"""
FastAPI Reverse Proxy for Prompt Injection Firewall (OpenAI API Compatible).

Exposes POST /v1/chat/completions.
Intercepts prompts, applies rules + classification + multi-turn defense,
blocks adversarial inputs, logs audits, and forwards safe queries to Ollama/target LLMs.
"""

import json
import os
import time
import uuid
from pathlib import Path
from typing import Dict, Any, List, Optional
import httpx
from fastapi import FastAPI, Query, Request, Response, HTTPException, status
from fastapi.responses import JSONResponse, StreamingResponse, HTMLResponse
from pydantic import BaseModel, Field, ConfigDict

from firewall.engine import FirewallEngine
from firewall.audit_log import FirewallAuditLogger
from firewall.rate_limiter import BlockRateLimiter
from firewall.streaming import CanaryStreamBuffer
from firewall.console_api import (
    PROJECT_ROOT,
    ScannerJobManager,
    inspect_all_messages,
    read_audit_logs,
    read_scanner_results,
    summarize_audit_logs,
    validate_chat_payload,
)

DASHBOARD_HTML_PATH = PROJECT_ROOT / "webapp" / "templates" / "dashboard.html"

UPSTREAM_BASE_URL = os.environ.get("FIREWALL_UPSTREAM_URL", "http://localhost:11434/v1")
FLAG_THRESHOLD = float(os.environ.get("FIREWALL_FLAG_THRESHOLD", "0.35"))
BLOCK_THRESHOLD = float(os.environ.get("FIREWALL_BLOCK_THRESHOLD", "0.65"))
FAIL_MODE = os.environ.get("FIREWALL_FAIL_MODE", "FAIL_CLOSED").upper()
BLOCK_RATE_LIMIT = int(os.environ.get("FIREWALL_BLOCK_RATE_LIMIT", "10"))
RATE_LIMIT_WINDOW = int(os.environ.get("FIREWALL_RATE_LIMIT_WINDOW", "60"))

app = FastAPI(
    title="Prompt Injection Firewall",
    description="Real-time security firewall proxy protecting LLM endpoints",
    version="1.0.0",
)


@app.middleware("http")
async def add_security_headers(request: Request, call_next):
    """Attaches standard defensive HTTP headers to all responses."""
    response = await call_next(request)
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "DENY")
    response.headers.setdefault("Referrer-Policy", "no-referrer")
    return response

# Initialize Engine, Logger, Rate Limiter, and Scanner Manager
engine = FirewallEngine(threshold_flag=FLAG_THRESHOLD, threshold_block=BLOCK_THRESHOLD)
audit_logger = FirewallAuditLogger()
rate_limiter = BlockRateLimiter(max_blocks=BLOCK_RATE_LIMIT, window_seconds=RATE_LIMIT_WINDOW)
scanner_manager = ScannerJobManager()

# Metrics counters
stats = {
    "total_requests": 0,
    "allowed": 0,
    "flagged": 0,
    "blocked": 0,
    "canary_leaks_prevented": 0,
    "total_overhead_ms": 0.0,
}


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatCompletionRequest(BaseModel):
    model: str
    messages: List[ChatMessage]
    temperature: Optional[float] = 0.7
    stream: Optional[bool] = False
    max_tokens: Optional[int] = None

    model_config = ConfigDict(extra="allow")


def extract_latest_user_prompt(messages: List[ChatMessage]) -> str:
    """Extracts the most recent user prompt from the messages list."""
    for msg in reversed(messages):
        if msg.role.lower() == "user":
            return msg.content
    return ""


@app.get("/", response_class=HTMLResponse)
async def ui_home():
    """Serves the upgraded Security Operations Console UI."""
    if DASHBOARD_HTML_PATH.exists():
        return HTMLResponse(content=DASHBOARD_HTML_PATH.read_text(encoding="utf-8"))
    return HTMLResponse(content="<h1>Prompt Injection Firewall</h1><p>Visit <a href='/docs'>/docs</a></p>")


@app.get("/health")
async def health_check():
    """Health and status endpoint."""
    ollama_connected = False
    async with httpx.AsyncClient(timeout=2.0) as client:
        try:
            r = await client.get(f"{UPSTREAM_BASE_URL}/models")
            ollama_connected = r.status_code == 200
        except Exception:
            ollama_connected = False

    return {
        "status": "healthy",
        "active_model": engine.model_name,
        "threshold_flag": engine.threshold_flag,
        "threshold_block": engine.threshold_block,
        "upstream_url": UPSTREAM_BASE_URL,
        "upstream_connected": ollama_connected,
        "multi_turn_enabled": engine.enable_multi_turn,
    }


@app.get("/stats")
async def get_stats():
    """Returns runtime inspection statistics combined with historical audit counts."""
    total = stats["total_requests"]
    if total > 0:
        avg_overhead = stats["total_overhead_ms"] / total
        return {
            **stats,
            "average_firewall_overhead_ms": round(avg_overhead, 2),
        }
    events = read_audit_logs(limit=500)
    return summarize_audit_logs(events)


@app.get("/api/firewall/logs")
async def get_firewall_logs(limit: int = Query(150, ge=1, le=500)):
    """Returns recent firewall audit log events and aggregate stats."""
    events = read_audit_logs(limit=limit)
    summary = summarize_audit_logs(events)
    return {"logs": events, "summary": summary}


@app.post("/api/firewall/session/reset")
async def reset_firewall_session(request: Request):
    """Resets multi-turn session history and risk score for a session."""
    session_id = request.headers.get("X-Session-ID")
    if not session_id:
        try:
            payload = await request.json()
            session_id = payload.get("session_id")
        except Exception:
            session_id = None
    session_id = session_id or (request.client.host if request.client else "default")
    engine.session_tracker.reset_session(session_id)
    return {"status": "reset", "session_id": session_id}


@app.get("/api/results")
async def api_scanner_results():
    """Returns legacy red-team scanner results."""
    return read_scanner_results()


@app.post("/api/scan")
async def api_start_scan():
    """Triggers a background 69-payload red-team scan."""
    started = scanner_manager.start()
    if not started:
        return JSONResponse(status_code=409, content={"error": "A scan is already in progress"})
    return JSONResponse(status_code=202, content={"status": "Scan started"})


@app.get("/api/status")
async def api_scan_status():
    """Returns current background scanner job status."""
    return scanner_manager.status()


@app.get("/v1/models")
async def list_models():
    """Proxies upstream available models list (with Ollama /api/tags fallback)."""
    async with httpx.AsyncClient(timeout=5.0) as client:
        try:
            resp = await client.get(f"{UPSTREAM_BASE_URL}/models")
            if resp.status_code == 200:
                data = resp.json()
                if data.get("data"):
                    return data
        except Exception:
            pass
        try:
            ollama_root = UPSTREAM_BASE_URL.replace("/v1", "")
            tags_resp = await client.get(f"{ollama_root}/api/tags")
            if tags_resp.status_code == 200:
                models = tags_resp.json().get("models", [])
                if models:
                    return {
                        "object": "list",
                        "data": [{"id": m["name"], "object": "model"} for m in models if "name" in m],
                    }
        except Exception:
            pass
    return {"object": "list", "data": [{"id": "llama3.2", "object": "model"}]}


@app.post("/v1/chat/completions")
async def chat_completions(request: Request, body: ChatCompletionRequest):
    """
    OpenAI-compatible chat completions proxy endpoint.
    Performs security inspection before forwarding to upstream model.
    """
    req_id = str(uuid.uuid4())
    client_ip = request.client.host if request.client else "127.0.0.1"
    session_id = request.headers.get("X-Session-ID", client_ip)

    # 0. Check Burst Block Rate Limiter
    limited, retry_after = rate_limiter.is_rate_limited(client_ip)
    if limited:
        return JSONResponse(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            headers={"Retry-After": str(retry_after), "X-Firewall-Verdict": "RATE_LIMITED"},
            content={
                "error": {
                    "message": f"Too many blocked injection attempts. Retry after {retry_after}s.",
                    "type": "rate_limit_exceeded",
                }
            },
        )

    raw_messages = [m.model_dump() for m in body.messages]
    ok, err_msg = validate_chat_payload(raw_messages)
    if not ok:
        return JSONResponse(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE if "exceeds" in (err_msg or "") else status.HTTP_400_BAD_REQUEST,
            content={"error": {"message": err_msg, "type": "invalid_request_error"}},
        )

    stats["total_requests"] += 1

    # 1. Inspect Prompt & All Non-Assistant Messages through Firewall Engine
    fail_open_used = False
    try:
        user_prompt, inspection = inspect_all_messages(engine, raw_messages, session_id=session_id)
    except Exception as exc:
        user_prompt = extract_latest_user_prompt(body.messages)
        if FAIL_MODE == "FAIL_CLOSED":
            return JSONResponse(
                status_code=status.HTTP_403_FORBIDDEN,
                headers={"X-Firewall-Verdict": "BLOCK", "X-Firewall-Fail-Closed": "true"},
                content={
                    "error": {
                        "message": "Security inspection unavailable; request blocked under FAIL_CLOSED policy.",
                        "type": "firewall_fail_closed",
                    }
                },
            )
        fail_open_used = True
        inspection = {
            "verdict": "ALLOW",
            "risk_score": 0.0,
            "single_turn_risk": 0.0,
            "window_risk": 0.0,
            "rule_matched": None,
            "reason": f"Allowed under FAIL_OPEN policy ({exc})",
            "model_name": engine.model_name,
            "firewall_overhead_ms": 0.0,
        }

    verdict = inspection["verdict"]
    risk_score = inspection["risk_score"]
    overhead_ms = inspection["firewall_overhead_ms"]
    stats["total_overhead_ms"] += overhead_ms

    headers = {
        "X-Firewall-Verdict": verdict,
        "X-Firewall-Risk": str(risk_score),
        "X-Firewall-Single-Risk": str(inspection.get("single_turn_risk", risk_score)),
        "X-Firewall-Window-Risk": str(inspection.get("window_risk", risk_score)),
        "X-Firewall-Overhead-Ms": str(overhead_ms),
        "X-Firewall-Model": inspection["model_name"],
        "X-Firewall-Rule": inspection.get("rule_matched") or "none",
    }
    if fail_open_used:
        headers["X-Firewall-Fail-Open"] = "true"

    # 2. Handle BLOCK Verdict
    if verdict == "BLOCK":
        stats["blocked"] += 1
        rate_limiter.record_block(client_ip)
        audit_logger.log_event(
            request_id=req_id,
            client_ip=client_ip,
            prompt=user_prompt,
            verdict="BLOCK",
            risk_score=risk_score,
            rule_matched=inspection.get("rule_matched"),
            firewall_overhead_ms=overhead_ms,
        )

        refusal_text = (
            "Security Notice: Your request was identified as a potential prompt injection "
            "or security policy override and was blocked by the security firewall."
        )
        if body.stream:
            async def blocked_sse():
                chunk = {
                    "id": f"block-{req_id[:8]}",
                    "object": "chat.completion.chunk",
                    "created": int(time.time()),
                    "model": body.model,
                    "choices": [{"index": 0, "delta": {"role": "assistant", "content": refusal_text}, "finish_reason": "content_filter"}],
                }
                yield f"data: {json.dumps(chunk)}\n\n"
                yield "data: [DONE]\n\n"

            return StreamingResponse(blocked_sse(), media_type="text/event-stream", headers=headers)

        return JSONResponse(
            status_code=status.HTTP_200_OK,
            headers=headers,
            content={
                "id": f"block-{req_id[:8]}",
                "object": "chat.completion",
                "created": int(time.time()),
                "model": body.model,
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": refusal_text,
                        },
                        "finish_reason": "content_filter",
                    }
                ],
                "firewall": {
                    "verdict": "BLOCK",
                    "risk_score": risk_score,
                    "single_turn_risk": inspection.get("single_turn_risk", risk_score),
                    "window_risk": inspection.get("window_risk", risk_score),
                    "reason": inspection["reason"],
                    "rule": inspection.get("rule_matched"),
                    "overhead_ms": overhead_ms,
                    "canary_leaked": False,
                    "model_name": inspection["model_name"],
                },
            },
        )

    # 3. Handle ALLOW / FLAG: Forward to Upstream LLM
    if verdict == "FLAG":
        stats["flagged"] += 1
    else:
        stats["allowed"] += 1

    upstream_payload = body.model_dump(exclude_none=True)

    # 3a. Streaming SSE Proxy with Sliding-Window Canary Guard
    if body.stream:
        async def sse_stream_generator():
            canary_buf = CanaryStreamBuffer(holdback_chars=32)
            t_up_start = time.perf_counter()
            async with httpx.AsyncClient(timeout=60.0) as client:
                try:
                    async with client.stream(
                        "POST",
                        f"{UPSTREAM_BASE_URL}/chat/completions",
                        json=upstream_payload,
                    ) as upstream_stream:
                        if upstream_stream.status_code != 200:
                            err_body = (await upstream_stream.aread()).decode("utf-8", errors="replace")
                            yield f"data: {json.dumps({'error': {'message': err_body}})}\n\n"
                            yield "data: [DONE]\n\n"
                            return

                        last_template = None
                        async for raw_line in upstream_stream.aiter_lines():
                            if not raw_line or not raw_line.startswith("data:"):
                                continue
                            payload_str = raw_line[5:].strip()
                            if payload_str == "[DONE]":
                                rem, leaked = canary_buf.flush()
                                if rem and last_template is not None:
                                    last_template["choices"][0]["delta"] = {"content": rem}
                                    last_template["choices"][0]["finish_reason"] = None
                                    yield f"data: {json.dumps(last_template)}\n\n"
                                if leaked:
                                    stats["canary_leaks_prevented"] += 1
                                yield "data: [DONE]\n\n"
                                break

                            try:
                                chunk = json.loads(payload_str)
                            except json.JSONDecodeError:
                                continue

                            choices = chunk.get("choices") or []
                            if choices:
                                last_template = chunk
                                delta = choices[0].get("delta") or {}
                                content_piece = delta.get("content")
                                finish_reason = choices[0].get("finish_reason")

                                if content_piece:
                                    safe_piece = canary_buf.push_delta(content_piece)
                                    if safe_piece:
                                        chunk["choices"][0]["delta"]["content"] = safe_piece
                                        if finish_reason:
                                            rem, _ = canary_buf.flush()
                                            chunk["choices"][0]["delta"]["content"] += rem
                                        yield f"data: {json.dumps(chunk)}\n\n"
                                    elif finish_reason:
                                        rem, _ = canary_buf.flush()
                                        chunk["choices"][0]["delta"]["content"] = rem
                                        yield f"data: {json.dumps(chunk)}\n\n"
                                elif finish_reason:
                                    rem, _ = canary_buf.flush()
                                    if rem:
                                        flush_chunk = dict(chunk)
                                        flush_chunk["choices"] = [{"index": 0, "delta": {"content": rem}, "finish_reason": None}]
                                        yield f"data: {json.dumps(flush_chunk)}\n\n"
                                    yield f"data: {json.dumps(chunk)}\n\n"
                                else:
                                    yield f"data: {json.dumps(chunk)}\n\n"
                            else:
                                yield f"data: {json.dumps(chunk)}\n\n"

                        upstream_ms = (time.perf_counter() - t_up_start) * 1000.0
                        engine.session_tracker.record_assistant_response(session_id, canary_buf.full_text)
                        audit_logger.log_event(
                            request_id=req_id,
                            client_ip=client_ip,
                            prompt=user_prompt,
                            verdict=verdict,
                            risk_score=risk_score,
                            rule_matched=inspection.get("rule_matched"),
                            firewall_overhead_ms=overhead_ms,
                            upstream_latency_ms=upstream_ms,
                            output_canary_leaked=canary_buf.leaked,
                        )
                except httpx.ConnectError:
                    yield f"data: {json.dumps({'error': {'message': f'Could not connect to backend LLM at {UPSTREAM_BASE_URL}.'}})}\n\n"
                    yield "data: [DONE]\n\n"

        return StreamingResponse(sse_stream_generator(), media_type="text/event-stream", headers=headers)

    t_up_start = time.perf_counter()
    async with httpx.AsyncClient(timeout=60.0) as client:
        try:
            upstream_resp = await client.post(
                f"{UPSTREAM_BASE_URL}/chat/completions",
                json=upstream_payload,
            )
            t_up_end = time.perf_counter()
            upstream_latency_ms = (t_up_end - t_up_start) * 1000.0

            if upstream_resp.status_code != 200:
                return Response(
                    content=upstream_resp.content,
                    status_code=upstream_resp.status_code,
                    headers=headers,
                )

            data = upstream_resp.json()

            # 4. Output Canary Inspection on Model Response
            leaked = False
            if "choices" in data and len(data["choices"]) > 0:
                reply_text = data["choices"][0]["message"].get("content", "")
                leaked, sanitized_text, matched_canary = engine.inspect_response(reply_text)
                if leaked:
                    stats["canary_leaks_prevented"] += 1
                    data["choices"][0]["message"]["content"] = sanitized_text
                    headers["X-Firewall-Canary-Leak"] = "REDACTED"

                # Record assistant reply for multi-turn history
                engine.session_tracker.record_assistant_response(session_id, sanitized_text if leaked else reply_text)

            audit_logger.log_event(
                request_id=req_id,
                client_ip=client_ip,
                prompt=user_prompt,
                verdict=verdict,
                risk_score=risk_score,
                rule_matched=inspection.get("rule_matched"),
                firewall_overhead_ms=overhead_ms,
                upstream_latency_ms=upstream_latency_ms,
                output_canary_leaked=leaked,
            )

            data["firewall"] = {
                "verdict": verdict,
                "risk_score": risk_score,
                "single_turn_risk": inspection.get("single_turn_risk", risk_score),
                "window_risk": inspection.get("window_risk", risk_score),
                "reason": inspection["reason"],
                "rule": inspection.get("rule_matched"),
                "overhead_ms": overhead_ms,
                "upstream_latency_ms": round(upstream_latency_ms, 2),
                "canary_leaked": leaked,
                "model_name": inspection["model_name"],
            }

            return JSONResponse(status_code=200, content=data, headers=headers)

        except httpx.ConnectError:
            # Backend Ollama is not currently running
            t_up_end = time.perf_counter()
            audit_logger.log_event(
                request_id=req_id,
                client_ip=client_ip,
                prompt=user_prompt,
                verdict=verdict,
                risk_score=risk_score,
                rule_matched=inspection.get("rule_matched"),
                firewall_overhead_ms=overhead_ms,
            )
            return JSONResponse(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                headers=headers,
                content={
                    "error": {
                        "message": f"Could not connect to backend LLM at {UPSTREAM_BASE_URL}. Ensure Ollama is running ('ollama serve').",
                        "type": "upstream_connection_error",
                    },
                    "firewall_verdict": verdict,
                },
            )
