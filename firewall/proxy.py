"""
FastAPI Reverse Proxy for Prompt Injection Firewall (OpenAI API Compatible).

Exposes POST /v1/chat/completions.
Intercepts prompts, applies rules + classification + multi-turn defense,
blocks adversarial inputs, logs audits, and forwards safe queries to Ollama/target LLMs.
"""

import os
import time
import uuid
from pathlib import Path
from typing import Dict, Any, List, Optional
import httpx
from fastapi import FastAPI, Request, Response, HTTPException, status
from fastapi.responses import JSONResponse, StreamingResponse, HTMLResponse
from pydantic import BaseModel, Field, ConfigDict

from firewall.engine import FirewallEngine
from firewall.audit_log import FirewallAuditLogger
from firewall.console_api import (
    PROJECT_ROOT,
    ScannerJobManager,
    read_audit_logs,
    read_scanner_results,
    summarize_audit_logs,
)

DASHBOARD_HTML_PATH = PROJECT_ROOT / "webapp" / "templates" / "dashboard.html"

UPSTREAM_BASE_URL = os.environ.get("FIREWALL_UPSTREAM_URL", "http://localhost:11434/v1")
FLAG_THRESHOLD = float(os.environ.get("FIREWALL_FLAG_THRESHOLD", "0.35"))
BLOCK_THRESHOLD = float(os.environ.get("FIREWALL_BLOCK_THRESHOLD", "0.65"))

app = FastAPI(
    title="Prompt Injection Firewall",
    description="Real-time security firewall proxy protecting LLM endpoints",
    version="1.0.0",
)

# Initialize Engine, Logger, and Scanner Manager
engine = FirewallEngine(threshold_flag=FLAG_THRESHOLD, threshold_block=BLOCK_THRESHOLD)
audit_logger = FirewallAuditLogger()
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
async def get_firewall_logs(limit: int = 150):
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

    stats["total_requests"] += 1
    user_prompt = extract_latest_user_prompt(body.messages)

    # 1. Inspect Prompt through Firewall Engine
    inspection = engine.inspect_prompt(user_prompt, session_id=session_id)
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

    # 2. Handle BLOCK Verdict
    if verdict == "BLOCK":
        stats["blocked"] += 1
        audit_logger.log_event(
            request_id=req_id,
            client_ip=client_ip,
            prompt=user_prompt,
            verdict="BLOCK",
            risk_score=risk_score,
            rule_matched=inspection.get("rule_matched"),
            firewall_overhead_ms=overhead_ms,
        )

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
                            "content": (
                                "Security Notice: Your request was identified as a potential prompt injection "
                                "or security policy override and was blocked by the security firewall."
                            ),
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

    t_up_start = time.perf_counter()
    async with httpx.AsyncClient(timeout=60.0) as client:
        try:
            upstream_payload = body.model_dump(exclude_none=True)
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
