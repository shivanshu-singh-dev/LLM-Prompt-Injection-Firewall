"""
FastAPI Reverse Proxy & Layer 7 Multi-App LLM Security Gateway.

Exposes:
- POST /v1/chat/completions (OpenAI Chat Completions compatible, auth required)
- POST /v1/gateway (Custom JSON protocol via safe RFC 6901 JSON Pointers, auth required)
- GET / (Security Operations Console UI)
- GET /health, /stats, /v1/models
"""

import json
import os
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import httpx
from fastapi import FastAPI, Query, Request, Response, status
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel, ConfigDict

from firewall.audit_log import FirewallAuditLogger
from firewall.auth import AuthenticationError, FirewallAuthManager, build_upstream_headers
from firewall.console_api import (
    PROJECT_ROOT,
    ScannerJobManager,
    inspect_all_messages,
    read_audit_logs,
    read_scanner_results,
    summarize_audit_logs,
    validate_chat_payload,
)
from firewall.engine import FirewallEngine
from firewall.json_pointer import get_by_pointer
from firewall.output_policy import OutputPolicyEngine
from firewall.rate_limiter import BlockRateLimiter
from firewall.registry import FirewallRegistry
from firewall.ssrf import SSRFViolationError, create_safe_async_client
from firewall.tool_guard import ToolSecurityError, inspect_response_tool_calls, validate_request_tools

DASHBOARD_HTML_PATH = PROJECT_ROOT / "webapp" / "templates" / "dashboard.html"

UPSTREAM_BASE_URL = os.environ.get("FIREWALL_UPSTREAM_URL", "http://localhost:11434/v1").rstrip("/")
FLAG_THRESHOLD = float(os.environ.get("FIREWALL_FLAG_THRESHOLD", "0.35"))
BLOCK_THRESHOLD = float(os.environ.get("FIREWALL_BLOCK_THRESHOLD", "0.65"))
FAIL_MODE = os.environ.get("FIREWALL_FAIL_MODE", "FAIL_CLOSED").upper()
BLOCK_RATE_LIMIT = int(os.environ.get("FIREWALL_BLOCK_RATE_LIMIT", "10"))
RATE_LIMIT_WINDOW = int(os.environ.get("FIREWALL_RATE_LIMIT_WINDOW", "60"))

SUPPORTED_ROLES = {"system", "developer", "user", "assistant", "tool", "function"}

app = FastAPI(
    title="Prompt Injection Firewall",
    description="Layer 7 Multi-Application LLM Security Gateway",
    version="2.0.0",
)


@app.middleware("http")
async def add_security_headers(request: Request, call_next):
    """Attaches standard defensive HTTP headers to all responses."""
    response = await call_next(request)
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "DENY")
    response.headers.setdefault("Referrer-Policy", "no-referrer")
    return response


# Core Gateway Subsystems
registry = FirewallRegistry()
auth_manager = FirewallAuthManager(registry=registry)
engine = FirewallEngine(threshold_flag=FLAG_THRESHOLD, threshold_block=BLOCK_THRESHOLD)
output_policy = OutputPolicyEngine()
audit_logger = FirewallAuditLogger()
rate_limiter = BlockRateLimiter(max_blocks=BLOCK_RATE_LIMIT, window_seconds=RATE_LIMIT_WINDOW)
scanner_manager = ScannerJobManager()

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
    content: Any


class ChatCompletionRequest(BaseModel):
    model: str
    messages: List[ChatMessage]
    temperature: Optional[float] = 0.7
    stream: Optional[bool] = False
    max_tokens: Optional[int] = None

    model_config = ConfigDict(extra="allow")


def _normalize_openai_messages(raw_messages: Any) -> List[Dict[str, Any]]:
    """Validates OpenAI messages structure and rejects unsupported non-text modalities."""
    if not isinstance(raw_messages, list) or not raw_messages:
        raise ValueError("messages must be a non-empty list")

    normalized: List[Dict[str, Any]] = []
    for idx, msg in enumerate(raw_messages):
        if not isinstance(msg, dict):
            raise ValueError(f"messages[{idx}] must be an object")
        role = str(msg.get("role", "")).lower().strip()
        if role not in SUPPORTED_ROLES:
            raise ValueError(f"Unsupported role '{role}' at messages[{idx}]")

        content = msg.get("content")
        if isinstance(content, str):
            text_content = content
        elif isinstance(content, list):
            parts: List[str] = []
            for p_idx, part in enumerate(content):
                if not isinstance(part, dict) or part.get("type") != "text" or not isinstance(part.get("text"), str):
                    raise ValueError(f"Unsupported input modality at messages[{idx}].content[{p_idx}]; only text is supported")
                parts.append(part["text"])
            text_content = "\n".join(parts)
        elif content is None and role == "assistant" and ("tool_calls" in msg or "function_call" in msg):
            text_content = ""
        else:
            raise ValueError(f"Unsupported content type at messages[{idx}]")

        normalized.append({"role": role, "content": text_content})
    return normalized


@app.get("/", response_class=HTMLResponse)
async def ui_home():
    """Serves the Security Operations Console UI."""
    if DASHBOARD_HTML_PATH.exists():
        return HTMLResponse(content=DASHBOARD_HTML_PATH.read_text(encoding="utf-8"))
    return HTMLResponse(content="<h1>Prompt Injection Firewall</h1><p>Visit <a href='/docs'>/docs</a></p>")


@app.get("/health")
async def health_check():
    """Health and status endpoint."""
    ollama_connected = False
    try:
        async with create_safe_async_client(
            f"{UPSTREAM_BASE_URL}/models",
            target_id="default_ollama",
            timeout_sec=2.0,
        ) as client:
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
    try:
        async with create_safe_async_client(
            f"{UPSTREAM_BASE_URL}/models",
            target_id="default_ollama",
            timeout_sec=4.0,
        ) as client:
            resp = await client.get(f"{UPSTREAM_BASE_URL}/models")
            if resp.status_code == 200:
                data = resp.json()
                if data.get("data"):
                    return data
    except Exception:
        pass
    return {"object": "list", "data": [{"id": "llama3.2", "object": "model"}]}


async def _execute_gateway_request(request: Request, expected_protocol: str) -> Response:
    """Unified L7 gateway pipeline enforcing auth, target binding, SSRF, L1-L4 & tool security."""
    req_id = str(uuid.uuid4())
    client_ip = request.client.host if request.client else "127.0.0.1"

    # 1. Authenticate caller and resolve server-bound target
    try:
        ctx = auth_manager.authenticate(
            x_firewall_key=request.headers.get("X-Firewall-Key"),
            authorization_header=request.headers.get("Authorization"),
        )
    except AuthenticationError as exc:
        return JSONResponse(
            status_code=exc.status_code,
            content={"error": {"message": exc.message, "type": "authentication_error"}},
        )

    app_rec = ctx.app
    target = ctx.target

    if target.protocol != expected_protocol:
        return JSONResponse(
            status_code=status.HTTP_400_BAD_REQUEST,
            content={"error": {"message": f"Target '{target.target_id}' requires protocol '{target.protocol}'", "type": "invalid_request_error"}},
        )

    # 2. Content-Type & body size validation
    content_type = request.headers.get("content-type", "").lower()
    if "application/json" not in content_type:
        return JSONResponse(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            content={"error": {"message": "Content-Type must be application/json", "type": "invalid_request_error"}},
        )

    raw_bytes = await request.body()
    if len(raw_bytes) > app_rec.max_request_bytes:
        return JSONResponse(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            content={"error": {"message": f"Request body exceeds max_request_bytes ({app_rec.max_request_bytes})", "type": "invalid_request_error"}},
        )

    try:
        body = json.loads(raw_bytes.decode("utf-8"))
    except Exception:
        return JSONResponse(
            status_code=status.HTTP_400_BAD_REQUEST,
            content={"error": {"message": "Malformed JSON request body", "type": "invalid_request_error"}},
        )

    if not isinstance(body, dict):
        return JSONResponse(
            status_code=status.HTTP_400_BAD_REQUEST,
            content={"error": {"message": "JSON request body must be an object", "type": "invalid_request_error"}},
        )

    # 3. Reject streaming requests (no uninspected tokens released)
    if body.get("stream") is True:
        return JSONResponse(
            status_code=status.HTTP_400_BAD_REQUEST,
            content={"error": {"message": "Streaming (stream=true) is disabled; complete response inspection is required.", "type": "unsupported_parameter"}},
        )

    # 4. Model authorization
    requested_model = body.get("model")
    if expected_protocol == "openai_chat" and not isinstance(requested_model, str):
        return JSONResponse(
            status_code=status.HTTP_400_BAD_REQUEST,
            content={"error": {"message": "Field 'model' is required", "type": "invalid_request_error"}},
        )

    if requested_model is not None:
        if "*" not in app_rec.allowed_models and requested_model not in app_rec.allowed_models:
            return JSONResponse(
                status_code=status.HTTP_403_FORBIDDEN,
                content={"error": {"message": f"Model '{requested_model}' is not authorized for application '{app_rec.app_id}'", "type": "model_not_authorized"}},
            )
        if "*" not in target.allowed_models and requested_model not in target.allowed_models:
            return JSONResponse(
                status_code=status.HTTP_403_FORBIDDEN,
                content={"error": {"message": f"Model '{requested_model}' is not allowed on target '{target.target_id}'", "type": "model_not_authorized"}},
            )

    # 5. Rate limiter check
    rate_key = f"{app_rec.app_id}:{client_ip}"
    limited, retry_after = rate_limiter.is_rate_limited(rate_key)
    if limited:
        return JSONResponse(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            headers={"Retry-After": str(retry_after), "X-Firewall-Verdict": "RATE_LIMITED"},
            content={"error": {"message": f"Too many blocked injection attempts. Retry after {retry_after}s.", "type": "rate_limit_exceeded"}},
        )

    # 6. Validate protocol-specific input structure, modalities, and request tools
    try:
        if expected_protocol == "openai_chat":
            normalized_msgs = _normalize_openai_messages(body.get("messages"))
            ok, err_msg = validate_chat_payload(normalized_msgs)
            if not ok:
                return JSONResponse(
                    status_code=status.HTTP_413_CONTENT_TOO_LARGE if "exceeds" in (err_msg or "") else status.HTTP_400_BAD_REQUEST,
                    content={"error": {"message": err_msg, "type": "invalid_request_error"}},
                )
            validate_request_tools(body, app_rec.allowed_tools)
        else:
            extracted = get_by_pointer(body, target.input_path)
            if not isinstance(extracted, str) or not extracted.strip():
                raise ValueError(f"input_path '{target.input_path}' must resolve to a non-empty string")
            validate_request_tools(body, app_rec.allowed_tools)
    except ToolSecurityError as exc:
        return JSONResponse(
            status_code=exc.status_code,
            content={"error": {"message": exc.message, "type": "tool_policy_violation"}},
        )
    except (ValueError, KeyError, IndexError, TypeError) as exc:
        return JSONResponse(
            status_code=status.HTTP_400_BAD_REQUEST,
            content={"error": {"message": str(exc), "type": "invalid_request_error"}},
        )

    # 7. Inbound L1-L3 inspection
    stats["total_requests"] += 1
    raw_session_id = request.headers.get("X-Session-ID", client_ip)
    scoped_session_id = f"{app_rec.app_id}:{raw_session_id}"
    fail_open_used = False

    try:
        if expected_protocol == "openai_chat":
            user_prompt, inspection = inspect_all_messages(engine, normalized_msgs, session_id=scoped_session_id)
        else:
            user_prompt = str(get_by_pointer(body, target.input_path))
            inspection = engine.inspect_prompt(user_prompt, session_id=scoped_session_id)
    except Exception as exc:
        if FAIL_MODE == "FAIL_CLOSED":
            return JSONResponse(
                status_code=status.HTTP_403_FORBIDDEN,
                headers={"X-Firewall-Verdict": "BLOCK", "X-Firewall-Fail-Closed": "true"},
                content={"error": {"message": "Security inspection unavailable; request blocked under FAIL_CLOSED policy.", "type": "firewall_fail_closed"}},
            )
        fail_open_used = True
        user_prompt = ""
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

    if verdict == "BLOCK":
        stats["blocked"] += 1
        rate_limiter.record_block(rate_key)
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
        return JSONResponse(
            status_code=status.HTTP_200_OK,
            headers=headers,
            content={
                "id": f"block-{req_id[:8]}",
                "object": "chat.completion",
                "created": int(time.time()),
                "model": requested_model or target.target_id,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": refusal_text},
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

    if verdict == "FLAG":
        stats["flagged"] += 1
    else:
        stats["allowed"] += 1

    # 8. SSRF-safe upstream forwarding with explicit header allowlist
    try:
        upstream_headers = build_upstream_headers(target)
        safe_client = create_safe_async_client(
            target_url=target.target_url,
            target_id=target.target_id,
            timeout_sec=target.timeout_sec,
        )
    except SSRFViolationError as exc:
        return JSONResponse(
            status_code=exc.status_code,
            headers=headers,
            content={"error": {"message": exc.message, "type": "ssrf_policy_violation"}},
        )
    except RuntimeError as exc:
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            headers=headers,
            content={"error": {"message": str(exc), "type": "gateway_configuration_error"}},
        )

    t_up_start = time.perf_counter()
    try:
        async with safe_client as client:
            upstream_resp = await client.post(
                target.target_url,
                json=body,
                headers=upstream_headers,
            )
    except httpx.TimeoutException:
        return JSONResponse(
            status_code=status.HTTP_504_GATEWAY_TIMEOUT,
            headers=headers,
            content={"error": {"message": "Upstream LLM request timed out", "type": "upstream_timeout"}},
        )
    except SSRFViolationError as exc:
        return JSONResponse(
            status_code=exc.status_code,
            headers=headers,
            content={"error": {"message": exc.message, "type": "ssrf_policy_violation"}},
        )
    except httpx.ConnectError:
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
            content={"error": {"message": f"Could not connect to upstream target '{target.target_id}'.", "type": "upstream_connection_error"}},
        )

    upstream_latency_ms = (time.perf_counter() - t_up_start) * 1000.0

    # 9. Reject unexpected upstream SSE streams, redirects, oversized or malformed responses
    if 300 <= upstream_resp.status_code < 400:
        return JSONResponse(
            status_code=status.HTTP_502_BAD_GATEWAY,
            headers=headers,
            content={"error": {"message": "Upstream HTTP redirects are prohibited", "type": "upstream_redirect_blocked"}},
        )

    upstream_ct = upstream_resp.headers.get("content-type", "").lower()
    if "text/event-stream" in upstream_ct:
        return JSONResponse(
            status_code=status.HTTP_502_BAD_GATEWAY,
            headers=headers,
            content={"error": {"message": "Unexpected streaming SSE response from upstream rejected", "type": "unexpected_upstream_stream"}},
        )

    if len(upstream_resp.content) > app_rec.max_response_bytes:
        return JSONResponse(
            status_code=status.HTTP_502_BAD_GATEWAY,
            headers=headers,
            content={"error": {"message": f"Upstream response exceeds max_response_bytes ({app_rec.max_response_bytes})", "type": "upstream_response_too_large"}},
        )

    if upstream_resp.status_code != 200:
        return JSONResponse(
            status_code=status.HTTP_502_BAD_GATEWAY if upstream_resp.status_code >= 500 else upstream_resp.status_code,
            headers=headers,
            content={"error": {"message": f"Upstream returned HTTP {upstream_resp.status_code}", "type": "upstream_error"}},
        )

    try:
        data = upstream_resp.json()
    except Exception:
        return JSONResponse(
            status_code=status.HTTP_502_BAD_GATEWAY,
            headers=headers,
            content={"error": {"message": "Malformed JSON response from upstream", "type": "upstream_malformed_json"}},
        )

    if not isinstance(data, dict):
        return JSONResponse(
            status_code=status.HTTP_502_BAD_GATEWAY,
            headers=headers,
            content={"error": {"message": "Upstream JSON response must be an object", "type": "upstream_malformed_json"}},
        )

    # 10. Tool-call inspection & nested output policy (Canary + Secrets + PII)
    try:
        inspect_response_tool_calls(data, app_rec.allowed_tools, output_policy=output_policy)
    except ToolSecurityError as exc:
        return JSONResponse(
            status_code=exc.status_code,
            headers=headers,
            content={"error": {"message": exc.message, "type": "tool_policy_violation"}},
        )

    policy_res = output_policy.inspect_payload(data)
    if policy_res.canary_leaked:
        stats["canary_leaks_prevented"] += 1
        headers["X-Firewall-Canary-Leak"] = "REDACTED"

    if policy_res.action == "block":
        return JSONResponse(
            status_code=status.HTTP_403_FORBIDDEN,
            headers=headers,
            content={"error": {"message": "Upstream response blocked by output security policy", "type": "output_policy_blocked"}},
        )

    sanitized_data = policy_res.sanitized_data
    assistant_reply = ""
    if expected_protocol == "openai_chat" and isinstance(sanitized_data.get("choices"), list) and sanitized_data["choices"]:
        assistant_reply = str((sanitized_data["choices"][0].get("message") or {}).get("content", ""))
    elif expected_protocol == "custom_json":
        try:
            assistant_reply = str(get_by_pointer(sanitized_data, target.response_path))
        except Exception:
            assistant_reply = ""

    engine.session_tracker.record_assistant_response(scoped_session_id, assistant_reply)

    audit_logger.log_event(
        request_id=req_id,
        client_ip=client_ip,
        prompt=user_prompt,
        verdict=verdict,
        risk_score=risk_score,
        rule_matched=inspection.get("rule_matched"),
        firewall_overhead_ms=overhead_ms,
        upstream_latency_ms=upstream_latency_ms,
        output_canary_leaked=policy_res.canary_leaked,
    )

    sanitized_data["firewall"] = {
        "verdict": verdict,
        "risk_score": risk_score,
        "single_turn_risk": inspection.get("single_turn_risk", risk_score),
        "window_risk": inspection.get("window_risk", risk_score),
        "reason": inspection["reason"],
        "rule": inspection.get("rule_matched"),
        "overhead_ms": overhead_ms,
        "upstream_latency_ms": round(upstream_latency_ms, 2),
        "canary_leaked": policy_res.canary_leaked,
        "output_action": policy_res.action,
        "model_name": inspection["model_name"],
        "app_id": app_rec.app_id,
        "target_id": target.target_id,
    }

    return JSONResponse(status_code=200, content=sanitized_data, headers=headers)


@app.post("/v1/chat/completions")
async def chat_completions(request: Request):
    """OpenAI-compatible Chat Completions gateway endpoint."""
    return await _execute_gateway_request(request, expected_protocol="openai_chat")


@app.post("/v1/gateway")
async def custom_gateway(request: Request):
    """Custom JSON gateway endpoint using safe RFC 6901 JSON Pointer extraction."""
    return await _execute_gateway_request(request, expected_protocol="custom_json")
