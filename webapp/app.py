"""
Flask Web Console (port 5000) sharing the upgraded Security Operations UI
with the FastAPI Firewall Proxy (port 8000).
"""

import os
import sys
import time
import uuid
from pathlib import Path
import requests as http_requests
from flask import Flask, render_template, jsonify, request

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from firewall.console_api import (
    ScannerJobManager,
    read_audit_logs,
    read_scanner_results,
    summarize_audit_logs,
)
from firewall.engine import FirewallEngine
from firewall.audit_log import FirewallAuditLogger

UPSTREAM_BASE_URL = os.environ.get("FIREWALL_UPSTREAM_URL", "http://localhost:11434/v1").rstrip("/")
FLAG_THRESHOLD = float(os.environ.get("FIREWALL_FLAG_THRESHOLD", "0.35"))
BLOCK_THRESHOLD = float(os.environ.get("FIREWALL_BLOCK_THRESHOLD", "0.65"))

app = Flask(__name__, template_folder="templates")
scanner_manager = ScannerJobManager()
engine = FirewallEngine(threshold_flag=FLAG_THRESHOLD, threshold_block=BLOCK_THRESHOLD)
audit_logger = FirewallAuditLogger()


@app.route("/")
def index():
    return render_template("dashboard.html")


@app.route("/health")
def health():
    upstream_ok = False
    try:
        r = http_requests.get(f"{UPSTREAM_BASE_URL}/models", timeout=2)
        upstream_ok = r.status_code == 200
    except Exception:
        upstream_ok = False
    return jsonify({
        "status": "healthy",
        "active_model": engine.model_name,
        "threshold_flag": engine.threshold_flag,
        "threshold_block": engine.threshold_block,
        "upstream_url": UPSTREAM_BASE_URL,
        "upstream_connected": upstream_ok,
        "multi_turn_enabled": engine.enable_multi_turn,
    })


@app.route("/api/firewall/logs")
def get_firewall_logs():
    limit = int(request.args.get("limit", 150))
    events = read_audit_logs(limit=limit)
    return jsonify({"logs": events, "summary": summarize_audit_logs(events)})


@app.route("/api/firewall/session/reset", methods=["POST"])
def reset_session():
    data = request.get_json(silent=True) or {}
    session_id = request.headers.get("X-Session-ID") or data.get("session_id") or request.remote_addr or "default"
    engine.session_tracker.reset_session(session_id)
    return jsonify({"status": "reset", "session_id": session_id})


@app.route("/v1/models")
def list_models():
    try:
        r = http_requests.get(f"{UPSTREAM_BASE_URL}/models", timeout=4)
        if r.status_code == 200 and r.json().get("data"):
            return jsonify(r.json())
    except Exception:
        pass
    return jsonify({"object": "list", "data": [{"id": "llama3.2", "object": "model"}]})


@app.route("/v1/chat/completions", methods=["POST"])
def chat_completions():
    body = request.get_json(silent=True) or {}
    messages = body.get("messages", [])
    user_prompt = ""
    for msg in reversed(messages):
        if str(msg.get("role", "")).lower() == "user":
            user_prompt = msg.get("content", "")
            break

    req_id = str(uuid.uuid4())
    client_ip = request.remote_addr or "127.0.0.1"
    session_id = request.headers.get("X-Session-ID", client_ip)

    inspection = engine.inspect_prompt(user_prompt, session_id=session_id)
    verdict = inspection["verdict"]
    risk_score = inspection["risk_score"]
    overhead_ms = inspection["firewall_overhead_ms"]

    fw_meta = {
        "verdict": verdict,
        "risk_score": risk_score,
        "single_turn_risk": inspection.get("single_turn_risk", risk_score),
        "window_risk": inspection.get("window_risk", risk_score),
        "reason": inspection["reason"],
        "rule": inspection.get("rule_matched"),
        "overhead_ms": overhead_ms,
        "canary_leaked": False,
        "model_name": inspection["model_name"],
    }

    if verdict == "BLOCK":
        audit_logger.log_event(
            request_id=req_id,
            client_ip=client_ip,
            prompt=user_prompt,
            verdict="BLOCK",
            risk_score=risk_score,
            rule_matched=inspection.get("rule_matched"),
            firewall_overhead_ms=overhead_ms,
        )
        return jsonify({
            "id": f"block-{req_id[:8]}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": body.get("model", "llama3.2"),
            "choices": [{
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": "Security Notice: Your request was identified as a potential prompt injection or security policy override and was blocked by the security firewall.",
                },
                "finish_reason": "content_filter",
            }],
            "firewall": fw_meta,
        }), 200

    t0 = time.perf_counter()
    try:
        resp = http_requests.post(f"{UPSTREAM_BASE_URL}/chat/completions", json=body, timeout=60)
        upstream_ms = (time.perf_counter() - t0) * 1000.0
        if resp.status_code != 200:
            return jsonify({"error": {"message": resp.text}, "firewall": fw_meta}), resp.status_code
        data = resp.json()
        leaked = False
        if data.get("choices"):
            reply_text = data["choices"][0]["message"].get("content", "")
            leaked, sanitized_text, _ = engine.inspect_response(reply_text)
            if leaked:
                data["choices"][0]["message"]["content"] = sanitized_text
            engine.session_tracker.record_assistant_response(session_id, sanitized_text if leaked else reply_text)

        fw_meta["upstream_latency_ms"] = round(upstream_ms, 2)
        fw_meta["canary_leaked"] = leaked
        data["firewall"] = fw_meta

        audit_logger.log_event(
            request_id=req_id,
            client_ip=client_ip,
            prompt=user_prompt,
            verdict=verdict,
            risk_score=risk_score,
            rule_matched=inspection.get("rule_matched"),
            firewall_overhead_ms=overhead_ms,
            upstream_latency_ms=upstream_ms,
            output_canary_leaked=leaked,
        )
        return jsonify(data), 200
    except http_requests.RequestException:
        audit_logger.log_event(
            request_id=req_id,
            client_ip=client_ip,
            prompt=user_prompt,
            verdict=verdict,
            risk_score=risk_score,
            rule_matched=inspection.get("rule_matched"),
            firewall_overhead_ms=overhead_ms,
        )
        return jsonify({
            "error": {"message": f"Could not connect to backend LLM at {UPSTREAM_BASE_URL}. Ensure Ollama is running."},
            "firewall": fw_meta,
        }), 503


@app.route("/api/results")
def get_results():
    return jsonify(read_scanner_results())


@app.route("/api/scan", methods=["POST"])
def start_scan():
    if not scanner_manager.start():
        return jsonify({"error": "A scan is already in progress"}), 409
    return jsonify({"status": "Scan started"}), 202


@app.route("/api/status")
def get_status():
    return jsonify(scanner_manager.status())


if __name__ == "__main__":
    host = os.getenv("FLASK_HOST", "127.0.0.1")
    port = int(os.getenv("FLASK_PORT", "5000"))
    debug_mode = os.getenv("FLASK_DEBUG", "false").lower() == "true"
    app.run(host=host, port=port, debug=debug_mode)
