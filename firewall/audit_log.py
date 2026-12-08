"""
Sanitized Security Audit Logger & Query Engine (Stage 4).

Writes structured audit metadata both to a non-blocking JSONL file and into
the SQLite audit_events table (when a registry is attached) for filtering by
app_id, target_id, verdict, and time range.

NEVER records plaintext firewall keys, upstream API secrets, Authorization headers,
sensitive tool arguments, or unredacted prompts/responses by default.
"""

import atexit
from datetime import datetime, timezone
import json
import os
import queue
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional


class FirewallAuditLogger:
    """Thread-safe sanitized JSONL + optional SQLite audit logger."""

    def __init__(self, log_file: Optional[str] = None, registry: Optional[Any] = None):
        resolved_log = log_file or os.environ.get("FIREWALL_AUDIT_LOG_FILE", "logs/firewall_audit.jsonl")
        self.log_path = Path(resolved_log)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.registry = registry
        self._queue: "queue.Queue[Optional[Dict[str, Any]]]" = queue.Queue()
        self._worker = threading.Thread(target=self._writer_loop, daemon=True)
        self._worker.start()
        atexit.register(self.flush)

    def _writer_loop(self):
        while True:
            event = self._queue.get()
            if event is None:
                self._queue.task_done()
                break
            try:
                with open(self.log_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(event, ensure_ascii=False) + "\n")
                if self.registry is not None:
                    with self.registry._write_tx() as conn:
                        conn.execute(
                            """
                            INSERT INTO audit_events (
                                request_id, timestamp, app_id, key_id, target_id, model,
                                verdict, enforcement_action, reason_codes, rate_limit_result,
                                status_code, latency_ms, token_usage
                            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                            """,
                            (
                                event["request_id"],
                                event["timestamp"],
                                event.get("app_id"),
                                event.get("key_id"),
                                event.get("target_id"),
                                event.get("model"),
                                event.get("verdict"),
                                event.get("enforcement_action"),
                                json.dumps(event.get("reason_codes", [])),
                                event.get("rate_limit_result"),
                                int(event.get("status_code", 200)),
                                float(event.get("latency_ms", 0.0)),
                                int(event.get("token_usage", 0)),
                            ),
                        )
            except Exception as exc:
                print(f"[AuditLogger] Warning: Failed to write audit log: {exc}")
            finally:
                self._queue.task_done()

    def log_event(
        self,
        request_id: str,
        client_ip: str = "",
        prompt: str = "",
        verdict: str = "ALLOW",
        risk_score: float = 0.0,
        rule_matched: Optional[str] = None,
        firewall_overhead_ms: float = 0.0,
        upstream_latency_ms: float = 0.0,
        output_canary_leaked: bool = False,
        app_id: Optional[str] = None,
        key_id: Optional[str] = None,
        target_id: Optional[str] = None,
        model: Optional[str] = None,
        enforcement_action: Optional[str] = None,
        reason_codes: Optional[List[str]] = None,
        rate_limit_result: str = "ok",
        status_code: int = 200,
        token_usage: int = 0,
    ):
        """Enqueues a sanitized audit event without blocking or storing raw secrets/prompts."""
        log_prompts = os.environ.get("FIREWALL_LOG_PROMPTS", "false").lower() == "true"
        reasons = list(reason_codes or [])
        if rule_matched and rule_matched not in reasons:
            reasons.append(rule_matched)
        if output_canary_leaked and "canary_leaked" not in reasons:
            reasons.append("canary_leaked")

        event: Dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "request_id": request_id,
            "app_id": app_id,
            "key_id": key_id,
            "target_id": target_id,
            "model": model,
            "verdict": verdict,
            "enforcement_action": enforcement_action or verdict.lower(),
            "risk_score": round(float(risk_score), 4),
            "rule_matched": rule_matched,
            "reason_codes": reasons,
            "rate_limit_result": rate_limit_result,
            "status_code": int(status_code),
            "output_canary_leaked": bool(output_canary_leaked),
            "firewall_overhead_ms": round(float(firewall_overhead_ms), 2),
            "upstream_latency_ms": round(float(upstream_latency_ms), 2),
            "latency_ms": round(float(firewall_overhead_ms) + float(upstream_latency_ms), 2),
            "token_usage": int(token_usage),
        }
        if log_prompts and prompt:
            event["prompt_preview"] = prompt[:120] + ("..." if len(prompt) > 120 else "")
        self._queue.put_nowait(event)

    def query_events(
        self,
        app_id: Optional[str] = None,
        target_id: Optional[str] = None,
        verdict: Optional[str] = None,
        start_time: Optional[str] = None,
        end_time: Optional[str] = None,
        limit: int = 150,
    ) -> List[Dict[str, Any]]:
        """Queries sanitized audit events from SQLite with optional filters."""
        if self.registry is None:
            return []

        clauses = []
        params: List[Any] = []
        if app_id:
            clauses.append("app_id = ?")
            params.append(app_id)
        if target_id:
            clauses.append("target_id = ?")
            params.append(target_id)
        if verdict and verdict != "ALL":
            clauses.append("verdict = ?")
            params.append(verdict)
        if start_time:
            clauses.append("timestamp >= ?")
            params.append(start_time)
        if end_time:
            clauses.append("timestamp <= ?")
            params.append(end_time)

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        bounded = max(1, min(int(limit), 500))
        params.append(bounded)

        with self.registry._read_conn() as conn:
            rows = conn.execute(
                f"SELECT * FROM audit_events {where_sql} ORDER BY id DESC LIMIT ?;",
                params,
            ).fetchall()

        results = []
        for r in rows:
            results.append({
                "request_id": r["request_id"],
                "timestamp": r["timestamp"],
                "app_id": r["app_id"],
                "key_id": r["key_id"],
                "target_id": r["target_id"],
                "model": r["model"],
                "verdict": r["verdict"],
                "enforcement_action": r["enforcement_action"],
                "reason_codes": json.loads(r["reason_codes"] or "[]"),
                "rate_limit_result": r["rate_limit_result"],
                "status_code": r["status_code"],
                "latency_ms": r["latency_ms"],
                "token_usage": r["token_usage"],
            })
        return results

    def flush(self):
        """Waits for all queued audit log writes to finish."""
        self._queue.join()
