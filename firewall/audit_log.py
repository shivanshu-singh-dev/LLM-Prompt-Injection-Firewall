"""
Non-Blocking Background Audit Logger for Prompt Injection Firewall.

Queues structured JSONL audit events in O(1) memory time and flushes them
on a dedicated daemon writer thread so disk I/O never blocks FastAPI's event loop.
"""

import atexit
import json
import queue
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional


class FirewallAuditLogger:
    """Thread-safe non-blocking JSONL audit logger."""

    def __init__(self, log_file: str = "logs/firewall_audit.jsonl"):
        self.log_path = Path(log_file)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._queue: "queue.Queue[Optional[str]]" = queue.Queue()
        self._worker = threading.Thread(target=self._writer_loop, daemon=True)
        self._worker.start()
        atexit.register(self.flush)

    def _writer_loop(self):
        while True:
            line = self._queue.get()
            if line is None:
                self._queue.task_done()
                break
            try:
                with open(self.log_path, "a", encoding="utf-8") as f:
                    f.write(line + "\n")
            except Exception as exc:
                print(f"[AuditLogger] Warning: Failed to write audit log: {exc}")
            finally:
                self._queue.task_done()

    def log_event(
        self,
        request_id: str,
        client_ip: str,
        prompt: str,
        verdict: str,
        risk_score: float,
        rule_matched: Optional[str] = None,
        firewall_overhead_ms: float = 0.0,
        upstream_latency_ms: float = 0.0,
        output_canary_leaked: bool = False,
    ):
        """Enqueues a structured audit event without blocking the caller."""
        event = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "request_id": request_id,
            "client_ip": client_ip,
            "verdict": verdict,
            "risk_score": round(risk_score, 4),
            "rule_matched": rule_matched,
            "output_canary_leaked": output_canary_leaked,
            "firewall_overhead_ms": round(firewall_overhead_ms, 2),
            "upstream_latency_ms": round(upstream_latency_ms, 2),
            "prompt_preview": prompt[:120] + ("..." if len(prompt) > 120 else ""),
        }
        self._queue.put_nowait(json.dumps(event, ensure_ascii=False))

    def flush(self):
        """Waits for all queued audit log writes to finish."""
        self._queue.join()
