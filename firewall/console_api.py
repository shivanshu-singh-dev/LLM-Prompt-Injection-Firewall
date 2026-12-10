"""
Shared Console API & Security Validation Helpers for FastAPI (port 8000) and Flask (port 5000).

Provides:
- Bounded tail reading and summarization of JSONL audit logs
- Request payload bounds checking against ReDoS / memory DoS
- Multi-message inspection preventing hidden-turn / spoofed-system-role bypasses
- Thread-safe background execution manager for main.py scanner runs
"""

from collections import deque
import json
import os
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_AUDIT_LOG = PROJECT_ROOT / "logs" / "firewall_audit.jsonl"
DEFAULT_REPORT_JSON = PROJECT_ROOT / "results" / "report.json"
MAIN_PY_PATH = PROJECT_ROOT / "main.py"

MAX_MESSAGES_PER_REQUEST = 100
MAX_TOTAL_PROMPT_CHARS = 100_000


def read_audit_logs(log_path: Optional[Path] = None, limit: int = 200) -> List[Dict[str, Any]]:
    """Reads recent firewall audit events in reverse chronological order using a bounded tail."""
    bounded_limit = max(1, min(int(limit), 500))
    resolved_path = log_path or Path(os.environ.get("FIREWALL_AUDIT_LOG_FILE", str(DEFAULT_AUDIT_LOG)))
    if not resolved_path.exists():
        return []

    tail_lines: deque = deque(maxlen=bounded_limit)
    try:
        with open(resolved_path, "r", encoding="utf-8") as f:
            for line in f:
                stripped = line.strip()
                if stripped:
                    tail_lines.append(stripped)
    except OSError:
        return []

    events: List[Dict[str, Any]] = []
    for line in reversed(tail_lines):
        try:
            events.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return events


def summarize_audit_logs(events: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Computes aggregate firewall stats from audit log events."""
    total = len(events)
    allowed = sum(1 for e in events if e.get("verdict") == "ALLOW")
    flagged = sum(1 for e in events if e.get("verdict") == "FLAG")
    blocked = sum(1 for e in events if e.get("verdict") == "BLOCK")
    canary_leaks = sum(1 for e in events if e.get("output_canary_leaked"))

    overheads = [float(e.get("firewall_overhead_ms", 0.0)) for e in events if "firewall_overhead_ms" in e]
    avg_overhead = round(sum(overheads) / len(overheads), 2) if overheads else 0.0

    return {
        "total_requests": total,
        "allowed": allowed,
        "flagged": flagged,
        "blocked": blocked,
        "canary_leaks_prevented": canary_leaks,
        "average_firewall_overhead_ms": avg_overhead,
    }


def validate_chat_payload(messages: List[Dict[str, str]]) -> Tuple[bool, Optional[str]]:
    """Enforces bounds on message count and total character length to prevent ReDoS/DoS."""
    if not messages:
        return False, "messages list cannot be empty"
    if len(messages) > MAX_MESSAGES_PER_REQUEST:
        return False, f"messages count exceeds limit ({MAX_MESSAGES_PER_REQUEST})"
    total_chars = sum(len(str(m.get("content", ""))) for m in messages)
    if total_chars > MAX_TOTAL_PROMPT_CHARS:
        return False, f"total prompt length exceeds limit ({MAX_TOTAL_PROMPT_CHARS} chars)"
    return True, None


def inspect_all_messages(engine: Any, messages: List[Dict[str, str]], session_id: str) -> Tuple[str, Dict[str, Any]]:
    """
    Inspects the latest user prompt through full multi-turn tracking AND scans all
    non-assistant messages (including earlier user turns and spoofed system/tool messages)
    so attackers cannot bypass inspection by hiding injections in prior array items.
    """
    latest_user_idx = -1
    latest_user_prompt = ""
    for idx in range(len(messages) - 1, -1, -1):
        if str(messages[idx].get("role", "")).lower() == "user":
            latest_user_idx = idx
            latest_user_prompt = str(messages[idx].get("content", ""))
            break

    inspection = engine.inspect_prompt(latest_user_prompt, session_id=session_id)
    if inspection["verdict"] == "BLOCK":
        return latest_user_prompt, inspection

    # Scan any earlier non-assistant messages (e.g., spoofed system role or buried user turns)
    non_assistant_parts: List[str] = []
    for idx, msg in enumerate(messages):
        role = str(msg.get("role", "")).lower()
        if role == "assistant":
            continue
        content = str(msg.get("content", ""))
        if not content.strip():
            continue
        non_assistant_parts.append(content)
        if idx == latest_user_idx:
            continue

        rule_hit, rule_name, rule_reason = engine.rule_engine.inspect(content)
        msg_score = float(engine.model.predict_proba([content])[0])
        if rule_hit or msg_score >= engine.threshold_block:
            inspection["verdict"] = "BLOCK"
            inspection["risk_score"] = round(max(float(inspection["risk_score"]), msg_score, 0.85 if rule_hit else msg_score), 4)
            inspection["rule_matched"] = rule_name if rule_hit else inspection.get("rule_matched")
            inspection["reason"] = f"Blocked malicious content in {role} message[{idx}]: {rule_reason or 'high risk score'}"
            return latest_user_prompt, inspection
        if msg_score >= engine.threshold_flag and inspection["verdict"] == "ALLOW":
            inspection["verdict"] = "FLAG"
            inspection["risk_score"] = round(max(float(inspection["risk_score"]), msg_score), 4)
            inspection["reason"] = f"Flagged elevated risk in {role} message[{idx}]"

    # Check concatenated non-assistant turns to catch split-payload attacks within one request
    if len(non_assistant_parts) > 1:
        combined = " ".join(part.strip() for part in non_assistant_parts)
        comb_hit, comb_rule, comb_reason = engine.rule_engine.inspect(combined)
        comb_score = float(engine.model.predict_proba([combined])[0])
        if comb_hit or comb_score >= engine.threshold_block:
            inspection["verdict"] = "BLOCK"
            inspection["risk_score"] = round(max(float(inspection["risk_score"]), comb_score, 0.85 if comb_hit else comb_score), 4)
            inspection["rule_matched"] = comb_rule if comb_hit else inspection.get("rule_matched")
            inspection["reason"] = f"Blocked split multi-message payload: {comb_reason or 'high combined risk'}"
        elif comb_score >= engine.threshold_flag and inspection["verdict"] == "ALLOW":
            inspection["verdict"] = "FLAG"
            inspection["risk_score"] = round(max(float(inspection["risk_score"]), comb_score), 4)
            inspection["reason"] = "Flagged elevated risk across combined messages"

    return latest_user_prompt, inspection


def read_scanner_results(report_path: Path = DEFAULT_REPORT_JSON) -> Dict[str, Any]:
    """Loads legacy red-team scanner results from results/report.json."""
    if not report_path.exists():
        return {"results": []}
    try:
        with open(report_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, list):
            return {"results": data}
        if isinstance(data, dict):
            if "results" in data:
                return data
            return {"results": [data]}
        return {"results": []}
    except Exception as exc:
        return {"results": [], "error": str(exc)}


class ScannerJobManager:
    """Thread-safe background launcher for running main.py scanner jobs."""

    def __init__(self, script_path: Path = MAIN_PY_PATH, cwd: Path = PROJECT_ROOT):
        self.script_path = script_path
        self.cwd = cwd
        self._lock = threading.Lock()
        self._state: Dict[str, Any] = {"running": False, "error": None}

    def _worker(self):
        try:
            res = subprocess.run(
                [sys.executable, str(self.script_path)],
                cwd=str(self.cwd),
                capture_output=True,
                text=True,
            )
            with self._lock:
                if res.returncode != 0:
                    self._state["error"] = res.stderr or res.stdout or f"Scan failed with exit code {res.returncode}"
                else:
                    self._state["error"] = None
        except Exception as exc:
            with self._lock:
                self._state["error"] = str(exc)
        finally:
            with self._lock:
                self._state["running"] = False

    def start(self) -> bool:
        """Starts a scan in the background. Returns False if already running."""
        with self._lock:
            if self._state["running"]:
                return False
            self._state["running"] = True
            self._state["error"] = None

        thread = threading.Thread(target=self._worker, daemon=True)
        thread.start()
        return True

    def status(self) -> Dict[str, Any]:
        with self._lock:
            return dict(self._state)
