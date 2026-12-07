"""
Shared Console API helpers for both FastAPI (port 8000) and Flask (port 5000).

Provides:
- Audit log JSONL reading & summary aggregation
- Scanner report reading
- Thread-safe background execution manager for main.py scanner runs
"""

import json
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any, Dict, List

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_AUDIT_LOG = PROJECT_ROOT / "logs" / "firewall_audit.jsonl"
DEFAULT_REPORT_JSON = PROJECT_ROOT / "results" / "report.json"
MAIN_PY_PATH = PROJECT_ROOT / "main.py"


def read_audit_logs(log_path: Path = DEFAULT_AUDIT_LOG, limit: int = 200) -> List[Dict[str, Any]]:
    """Reads recent firewall audit events in reverse chronological order."""
    if not log_path.exists():
        return []

    events: List[Dict[str, Any]] = []
    try:
        with open(log_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    events.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    except OSError:
        return []

    events.reverse()
    return events[:limit]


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
