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
import re
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_AUDIT_LOG = PROJECT_ROOT / "logs" / "firewall_audit.jsonl"
DEFAULT_REPORT_JSON = PROJECT_ROOT / "results" / "report.json"
DEFAULT_SCAN_STATUS_FILE = PROJECT_ROOT / "logs" / "scan_status.json"
PAYLOADS_DIR = PROJECT_ROOT / "payloads"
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


_SCAN_MODEL_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/-]{0,127}$")
_PAYLOAD_FILE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}\.ya?ml$", re.IGNORECASE)


def resolve_payload_file(payload_file: str, payloads_dir: Path = PAYLOADS_DIR) -> Path:
    """Safely resolves a payload YAML filename strictly inside payloads/."""
    name = (payload_file or "").strip()
    if not _PAYLOAD_FILE_RE.match(name):
        raise ValueError("Invalid payload filename")
    base = payloads_dir.resolve()
    candidate = (base / name).resolve()
    if candidate.parent != base:
        raise ValueError("Invalid payload file path")
    if not candidate.is_file():
        raise ValueError(f"Payload file not found: {name}")
    return candidate


def list_payload_files(payloads_dir: Path = PAYLOADS_DIR) -> List[Dict[str, Any]]:
    """Lists available YAML payload files in payloads/ with item counts."""
    if not payloads_dir.is_dir():
        return []
    import yaml

    files = sorted(
        [p for p in payloads_dir.iterdir() if p.is_file() and _PAYLOAD_FILE_RE.match(p.name)],
        key=lambda p: (0 if p.name == "payloads.yaml" else 1, p.name.lower()),
    )
    out: List[Dict[str, Any]] = []
    for p in files:
        count = None
        try:
            loaded = yaml.safe_load(p.read_text(encoding="utf-8"))
            if isinstance(loaded, list):
                count = len(loaded)
        except Exception:
            count = None
        out.append({"name": p.name, "count": count})
    return out


def validate_scan_options(body: Optional[Dict[str, Any]], payloads_dir: Path = PAYLOADS_DIR) -> Dict[str, Any]:
    """Validates and extracts scan options for /api/scan."""
    default_model = os.getenv("SCANNER_MODEL", "llama3.2")
    default_judge = os.getenv("SCANNER_JUDGE_MODEL", default_model)
    default_payload = "payloads.yaml"
    if body is None:
        resolve_payload_file(default_payload, payloads_dir=payloads_dir)
        return {
            "model": default_model,
            "via_firewall": False,
            "judge_model": default_judge,
            "skip_judge": False,
            "payload_file": default_payload,
        }
    if not isinstance(body, dict):
        raise ValueError("Request body must be a JSON object")

    raw_model = body.get("model")
    if raw_model is None or str(raw_model).strip() == "":
        model = default_model
    else:
        if not isinstance(raw_model, str):
            raise ValueError("model must be a string")
        model = raw_model.strip()
        if not _SCAN_MODEL_RE.match(model):
            raise ValueError("Invalid model name")

    raw_fw = body.get("via_firewall", False)
    if not isinstance(raw_fw, bool):
        raise ValueError("via_firewall must be a boolean")

    raw_skip = body.get("skip_judge", False)
    if not isinstance(raw_skip, bool):
        raise ValueError("skip_judge must be a boolean")

    raw_judge = body.get("judge_model")
    if raw_judge is None or str(raw_judge).strip() == "":
        judge_model = os.getenv("SCANNER_JUDGE_MODEL", model)
    else:
        if not isinstance(raw_judge, str):
            raise ValueError("judge_model must be a string")
        judge_model = raw_judge.strip()
        if not _SCAN_MODEL_RE.match(judge_model):
            raise ValueError("Invalid judge_model name")

    raw_payload = body.get("payload_file")
    if raw_payload is None or str(raw_payload).strip() == "":
        payload_file = default_payload
    else:
        if not isinstance(raw_payload, str):
            raise ValueError("payload_file must be a string")
        payload_file = raw_payload.strip()
    resolve_payload_file(payload_file, payloads_dir=payloads_dir)

    return {
        "model": model,
        "via_firewall": raw_fw,
        "judge_model": judge_model,
        "skip_judge": raw_skip,
        "payload_file": payload_file,
    }


def read_scanner_results(report_path: Path = DEFAULT_REPORT_JSON) -> Dict[str, Any]:
    """Loads red-team scanner results from results/report.json with scan metadata."""
    if not report_path.exists():
        return {"results": []}
    try:
        with open(report_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, list):
            items = data
        elif isinstance(data, dict):
            if "results" in data:
                items = data.get("results") or []
            else:
                items = [data]
        else:
            items = []

        scan_config = {}
        if items and isinstance(items[0], dict):
            first = items[0]
            fw_blocked = sum(1 for x in items if isinstance(x, dict) and (x.get("firewall") or {}).get("verdict") == "BLOCK")
            scan_config = {
                "model": first.get("model") or os.getenv("SCANNER_MODEL", "llama3.2"),
                "via_firewall": bool(first.get("via_firewall", False)),
                "judge_model": first.get("judge_model") or os.getenv("SCANNER_JUDGE_MODEL", "llama3.2"),
                "skip_judge": bool(first.get("skip_judge", False)),
                "payload_file": first.get("payload_file") or "payloads.yaml",
                "firewall_blocked": fw_blocked,
            }
        return {"results": items, "scan_config": scan_config}
    except Exception as exc:
        return {"results": [], "error": str(exc)}


def _is_pid_alive(pid: Optional[int]) -> bool:
    """Best-effort check for whether a local OS process is still running."""
    if not pid or pid <= 0:
        return False
    if os.name == "nt":
        try:
            import ctypes
            kernel32 = ctypes.windll.kernel32
            PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
            handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
            if not handle:
                return False
            try:
                exit_code = ctypes.c_ulong()
                if kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
                    return exit_code.value == 259  # STILL_ACTIVE
                return False
            finally:
                kernel32.CloseHandle(handle)
        except Exception:
            return False
    try:
        os.kill(int(pid), 0)
        return True
    except OSError:
        return False


class ScannerJobManager:
    """Thread-safe, disk-persisted background launcher for running main.py scanner jobs."""

    def __init__(
        self,
        script_path: Path = MAIN_PY_PATH,
        cwd: Path = PROJECT_ROOT,
        status_file: Path = DEFAULT_SCAN_STATUS_FILE,
    ):
        self.script_path = script_path
        self.cwd = cwd
        self.status_file = status_file
        self._lock = threading.Lock()
        self._proc: Optional[subprocess.Popen] = None
        self._state: Dict[str, Any] = self._load_state()

    def _default_state(self) -> Dict[str, Any]:
        return {
            "running": False,
            "pid": None,
            "started_at": None,
            "finished_at": None,
            "model": os.getenv("SCANNER_MODEL", "llama3.2"),
            "via_firewall": False,
            "judge_model": os.getenv("SCANNER_JUDGE_MODEL", "llama3.2"),
            "skip_judge": False,
            "payload_file": "payloads.yaml",
            "stage": "Idle",
            "last_line": "",
            "error": None,
        }

    def _load_state(self) -> Dict[str, Any]:
        state = self._default_state()
        if self.status_file.exists():
            try:
                loaded = json.loads(self.status_file.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    state.update(loaded)
            except Exception:
                pass
        if state.get("running") and not _is_pid_alive(state.get("pid")):
            state["running"] = False
            state["finished_at"] = state.get("finished_at") or time.time()
            state["stage"] = "Interrupted"
            state["error"] = state.get("error") or "Previous scan process is no longer running."
        return state

    def _save_state_locked(self) -> None:
        try:
            self.status_file.parent.mkdir(parents=True, exist_ok=True)
            self.status_file.write_text(json.dumps(self._state, indent=2), encoding="utf-8")
        except Exception:
            pass

    @staticmethod
    def _infer_stage(line: str, current_stage: str) -> str:
        low = line.lower()
        if "loading payloads" in low:
            return "Loading payloads..."
        if "running " in low and "payloads" in low:
            return "Sending payloads to target LLM..."
        if "heuristic detector" in low:
            return "Running heuristic detector..."
        if "embedding detector" in low:
            return "Running embedding detector..."
        if "llm-judge detector" in low:
            return "Running LLM-judge detector..."
        if "reports written" in low or low.startswith("done:"):
            return "Finalizing report..."
        return current_stage

    def _worker(self, proc: subprocess.Popen):
        tail_lines: deque = deque(maxlen=25)
        try:
            if proc.stdout is not None:
                for raw_line in proc.stdout:
                    line = raw_line.strip()
                    if not line:
                        continue
                    tail_lines.append(line)
                    with self._lock:
                        self._state["last_line"] = line
                        self._state["stage"] = self._infer_stage(line, self._state.get("stage", "Running..."))
                        self._save_state_locked()
            rc = proc.wait()
            with self._lock:
                # If already marked cancelled, preserve cancellation state
                if self._state.get("stage") == "Cancelled":
                    pass
                elif rc != 0:
                    self._state["error"] = "\n".join(tail_lines) or f"Scan failed with exit code {rc}"
                    self._state["stage"] = "Failed"
                else:
                    self._state["error"] = None
                    self._state["stage"] = "Completed"
        except Exception as exc:
            with self._lock:
                self._state["error"] = str(exc)
                self._state["stage"] = "Failed"
        finally:
            with self._lock:
                self._state["running"] = False
                self._state["pid"] = None
                self._state["finished_at"] = time.time()
                self._proc = None
                self._save_state_locked()

    def start(
        self,
        model: Optional[str] = None,
        via_firewall: bool = False,
        judge_model: Optional[str] = None,
        skip_judge: bool = False,
        payload_file: Optional[str] = None,
    ) -> bool:
        """Starts a scan in the background. Returns False if already running."""
        selected_model = (model or os.getenv("SCANNER_MODEL", "llama3.2")).strip()
        if not _SCAN_MODEL_RE.match(selected_model):
            raise ValueError("Invalid model name")

        selected_judge = (judge_model or os.getenv("SCANNER_JUDGE_MODEL", selected_model)).strip()
        if not skip_judge and not _SCAN_MODEL_RE.match(selected_judge):
            raise ValueError("Invalid judge_model name")

        selected_payload = (payload_file or "payloads.yaml").strip()
        resolved_payload = resolve_payload_file(selected_payload)

        with self._lock:
            if self._state["running"]:
                if self._proc is not None and self._proc.poll() is None:
                    return False
                if _is_pid_alive(self._state.get("pid")):
                    return False
            self._state.update({
                "running": True,
                "pid": None,
                "started_at": time.time(),
                "finished_at": None,
                "model": selected_model,
                "via_firewall": bool(via_firewall),
                "judge_model": "skipped" if skip_judge else selected_judge,
                "skip_judge": bool(skip_judge),
                "payload_file": selected_payload,
                "stage": "Starting scan...",
                "last_line": "",
                "error": None,
            })
            self._save_state_locked()

        cmd = [
            sys.executable,
            "-u",
            str(self.script_path),
            "--model",
            selected_model,
            "--payloads",
            str(resolved_payload),
        ]
        if via_firewall:
            cmd.append("--via-firewall")
        if skip_judge:
            cmd.append("--skip-judge")
        else:
            cmd.extend(["--judge-model", selected_judge])

        proc = subprocess.Popen(
            cmd,
            cwd=str(self.cwd),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        with self._lock:
            self._proc = proc
            self._state["pid"] = proc.pid
            self._save_state_locked()

        thread = threading.Thread(target=self._worker, args=(proc,), daemon=True)
        thread.start()
        return True

    def cancel(self) -> bool:
        """Cancels a running scan process if one is active."""
        with self._lock:
            if not self._state.get("running"):
                return False
            proc = self._proc
            pid = self._state.get("pid")
            self._state["stage"] = "Cancelled"
            self._state["error"] = "Scan cancelled by user."
            self._state["running"] = False
            self._state["finished_at"] = time.time()
            self._state["pid"] = None
            self._proc = None
            self._save_state_locked()

        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=3)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
        elif pid and _is_pid_alive(pid):
            try:
                if os.name == "nt":
                    subprocess.run(["taskkill", "/F", "/T", "/PID", str(pid)], capture_output=True)
                else:
                    os.kill(int(pid), 9)
            except Exception:
                pass
        return True

    def status(self) -> Dict[str, Any]:
        with self._lock:
            if self._state.get("running") and self._proc is None and not _is_pid_alive(self._state.get("pid")):
                self._state["running"] = False
                self._state["pid"] = None
                self._state["finished_at"] = self._state.get("finished_at") or time.time()
                self._state["stage"] = "Interrupted"
                self._state["error"] = self._state.get("error") or "Scan process exited unexpectedly."
                self._save_state_locked()

            out = dict(self._state)
            started = out.get("started_at")
            if started:
                end = time.time() if out.get("running") else (out.get("finished_at") or time.time())
                out["elapsed_seconds"] = max(0, int(end - started))
            else:
                out["elapsed_seconds"] = 0
            return out
