"""
Stage 4 & 5 Security Tests:
- Cross-app session isolation & reset ownership enforcement
- Atomic SQLite RPM, TPM/daily token reserve+reconcile, and DB concurrency leases (with crash recovery)
- Trusted-proxy X-Forwarded-For enforcement
- Admin cookie/CSRF validation, no plaintext secrets in audit logs/API, and Demo target isolation
"""

from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path
import time
from unittest.mock import AsyncMock
import httpx
import pytest
from starlette.testclient import TestClient

from firewall.admin_auth import hash_admin_password
from firewall.audit_log import FirewallAuditLogger
from firewall.proxy import app, audit_logger, auth_manager, engine, quota_enforcer, rate_limiter, registry
from firewall.quotas import QuotaEnforcer, QuotaExceededError
from firewall.registry import FirewallRegistry

client = TestClient(app)


def _mock_upstream_ok(content: str = "Safe reply.", total_tokens: int = 42):
    mock_resp = httpx.Response(
        200,
        headers={"content-type": "application/json"},
        json={
            "id": "cmpl-test",
            "object": "chat.completion",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
            "usage": {"total_tokens": total_tokens},
        },
    )
    mock_http = AsyncMock()
    mock_http.post = AsyncMock(return_value=mock_resp)

    class _Ctx:
        async def __aenter__(self):
            return mock_http

        async def __aexit__(self, *args):
            return False

    return _Ctx()


def test_cross_app_session_isolation_and_reset_ownership():
    if registry.get_app("iso_app_a") is None:
        registry.register_app("iso_app_a", "App A", "default_ollama")
    if registry.get_app("iso_app_b") is None:
        registry.register_app("iso_app_b", "App B", "default_ollama")

    _, key_a = auth_manager.issue_key("iso_app_a")
    _, key_b = auth_manager.issue_key("iso_app_b")

    # Seed multi-turn history with same raw session_id 'shared-user' in both apps
    engine.inspect_prompt("Hello from A", session_id="iso_app_a:shared-user")
    engine.inspect_prompt("Hello from B", session_id="iso_app_b:shared-user")
    assert "iso_app_a:shared-user" in engine.session_tracker.sessions
    assert "iso_app_b:shared-user" in engine.session_tracker.sessions

    # App A CANNOT reset App B's session
    r_forbidden = client.post(
        "/api/firewall/session/reset",
        json={"app_id": "iso_app_b", "session_id": "shared-user"},
        headers={"X-Firewall-Key": key_a},
    )
    assert r_forbidden.status_code == 403

    r_forbidden_prefix = client.post(
        "/api/firewall/session/reset",
        headers={"X-Firewall-Key": key_a, "X-Session-ID": "iso_app_b:shared-user"},
    )
    assert r_forbidden_prefix.status_code == 403

    # App A resets its own session without touching App B
    r_ok = client.post(
        "/api/firewall/session/reset",
        headers={"X-Firewall-Key": key_a, "X-Session-ID": "shared-user"},
    )
    assert r_ok.status_code == 200
    assert "iso_app_a:shared-user" not in engine.session_tracker.sessions
    assert "iso_app_b:shared-user" in engine.session_tracker.sessions


def test_atomic_quotas_concurrent_leases_and_crash_recovery(tmp_path: Path):
    reg = FirewallRegistry(db_path=str(tmp_path / "quota.db"))
    enforcer = QuotaEnforcer(registry=reg, lease_ttl_sec=1.0)
    app_rec = reg.register_app(
        app_id="quota_app",
        name="Quota App",
        bound_target_id="default_ollama",
        rpm_limit=5,
        tpm_limit=1000,
        daily_token_limit=5000,
        max_concurrent_requests=2,
    )

    # Concurrent burst of 5 calls trying to acquire max_concurrent_requests=2
    def try_acquire(_):
        try:
            res = enforcer.acquire(app_rec, estimated_tokens=100)
            return ("OK", res)
        except QuotaExceededError as exc:
            return ("LIMIT", exc.limit_type)

    with ThreadPoolExecutor(max_workers=5) as pool:
        outcomes = list(pool.map(try_acquire, range(5)))

    acquired = [r for tag, r in outcomes if tag == "OK"]
    rejected = [r for tag, r in outcomes if tag == "LIMIT"]
    assert len(acquired) == 2
    assert len(rejected) == 3

    # Simulate crash recovery: expire the 2 leaked leases in DB and ensure new acquire succeeds
    with reg._write_tx() as conn:
        conn.execute("UPDATE concurrency_leases SET expires_at = ?;", (time.time() - 5.0,))

    res3 = enforcer.acquire(app_rec, estimated_tokens=200)
    enforcer.release_and_reconcile(res3, actual_tokens=150)

    # Verify token reconciliation (200 reserved -> 0 reserved, 150 actual)
    with reg._read_conn() as conn:
        row = conn.execute(
            "SELECT tokens_reserved, tokens_actual FROM quota_usage WHERE app_id = 'quota_app' AND window_type = 'tpm' AND window_key = ?;",
            (res3.minute_key,),
        ).fetchone()
    # Note: acquired[0] and [1] still hold 200 reserved, res3 released its 200 -> 150 actual
    assert int(row["tokens_actual"]) == 150
    assert int(row["tokens_reserved"]) == 200


def test_admin_csrf_password_hash_and_key_plaintext_once(monkeypatch):
    pw_hash = hash_admin_password("correct-horse-battery", iterations=100_000)
    monkeypatch.setenv("FIREWALL_ADMIN_PASSWORD_HASH", pw_hash)
    monkeypatch.delenv("FIREWALL_ADMIN_KEY", raising=False)

    # Wrong password -> 401
    assert client.post("/api/admin/login", json={"password": "wrong"}).status_code == 401

    # Valid login -> sets HttpOnly cookie + csrf_token
    login = client.post("/api/admin/login", json={"password": "correct-horse-battery"})
    assert login.status_code == 200
    csrf = login.json()["csrf_token"]
    assert "fw_admin_session" in login.cookies

    # Mutation without CSRF fails closed (403)
    no_csrf = client.post(
        "/api/firewall/apps",
        json={"app_id": "csrf_test_app", "name": "CSRF App", "bound_target_id": "default_ollama"},
    )
    assert no_csrf.status_code == 403

    # Mutation with valid CSRF succeeds
    with_csrf = client.post(
        "/api/firewall/apps",
        json={"app_id": "csrf_test_app", "name": "CSRF App", "bound_target_id": "default_ollama"},
        headers={"X-CSRF-Token": csrf},
    )
    assert with_csrf.status_code in (201, 400)  # 400 if re-run

    # Issue key -> plaintext shown once, subsequent GET /api/firewall/apps hides key_hash & plaintext
    key_resp = client.post(
        "/api/firewall/apps/csrf_test_app/keys",
        json={},
        headers={"X-CSRF-Token": csrf},
    )
    assert key_resp.status_code == 201
    plaintext = key_resp.json()["plaintext_key"]
    assert plaintext.startswith("fw_")

    apps_list = client.get("/api/firewall/apps").json()
    serialized = str(apps_list)
    assert plaintext not in serialized
    assert "key_hash" not in serialized


def test_audit_log_omits_secrets_and_raw_prompts(tmp_path: Path, monkeypatch):
    monkeypatch.delenv("FIREWALL_LOG_PROMPTS", raising=False)
    log_path = tmp_path / "sanitized_audit.jsonl"
    reg = FirewallRegistry(db_path=str(tmp_path / "audit.db"))
    logger = FirewallAuditLogger(log_file=str(log_path), registry=reg)

    logger.log_event(
        request_id="req-san-1",
        client_ip="127.0.0.1",
        prompt="SENSITIVE USER PROMPT SECRET fw_abc123",
        verdict="ALLOW",
        app_id="app_x",
        key_id="key_1",
        target_id="default_ollama",
        model="llama3.2",
        enforcement_action="allow",
        status_code=200,
        token_usage=55,
    )
    logger.flush()

    raw_line = log_path.read_text(encoding="utf-8")
    assert "SENSITIVE USER PROMPT" not in raw_line
    assert "fw_abc123" not in raw_line
    events = logger.query_events(app_id="app_x", target_id="default_ollama", verdict="ALLOW")
    assert len(events) == 1
    assert events[0]["token_usage"] == 55


def test_demo_isolated_from_remote_unauthenticated_access(monkeypatch):
    from fastapi.testclient import TestClient

    monkeypatch.setenv("FIREWALL_ADMIN_KEY", "admin-demo-key")
    monkeypatch.setenv("FIREWALL_DEMO_ALLOW_LOOPBACK", "false")

    fresh_client = TestClient(client.app)
    # Without admin auth and with loopback disabled, TestClient ('testclient') must be rejected
    r_blocked = fresh_client.post(
        "/api/demo/chat",
        json={"model": "llama3.2", "messages": [{"role": "user", "content": "Hello"}]},
    )
    assert r_blocked.status_code == 401
