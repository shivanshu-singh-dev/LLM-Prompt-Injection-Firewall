"""
Stage 1 Tests: SQLite Registry, App Registration, Key Lifecycle & Concurrency.

Covers:
1. Schema migrations, persistence across re-instantiation, and default_ollama seeding.
2. Target model including upstream_auth_header and upstream_auth_scheme.
3. App registration, 256-bit API key issuance, HMAC-SHA256 verification, and public metadata masking.
4. Both X-Firewall-Key and Authorization: Bearer fw_... auth + conflicting credential rejection.
5. Key expiration, revocation, zero-downtime rotation, and disabled app/target handling.
6. Explicit upstream request header allowlist (build_upstream_headers).
7. Concurrent multi-threaded SQLite reads and BEGIN IMMEDIATE writes.
"""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
import pytest

from firewall.auth import AuthenticationError, FirewallAuthManager, build_upstream_headers
from firewall.registry import FirewallRegistry


@pytest.fixture
def auth_env(tmp_path: Path):
    db_file = tmp_path / "test_firewall.db"
    registry = FirewallRegistry(db_path=str(db_file))
    auth = FirewallAuthManager(registry=registry, pepper="test-pepper-secret-value")
    return registry, auth, db_file


def test_schema_migration_and_default_ollama_seeding(auth_env):
    from firewall.registry import CURRENT_SCHEMA_VERSION

    registry, _, db_file = auth_env
    assert registry.get_schema_version() == CURRENT_SCHEMA_VERSION
    default_target = registry.get_target("default_ollama")
    assert default_target is not None
    assert default_target.protocol == "openai_chat"
    assert default_target.upstream_auth_header == "Authorization"
    assert default_target.upstream_auth_scheme == "Bearer"

    # Re-open from disk to confirm persistence & idempotency
    reopened = FirewallRegistry(db_path=str(db_file))
    assert reopened.get_schema_version() == CURRENT_SCHEMA_VERSION
    assert len(reopened.list_targets()) == 1


def test_auth_headers_bearer_x_firewall_key_and_conflicts(auth_env):
    registry, auth, _ = auth_env
    registry.register_app(app_id="app_support", name="Support Bot", bound_target_id="default_ollama")
    key_rec, plaintext = auth.issue_key("app_support")

    assert plaintext.startswith("fw_")
    assert len(plaintext) >= 40
    assert plaintext not in key_rec.key_hash
    assert "key_hash" not in key_rec.public_dict()

    ctx1 = auth.authenticate(x_firewall_key=plaintext)
    assert ctx1.app.app_id == "app_support"
    assert ctx1.target.target_id == "default_ollama"
    assert ctx1.key.key_id == key_rec.key_id

    ctx2 = auth.authenticate(authorization_header=f"Bearer {plaintext}")
    assert ctx2.app.app_id == "app_support"

    # Identical headers succeed; conflicting headers fail closed with 401
    ctx3 = auth.authenticate(x_firewall_key=plaintext, authorization_header=f"Bearer {plaintext}")
    assert ctx3.app.app_id == "app_support"

    with pytest.raises(AuthenticationError) as exc_conflict:
        auth.authenticate(x_firewall_key=plaintext, authorization_header="Bearer fw_different_key_value")
    assert exc_conflict.value.status_code == 401


def test_invalid_expired_revoked_and_disabled_states(auth_env):
    registry, auth, _ = auth_env
    registry.register_app(app_id="app_1", name="App One", bound_target_id="default_ollama")

    # Invalid key
    with pytest.raises(AuthenticationError) as exc_bad:
        auth.authenticate(x_firewall_key="fw_nonexistent_secret")
    assert exc_bad.value.status_code == 401

    # Expired key
    past_iso = (datetime.now(timezone.utc) - timedelta(minutes=5)).isoformat()
    _, expired_plain = auth.issue_key("app_1", expires_at=past_iso)
    with pytest.raises(AuthenticationError) as exc_exp:
        auth.authenticate(x_firewall_key=expired_plain)
    assert exc_exp.value.status_code == 401

    # Revoked key
    key_rec, active_plain = auth.issue_key("app_1")
    assert auth.revoke_key(key_rec.key_id) is True
    with pytest.raises(AuthenticationError) as exc_rev:
        auth.authenticate(x_firewall_key=active_plain)
    assert exc_rev.value.status_code == 401

    # Disabled app
    _, plain_2 = auth.issue_key("app_1")
    registry.set_app_enabled("app_1", False)
    with pytest.raises(AuthenticationError) as exc_app:
        auth.authenticate(x_firewall_key=plain_2)
    assert exc_app.value.status_code == 403


def test_zero_downtime_rotation_and_multiple_active_keys(auth_env):
    registry, auth, _ = auth_env
    registry.register_app(app_id="app_rot", name="Rotation App", bound_target_id="default_ollama")

    k1, p1 = auth.issue_key("app_rot")
    k2, p2 = auth.rotate_key("app_rot")  # Both active simultaneously

    assert auth.authenticate(x_firewall_key=p1).key.key_id == k1.key_id
    assert auth.authenticate(x_firewall_key=p2).key.key_id == k2.key_id

    # Revoke k1 via rotation while k3 is issued
    k3, p3 = auth.rotate_key("app_rot", revoke_key_id=k1.key_id)
    with pytest.raises(AuthenticationError):
        auth.authenticate(x_firewall_key=p1)
    assert auth.authenticate(x_firewall_key=p2).key.key_id == k2.key_id
    assert auth.authenticate(x_firewall_key=p3).key.key_id == k3.key_id


def test_upstream_auth_header_and_scheme_allowlist(auth_env, monkeypatch):
    registry, _, _ = auth_env
    monkeypatch.setenv("ANTHROPIC_TEST_KEY", "sk-ant-secret-123")

    target = registry.create_target(
        target_id="anthropic_proxy",
        target_url="https://api.anthropic.com/v1/messages",
        protocol="custom_json",
        input_path="/messages/0/content",
        response_path="/content/0/text",
        upstream_auth_env="ANTHROPIC_TEST_KEY",
        upstream_auth_header="x-api-key",
        upstream_auth_scheme="",
    )

    headers = build_upstream_headers(target)
    assert headers == {
        "Content-Type": "application/json",
        "Accept": "application/json",
        "x-api-key": "sk-ant-secret-123",
    }
    assert "Authorization" not in headers


def test_concurrent_sqlite_operations(auth_env):
    registry, auth, _ = auth_env
    registry.register_app(app_id="app_conc", name="Concurrent App", bound_target_id="default_ollama")

    def worker(idx: int):
        rec, plain = auth.issue_key("app_conc")
        ctx = auth.authenticate(x_firewall_key=plain)
        return rec.key_id, ctx.key.key_id

    with ThreadPoolExecutor(max_workers=12) as pool:
        results = list(pool.map(worker, range(24)))

    assert len(results) == 24
    assert all(r[0] == r[1] for r in results)
    assert len(registry.list_keys_for_app("app_conc")) == 24
