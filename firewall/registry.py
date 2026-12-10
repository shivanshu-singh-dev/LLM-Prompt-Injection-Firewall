"""
SQLite-backed Target, Application, and API Key Registry (Stage 1).

Uses WAL mode, busy timeouts, foreign keys, schema versioning/migrations,
and explicit BEGIN IMMEDIATE transactions for safe concurrent mutations.
Never stores plaintext API keys or upstream provider secrets.
"""

from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sqlite3
from typing import Any, Dict, Iterator, List, Optional

from firewall.json_pointer import validate_json_pointer

DEFAULT_DB_PATH = os.environ.get("FIREWALL_DB_PATH", "config/firewall.db")
CURRENT_SCHEMA_VERSION = 2

SUPPORTED_PROTOCOLS = {"openai_chat", "custom_json"}
SUPPORTED_AUTH_SCHEMES = {"", "Bearer", "Api-Key", "Token"}


class RegistryError(RuntimeError):
    """Raised when the firewall registry configuration is corrupted or unreadable (fail-closed)."""


def utc_now_iso() -> str:
    """Returns an ISO-8601 UTC timestamp string."""
    return datetime.now(timezone.utc).isoformat()


@dataclass(frozen=True)
class TargetRecord:
    target_id: str
    target_url: str
    protocol: str
    input_path: str
    response_path: str
    upstream_auth_env: Optional[str]
    upstream_auth_header: str
    upstream_auth_scheme: str
    timeout_sec: float
    enabled: bool
    allowed_models: List[str]
    created_at: str
    updated_at: str


@dataclass(frozen=True)
class AppRecord:
    app_id: str
    name: str
    bound_target_id: str
    enabled: bool
    allowed_models: List[str]
    allowed_tools: List[str]
    rpm_limit: int
    tpm_limit: int
    daily_token_limit: int
    max_concurrent_requests: int
    max_request_bytes: int
    max_response_bytes: int
    expires_at: Optional[str]
    created_at: str
    updated_at: str


@dataclass(frozen=True)
class ApiKeyRecord:
    key_id: str
    app_id: str
    key_prefix: str
    key_hash: str
    created_at: str
    last_used_at: Optional[str]
    expires_at: Optional[str]
    revoked_at: Optional[str]
    enabled: bool

    def public_dict(self) -> Dict[str, Any]:
        """Returns non-secret metadata only; never exposes key_hash."""
        return {
            "key_id": self.key_id,
            "app_id": self.app_id,
            "key_prefix": self.key_prefix,
            "created_at": self.created_at,
            "last_used_at": self.last_used_at,
            "expires_at": self.expires_at,
            "revoked_at": self.revoked_at,
            "enabled": self.enabled,
        }


class FirewallRegistry:
    """Thread- and multi-process-safe SQLite registry with schema migrations."""

    def __init__(self, db_path: Optional[str] = None, busy_timeout_ms: int = 10000):
        self.db_path = Path(db_path or os.environ.get("FIREWALL_DB_PATH", DEFAULT_DB_PATH))
        self.busy_timeout_ms = busy_timeout_ms
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._apply_migrations()
        self._restrict_file_permissions()
        self.seed_default_ollama()

    def _restrict_file_permissions(self) -> None:
        if os.name == "posix" and self.db_path.exists():
            try:
                os.chmod(self.db_path, 0o600)
            except OSError:
                pass

    def _connect(self) -> sqlite3.Connection:
        try:
            conn = sqlite3.connect(
                str(self.db_path),
                timeout=max(1.0, self.busy_timeout_ms / 1000.0),
                isolation_level=None,
                check_same_thread=False,
            )
            conn.row_factory = sqlite3.Row
            conn.execute(f"PRAGMA busy_timeout = {int(self.busy_timeout_ms)};")
            conn.execute("PRAGMA foreign_keys = ON;")
            conn.execute("PRAGMA journal_mode = WAL;")
            return conn
        except sqlite3.DatabaseError as exc:
            raise RegistryError("Firewall configuration registry is corrupted or unreadable") from exc

    @contextmanager
    def _write_tx(self) -> Iterator[sqlite3.Connection]:
        """Executes an atomic write transaction using BEGIN IMMEDIATE."""
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE;")
            yield conn
            conn.execute("COMMIT;")
        except sqlite3.IntegrityError as exc:
            try:
                conn.execute("ROLLBACK;")
            except sqlite3.Error:
                pass
            raise ValueError("Registry constraint violation (duplicate ID or invalid reference)") from exc
        except sqlite3.DatabaseError as exc:
            try:
                conn.execute("ROLLBACK;")
            except sqlite3.Error:
                pass
            raise RegistryError("Firewall configuration database error") from exc
        except Exception:
            try:
                conn.execute("ROLLBACK;")
            except sqlite3.Error:
                pass
            raise
        finally:
            conn.close()

    @contextmanager
    def _read_conn(self) -> Iterator[sqlite3.Connection]:
        conn = self._connect()
        try:
            yield conn
        except sqlite3.DatabaseError as exc:
            raise RegistryError("Firewall configuration database read failed") from exc
        finally:
            conn.close()

    def _apply_migrations(self) -> None:
        """Applies versioned SQLite schema migrations atomically and verifies integrity."""
        with self._write_tx() as conn:
            chk = conn.execute("PRAGMA quick_check(1);").fetchone()
            if chk is None or str(chk[0]).lower() != "ok":
                raise RegistryError("Firewall configuration database failed integrity check")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS schema_migrations (
                    version INTEGER PRIMARY KEY,
                    applied_at TEXT NOT NULL
                );
                """
            )
            row = conn.execute("SELECT COALESCE(MAX(version), 0) AS v FROM schema_migrations;").fetchone()
            current_version = int(row["v"])

            if current_version < 1:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS targets (
                        target_id TEXT PRIMARY KEY,
                        target_url TEXT NOT NULL,
                        protocol TEXT NOT NULL CHECK(protocol IN ('openai_chat', 'custom_json')),
                        input_path TEXT NOT NULL DEFAULT '/messages/-1/content',
                        response_path TEXT NOT NULL DEFAULT '/choices/0/message/content',
                        upstream_auth_env TEXT,
                        upstream_auth_header TEXT NOT NULL DEFAULT 'Authorization',
                        upstream_auth_scheme TEXT NOT NULL DEFAULT 'Bearer',
                        timeout_sec REAL NOT NULL DEFAULT 60.0,
                        enabled INTEGER NOT NULL DEFAULT 1,
                        allowed_models TEXT NOT NULL DEFAULT '[]',
                        created_at TEXT NOT NULL,
                        updated_at TEXT NOT NULL
                    );
                    """
                )
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS apps (
                        app_id TEXT PRIMARY KEY,
                        name TEXT NOT NULL,
                        bound_target_id TEXT NOT NULL REFERENCES targets(target_id) ON DELETE RESTRICT,
                        enabled INTEGER NOT NULL DEFAULT 1,
                        allowed_models TEXT NOT NULL DEFAULT '[]',
                        allowed_tools TEXT NOT NULL DEFAULT '[]',
                        rpm_limit INTEGER NOT NULL DEFAULT 60,
                        tpm_limit INTEGER NOT NULL DEFAULT 100000,
                        daily_token_limit INTEGER NOT NULL DEFAULT 1000000,
                        max_concurrent_requests INTEGER NOT NULL DEFAULT 10,
                        max_request_bytes INTEGER NOT NULL DEFAULT 102400,
                        max_response_bytes INTEGER NOT NULL DEFAULT 524288,
                        expires_at TEXT,
                        created_at TEXT NOT NULL,
                        updated_at TEXT NOT NULL
                    );
                    """
                )
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS api_keys (
                        key_id TEXT PRIMARY KEY,
                        app_id TEXT NOT NULL REFERENCES apps(app_id) ON DELETE CASCADE,
                        key_prefix TEXT NOT NULL,
                        key_hash TEXT NOT NULL UNIQUE,
                        created_at TEXT NOT NULL,
                        last_used_at TEXT,
                        expires_at TEXT,
                        revoked_at TEXT,
                        enabled INTEGER NOT NULL DEFAULT 1
                    );
                    """
                )
                conn.execute("CREATE INDEX IF NOT EXISTS idx_api_keys_app ON api_keys(app_id);")
                conn.execute("CREATE INDEX IF NOT EXISTS idx_api_keys_hash ON api_keys(key_hash);")
                conn.execute(
                    "INSERT INTO schema_migrations (version, applied_at) VALUES (1, ?);",
                    (utc_now_iso(),),
                )

            if current_version < 2:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS quota_usage (
                        app_id TEXT NOT NULL REFERENCES apps(app_id) ON DELETE CASCADE,
                        window_type TEXT NOT NULL CHECK(window_type IN ('rpm', 'tpm', 'daily')),
                        window_key TEXT NOT NULL,
                        requests_count INTEGER NOT NULL DEFAULT 0,
                        tokens_reserved INTEGER NOT NULL DEFAULT 0,
                        tokens_actual INTEGER NOT NULL DEFAULT 0,
                        PRIMARY KEY (app_id, window_type, window_key)
                    );
                    """
                )
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS concurrency_leases (
                        lease_id TEXT PRIMARY KEY,
                        app_id TEXT NOT NULL REFERENCES apps(app_id) ON DELETE CASCADE,
                        expires_at REAL NOT NULL,
                        created_at REAL NOT NULL
                    );
                    """
                )
                conn.execute("CREATE INDEX IF NOT EXISTS idx_leases_app_exp ON concurrency_leases(app_id, expires_at);")
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS audit_events (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        request_id TEXT NOT NULL,
                        timestamp TEXT NOT NULL,
                        app_id TEXT,
                        key_id TEXT,
                        target_id TEXT,
                        model TEXT,
                        verdict TEXT,
                        enforcement_action TEXT,
                        reason_codes TEXT,
                        rate_limit_result TEXT,
                        status_code INTEGER,
                        latency_ms REAL,
                        token_usage INTEGER DEFAULT 0
                    );
                    """
                )
                conn.execute("CREATE INDEX IF NOT EXISTS idx_audit_app ON audit_events(app_id, timestamp);")
                conn.execute("CREATE INDEX IF NOT EXISTS idx_audit_target ON audit_events(target_id, timestamp);")
                conn.execute("CREATE INDEX IF NOT EXISTS idx_audit_verdict ON audit_events(verdict, timestamp);")
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS admin_sessions (
                        session_id TEXT PRIMARY KEY,
                        csrf_token TEXT NOT NULL,
                        expires_at TEXT NOT NULL,
                        revoked_at TEXT,
                        created_at TEXT NOT NULL
                    );
                    """
                )
                conn.execute(
                    "INSERT INTO schema_migrations (version, applied_at) VALUES (2, ?);",
                    (utc_now_iso(),),
                )

    def get_schema_version(self) -> int:
        with self._read_conn() as conn:
            row = conn.execute("SELECT COALESCE(MAX(version), 0) AS v FROM schema_migrations;").fetchone()
            return int(row["v"])

    def seed_default_ollama(self) -> TargetRecord:
        """Idempotently seeds the default_ollama target from FIREWALL_UPSTREAM_URL."""
        upstream_base = os.environ.get("FIREWALL_UPSTREAM_URL", "http://localhost:11434/v1").rstrip("/")
        target_url = f"{upstream_base}/chat/completions"
        now = utc_now_iso()
        with self._write_tx() as conn:
            existing = conn.execute("SELECT * FROM targets WHERE target_id = 'default_ollama';").fetchone()
            if existing is None:
                conn.execute(
                    """
                    INSERT INTO targets (
                        target_id, target_url, protocol, input_path, response_path,
                        upstream_auth_env, upstream_auth_header, upstream_auth_scheme,
                        timeout_sec, enabled, allowed_models, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                    """,
                    (
                        "default_ollama",
                        target_url,
                        "openai_chat",
                        "/messages/-1/content",
                        "/choices/0/message/content",
                        None,
                        "Authorization",
                        "Bearer",
                        60.0,
                        1,
                        json.dumps(["*"]),
                        now,
                        now,
                    ),
                )
                row = conn.execute("SELECT * FROM targets WHERE target_id = 'default_ollama';").fetchone()
            else:
                row = existing
        return self._row_to_target(row)

    @staticmethod
    def _row_to_target(row: sqlite3.Row) -> TargetRecord:
        try:
            models = json.loads(row["allowed_models"])
            if not isinstance(models, list):
                raise ValueError("allowed_models must be a list")
        except Exception as exc:
            raise RegistryError("Corrupted target configuration record") from exc
        return TargetRecord(
            target_id=row["target_id"],
            target_url=row["target_url"],
            protocol=row["protocol"],
            input_path=row["input_path"],
            response_path=row["response_path"],
            upstream_auth_env=row["upstream_auth_env"],
            upstream_auth_header=row["upstream_auth_header"],
            upstream_auth_scheme=row["upstream_auth_scheme"],
            timeout_sec=float(row["timeout_sec"]),
            enabled=bool(row["enabled"]),
            allowed_models=models,
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    @staticmethod
    def _row_to_app(row: sqlite3.Row) -> AppRecord:
        try:
            models = json.loads(row["allowed_models"])
            tools = json.loads(row["allowed_tools"])
            if not isinstance(models, list) or not isinstance(tools, list):
                raise ValueError("allowed lists must be JSON arrays")
        except Exception as exc:
            raise RegistryError("Corrupted application configuration record") from exc
        return AppRecord(
            app_id=row["app_id"],
            name=row["name"],
            bound_target_id=row["bound_target_id"],
            enabled=bool(row["enabled"]),
            allowed_models=models,
            allowed_tools=tools,
            rpm_limit=int(row["rpm_limit"]),
            tpm_limit=int(row["tpm_limit"]),
            daily_token_limit=int(row["daily_token_limit"]),
            max_concurrent_requests=int(row["max_concurrent_requests"]),
            max_request_bytes=int(row["max_request_bytes"]),
            max_response_bytes=int(row["max_response_bytes"]),
            expires_at=row["expires_at"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    @staticmethod
    def _row_to_key(row: sqlite3.Row) -> ApiKeyRecord:
        return ApiKeyRecord(
            key_id=row["key_id"],
            app_id=row["app_id"],
            key_prefix=row["key_prefix"],
            key_hash=row["key_hash"],
            created_at=row["created_at"],
            last_used_at=row["last_used_at"],
            expires_at=row["expires_at"],
            revoked_at=row["revoked_at"],
            enabled=bool(row["enabled"]),
        )

    def create_target(
        self,
        target_id: str,
        target_url: str,
        protocol: str = "openai_chat",
        input_path: str = "/messages/-1/content",
        response_path: str = "/choices/0/message/content",
        upstream_auth_env: Optional[str] = None,
        upstream_auth_header: str = "Authorization",
        upstream_auth_scheme: str = "Bearer",
        timeout_sec: float = 60.0,
        enabled: bool = True,
        allowed_models: Optional[List[str]] = None,
    ) -> TargetRecord:
        if protocol not in SUPPORTED_PROTOCOLS:
            raise ValueError(f"Unsupported protocol '{protocol}'. Must be one of {sorted(SUPPORTED_PROTOCOLS)}")
        if upstream_auth_scheme not in SUPPORTED_AUTH_SCHEMES:
            raise ValueError(f"Unsupported auth scheme '{upstream_auth_scheme}'.")
        if not isinstance(target_id, str) or not target_id.strip():
            raise ValueError("target_id must be non-empty")
        if float(timeout_sec) <= 0:
            raise ValueError("timeout_sec must be positive")
        if allowed_models is not None and (not isinstance(allowed_models, list) or not all(isinstance(m, str) for m in allowed_models)):
            raise ValueError("allowed_models must be a list of strings")
        validate_json_pointer(input_path)
        validate_json_pointer(response_path)

        now = utc_now_iso()
        models_json = json.dumps(allowed_models if allowed_models is not None else ["*"])
        with self._write_tx() as conn:
            conn.execute(
                """
                INSERT INTO targets (
                    target_id, target_url, protocol, input_path, response_path,
                    upstream_auth_env, upstream_auth_header, upstream_auth_scheme,
                    timeout_sec, enabled, allowed_models, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    target_id.strip(),
                    target_url.strip(),
                    protocol,
                    input_path,
                    response_path,
                    upstream_auth_env,
                    upstream_auth_header,
                    upstream_auth_scheme,
                    float(timeout_sec),
                    1 if enabled else 0,
                    models_json,
                    now,
                    now,
                ),
            )
            row = conn.execute("SELECT * FROM targets WHERE target_id = ?;", (target_id.strip(),)).fetchone()
        return self._row_to_target(row)

    def get_target(self, target_id: str) -> Optional[TargetRecord]:
        with self._read_conn() as conn:
            row = conn.execute("SELECT * FROM targets WHERE target_id = ?;", (target_id,)).fetchone()
        return self._row_to_target(row) if row else None

    def list_targets(self) -> List[TargetRecord]:
        with self._read_conn() as conn:
            rows = conn.execute("SELECT * FROM targets ORDER BY created_at ASC;").fetchall()
        return [self._row_to_target(r) for r in rows]

    def register_app(
        self,
        app_id: str,
        name: str,
        bound_target_id: str,
        enabled: bool = True,
        allowed_models: Optional[List[str]] = None,
        allowed_tools: Optional[List[str]] = None,
        rpm_limit: int = 60,
        tpm_limit: int = 100_000,
        daily_token_limit: int = 1_000_000,
        max_concurrent_requests: int = 10,
        max_request_bytes: int = 102_400,
        max_response_bytes: int = 524_288,
        expires_at: Optional[str] = None,
    ) -> AppRecord:
        if not isinstance(app_id, str) or not app_id.strip() or not isinstance(name, str) or not name.strip():
            raise ValueError("app_id and name must be non-empty strings")
        if allowed_models is not None and (not isinstance(allowed_models, list) or not all(isinstance(m, str) for m in allowed_models)):
            raise ValueError("allowed_models must be a list of strings")
        if allowed_tools is not None and (not isinstance(allowed_tools, list) or not all(isinstance(t, str) for t in allowed_tools)):
            raise ValueError("allowed_tools must be a list of strings")
        for field_name, val in (
            ("rpm_limit", rpm_limit),
            ("tpm_limit", tpm_limit),
            ("daily_token_limit", daily_token_limit),
            ("max_concurrent_requests", max_concurrent_requests),
            ("max_request_bytes", max_request_bytes),
            ("max_response_bytes", max_response_bytes),
        ):
            if isinstance(val, bool) or int(val) < 1:
                raise ValueError(f"{field_name} must be a positive integer")

        now = utc_now_iso()
        with self._write_tx() as conn:
            target = conn.execute("SELECT 1 FROM targets WHERE target_id = ?;", (bound_target_id,)).fetchone()
            if target is None:
                raise ValueError(f"Unknown bound_target_id '{bound_target_id}'")

            conn.execute(
                """
                INSERT INTO apps (
                    app_id, name, bound_target_id, enabled, allowed_models, allowed_tools,
                    rpm_limit, tpm_limit, daily_token_limit, max_concurrent_requests,
                    max_request_bytes, max_response_bytes, expires_at, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    app_id.strip(),
                    name.strip(),
                    bound_target_id,
                    1 if enabled else 0,
                    json.dumps(allowed_models if allowed_models is not None else ["*"]),
                    json.dumps(allowed_tools if allowed_tools is not None else []),
                    int(rpm_limit),
                    int(tpm_limit),
                    int(daily_token_limit),
                    int(max_concurrent_requests),
                    int(max_request_bytes),
                    int(max_response_bytes),
                    expires_at,
                    now,
                    now,
                ),
            )
            row = conn.execute("SELECT * FROM apps WHERE app_id = ?;", (app_id.strip(),)).fetchone()
        return self._row_to_app(row)

    def get_app(self, app_id: str) -> Optional[AppRecord]:
        with self._read_conn() as conn:
            row = conn.execute("SELECT * FROM apps WHERE app_id = ?;", (app_id,)).fetchone()
        return self._row_to_app(row) if row else None

    def list_apps(self) -> List[AppRecord]:
        with self._read_conn() as conn:
            rows = conn.execute("SELECT * FROM apps ORDER BY created_at ASC;").fetchall()
        return [self._row_to_app(r) for r in rows]

    def set_app_enabled(self, app_id: str, enabled: bool) -> bool:
        with self._write_tx() as conn:
            cur = conn.execute(
                "UPDATE apps SET enabled = ?, updated_at = ? WHERE app_id = ?;",
                (1 if enabled else 0, utc_now_iso(), app_id),
            )
            return cur.rowcount > 0

    def update_target(
        self,
        target_id: str,
        target_url: Optional[str] = None,
        protocol: Optional[str] = None,
        input_path: Optional[str] = None,
        response_path: Optional[str] = None,
        upstream_auth_env: Optional[str] = None,
        upstream_auth_header: Optional[str] = None,
        upstream_auth_scheme: Optional[str] = None,
        timeout_sec: Optional[float] = None,
        enabled: Optional[bool] = None,
        allowed_models: Optional[List[str]] = None,
    ) -> Optional[TargetRecord]:
        with self._write_tx() as conn:
            existing = conn.execute("SELECT * FROM targets WHERE target_id = ?;", (target_id,)).fetchone()
            if existing is None:
                return None
            new_proto = protocol if protocol is not None else existing["protocol"]
            if new_proto not in SUPPORTED_PROTOCOLS:
                raise ValueError(f"Unsupported protocol '{new_proto}'")
            new_scheme = upstream_auth_scheme if upstream_auth_scheme is not None else existing["upstream_auth_scheme"]
            if new_scheme not in SUPPORTED_AUTH_SCHEMES:
                raise ValueError(f"Unsupported auth scheme '{new_scheme}'")
            new_in_path = input_path if input_path is not None else existing["input_path"]
            new_out_path = response_path if response_path is not None else existing["response_path"]
            if timeout_sec is not None and float(timeout_sec) <= 0:
                raise ValueError("timeout_sec must be positive")
            if allowed_models is not None and (not isinstance(allowed_models, list) or not all(isinstance(m, str) for m in allowed_models)):
                raise ValueError("allowed_models must be a list of strings")
            validate_json_pointer(new_in_path)
            validate_json_pointer(new_out_path)
            conn.execute(
                """
                UPDATE targets SET
                    target_url = ?, protocol = ?, input_path = ?, response_path = ?,
                    upstream_auth_env = ?, upstream_auth_header = ?, upstream_auth_scheme = ?,
                    timeout_sec = ?, enabled = ?, allowed_models = ?, updated_at = ?
                WHERE target_id = ?;
                """,
                (
                    target_url.strip() if target_url is not None else existing["target_url"],
                    new_proto,
                    input_path if input_path is not None else existing["input_path"],
                    response_path if response_path is not None else existing["response_path"],
                    upstream_auth_env if upstream_auth_env is not None else existing["upstream_auth_env"],
                    upstream_auth_header if upstream_auth_header is not None else existing["upstream_auth_header"],
                    new_scheme,
                    float(timeout_sec) if timeout_sec is not None else float(existing["timeout_sec"]),
                    (1 if enabled else 0) if enabled is not None else int(existing["enabled"]),
                    json.dumps(allowed_models) if allowed_models is not None else existing["allowed_models"],
                    utc_now_iso(),
                    target_id,
                ),
            )
            row = conn.execute("SELECT * FROM targets WHERE target_id = ?;", (target_id,)).fetchone()
        return self._row_to_target(row)

    def insert_api_key(
        self,
        key_id: str,
        app_id: str,
        key_prefix: str,
        key_hash: str,
        expires_at: Optional[str] = None,
    ) -> ApiKeyRecord:
        now = utc_now_iso()
        with self._write_tx() as conn:
            app_exists = conn.execute("SELECT 1 FROM apps WHERE app_id = ?;", (app_id,)).fetchone()
            if app_exists is None:
                raise ValueError(f"Unknown app_id '{app_id}'")
            conn.execute(
                """
                INSERT INTO api_keys (
                    key_id, app_id, key_prefix, key_hash, created_at,
                    last_used_at, expires_at, revoked_at, enabled
                ) VALUES (?, ?, ?, ?, ?, NULL, ?, NULL, 1);
                """,
                (key_id, app_id, key_prefix, key_hash, now, expires_at),
            )
            row = conn.execute("SELECT * FROM api_keys WHERE key_id = ?;", (key_id,)).fetchone()
        return self._row_to_key(row)

    def get_key_by_hash(self, key_hash: str) -> Optional[ApiKeyRecord]:
        with self._read_conn() as conn:
            row = conn.execute("SELECT * FROM api_keys WHERE key_hash = ?;", (key_hash,)).fetchone()
        return self._row_to_key(row) if row else None

    def list_keys_for_app(self, app_id: str) -> List[ApiKeyRecord]:
        with self._read_conn() as conn:
            rows = conn.execute(
                "SELECT * FROM api_keys WHERE app_id = ? ORDER BY created_at DESC;", (app_id,)
            ).fetchall()
        return [self._row_to_key(r) for r in rows]

    def revoke_key(self, key_id: str) -> bool:
        now = utc_now_iso()
        with self._write_tx() as conn:
            cur = conn.execute(
                "UPDATE api_keys SET enabled = 0, revoked_at = COALESCE(revoked_at, ?) WHERE key_id = ?;",
                (now, key_id),
            )
            return cur.rowcount > 0

    def touch_key_last_used(self, key_id: str) -> None:
        with self._write_tx() as conn:
            conn.execute(
                "UPDATE api_keys SET last_used_at = ? WHERE key_id = ?;",
                (utc_now_iso(), key_id),
            )
