"""
Administrative Authentication, Server-Side Sessions & CSRF Protection (Stage 5).

Supports:
- X-Admin-Key (backed by FIREWALL_ADMIN_KEY env var) for server-to-server / CLI access
- Server-side browser login verified against FIREWALL_ADMIN_PASSWORD_HASH (PBKDF2-SHA256)
  or FIREWALL_ADMIN_KEY, setting HttpOnly + SameSite=Strict session cookies + CSRF token.
- Never embeds permanent admin credentials in HTML/JS; fails closed if unconfigured.
"""

from datetime import datetime, timedelta, timezone
import hashlib
import hmac
import os
import secrets
from typing import Optional, Tuple

from firewall.registry import FirewallRegistry, utc_now_iso

ADMIN_COOKIE_NAME = "fw_admin_session"


class AdminAuthError(Exception):
    def __init__(self, message: str, status_code: int = 401):
        super().__init__(message)
        self.message = message
        self.status_code = status_code


def hash_admin_password(password: str, iterations: int = 390_000) -> str:
    """Creates a salted PBKDF2-HMAC-SHA256 password hash string for FIREWALL_ADMIN_PASSWORD_HASH."""
    salt = secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, iterations)
    return f"pbkdf2_sha256${iterations}${salt.hex()}${digest.hex()}"


def verify_admin_password_hash(password: str, stored_hash: str) -> bool:
    """Verifies a plaintext password against a stored pbkdf2_sha256 hash in constant time."""
    try:
        scheme, iter_str, salt_hex, hash_hex = stored_hash.split("$", 3)
        if scheme != "pbkdf2_sha256":
            return False
        iterations = int(iter_str)
        salt = bytes.fromhex(salt_hex)
        expected = bytes.fromhex(hash_hex)
        computed = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, iterations)
        return hmac.compare_digest(computed, expected)
    except Exception:
        return False


class AdminAuthManager:
    """Manages server-side admin verification, sessions, and CSRF validation."""

    def __init__(self, registry: FirewallRegistry, session_ttl_seconds: int = 3600):
        self.registry = registry
        self.session_ttl_seconds = session_ttl_seconds

    @staticmethod
    def is_configured() -> bool:
        return bool(os.environ.get("FIREWALL_ADMIN_KEY") or os.environ.get("FIREWALL_ADMIN_PASSWORD_HASH"))

    def verify_credentials(self, secret: str) -> None:
        if not self.is_configured():
            raise AdminAuthError(
                "Administrative authentication is not configured (set FIREWALL_ADMIN_KEY or FIREWALL_ADMIN_PASSWORD_HASH)",
                status_code=503,
            )
        if not secret:
            raise AdminAuthError("Missing administrative credential", status_code=401)

        pw_hash = os.environ.get("FIREWALL_ADMIN_PASSWORD_HASH")
        if pw_hash and verify_admin_password_hash(secret, pw_hash):
            return

        admin_key = os.environ.get("FIREWALL_ADMIN_KEY")
        if admin_key and hmac.compare_digest(secret, admin_key):
            return

        raise AdminAuthError("Invalid administrative credentials", status_code=401)

    def create_session(self) -> Tuple[str, str]:
        """Creates a persistent admin session and CSRF token in SQLite."""
        session_id = f"adm_{secrets.token_urlsafe(32)}"
        csrf_token = secrets.token_urlsafe(32)
        now = datetime.now(timezone.utc)
        expires_at = (now + timedelta(seconds=self.session_ttl_seconds)).isoformat()
        with self.registry._write_tx() as conn:
            conn.execute(
                "DELETE FROM admin_sessions WHERE expires_at <= ? OR revoked_at IS NOT NULL;",
                (now.isoformat(),),
            )
            conn.execute(
                "INSERT INTO admin_sessions (session_id, csrf_token, expires_at, revoked_at, created_at) VALUES (?, ?, ?, NULL, ?);",
                (session_id, csrf_token, expires_at, now.isoformat()),
            )
        return session_id, csrf_token

    def get_session(self, session_id: str) -> Optional[dict]:
        if not session_id:
            return None
        with self.registry._read_conn() as conn:
            row = conn.execute("SELECT * FROM admin_sessions WHERE session_id = ?;", (session_id,)).fetchone()
        if row is None or row["revoked_at"] is not None:
            return None
        exp = datetime.fromisoformat(row["expires_at"])
        if exp.tzinfo is None:
            exp = exp.replace(tzinfo=timezone.utc)
        if datetime.now(timezone.utc) >= exp:
            return None
        return {
            "session_id": row["session_id"],
            "csrf_token": row["csrf_token"],
            "expires_at": row["expires_at"],
        }

    def revoke_session(self, session_id: str) -> None:
        if not session_id:
            return
        with self.registry._write_tx() as conn:
            conn.execute(
                "UPDATE admin_sessions SET revoked_at = COALESCE(revoked_at, ?) WHERE session_id = ?;",
                (utc_now_iso(), session_id),
            )

    def authenticate_request(
        self,
        x_admin_key: Optional[str],
        session_cookie: Optional[str],
        method: str,
        x_csrf_token: Optional[str],
    ) -> str:
        """
        Verifies either X-Admin-Key or server-side HttpOnly session cookie + CSRF token.
        Returns auth mode ('admin_key' or 'session').
        """
        if not self.is_configured():
            raise AdminAuthError(
                "Administrative authentication is not configured; refusing administrative access",
                status_code=503,
            )

        if x_admin_key is not None:
            admin_key = os.environ.get("FIREWALL_ADMIN_KEY")
            if admin_key and hmac.compare_digest(x_admin_key, admin_key):
                return "admin_key"
            raise AdminAuthError("Invalid X-Admin-Key", status_code=401)

        sess = self.get_session(session_cookie or "")
        if sess is None:
            raise AdminAuthError("Administrative authentication required", status_code=401)

        if method.upper() in {"POST", "PUT", "PATCH", "DELETE"}:
            if not x_csrf_token or not hmac.compare_digest(x_csrf_token, sess["csrf_token"]):
                raise AdminAuthError("Invalid or missing CSRF token", status_code=403)

        return "session"
