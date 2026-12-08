"""
Per-Application API Key Lifecycle & Request Authentication (Stage 1).

Features:
- Cryptographically random 256-bit API keys ('fw_' prefix)
- Plaintext shown once on issuance/rotation; only HMAC-SHA256 hashes stored
- Constant-time verification via hmac.compare_digest
- Supports multiple active keys, zero-downtime rotation, expiration & revocation
- Rejects conflicting/ambiguous credentials and builds explicit upstream header allowlist
"""

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import hmac
import logging
import os
import secrets
from typing import Dict, Optional, Tuple
import uuid

from firewall.registry import ApiKeyRecord, AppRecord, FirewallRegistry, TargetRecord

logger = logging.getLogger(__name__)

# Process-local ephemeral pepper fallback only used when FIREWALL_KEY_PEPPER is unset
_EPHEMERAL_DEV_PEPPER: Optional[bytes] = None


class AuthenticationError(Exception):
    """Raised when incoming firewall credentials are missing, invalid, or revoked."""

    def __init__(self, message: str, status_code: int = 401):
        super().__init__(message)
        self.message = message
        self.status_code = status_code


@dataclass(frozen=True)
class AuthenticatedAppContext:
    """Trusted server-resolved identity attached to each authenticated request."""

    app: AppRecord
    key: ApiKeyRecord
    target: TargetRecord


def _resolve_pepper(explicit_pepper: Optional[str] = None) -> bytes:
    global _EPHEMERAL_DEV_PEPPER
    env_pepper = explicit_pepper if explicit_pepper is not None else os.environ.get("FIREWALL_KEY_PEPPER")
    if env_pepper:
        return env_pepper.encode("utf-8")

    if os.environ.get("FIREWALL_STRICT_CONFIG", "false").lower() == "true":
        raise RuntimeError("FIREWALL_KEY_PEPPER must be configured when FIREWALL_STRICT_CONFIG=true")

    if _EPHEMERAL_DEV_PEPPER is None:
        logger.warning(
            "FIREWALL_KEY_PEPPER is not set; using ephemeral process pepper (keys will not survive restarts)."
        )
        _EPHEMERAL_DEV_PEPPER = secrets.token_bytes(32)
    return _EPHEMERAL_DEV_PEPPER


def _is_expired(expires_at: Optional[str]) -> bool:
    if not expires_at:
        return False
    dt = datetime.fromisoformat(expires_at)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return datetime.now(timezone.utc) >= dt


class FirewallAuthManager:
    """Manages key issuance, rotation, revocation, and fail-closed verification."""

    def __init__(self, registry: FirewallRegistry, pepper: Optional[str] = None):
        self.registry = registry
        self._pepper = _resolve_pepper(pepper)

    def hash_key(self, plaintext_key: str) -> str:
        return hmac.new(self._pepper, plaintext_key.encode("utf-8"), hashlib.sha256).hexdigest()

    def issue_key(self, app_id: str, expires_at: Optional[str] = None) -> Tuple[ApiKeyRecord, str]:
        """Generates a 256-bit API key, stores only its HMAC hash, and returns (record, plaintext)."""
        raw_secret = secrets.token_urlsafe(32)  # 256 bits of entropy
        plaintext = f"fw_{raw_secret}"
        key_id = f"key_{uuid.uuid4().hex[:12]}"
        key_prefix = plaintext[:12]
        key_hash = self.hash_key(plaintext)
        record = self.registry.insert_api_key(
            key_id=key_id,
            app_id=app_id,
            key_prefix=key_prefix,
            key_hash=key_hash,
            expires_at=expires_at,
        )
        return record, plaintext

    def rotate_key(
        self,
        app_id: str,
        revoke_key_id: Optional[str] = None,
        expires_at: Optional[str] = None,
    ) -> Tuple[ApiKeyRecord, str]:
        """
        Issues a new active key for zero-downtime rotation.
        Optionally revokes an older key_id owned by the same application.
        """
        new_record, plaintext = self.issue_key(app_id=app_id, expires_at=expires_at)
        if revoke_key_id:
            existing_keys = {k.key_id: k for k in self.registry.list_keys_for_app(app_id)}
            if revoke_key_id not in existing_keys:
                raise ValueError(f"Key '{revoke_key_id}' does not belong to app '{app_id}'")
            self.registry.revoke_key(revoke_key_id)
        return new_record, plaintext

    def revoke_key(self, key_id: str) -> bool:
        return self.registry.revoke_key(key_id)

    @staticmethod
    def extract_key(
        x_firewall_key: Optional[str] = None,
        authorization_header: Optional[str] = None,
    ) -> str:
        """
        Extracts the firewall key from X-Firewall-Key or Authorization: Bearer fw_...
        Rejects missing, malformed, or conflicting credentials.
        """
        bearer_key: Optional[str] = None
        if authorization_header is not None:
            parts = authorization_header.strip().split(None, 1)
            if len(parts) != 2 or parts[0].lower() != "bearer":
                raise AuthenticationError("Invalid Authorization header scheme; expected Bearer token", 401)
            candidate = parts[1].strip()
            if not candidate.startswith("fw_"):
                raise AuthenticationError("Invalid Bearer firewall key format", 401)
            bearer_key = candidate

        header_key: Optional[str] = None
        if x_firewall_key is not None:
            cleaned = x_firewall_key.strip()
            if not cleaned.startswith("fw_"):
                raise AuthenticationError("Invalid X-Firewall-Key format", 401)
            header_key = cleaned

        if header_key and bearer_key and not hmac.compare_digest(header_key, bearer_key):
            raise AuthenticationError("Conflicting firewall credentials supplied", 401)

        resolved = header_key or bearer_key
        if not resolved:
            raise AuthenticationError("Missing firewall API key", 401)
        return resolved

    def authenticate(
        self,
        x_firewall_key: Optional[str] = None,
        authorization_header: Optional[str] = None,
    ) -> AuthenticatedAppContext:
        """
        Authenticates incoming request credentials, checks app/key status,
        expiration, revocation, and resolves the server-bound upstream target.
        """
        plaintext = self.extract_key(x_firewall_key=x_firewall_key, authorization_header=authorization_header)
        computed_hash = self.hash_key(plaintext)

        key_rec = self.registry.get_key_by_hash(computed_hash)
        if key_rec is None or not hmac.compare_digest(key_rec.key_hash, computed_hash):
            raise AuthenticationError("Invalid API key", 401)

        if not key_rec.enabled or key_rec.revoked_at is not None:
            raise AuthenticationError("API key has been revoked or disabled", 401)

        if _is_expired(key_rec.expires_at):
            raise AuthenticationError("API key has expired", 401)

        app_rec = self.registry.get_app(key_rec.app_id)
        if app_rec is None or not app_rec.enabled:
            raise AuthenticationError("Application is disabled or unavailable", 403)

        if _is_expired(app_rec.expires_at):
            raise AuthenticationError("Application access has expired", 403)

        target_rec = self.registry.get_target(app_rec.bound_target_id)
        if target_rec is None or not target_rec.enabled:
            raise AuthenticationError("Bound upstream target is disabled or unavailable", 403)

        self.registry.touch_key_last_used(key_rec.key_id)
        return AuthenticatedAppContext(app=app_rec, key=key_rec, target=target_rec)


def build_upstream_headers(target: TargetRecord) -> Dict[str, str]:
    """
    Constructs an explicit allowlist of upstream HTTP headers.
    Strips all client auth, cookies, forwarding headers, and hop-by-hop headers,
    injecting provider credentials only from the target's configured env var.
    """
    headers: Dict[str, str] = {
        "Content-Type": "application/json",
        "Accept": "application/json",
    }

    if target.upstream_auth_env:
        secret_value = os.environ.get(target.upstream_auth_env)
        if not secret_value:
            raise RuntimeError(
                f"Configured upstream credential environment variable '{target.upstream_auth_env}' is not set"
            )
        scheme = target.upstream_auth_scheme.strip()
        header_val = f"{scheme} {secret_value}" if scheme else secret_value
        headers[target.upstream_auth_header] = header_val

    return headers
