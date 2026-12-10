"""
Atomic SQLite Quotas & Concurrency Leases (Stage 4).

Uses BEGIN IMMEDIATE transactions and database-backed leases with TTL expiration
for crash recovery across single- and multi-worker deployments:
- Per-app Requests Per Minute (RPM)
- Per-app Tokens Per Minute (TPM) & Daily Token Limits with pre-request reservation
  and post-upstream reconciliation against actual token usage
- Per-app Concurrent Request Leases with TTL crash recovery
"""

from dataclasses import dataclass
from datetime import datetime, timezone
import time
import uuid
from typing import Optional

from firewall.registry import AppRecord, FirewallRegistry


class QuotaExceededError(Exception):
    """Raised when an application exceeds RPM, TPM, daily tokens, or concurrency."""

    def __init__(self, message: str, limit_type: str, retry_after: int = 60):
        super().__init__(message)
        self.message = message
        self.limit_type = limit_type
        self.retry_after = retry_after


@dataclass(frozen=True)
class QuotaReservation:
    lease_id: str
    app_id: str
    reserved_tokens: int
    minute_key: str
    day_key: str


def estimate_request_tokens(prompt_text: str, max_tokens: Optional[int] = None) -> int:
    """Conservatively estimates prompt + completion tokens prior to upstream forwarding."""
    prompt_est = max(1, len(prompt_text or "") // 4)
    completion_est = 256
    if max_tokens is not None and not isinstance(max_tokens, bool):
        try:
            parsed = int(max_tokens)
            if parsed > 0:
                completion_est = parsed
        except (TypeError, ValueError):
            pass
    return prompt_est + min(completion_est, 8192)


class QuotaEnforcer:
    """Enforces atomic SQLite quotas and concurrency leases."""

    def __init__(self, registry: FirewallRegistry, lease_ttl_sec: float = 90.0):
        self.registry = registry
        self.lease_ttl_sec = lease_ttl_sec

    def acquire(self, app: AppRecord, estimated_tokens: int) -> QuotaReservation:
        """
        Atomically acquires a concurrency lease, increments RPM, and reserves
        estimated tokens against TPM and daily quotas inside BEGIN IMMEDIATE.
        """
        now_ts = time.time()
        now_dt = datetime.fromtimestamp(now_ts, tz=timezone.utc)
        minute_key = now_dt.strftime("%Y-%m-%dT%H:%M")
        day_key = now_dt.strftime("%Y-%m-%d")
        lease_id = f"lease_{uuid.uuid4().hex[:16]}"
        expires_at = now_ts + self.lease_ttl_sec

        with self.registry._write_tx() as conn:
            # 1. Crash recovery: purge expired leases first
            conn.execute("DELETE FROM concurrency_leases WHERE expires_at <= ?;", (now_ts,))

            # 2. Enforce max_concurrent_requests
            active_row = conn.execute(
                "SELECT COUNT(*) AS c FROM concurrency_leases WHERE app_id = ?;",
                (app.app_id,),
            ).fetchone()
            if int(active_row["c"]) >= app.max_concurrent_requests:
                raise QuotaExceededError(
                    f"Concurrent request limit ({app.max_concurrent_requests}) exceeded",
                    limit_type="concurrency",
                    retry_after=5,
                )

            # 3. Enforce RPM
            rpm_row = conn.execute(
                "SELECT requests_count FROM quota_usage WHERE app_id = ? AND window_type = 'rpm' AND window_key = ?;",
                (app.app_id, minute_key),
            ).fetchone()
            curr_rpm = int(rpm_row["requests_count"]) if rpm_row else 0
            if curr_rpm + 1 > app.rpm_limit:
                raise QuotaExceededError(
                    f"RPM limit ({app.rpm_limit}) exceeded",
                    limit_type="rpm",
                    retry_after=60,
                )

            # 4. Enforce TPM (reserved + actual)
            tpm_row = conn.execute(
                "SELECT tokens_reserved, tokens_actual FROM quota_usage WHERE app_id = ? AND window_type = 'tpm' AND window_key = ?;",
                (app.app_id, minute_key),
            ).fetchone()
            curr_tpm = (int(tpm_row["tokens_reserved"]) + int(tpm_row["tokens_actual"])) if tpm_row else 0
            if curr_tpm + estimated_tokens > app.tpm_limit:
                raise QuotaExceededError(
                    f"TPM limit ({app.tpm_limit}) exceeded",
                    limit_type="tpm",
                    retry_after=60,
                )

            # 5. Enforce Daily Token Limit
            day_row = conn.execute(
                "SELECT tokens_reserved, tokens_actual FROM quota_usage WHERE app_id = ? AND window_type = 'daily' AND window_key = ?;",
                (app.app_id, day_key),
            ).fetchone()
            curr_day = (int(day_row["tokens_reserved"]) + int(day_row["tokens_actual"])) if day_row else 0
            if curr_day + estimated_tokens > app.daily_token_limit:
                raise QuotaExceededError(
                    f"Daily token limit ({app.daily_token_limit}) exceeded",
                    limit_type="daily_tokens",
                    retry_after=3600,
                )

            # 6. Atomically commit RPM increment, token reservations, and lease row
            conn.execute(
                """
                INSERT INTO quota_usage (app_id, window_type, window_key, requests_count, tokens_reserved, tokens_actual)
                VALUES (?, 'rpm', ?, 1, 0, 0)
                ON CONFLICT(app_id, window_type, window_key) DO UPDATE SET requests_count = requests_count + 1;
                """,
                (app.app_id, minute_key),
            )
            conn.execute(
                """
                INSERT INTO quota_usage (app_id, window_type, window_key, requests_count, tokens_reserved, tokens_actual)
                VALUES (?, 'tpm', ?, 0, ?, 0)
                ON CONFLICT(app_id, window_type, window_key) DO UPDATE SET tokens_reserved = tokens_reserved + ?;
                """,
                (app.app_id, minute_key, estimated_tokens, estimated_tokens),
            )
            conn.execute(
                """
                INSERT INTO quota_usage (app_id, window_type, window_key, requests_count, tokens_reserved, tokens_actual)
                VALUES (?, 'daily', ?, 0, ?, 0)
                ON CONFLICT(app_id, window_type, window_key) DO UPDATE SET tokens_reserved = tokens_reserved + ?;
                """,
                (app.app_id, day_key, estimated_tokens, estimated_tokens),
            )
            conn.execute(
                "INSERT INTO concurrency_leases (lease_id, app_id, expires_at, created_at) VALUES (?, ?, ?, ?);",
                (lease_id, app.app_id, expires_at, now_ts),
            )

        return QuotaReservation(
            lease_id=lease_id,
            app_id=app.app_id,
            reserved_tokens=estimated_tokens,
            minute_key=minute_key,
            day_key=day_key,
        )

    def release_and_reconcile(self, reservation: QuotaReservation, actual_tokens: Optional[int] = None) -> None:
        """
        Reconciles reserved tokens with actual upstream token usage (or 0 if never forwarded)
        and releases the concurrency lease atomically.
        """
        final_tokens = max(0, int(actual_tokens)) if actual_tokens is not None else 0
        with self.registry._write_tx() as conn:
            for wtype, wkey in (("tpm", reservation.minute_key), ("daily", reservation.day_key)):
                conn.execute(
                    """
                    UPDATE quota_usage
                    SET tokens_reserved = MAX(0, tokens_reserved - ?),
                        tokens_actual = tokens_actual + ?
                    WHERE app_id = ? AND window_type = ? AND window_key = ?;
                    """,
                    (reservation.reserved_tokens, final_tokens, reservation.app_id, wtype, wkey),
                )
            conn.execute("DELETE FROM concurrency_leases WHERE lease_id = ?;", (reservation.lease_id,))
