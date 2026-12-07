"""
Sliding-Window IP Burst Rate Limiter for Automated Attackers.

Tracks repeated BLOCK verdicts per client IP within a sliding time window.
Temporarily throttles abusive clients (HTTP 429) before they consume classifier
or upstream LLM resources.
"""

import time
from collections import defaultdict, deque
from typing import Deque, Dict, Optional, Tuple


class BlockRateLimiter:
    """Throttles clients generating excessive BLOCK verdicts in a time window."""

    def __init__(self, max_blocks: int = 10, window_seconds: int = 60, ban_seconds: int = 120):
        self.max_blocks = max_blocks
        self.window_seconds = window_seconds
        self.ban_seconds = ban_seconds
        self._block_times: Dict[str, Deque[float]] = defaultdict(deque)
        self._banned_until: Dict[str, float] = {}

    def is_rate_limited(self, client_ip: str) -> Tuple[bool, int]:
        """Returns (is_limited, retry_after_seconds)."""
        now = time.time()
        ban_end = self._banned_until.get(client_ip, 0.0)
        if now < ban_end:
            return True, max(1, int(ban_end - now))
        if client_ip in self._banned_until:
            del self._banned_until[client_ip]
        return False, 0

    def record_block(self, client_ip: str) -> bool:
        """Records a BLOCK verdict; returns True if the client is now banned."""
        if self.max_blocks <= 0:
            return False
        now = time.time()
        dq = self._block_times[client_ip]
        dq.append(now)
        cutoff = now - self.window_seconds
        while dq and dq[0] < cutoff:
            dq.popleft()

        if len(dq) >= self.max_blocks:
            self._banned_until[client_ip] = now + self.ban_seconds
            return True
        return False

    def reset(self, client_ip: Optional[str] = None) -> None:
        if client_ip is None:
            self._block_times.clear()
            self._banned_until.clear()
        else:
            self._block_times.pop(client_ip, None)
            self._banned_until.pop(client_ip, None)
