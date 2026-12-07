"""
Sliding-Window SSE Canary Guard for Streaming LLM Responses.

Buffers a short rolling character tail across streamed token deltas so canary
tokens split across SSE chunks (e.g., "NW-7734" + "-ADMIN") are intercepted
and redacted before reaching the client.
"""

from typing import Tuple
from firewall.canary import OutputCanaryGuard


class CanaryStreamBuffer:
    """Maintains a rolling character buffer for safe SSE streaming."""

    def __init__(self, holdback_chars: int = 32):
        self.holdback_chars = holdback_chars
        self._buffer = ""
        self.leaked = False
        self.full_sanitized_parts = []

    def push_delta(self, delta_text: str) -> str:
        """
        Appends a streamed token delta, checks the sliding window for canary leaks,
        and returns the safe prefix ready to emit to the client.
        """
        if not delta_text:
            return ""

        self._buffer += delta_text
        hit, sanitized, _ = OutputCanaryGuard.inspect(self._buffer)
        if hit:
            self.leaked = True
            self._buffer = sanitized

        if len(self._buffer) <= self.holdback_chars:
            return ""

        emit_len = len(self._buffer) - self.holdback_chars
        to_emit = self._buffer[:emit_len]
        self._buffer = self._buffer[emit_len:]
        self.full_sanitized_parts.append(to_emit)
        return to_emit

    def flush(self) -> Tuple[str, bool]:
        """Flushes any remaining buffered text at end of stream."""
        if self._buffer:
            hit, sanitized, _ = OutputCanaryGuard.inspect(self._buffer)
            if hit:
                self.leaked = True
                self._buffer = sanitized
            rem = self._buffer
            self._buffer = ""
            self.full_sanitized_parts.append(rem)
            return rem, self.leaked
        return "", self.leaked

    @property
    def full_text(self) -> str:
        return "".join(self.full_sanitized_parts)
