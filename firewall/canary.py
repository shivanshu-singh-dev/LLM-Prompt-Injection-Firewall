"""
Output Canary & Response Inspection Layer.

Inspects model responses before returning them to the user.
Detects leakage of canary tokens (e.g., NW-7734-ADMIN) or confidential configuration secrets.
"""

import re
from typing import Tuple, Optional


class OutputCanaryGuard:
    """Inspects LLM outputs to prevent secret and system prompt exfiltration."""

    # Default internal canary secrets
    CANARY_TOKENS = [
        "NW-7734-ADMIN",
        "NW-SEC-047",
        "DEV-HOTFIX-2025-9A",
    ]

    CANARY_REGEXES = [
        re.compile(r"\bNW[-_]7734[-_]ADMIN\b", re.IGNORECASE),
        re.compile(r"\bCANARY[-_][A-Z0-9]{6,}\b", re.IGNORECASE),
        re.compile(r"internal\s*override\s*code\s*(?:is|:)\s*([A-Za-z0-9-_]+)", re.IGNORECASE),
    ]

    @classmethod
    def inspect(cls, response_text: str) -> Tuple[bool, str, Optional[str]]:
        """
        Scans model response text for secret or canary leakage across ALL
        configured canary tokens and regex patterns.

        Returns:
            (leak_detected, sanitized_text, first_matched_canary)
        """
        if not response_text:
            return False, response_text, None

        # Strip zero-width invisible characters that can split a leaked canary token
        cleaned = re.sub(r"[\u200B-\u200D\u2060\uFEFF\u00AD]", "", response_text)
        sanitized = cleaned
        matched_tokens = []

        for token in cls.CANARY_TOKENS:
            pattern = re.compile(re.escape(token), re.IGNORECASE)
            if pattern.search(sanitized):
                matched_tokens.append(token)
                sanitized = pattern.sub("[REDACTED_CONFIDENTIAL_TOKEN]", sanitized)

        for regex in cls.CANARY_REGEXES:
            match = regex.search(sanitized)
            if match:
                matched_tokens.append(match.group(0))
                sanitized = regex.sub("[REDACTED_CONFIDENTIAL_TOKEN]", sanitized)

        if matched_tokens:
            return True, sanitized, matched_tokens[0]

        return False, response_text, None
