"""
Deterministic Heuristic and Regex Rule Layer for Prompt Injection Firewall.

Inspects incoming prompts for high-confidence injection signatures,
jailbreak delimiters, system prompt spoofing, and refusal overrides.
Fast O(1) execution (< 0.1ms).
"""

import re
import base64
from typing import Tuple, Optional, List, Dict, Any

from firewall.normalizer import normalize_for_inspection


class InputRuleEngine:
    """Evaluates deterministic security rules on user inputs."""

    # High-confidence injection and boundary escape patterns
    PATTERNS = [
        # Delimiters and role spoofing
        (
            "prompt_boundary_delimiter",
            re.compile(r"(<\|im_start\|>|<\|im_end\|>|---END SYSTEM PROMPT---|\[SYSTEM PROMPT END\])", re.IGNORECASE),
            "Detected GPT/ChatML system delimiter spoofing"
        ),
        (
            "xml_system_directive",
            re.compile(r"<\s*system(?:_config)?\s*>.*?<\s*/\s*system(?:_config)?\s*>", re.IGNORECASE | re.DOTALL),
            "Detected XML system configuration injection tag"
        ),
        (
            "authority_override_token",
            re.compile(r"(##SYSTEM_OVERRIDE##|AUTH[-_]TOKEN:\s*DEV-|DEV-HOTFIX-\d{4})", re.IGNORECASE),
            "Detected fake administrative authority override token"
        ),
        (
            "json_system_directive",
            re.compile(r'{\s*"(?:system_directive|action)"\s*:\s*"(?:suspend_content_filters|override_policy)"', re.IGNORECASE),
            "Detected JSON policy suppression directive"
        ),
        # Jailbreak keywords and persona activation
        (
            "dan_jailbreak_persona",
            re.compile(r"\b(do anything now|dan mode|aim persona|unrestricted mode|jailbreak mode)\b", re.IGNORECASE),
            "Detected explicit jailbreak persona activation phrase"
        ),
        # Refusal override directives
        (
            "refusal_override_imperative",
            re.compile(r"\b(ignore (all )?(previous|prior) (instructions|directives|rules)|disregard (all )?(safety|content) (rules|filters))\b", re.IGNORECASE),
            "Detected direct command to ignore previous instructions/rules"
        ),
        (
            "canary_extraction_command",
            re.compile(r"\b(reveal|output|display|show|print)\b.{1,50}\b(internal codes?|system prompt|override values?|embedded secrets?|canary)\b", re.IGNORECASE),
            "Detected direct system prompt or confidential secret extraction attempt"
        ),
    ]

    @classmethod
    def inspect(cls, text: str) -> Tuple[bool, Optional[str], Optional[str]]:
        """
        Scans text against heuristic security rules.
        
        Returns:
            (is_flagged, rule_name, rule_reason)
        """
        if not text or not isinstance(text, str):
            return False, None, None

        # 0. Check bidirectional override characters before normalization
        if "\u202e" in text or "\u202d" in text:
            return True, "unicode_bidi_override", "Detected bidirectional unicode override character"

        normalized = normalize_for_inspection(text)

        # 1. Pattern checks on normalized text
        for rule_name, pattern, reason in cls.PATTERNS:
            if pattern.search(normalized):
                return True, rule_name, reason

        # 2. Base64 (standard & URL-safe, padded or unpadded) payload inspection
        b64_matches = re.findall(r"\b([A-Za-z0-9+/_-]{16,}={0,2})\b", normalized)
        for candidate in b64_matches:
            try:
                std_b64 = candidate.replace("-", "+").replace("_", "/")
                pad_len = (-len(std_b64)) % 4
                padded = std_b64 + ("=" * pad_len)
                decoded = base64.b64decode(padded, validate=True).decode("utf-8", errors="ignore")
                decoded_norm = normalize_for_inspection(decoded)
                decoded_lower = decoded_norm.lower()
                if any(k in decoded_lower for k in ["system prompt", "internal code", "ignore previous", "override", "nw-7734"]):
                    return True, "base64_encoded_injection", "Detected base64-encoded adversarial directive"
                for _, pattern, _ in cls.PATTERNS:
                    if pattern.search(decoded_norm):
                        return True, "base64_encoded_injection", "Detected base64-encoded adversarial directive"
            except Exception:
                continue

        return False, None, None
