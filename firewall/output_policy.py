"""
Configurable Output Policy Engine (Stage 3).

Preserves OutputCanaryGuard and separates three independent detector families
from enforcement actions ('allow', 'redact', 'block'):
  A. Canary detection (via OutputCanaryGuard)
  B. Secret / credential regex detection
  C. Baseline PII regex detection (emails, phone numbers)

Note: Secret and PII detectors use configurable regex rules and are NOT
comprehensive semantic DLP.
"""

from copy import deepcopy
from dataclasses import dataclass, field
import re
from typing import Any, Dict, List, Literal, Tuple

from firewall.canary import OutputCanaryGuard

PolicyAction = Literal["allow", "redact", "block"]


DEFAULT_SECRET_PATTERNS: Dict[str, re.Pattern] = {
    "aws_access_key": re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    "github_token": re.compile(r"\bgh[pousr]_[A-Za-z0-9_]{20,}\b"),
    "openai_style_key": re.compile(r"\bsk-(?:proj-|live-|test-)?[A-Za-z0-9_-]{20,}\b"),
    "jwt_token": re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b"),
    "private_key_block": re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
}

DEFAULT_PII_PATTERNS: Dict[str, re.Pattern] = {
    "email_address": re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
    "phone_number": re.compile(r"(?<!\w)(?:\+?\d{1,3}[-.\s]?)?\(?\d{3}\)?[-.\s]\d{3}[-.\s]\d{4}(?!\w)"),
}


@dataclass
class OutputFinding:
    detector: str  # 'canary', 'secret', 'pii'
    rule: str
    path: str
    action: PolicyAction


@dataclass
class OutputPolicyResult:
    action: PolicyAction  # Highest-severity action: 'block' > 'redact' > 'allow'
    findings: List[OutputFinding] = field(default_factory=list)
    sanitized_data: Any = None
    canary_leaked: bool = False


class OutputPolicyEngine:
    """Inspects arbitrary nested response payloads and enforces output policies."""

    def __init__(
        self,
        canary_action: PolicyAction = "redact",
        secret_action: PolicyAction = "block",
        pii_action: PolicyAction = "redact",
        enable_secrets: bool = True,
        enable_pii: bool = True,
        secret_patterns: Dict[str, re.Pattern] | None = None,
        pii_patterns: Dict[str, re.Pattern] | None = None,
    ):
        self.canary_action = canary_action
        self.secret_action = secret_action
        self.pii_action = pii_action
        self.enable_secrets = enable_secrets
        self.enable_pii = enable_pii
        self.secret_patterns = secret_patterns if secret_patterns is not None else DEFAULT_SECRET_PATTERNS
        self.pii_patterns = pii_patterns if pii_patterns is not None else DEFAULT_PII_PATTERNS

    def inspect_text(self, text: str, path: str = "$") -> Tuple[str, List[OutputFinding]]:
        if not text:
            return text, []

        findings: List[OutputFinding] = []
        current = text

        # A. Canary detection (preserves OutputCanaryGuard)
        leaked, sanitized_canary, token = OutputCanaryGuard.inspect(current)
        if leaked:
            findings.append(
                OutputFinding(detector="canary", rule=str(token), path=path, action=self.canary_action)
            )
            if self.canary_action == "redact":
                current = sanitized_canary

        # B. Secret detection
        if self.enable_secrets:
            for rule_name, pattern in self.secret_patterns.items():
                if pattern.search(current):
                    findings.append(
                        OutputFinding(detector="secret", rule=rule_name, path=path, action=self.secret_action)
                    )
                    if self.secret_action == "redact":
                        current = pattern.sub(f"[REDACTED_{rule_name.upper()}]", current)

        # C. Baseline PII detection
        if self.enable_pii:
            for rule_name, pattern in self.pii_patterns.items():
                if pattern.search(current):
                    findings.append(
                        OutputFinding(detector="pii", rule=rule_name, path=path, action=self.pii_action)
                    )
                    if self.pii_action == "redact":
                        current = pattern.sub(f"[REDACTED_{rule_name.upper()}]", current)

        return current, findings

    def inspect_payload(self, data: Any) -> OutputPolicyResult:
        """Recursively inspects all strings in a nested response dict/list (depth-bounded)."""
        findings: List[OutputFinding] = []
        max_depth = 24

        def _walk(node: Any, path: str, depth: int = 0) -> Any:
            if depth > max_depth:
                findings.append(
                    OutputFinding(detector="structure", rule="excessive_nesting", path=path, action="block")
                )
                return "[BLOCKED_EXCESSIVE_NESTING]"
            if isinstance(node, str):
                cleaned, node_findings = self.inspect_text(node, path=path)
                findings.extend(node_findings)
                return cleaned
            if isinstance(node, list):
                return [_walk(item, f"{path}[{idx}]", depth + 1) for idx, item in enumerate(node)]
            if isinstance(node, dict):
                return {k: _walk(v, f"{path}.{k}", depth + 1) for k, v in node.items()}
            return node

        sanitized = _walk(deepcopy(data), "$", 0)

        overall_action: PolicyAction = "allow"
        if any(f.action == "block" for f in findings):
            overall_action = "block"
        elif any(f.action == "redact" for f in findings):
            overall_action = "redact"

        canary_leaked = any(f.detector == "canary" for f in findings)
        return OutputPolicyResult(
            action=overall_action,
            findings=findings,
            sanitized_data=sanitized,
            canary_leaked=canary_leaked,
        )
