"""
Tool-Call & Function-Call Security Guard (Stage 3).

Default-deny policy for LLM tool definitions in requests and tool/function calls
in responses. Inspects tool names and recursively parses nested JSON arguments
for injection directives, canary tokens, and secrets before returning to the app.

Note: This guard controls what tool definitions/calls pass through the gateway,
but downstream application code remains responsible for execution authorization
and least-privilege tool credentials.
"""

import json
from typing import Any, Dict, List, Optional, Tuple

from firewall.output_policy import OutputPolicyEngine
from firewall.rules import InputRuleEngine


class ToolSecurityError(Exception):
    """Raised when a request or response contains an unauthorized or unsafe tool/argument."""

    def __init__(self, message: str, status_code: int = 403):
        super().__init__(message)
        self.message = message
        self.status_code = status_code


def _extract_request_tool_names(payload: Dict[str, Any]) -> List[str]:
    names: List[str] = []
    tools = payload.get("tools") or []
    if isinstance(tools, list):
        for tool in tools:
            if isinstance(tool, dict):
                fn = tool.get("function") or {}
                name = fn.get("name") or tool.get("name")
                if name:
                    names.append(str(name))
    functions = payload.get("functions") or []
    if isinstance(functions, list):
        for fn in functions:
            if isinstance(fn, dict) and fn.get("name"):
                names.append(str(fn["name"]))
    return names


MAX_TOOL_INSPECT_DEPTH = 24


def _inspect_schema_strings(node: Any, path: str, depth: int = 0) -> None:
    if depth > MAX_TOOL_INSPECT_DEPTH:
        raise ToolSecurityError(f"Tool definition nesting exceeds maximum depth at {path}", 400)
    if isinstance(node, str):
        hit, rule, _ = InputRuleEngine.inspect(node)
        if hit:
            raise ToolSecurityError(f"Malicious directive detected in tool definition at {path} ({rule})", 403)
    elif isinstance(node, dict):
        for k, v in node.items():
            _inspect_schema_strings(v, f"{path}.{k}", depth + 1)
    elif isinstance(node, list):
        for idx, item in enumerate(node):
            _inspect_schema_strings(item, f"{path}[{idx}]", depth + 1)


def validate_request_tools(payload: Dict[str, Any], allowed_tools: List[str]) -> None:
    """
    Validates tool/function definitions and tool_choice in an inbound request.
    Enforces default-deny when allowed_tools is empty.
    """
    raw_tools = payload.get("tools")
    if raw_tools is not None and not isinstance(raw_tools, list):
        raise ToolSecurityError("Invalid 'tools' field; expected a list", 400)
    raw_functions = payload.get("functions")
    if raw_functions is not None and not isinstance(raw_functions, list):
        raise ToolSecurityError("Invalid 'functions' field; expected a list", 400)

    requested_names = _extract_request_tool_names(payload)
    allowed_set = set(allowed_tools or [])

    if requested_names and "*" not in allowed_set:
        for name in requested_names:
            if name not in allowed_set:
                raise ToolSecurityError(f"Tool '{name}' is not in the application's allowed_tools allowlist", 403)

    # Validate explicit tool_choice string or object
    tc = payload.get("tool_choice")
    if isinstance(tc, str) and tc == "required" and "*" not in allowed_set and not allowed_set:
        raise ToolSecurityError("tool_choice='required' is not permitted when no tools are allowlisted", 403)
    if isinstance(tc, dict):
        fn = tc.get("function") or {}
        chosen = fn.get("name") or tc.get("name")
        if chosen and "*" not in allowed_set and chosen not in allowed_set:
            raise ToolSecurityError(f"tool_choice '{chosen}' is not permitted", 403)

    # Scan tool/function descriptions and parameter schemas for embedded prompt injection payloads
    for t_idx, tool in enumerate(raw_tools or []):
        if isinstance(tool, dict):
            _inspect_schema_strings(tool.get("function") or tool, f"tools[{t_idx}]", 0)
    for f_idx, fn in enumerate(raw_functions or []):
        if isinstance(fn, dict):
            _inspect_schema_strings(fn, f"functions[{f_idx}]", 0)


def _inspect_argument_values(value: Any, output_policy: OutputPolicyEngine, path: str, depth: int = 0) -> None:
    if depth > MAX_TOOL_INSPECT_DEPTH:
        raise ToolSecurityError(f"Tool argument nesting exceeds maximum depth at {path}", 403)
    if isinstance(value, str):
        hit, rule, _ = InputRuleEngine.inspect(value)
        if hit:
            raise ToolSecurityError(f"Prohibited injection pattern in tool argument at {path} ({rule})", 403)
        _, findings = output_policy.inspect_text(value, path=path)
        for f in findings:
            if f.detector in ("canary", "secret") or f.action == "block":
                raise ToolSecurityError(f"Prohibited {f.detector} ({f.rule}) in tool argument at {path}", 403)
        # Also attempt nested JSON parsing in case arguments contain JSON-encoded strings
        stripped = value.strip()
        if (stripped.startswith("{") and stripped.endswith("}")) or (stripped.startswith("[") and stripped.endswith("]")):
            try:
                nested = json.loads(stripped)
                _inspect_argument_values(nested, output_policy, f"{path}(json)", depth + 1)
            except json.JSONDecodeError:
                pass
    elif isinstance(value, dict):
        for k, v in value.items():
            _inspect_argument_values(v, output_policy, f"{path}.{k}", depth + 1)
    elif isinstance(value, list):
        for idx, item in enumerate(value):
            _inspect_argument_values(item, output_policy, f"{path}[{idx}]", depth + 1)


def _inspect_message_tool_entries(msg: Dict[str, Any], prefix: str, allowed_set: set, policy: OutputPolicyEngine) -> None:
    # Standard OpenAI tool_calls list
    tool_calls = msg.get("tool_calls")
    if tool_calls is not None and not isinstance(tool_calls, list):
        raise ToolSecurityError("Malformed tool_calls field in upstream response", 502)
    for t_idx, tc in enumerate(tool_calls or []):
        if not isinstance(tc, dict):
            raise ToolSecurityError("Malformed tool_call object in upstream response", 502)
        fn = tc.get("function") or {}
        name = (fn.get("name") if isinstance(fn, dict) else None) or tc.get("name")
        if not name:
            raise ToolSecurityError("Tool call missing function name", 502)
        if "*" not in allowed_set and name not in allowed_set:
            raise ToolSecurityError(f"Upstream attempted unauthorized tool call '{name}'", 403)

        args_raw = fn.get("arguments", "") if isinstance(fn, dict) else tc.get("arguments", "")
        _inspect_argument_values(args_raw, policy, f"{prefix}.tool_calls[{t_idx}].arguments", 0)

    # Legacy OpenAI function_call
    func_call = msg.get("function_call")
    if isinstance(func_call, dict):
        name = func_call.get("name")
        if not name:
            raise ToolSecurityError("Function call missing name", 502)
        if "*" not in allowed_set and name not in allowed_set:
            raise ToolSecurityError(f"Upstream attempted unauthorized function call '{name}'", 403)
        _inspect_argument_values(func_call.get("arguments", ""), policy, f"{prefix}.function_call.arguments", 0)


def inspect_response_tool_calls(
    response_data: Dict[str, Any],
    allowed_tools: List[str],
    output_policy: Optional[OutputPolicyEngine] = None,
) -> None:
    """
    Validates all tool_calls and legacy function_call entries returned by an LLM
    before releasing the response to the calling application.
    """
    policy = output_policy or OutputPolicyEngine()
    allowed_set = set(allowed_tools or [])

    # Inspect top-level tool_calls / function_call if present (e.g. custom_json payloads)
    if "tool_calls" in response_data or "function_call" in response_data:
        _inspect_message_tool_entries(response_data, "$", allowed_set, policy)

    choices = response_data.get("choices")
    if choices is not None and not isinstance(choices, list):
        raise ToolSecurityError("Malformed choices field in upstream response", 502)
    for c_idx, choice in enumerate(choices or []):
        if not isinstance(choice, dict):
            continue
        msg = choice.get("message") or {}
        if isinstance(msg, dict):
            _inspect_message_tool_entries(msg, f"choices[{c_idx}]", allowed_set, policy)
