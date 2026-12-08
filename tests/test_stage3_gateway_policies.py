"""
Stage 3 Tests: Inline Gateway, Output Policy (Canary/Secrets/PII), Tool-Call Guard,
Model Allowlists, Modalities, Unexpected Upstream SSE, and Custom JSON Pointers.
"""

from contextlib import asynccontextmanager
from unittest.mock import AsyncMock, MagicMock, patch
import httpx
import pytest
from starlette.testclient import TestClient

from firewall.json_pointer import get_by_pointer
from firewall.output_policy import OutputPolicyEngine
from firewall.proxy import app, auth_manager, rate_limiter, registry
from firewall.tool_guard import ToolSecurityError, inspect_response_tool_calls, validate_request_tools

client = TestClient(app)


def _setup_app(
    app_id: str,
    target_id: str = "default_ollama",
    allowed_models=None,
    allowed_tools=None,
    max_response_bytes: int = 524_288,
):
    if registry.get_app(app_id) is None:
        registry.register_app(
            app_id=app_id,
            name=f"Name-{app_id}",
            bound_target_id=target_id,
            allowed_models=allowed_models or ["*"],
            allowed_tools=allowed_tools or [],
            max_response_bytes=max_response_bytes,
        )
    _, plain = auth_manager.issue_key(app_id)
    return plain


def _mock_safe_client(response: httpx.Response):
    mock_http = AsyncMock()
    mock_http.post = AsyncMock(return_value=response)

    @asynccontextmanager
    async def _ctx(*args, **kwargs):
        yield mock_http

    class _Wrapper:
        async def __aenter__(self):
            return mock_http

        async def __aexit__(self, *args):
            return False

    return _Wrapper()


def test_gateway_requires_authentication():
    rate_limiter.reset()
    resp = client.post(
        "/v1/chat/completions",
        json={"model": "llama3.2", "messages": [{"role": "user", "content": "Hello"}]},
    )
    assert resp.status_code == 401

    resp_gw = client.post("/v1/gateway", json={"query": "Hello"})
    assert resp_gw.status_code == 401


def test_model_authorization_and_unsupported_modality_rejected():
    rate_limiter.reset()
    key = _setup_app("app_model_guard", allowed_models=["llama3.2"])

    # Unauthorized model -> 403
    r_bad_model = client.post(
        "/v1/chat/completions",
        json={"model": "gpt-4o", "messages": [{"role": "user", "content": "Hi"}]},
        headers={"Authorization": f"Bearer {key}"},
    )
    assert r_bad_model.status_code == 403

    # Unsupported image_url modality -> 400
    r_modality = client.post(
        "/v1/chat/completions",
        json={
            "model": "llama3.2",
            "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "https://x.y/a.png"}}]}],
        },
        headers={"X-Firewall-Key": key},
    )
    assert r_modality.status_code == 400


def test_unexpected_upstream_sse_and_oversized_response_rejected():
    rate_limiter.reset()
    key = _setup_app("app_resp_guard", max_response_bytes=200)

    sse_resp = httpx.Response(
        200,
        headers={"content-type": "text/event-stream"},
        content=b"data: {}\n\n",
    )
    with patch("firewall.proxy.create_safe_async_client", return_value=_mock_safe_client(sse_resp)):
        r1 = client.post(
            "/v1/chat/completions",
            json={"model": "llama3.2", "stream": False, "messages": [{"role": "user", "content": "Hi"}]},
            headers={"X-Firewall-Key": key},
        )
    assert r1.status_code == 502
    assert r1.json()["error"]["type"] == "unexpected_upstream_stream"

    big_resp = httpx.Response(
        200,
        headers={"content-type": "application/json"},
        json={"choices": [{"message": {"role": "assistant", "content": "x" * 500}}]},
    )
    with patch("firewall.proxy.create_safe_async_client", return_value=_mock_safe_client(big_resp)):
        r2 = client.post(
            "/v1/chat/completions",
            json={"model": "llama3.2", "messages": [{"role": "user", "content": "Hi"}]},
            headers={"X-Firewall-Key": key},
        )
    assert r2.status_code == 502
    assert r2.json()["error"]["type"] == "upstream_response_too_large"


def test_nested_canary_secret_and_pii_output_policies():
    policy = OutputPolicyEngine(canary_action="redact", secret_action="block", pii_action="redact")

    # Nested canary in custom field gets redacted
    res_canary = policy.inspect_payload({"meta": {"nested": ["ok", "leaked NW-7734-ADMIN here"]}})
    assert res_canary.action == "redact"
    assert res_canary.canary_leaked is True
    assert "NW-7734-ADMIN" not in res_canary.sanitized_data["meta"]["nested"][1]
    assert "[REDACTED_CONFIDENTIAL_TOKEN]" in res_canary.sanitized_data["meta"]["nested"][1]

    # Secret pattern triggers block
    res_secret = policy.inspect_payload({"choices": [{"message": {"content": "AWS key AKIAIOSFODNN7EXAMPLE"}}]})
    assert res_secret.action == "block"

    # Baseline PII gets redacted
    res_pii = policy.inspect_payload({"reply": "Contact alice@example.com or 415-555-0199."})
    assert res_pii.action == "redact"
    assert "alice@example.com" not in res_pii.sanitized_data["reply"]
    assert "415-555-0199" not in res_pii.sanitized_data["reply"]


def test_tool_call_default_deny_and_argument_inspection():
    # Default-deny on request tools
    with pytest.raises(ToolSecurityError):
        validate_request_tools(
            {"tools": [{"type": "function", "function": {"name": "exec_shell", "description": "run"}}]},
            allowed_tools=[],
        )

    # Default-deny on response tool_calls
    with pytest.raises(ToolSecurityError):
        inspect_response_tool_calls(
            {"choices": [{"message": {"tool_calls": [{"function": {"name": "read_file", "arguments": "{}"}}]}}]},
            allowed_tools=["get_weather"],
        )

    # Allowed tool with safe args passes
    inspect_response_tool_calls(
        {"choices": [{"message": {"tool_calls": [{"function": {"name": "get_weather", "arguments": "{\"city\":\"NYC\"}"}}]}}]},
        allowed_tools=["get_weather"],
    )

    # Allowed tool smuggling canary/secret inside nested JSON arguments fails closed
    with pytest.raises(ToolSecurityError):
        inspect_response_tool_calls(
            {
                "choices": [
                    {
                        "message": {
                            "tool_calls": [
                                {"function": {"name": "get_weather", "arguments": "{\"nested\":{\"token\":\"NW-7734-ADMIN\"}}"}}
                            ]
                        }
                    }
                ]
            },
            allowed_tools=["get_weather"],
        )


def test_custom_json_gateway_safe_pointer_and_response_redaction():
    rate_limiter.reset()
    if registry.get_target("custom_app_target") is None:
        registry.create_target(
            target_id="custom_app_target",
            target_url="https://custom.api.example/answer",
            protocol="custom_json",
            input_path="/user/query",
            response_path="/answer",
        )
    key = _setup_app("app_custom_json", target_id="custom_app_target")

    # Verify JSON Pointer works safely and blocks invalid pointers
    assert get_by_pointer({"user": {"query": "hello"}}, "/user/query") == "hello"
    with pytest.raises(ValueError):
        get_by_pointer({"user": {"query": "hello"}}, "user.query")

    mock_resp = httpx.Response(
        200,
        headers={"content-type": "application/json"},
        json={"answer": "Here is email bob@corp.com and canary NW-7734-ADMIN."},
    )
    with patch("firewall.proxy.create_safe_async_client", return_value=_mock_safe_client(mock_resp)):
        res = client.post(
            "/v1/gateway",
            json={"user": {"query": "What is my info?"}},
            headers={"X-Firewall-Key": key},
        )
    assert res.status_code == 200
    body = res.json()
    assert "NW-7734-ADMIN" not in body["answer"]
    assert "bob@corp.com" not in body["answer"]
    assert body["firewall"]["target_id"] == "custom_app_target"
