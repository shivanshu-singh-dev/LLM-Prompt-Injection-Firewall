"""
Stage 2 Tests: SSRF-Resistant Upstream Validation & DNS Rebinding Protection.

Covers:
1. Disallowed schemes (file://, ftp://), embedded credentials, fragments, malformed URLs.
2. Exact host:port allowlisting and default_ollama / FIREWALL_ALLOWED_INTERNAL_HOSTS exceptions.
3. IPv4 & IPv6 blocking (metadata 169.254.169.254, fd00:ec2::254, loopback, private, multicast).
4. IPv4-mapped IPv6 bypass protection (::ffff:169.254.169.254, ::ffff:127.0.0.1).
5. Connection-time DNS rebinding simulation in PinnedSSRFBackend (both TTL=0 rebind and mixed A/AAAA).
6. create_safe_async_client configuration (follow_redirects=False, trust_env=False, bounded timeouts/limits).
"""

import asyncio
import socket
from unittest.mock import AsyncMock, patch
import httpx
import pytest

from firewall.ssrf import (
    PinnedSSRFBackend,
    SSRFViolationError,
    create_safe_async_client,
    validate_ip_address,
    validate_target_url,
)


def test_disallowed_schemes_credentials_and_fragments():
    for bad_url in [
        "file:///etc/passwd",
        "ftp://example.com/model",
        "gopher://127.0.0.1:6379/_INFO",
        "https://user:pass@api.openai.com/v1/chat/completions",
        "https://api.openai.com/v1/chat/completions#frag",
        "not-a-url",
    ]:
        with pytest.raises(SSRFViolationError):
            validate_target_url(bad_url)


def test_metadata_loopback_private_and_ipv6_mapped_blocked():
    for bad_ip in [
        "169.254.169.254",
        "127.0.0.1",
        "10.0.0.5",
        "172.16.0.1",
        "192.168.1.1",
        "0.0.0.0",
        "224.0.0.1",
        "::1",
        "::",
        "fe80::1",
        "fd00:ec2::254",
        "::ffff:169.254.169.254",
        "::ffff:127.0.0.1",
    ]:
        with pytest.raises(SSRFViolationError):
            validate_ip_address(bad_ip, allow_internal=False)

    # Even with allow_internal=True (e.g., default_ollama), cloud metadata MUST stay blocked
    with pytest.raises(SSRFViolationError):
        validate_ip_address("169.254.169.254", allow_internal=True)
    with pytest.raises(SSRFViolationError):
        validate_ip_address("::ffff:169.254.169.254", allow_internal=True)
    with pytest.raises(SSRFViolationError):
        validate_ip_address("fd00:ec2::254", allow_internal=True)

    # Global public IP passes
    assert str(validate_ip_address("93.184.216.34")) == "93.184.216.34"


def test_exact_host_port_allowlist_and_default_ollama():
    # default_ollama explicitly permitted for localhost:11434
    host, port, allow_int = validate_target_url(
        "http://localhost:11434/v1/chat/completions",
        target_id="default_ollama",
        require_host_allowlist=True,
    )
    assert (host, port, allow_int) == ("localhost", 11434, True)

    # Public target in exact allowlist passes
    host2, port2, allow_int2 = validate_target_url(
        "https://api.openai.com/v1/chat/completions",
        allowed_hosts={("api.openai.com", 443)},
        require_host_allowlist=True,
    )
    assert (host2, port2, allow_int2) == ("api.openai.com", 443, False)

    # Subdomain / port spoofing rejected
    with pytest.raises(SSRFViolationError):
        validate_target_url(
            "https://api.openai.com.evil.example/v1/chat/completions",
            allowed_hosts={("api.openai.com", 443)},
            require_host_allowlist=True,
        )
    with pytest.raises(SSRFViolationError):
        validate_target_url(
            "https://api.openai.com:8443/v1/chat/completions",
            allowed_hosts={("api.openai.com", 443)},
            require_host_allowlist=True,
        )


def test_dns_rebinding_blocked_at_connection_time():
    """Simulates a domain passing initial URL check then rebinding to 169.254.169.254 on connect."""
    validate_target_url(
        "https://rebind.attacker.example/v1/chat/completions",
        allowed_hosts={("rebind.attacker.example", 443)},
    )

    backend = PinnedSSRFBackend("rebind.attacker.example", 443, allow_internal=False)

    # DNS resolves to cloud metadata at TCP connect time -> must fail closed
    fake_rebind = [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("169.254.169.254", 443))]
    with patch("firewall.ssrf.socket.getaddrinfo", return_value=fake_rebind):
        with pytest.raises(SSRFViolationError):
            asyncio.run(backend.connect_tcp("rebind.attacker.example", 443))

    # Mixed public + private IP in same DNS answer -> must fail closed
    fake_mixed = [
        (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443)),
        (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", 443)),
    ]
    with patch("firewall.ssrf.socket.getaddrinfo", return_value=fake_mixed):
        with pytest.raises(SSRFViolationError):
            asyncio.run(backend.connect_tcp("rebind.attacker.example", 443))


def test_pinned_backend_connects_directly_to_validated_ip():
    backend = PinnedSSRFBackend("api.openai.com", 443, allow_internal=False)
    fake_public = [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("104.18.7.192", 443))]

    with patch("firewall.ssrf.socket.getaddrinfo", return_value=fake_public):
        with patch("httpcore._backends.anyio.AnyIOBackend.connect_tcp", new_callable=AsyncMock) as mock_tcp:
            asyncio.run(backend.connect_tcp("api.openai.com", 443, timeout=3.0))
            mock_tcp.assert_awaited_once()
            called_host = mock_tcp.call_args.args[0]
            assert called_host == "104.18.7.192"


def test_safe_client_redirects_disabled_and_timeouts_configured():
    client = create_safe_async_client(
        "https://api.openai.com/v1/chat/completions",
        allowed_hosts={("api.openai.com", 443)},
        timeout_sec=25.0,
    )
    assert client.follow_redirects is False
    assert client.trust_env is False
    assert client.timeout.connect == 5.0
    assert client.timeout.read == 25.0
    assert isinstance(client._transport._pool._network_backend, PinnedSSRFBackend)
    asyncio.run(client.aclose())
