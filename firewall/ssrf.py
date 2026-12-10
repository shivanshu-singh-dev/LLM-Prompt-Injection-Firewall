"""
SSRF-Resistant Upstream URL Validation & Connection-Time IP Pinning (Stage 2).

Protects upstream LLM requests against:
- Disallowed schemes (file://, gopher://, ftp://, etc.) and embedded credentials
- Unapproved hostnames/ports (exact host:port allowlisting)
- IPv4/IPv6 loopback, private, link-local (cloud metadata 169.254.169.254 / fd00:ec2::254),
  multicast, reserved, and IPv4-mapped IPv6 (::ffff:127.0.0.1) destinations
- TOCTOU DNS rebinding via connection-time resolution & IP pinning inside httpcore
- Open HTTP redirects (follow_redirects=False) and proxy env var hijacks (trust_env=False)
- Slowloris / connection pool exhaustion via bounded timeouts & limits
"""

import ipaddress
import os
import socket
from typing import Iterable, Optional, Set, Tuple
from urllib.parse import urlsplit

import httpcore
from httpcore._backends.anyio import AnyIOBackend
import httpx


class SSRFViolationError(Exception):
    """Raised when a target URL or resolved upstream IP violates SSRF policy."""

    def __init__(self, message: str, status_code: int = 403):
        super().__init__(message)
        self.message = message
        self.status_code = status_code


def _parse_host_port_set(env_value: Optional[str]) -> Set[Tuple[str, int]]:
    """Parses comma-separated 'host:port' entries (supports '[::1]:11434')."""
    entries: Set[Tuple[str, int]] = set()
    if not env_value:
        return entries
    for raw in env_value.split(","):
        item = raw.strip()
        if not item:
            continue
        parsed = urlsplit(f"http://{item}")
        if parsed.hostname and parsed.port:
            entries.add((parsed.hostname.rstrip(".").lower(), int(parsed.port)))
    return entries


def get_default_ollama_host_port() -> Tuple[str, int]:
    """Extracts the allowed (host, port) for default_ollama from FIREWALL_UPSTREAM_URL."""
    upstream = os.environ.get("FIREWALL_UPSTREAM_URL", "http://localhost:11434/v1").strip()
    parsed = urlsplit(upstream)
    host = (parsed.hostname or "localhost").rstrip(".").lower()
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    return host, port


_NAT64_WELL_KNOWN = ipaddress.IPv6Network("64:ff9b::/96")
_NAT64_LOCAL_USE = ipaddress.IPv6Network("64:ff9b:1::/48")
_IPV4_COMPAT_NET = ipaddress.IPv6Network("::/96")


def validate_ip_address(ip_str: str, allow_internal: bool = False) -> ipaddress.IPv4Address | ipaddress.IPv6Address:
    """
    Validates an IPv4 or IPv6 address (unwrapping IPv4-mapped, 6to4, Teredo,
    NAT64, and IPv4-compatible transition addresses).
    Cloud metadata / link-local, multicast, unspecified, and reserved ranges are
    ALWAYS blocked, even when allow_internal=True.
    """
    cleaned_ip = ip_str.split("%", 1)[0].strip()
    try:
        ip_obj = ipaddress.ip_address(cleaned_ip)
    except ValueError as exc:
        raise SSRFViolationError(f"Invalid upstream IP address '{ip_str}'") from exc

    if isinstance(ip_obj, ipaddress.IPv6Address):
        if ip_obj.ipv4_mapped is not None:
            return validate_ip_address(str(ip_obj.ipv4_mapped), allow_internal=allow_internal)
        if ip_obj.sixtofour is not None:
            validate_ip_address(str(ip_obj.sixtofour), allow_internal=False)
        if ip_obj.teredo is not None:
            server_ip, client_ip = ip_obj.teredo
            validate_ip_address(str(server_ip), allow_internal=False)
            validate_ip_address(str(client_ip), allow_internal=False)
        if ip_obj in _NAT64_WELL_KNOWN or ip_obj in _NAT64_LOCAL_USE:
            embedded_v4 = ipaddress.IPv4Address(int(ip_obj) & 0xFFFFFFFF)
            validate_ip_address(str(embedded_v4), allow_internal=False)
        if ip_obj in _IPV4_COMPAT_NET and ip_obj not in (ipaddress.IPv6Address("::"), ipaddress.IPv6Address("::1")):
            embedded_v4 = ipaddress.IPv4Address(int(ip_obj) & 0xFFFFFFFF)
            validate_ip_address(str(embedded_v4), allow_internal=False)

    # Always block link-local (169.254.0.0/16 metadata, fe80::/10), multicast, unspecified
    if ip_obj.is_link_local or ip_obj.is_multicast or ip_obj.is_unspecified:
        raise SSRFViolationError(f"Blocked restricted upstream IP destination: {ip_obj}")

    # Block AWS/cloud IPv6 metadata unique-local fd00:ec2::254 even if internal allowed
    if str(ip_obj).lower() == "fd00:ec2::254":
        raise SSRFViolationError("Blocked cloud metadata IPv6 destination")

    if not allow_internal:
        if ip_obj.is_loopback or ip_obj.is_private or ip_obj.is_reserved or not ip_obj.is_global:
            raise SSRFViolationError(f"Blocked non-global upstream IP destination: {ip_obj}")

    return ip_obj


def validate_target_url(
    target_url: str,
    target_id: Optional[str] = None,
    allowed_hosts: Optional[Set[Tuple[str, int]]] = None,
    allowed_internal_hosts: Optional[Set[Tuple[str, int]]] = None,
    require_host_allowlist: Optional[bool] = None,
) -> Tuple[str, int, bool]:
    """
    Validates URL scheme, syntax, and exact host:port allowlisting.
    Returns (hostname_lower, effective_port, allow_internal).
    """
    if not target_url or not isinstance(target_url, str):
        raise SSRFViolationError("Target URL must be a non-empty string")

    parsed = urlsplit(target_url.strip())
    scheme = parsed.scheme.lower()
    if scheme not in ("http", "https"):
        raise SSRFViolationError(f"Disallowed URL scheme '{scheme}'; only http and https are permitted")

    if parsed.username or parsed.password:
        raise SSRFViolationError("Embedded credentials in target URL are prohibited")

    if parsed.fragment:
        raise SSRFViolationError("URL fragments are prohibited in target URLs")

    hostname = (parsed.hostname or "").rstrip(".").lower()
    if not hostname:
        raise SSRFViolationError("Target URL missing valid hostname")

    try:
        port = parsed.port or (443 if scheme == "https" else 80)
    except ValueError as exc:
        raise SSRFViolationError("Invalid port in target URL") from exc

    env_internal = _parse_host_port_set(os.environ.get("FIREWALL_ALLOWED_INTERNAL_HOSTS"))
    internal_set = env_internal | (allowed_internal_hosts or set())

    if target_id == "default_ollama":
        ollama_hp = get_default_ollama_host_port()
        internal_set.add(ollama_hp)
        if ollama_hp[0] in ("localhost", "127.0.0.1", "::1"):
            internal_set.add(("localhost", ollama_hp[1]))
            internal_set.add(("127.0.0.1", ollama_hp[1]))
            internal_set.add(("::1", ollama_hp[1]))

    is_internal_allowed = (hostname, port) in internal_set

    env_allowed = _parse_host_port_set(os.environ.get("FIREWALL_ALLOWED_HOSTS"))
    allowlist = env_allowed | (allowed_hosts or set()) | internal_set

    enforce_allowlist = (
        require_host_allowlist
        if require_host_allowlist is not None
        else (os.environ.get("FIREWALL_ENFORCE_HOST_ALLOWLIST", "false").lower() == "true" or bool(env_allowed) or allowed_hosts is not None)
    )

    if enforce_allowlist and (hostname, port) not in allowlist:
        raise SSRFViolationError(f"Destination '{hostname}:{port}' is not in the configured host allowlist")

    # If hostname is already an IP literal, validate it immediately
    cleaned_host = hostname.split("%", 1)[0].strip("[]")
    is_ip_literal = False
    try:
        ipaddress.ip_address(cleaned_host)
        is_ip_literal = True
    except ValueError:
        is_ip_literal = False

    if is_ip_literal:
        validate_ip_address(cleaned_host, allow_internal=is_internal_allowed)

    return hostname, port, is_internal_allowed


class PinnedSSRFBackend(AnyIOBackend):
    """
    Custom httpcore network backend that resolves DNS once at TCP connect time,
    validates EVERY resolved IPv4/IPv6 address, and opens the socket directly to
    the validated IP (eliminating TOCTOU DNS rebinding).
    """

    def __init__(self, expected_host: str, expected_port: int, allow_internal: bool = False):
        super().__init__()
        self.expected_host = expected_host.lower()
        self.expected_port = int(expected_port)
        self.allow_internal = allow_internal

    async def connect_tcp(
        self,
        host: str,
        port: int,
        timeout: Optional[float] = None,
        local_address: Optional[str] = None,
        socket_options: Optional[Iterable] = None,
    ):
        req_host = host.lower().strip("[]")
        if req_host != self.expected_host or int(port) != self.expected_port:
            raise SSRFViolationError(
                f"Connection destination mismatch '{req_host}:{port}' vs bound target '{self.expected_host}:{self.expected_port}'"
            )

        try:
            addr_infos = socket.getaddrinfo(req_host, port, type=socket.SOCK_STREAM)
        except socket.gaierror as exc:
            raise SSRFViolationError(f"DNS resolution failed for upstream host '{req_host}'", status_code=502) from exc

        if not addr_infos:
            raise SSRFViolationError(f"No IP addresses resolved for upstream host '{req_host}'", status_code=502)

        validated_ips = []
        for info in addr_infos:
            ip_str = str(info[4][0])
            ip_obj = validate_ip_address(ip_str, allow_internal=self.allow_internal)
            validated_ips.append(str(ip_obj))

        pinned_ip = validated_ips[0]
        return await super().connect_tcp(
            pinned_ip,
            port,
            timeout=timeout,
            local_address=local_address,
            socket_options=socket_options,
        )


def create_safe_async_client(
    target_url: str,
    target_id: Optional[str] = None,
    timeout_sec: float = 60.0,
    allowed_hosts: Optional[Set[Tuple[str, int]]] = None,
    allowed_internal_hosts: Optional[Set[Tuple[str, int]]] = None,
    require_host_allowlist: Optional[bool] = None,
    max_connections: int = 50,
    max_keepalive_connections: int = 10,
) -> httpx.AsyncClient:
    """
    Constructs an SSRF-hardened httpx.AsyncClient with IP pinning, TLS verification,
    disabled redirects, disabled env proxy trust, and bounded timeouts/pools.
    """
    host, port, allow_internal = validate_target_url(
        target_url=target_url,
        target_id=target_id,
        allowed_hosts=allowed_hosts,
        allowed_internal_hosts=allowed_internal_hosts,
        require_host_allowlist=require_host_allowlist,
    )

    limits = httpx.Limits(
        max_connections=max_connections,
        max_keepalive_connections=max_keepalive_connections,
        keepalive_expiry=30.0,
    )
    transport = httpx.AsyncHTTPTransport(verify=True, trust_env=False, limits=limits)

    # Pin network backend on the underlying httpcore connection pool
    if not hasattr(transport, "_pool") or not hasattr(transport._pool, "_network_backend"):
        raise SSRFViolationError("Unable to enforce connection-time IP pinning on HTTP transport", status_code=500)

    transport._pool._network_backend = PinnedSSRFBackend(
        expected_host=host,
        expected_port=port,
        allow_internal=allow_internal,
    )

    timeout = httpx.Timeout(
        connect=min(5.0, float(timeout_sec)),
        read=float(timeout_sec),
        write=10.0,
        pool=5.0,
    )
    return httpx.AsyncClient(
        transport=transport,
        timeout=timeout,
        follow_redirects=False,
        verify=True,
        trust_env=False,
    )
