import asyncio
import contextlib
import socket
from collections.abc import AsyncIterator

import pytest

from verifiers.v1.configs.runtime import NetworkPolicyConfig
from verifiers.v1.runtimes.egress import HOST_ALIAS, EgressProxy, NetworkPolicy


@contextlib.asynccontextmanager
async def _http_server(
    body: bytes = b"secret",
) -> AsyncIterator[tuple[int, list[bytes]]]:
    seen: list[bytes] = []

    async def handle(
        reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        try:
            with contextlib.suppress(
                asyncio.IncompleteReadError, TimeoutError, OSError
            ):
                head = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), 2)
                seen.append(head)
                writer.write(
                    b"HTTP/1.1 200 OK\r\nContent-Length: %d\r\nConnection: close\r\n\r\n%s"
                    % (len(body), body)
                )
                await writer.drain()
        finally:
            writer.close()

    server = await asyncio.start_server(handle, "127.0.0.1", 0)
    async with server:
        yield server.sockets[0].getsockname()[1], seen


async def _send_raw(proxy_port: int, request: str, *, head_only: bool = False) -> bytes:
    reader, writer = await asyncio.open_connection("127.0.0.1", proxy_port)
    try:
        writer.write(request.encode("ascii"))
        await writer.drain()
        read = reader.readuntil(b"\r\n\r\n") if head_only else reader.read()
        return await asyncio.wait_for(read, 2)
    finally:
        writer.close()


@pytest.mark.parametrize(
    "host",
    [
        "127.0.0.1",
        "2130706433",
        "0x7f.0.0.1",
        "0177.0.0.1",
        "127.000.000.001",
        "127.1",
        "0.0.0.0",
        "0",
        "[::]",
        "[::1]",
        "[::ffff:127.0.0.1]",
        "[::ffff:0.0.0.0]",
        HOST_ALIAS,
        f"{HOST_ALIAS}.",
    ],
)
@pytest.mark.parametrize("method", ["GET", "CONNECT"])
async def test_open_proxy_blocks_host_loopback_and_unspecified_targets(
    host: str, method: str
) -> None:
    async with _http_server() as (upstream_port, seen):
        proxy = EgressProxy(
            NetworkPolicy(NetworkPolicyConfig(), [], allow_non_global=True)
        )
        await proxy.start("127.0.0.1")
        try:
            if method == "CONNECT":
                request = (
                    f"CONNECT {host}:{upstream_port} HTTP/1.1\r\n"
                    f"Host: {host}:{upstream_port}\r\n\r\n"
                )
            else:
                request = (
                    f"GET http://{host}:{upstream_port}/ HTTP/1.1\r\n"
                    f"Host: {host}:{upstream_port}\r\n\r\n"
                )
            response = await _send_raw(
                proxy.port, request, head_only=method == "CONNECT"
            )
        finally:
            await proxy.stop()

    assert response.startswith(b"HTTP/1.1 403 "), (host, method, response)
    assert seen == []


@pytest.mark.parametrize(
    ("family", "resolved_ip"),
    [
        (socket.AF_INET, "127.0.0.1"),
        (socket.AF_INET, "0.0.0.0"),
        (socket.AF_INET6, "::1"),
        (socket.AF_INET6, "::"),
        (socket.AF_INET6, "::ffff:127.0.0.1"),
        (socket.AF_INET6, "::ffff:0.0.0.0"),
    ],
)
@pytest.mark.parametrize("method", ["GET", "CONNECT"])
async def test_open_proxy_blocks_dns_resolving_to_loopback_or_unspecified(
    monkeypatch: pytest.MonkeyPatch,
    family: socket.AddressFamily,
    resolved_ip: str,
    method: str,
) -> None:
    async with _http_server() as (upstream_port, seen):
        loop = asyncio.get_running_loop()
        real_getaddrinfo = loop.getaddrinfo

        async def fake_getaddrinfo(host, port, *args, **kwargs):
            if host == "rebind.example":
                sockaddr = (
                    (resolved_ip, port)
                    if family == socket.AF_INET
                    else (resolved_ip, port, 0, 0)
                )
                return [(family, socket.SOCK_STREAM, socket.IPPROTO_TCP, "", sockaddr)]
            return await real_getaddrinfo(host, port, *args, **kwargs)

        monkeypatch.setattr(loop, "getaddrinfo", fake_getaddrinfo)

        proxy = EgressProxy(
            NetworkPolicy(NetworkPolicyConfig(), [], allow_non_global=True)
        )
        await proxy.start("127.0.0.1")
        try:
            if method == "CONNECT":
                request = (
                    f"CONNECT rebind.example:{upstream_port} HTTP/1.1\r\n"
                    f"Host: rebind.example:{upstream_port}\r\n\r\n"
                )
            else:
                request = (
                    f"GET http://rebind.example:{upstream_port}/ HTTP/1.1\r\n"
                    f"Host: rebind.example:{upstream_port}\r\n\r\n"
                )
            response = await _send_raw(
                proxy.port, request, head_only=method == "CONNECT"
            )
        finally:
            await proxy.stop()

    assert response.startswith(b"HTTP/1.1 403 "), response
    assert seen == []


async def test_open_proxy_keeps_callbacks_and_non_loopback_private_targets_working(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async with _http_server(b"ok") as (upstream_port, seen):
        proxy = EgressProxy(
            NetworkPolicy(NetworkPolicyConfig(), [], allow_non_global=True)
        )
        await proxy.start("127.0.0.1")
        try:
            # Framework callbacks must still reach host loopback via their token path.
            callback = proxy.callback_url(
                f"http://127.0.0.1:{upstream_port}/ping", "127.0.0.1"
            )
            path = callback.split(f"127.0.0.1:{proxy.port}", 1)[1]
            callback_resp = await _send_raw(
                proxy.port,
                f"GET {path} HTTP/1.1\r\nHost: 127.0.0.1:{proxy.port}\r\n\r\n",
            )
            assert callback_resp.startswith(b"HTTP/1.1 200 "), callback_resp
            assert callback_resp.endswith(b"ok")

            # Non-loopback private/LAN addresses remain allowed when allow_non_global=True.
            loop = asyncio.get_running_loop()
            real_getaddrinfo = loop.getaddrinfo
            real_open_connection = asyncio.open_connection
            dialed: list[tuple[str, int]] = []

            async def fake_getaddrinfo(host, port, *args, **kwargs):
                if host == "registry.internal":
                    return [
                        (
                            socket.AF_INET,
                            socket.SOCK_STREAM,
                            socket.IPPROTO_TCP,
                            "",
                            ("10.0.0.5", port),
                        )
                    ]
                return await real_getaddrinfo(host, port, *args, **kwargs)

            async def fake_open_connection(host, port, **kwargs):
                if host == "10.0.0.5":
                    dialed.append((host, port))
                    return await real_open_connection("127.0.0.1", upstream_port)
                return await real_open_connection(host, port, **kwargs)

            monkeypatch.setattr(loop, "getaddrinfo", fake_getaddrinfo)
            monkeypatch.setattr(asyncio, "open_connection", fake_open_connection)

            private_resp = await _send_raw(
                proxy.port,
                f"GET http://registry.internal:{upstream_port}/ HTTP/1.1\r\n"
                f"Host: registry.internal:{upstream_port}\r\n\r\n",
            )
            assert private_resp.startswith(b"HTTP/1.1 200 "), private_resp
            assert dialed == [("10.0.0.5", upstream_port)]
        finally:
            await proxy.stop()

    assert len(seen) == 2


@pytest.mark.parametrize("method", ["GET", "CONNECT"])
async def test_open_proxy_blocks_multi_record_dns_containing_loopback(
    monkeypatch: pytest.MonkeyPatch, method: str
) -> None:
    async with _http_server() as (upstream_port, seen):
        loop = asyncio.get_running_loop()
        real_getaddrinfo = loop.getaddrinfo

        async def fake_getaddrinfo(host, port, *args, **kwargs):
            if host == "mixed.example":
                return [
                    (
                        socket.AF_INET,
                        socket.SOCK_STREAM,
                        socket.IPPROTO_TCP,
                        "",
                        ("93.184.216.34", port),
                    ),
                    (
                        socket.AF_INET,
                        socket.SOCK_STREAM,
                        socket.IPPROTO_TCP,
                        "",
                        ("127.0.0.1", port),
                    ),
                ]
            return await real_getaddrinfo(host, port, *args, **kwargs)

        monkeypatch.setattr(loop, "getaddrinfo", fake_getaddrinfo)

        proxy = EgressProxy(
            NetworkPolicy(NetworkPolicyConfig(), [], allow_non_global=True)
        )
        await proxy.start("127.0.0.1")
        try:
            if method == "CONNECT":
                request = (
                    f"CONNECT mixed.example:{upstream_port} HTTP/1.1\r\n"
                    f"Host: mixed.example:{upstream_port}\r\n\r\n"
                )
            else:
                request = (
                    f"GET http://mixed.example:{upstream_port}/ HTTP/1.1\r\n"
                    f"Host: mixed.example:{upstream_port}\r\n\r\n"
                )
            response = await _send_raw(
                proxy.port, request, head_only=method == "CONNECT"
            )
        finally:
            await proxy.stop()

    assert response.startswith(b"HTTP/1.1 403 "), response
    assert seen == []


async def test_framework_host_alias_route_still_reaches_host_loopback() -> None:
    async with _http_server(b"framework") as (upstream_port, seen):
        proxy = EgressProxy(
            NetworkPolicy(
                NetworkPolicyConfig(allow=[]),
                [f"http://{HOST_ALIAS}:{upstream_port}"],
            )
        )
        await proxy.start("127.0.0.1")
        try:
            response = await _send_raw(
                proxy.port,
                f"GET http://{HOST_ALIAS}:{upstream_port}/ HTTP/1.1\r\n"
                f"Host: {HOST_ALIAS}:{upstream_port}\r\n\r\n",
            )
        finally:
            await proxy.stop()

    assert response.startswith(b"HTTP/1.1 200 "), response
    assert response.endswith(b"framework")
    assert len(seen) == 1
