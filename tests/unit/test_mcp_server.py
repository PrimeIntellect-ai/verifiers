"""Regression checks for TCP_NODELAY on pre-bound MCP server sockets."""

from __future__ import annotations

import asyncio
import socket
import threading
import time
from pathlib import Path
from typing import Any

import uvicorn
from pydantic_config import BaseConfig

from verifiers.v1.mcp.server import ServerBase


class _EmptyConfig(BaseConfig):
    pass


class _DummyServer(ServerBase[_EmptyConfig]):
    def register(self, mcp: Any) -> None:
        pass


def test_mcp_server_accepted_socket_enables_tcp_nodelay(
    monkeypatch, tmp_path: Path
) -> None:
    """ServerBase._serve passes a pre-bound socket to uvicorn; verify accepted sockets
    have TCP_NODELAY enabled so uvicorn's split header/body writes avoid 40ms stalls."""
    port_file = tmp_path / "port"
    monkeypatch.setenv("MCP_HOST", "127.0.0.1")
    monkeypatch.setenv("MCP_PORT", "0")
    monkeypatch.setenv("MCP_PORT_FILE", str(port_file))

    accepted_nodelay: list[int] = []
    server_holder: list[uvicorn.Server] = []
    orig_serve = uvicorn.Server.serve

    async def capture_serve(self, sockets=None):
        server_holder.append(self)
        loop = asyncio.get_running_loop()
        orig_create_server = loop.create_server

        async def wrapped_create_server(protocol_factory, *args, **kwargs):
            def wrapped_factory():
                proto = protocol_factory()
                orig_cm = proto.connection_made

                def wrapped_cm(transport):
                    sock = transport.get_extra_info("socket")
                    if sock is not None:
                        accepted_nodelay.append(
                            sock.getsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY)
                        )
                    return orig_cm(transport)

                proto.connection_made = wrapped_cm
                return proto

            return await orig_create_server(wrapped_factory, *args, **kwargs)

        monkeypatch.setattr(loop, "create_server", wrapped_create_server)
        return await orig_serve(self, sockets=sockets)

    monkeypatch.setattr(uvicorn.Server, "serve", capture_serve)

    thread = threading.Thread(target=_DummyServer(_EmptyConfig())._serve, daemon=True)
    thread.start()
    try:
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline:
            if port_file.exists() and server_holder and server_holder[0].started:
                break
            time.sleep(0.02)
        assert server_holder and server_holder[0].started
        port = int(port_file.read_text().strip())

        from verifiers.v1.interception.tunnel.base import HEALTH_PATH

        with socket.create_connection(("127.0.0.1", port), timeout=5) as client:
            client.sendall(
                f"GET {HEALTH_PATH} HTTP/1.1\r\nHost: localhost\r\n\r\n".encode()
            )
            data = client.recv(4096)
        assert b"200 OK" in data
        assert accepted_nodelay == [1]
    finally:
        if server_holder:
            server_holder[0].should_exit = True
        thread.join(timeout=5)
