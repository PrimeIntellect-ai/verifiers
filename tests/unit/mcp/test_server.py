"""Unit tests for MCP `ServerBase` loopback state channel proxy handling."""

import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import httpx
import pytest
from pydantic_config import BaseConfig

from verifiers.v1.mcp.server import ServerBase, _channel_request, _is_loopback_url
from verifiers.v1.state import State


class _DummyConfig(BaseConfig):
    pass


class _DummyServer(ServerBase[_DummyConfig, State]):
    def register(self, mcp) -> None:
        pass


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("http://127.0.0.1:8000/state", True),
        ("http://127.1.2.3:8000/state", True),
        ("http://localhost:9000/state", True),
        ("http://LOCALHOST:9000/state", True),
        ("http://sub.localhost:9000/state", True),
        ("http://localhost.:9000/state", True),
        ("http://[::1]:8000/state", True),
        ("https://tunnel.prime.ai/state", False),
        ("http://10.12.42.161:8000/state", False),
        ("http://notlocalhost:8000/state", False),
        ("", False),
        ("not-a-url", False),
        ("http://[::1", False),
    ],
)
def test_is_loopback_url(url: str, expected: bool) -> None:
    assert _is_loopback_url(url) is expected


async def test_channel_request_sets_trust_env_by_url(monkeypatch) -> None:
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:1")
    monkeypatch.setenv("http_proxy", "http://127.0.0.1:1")
    seen_trust_env: list[bool] = []

    class FakeAsyncClient:
        def __init__(self, *, timeout: float, trust_env: bool = True) -> None:
            seen_trust_env.append(trust_env)

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc) -> None:
            return None

        async def request(self, method: str, url: str, **kwargs) -> httpx.Response:
            return httpx.Response(
                200,
                json={"ok": True},
                request=httpx.Request(method, url),
            )

    monkeypatch.setattr(httpx, "AsyncClient", FakeAsyncClient)

    await _channel_request("GET", "http://127.0.0.1:8000/state", "sec")
    await _channel_request("GET", "http://localhost:9000/state", "sec")
    await _channel_request("GET", "https://tunnel.prime.ai/state", "sec")
    assert seen_trust_env == [False, False, True]


async def test_server_state_client_for_separates_loopback_and_remote(
    monkeypatch,
) -> None:
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:1")
    monkeypatch.setenv("http_proxy", "http://127.0.0.1:1")
    seen_trust_env: list[bool] = []

    class FakeAsyncClient:
        def __init__(self, *, timeout: float, trust_env: bool = True) -> None:
            self.trust_env = trust_env
            seen_trust_env.append(trust_env)

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc) -> None:
            return None

    monkeypatch.setattr(httpx, "AsyncClient", FakeAsyncClient)

    server = _DummyServer(_DummyConfig())
    async with server._exit_stack:
        server._serving = True
        local_a = await server._state_client_for("http://127.0.0.1:8000/state")
        local_b = await server._state_client_for("http://localhost:9000/state")
        remote = await server._state_client_for("https://tunnel.prime.ai/state")

    assert local_a is local_b
    assert local_a is not remote
    assert seen_trust_env == [False, True]


async def test_channel_request_reaches_loopback_despite_dead_env_proxy(
    monkeypatch,
) -> None:
    # With a dead HTTP_PROXY in the environment, loopback state calls must still connect directly.
    monkeypatch.delenv("NO_PROXY", raising=False)
    monkeypatch.delenv("no_proxy", raising=False)
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:1")
    monkeypatch.setenv("http_proxy", "http://127.0.0.1:1")

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args) -> None:
            pass

        def do_GET(self) -> None:
            body = b'{"ok": true}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = httpd.server_address[1]
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        resp = await _channel_request("GET", f"http://127.0.0.1:{port}/state", "sec")
        assert resp.status_code == 200
        assert resp.json() == {"ok": True}
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=2)
