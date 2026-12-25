"""Unit tests for OfflineWebToolset, BashHarness offline search backend, and AutoworldSidecarConfig."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer
from mcp.server.mcpserver import MCPServer

from verifiers.v1.harnesses.bash.harness import BashHarness, BashHarnessConfig
from verifiers.v1.harnesses.utils import core as core_utils
from verifiers.v1.mcp import OfflineWebToolset, OfflineWebToolsetConfig
from verifiers.v1.runtimes import (
    AutoworldSidecarConfig,
    DockerConfig,
    PrimeConfig,
    SubprocessConfig,
)
from verifiers.v1.task import TaskData


def _make_stub_daemon_app(recorded: list[tuple[str, dict]]) -> web.Application:
    app = web.Application()

    async def handle_search(request: web.Request) -> web.Response:
        body = await request.json()
        recorded.append(("/search", body))
        q = body.get("query", "")
        if "empty" in q:
            return web.json_response({"query": q, "results": []})
        return web.json_response(
            {
                "query": q,
                "results": [
                    {
                        "title": "Attention Is All You Need",
                        "url": "https://en.wikipedia.org/wiki/Attention_Is_All_You_Need",
                        "domain": "en.wikipedia.org",
                        "date": "2024-05-01",
                        "snippet": "The Transformer architecture relies entirely on self-attention.",
                    },
                    {
                        "title": "Blocked Result",
                        "url": "https://blocked.example.com/leak",
                        "domain": "blocked.example.com",
                        "snippet": "Should be filtered by network_block.",
                    },
                ],
            }
        )

    async def handle_fetch(request: web.Request) -> web.Response:
        body = await request.json()
        recorded.append(("/fetch", body))
        url = body.get("url", "")
        if "missing" in url:
            return web.json_response(
                {
                    "found": False,
                    "url": url,
                    "error": "URL not found in offline web snapshot. Live network access is disabled.",
                },
                status=404,
            )
        return web.json_response(
            {
                "found": True,
                "url": url,
                "title": "Attention Is All You Need",
                "content": "The Transformer architecture relies on self-attention.",
                "offset": int(body.get("offset", 0)),
                "total_chars": 500,
                "truncated": True,
            }
        )

    async def handle_find(request: web.Request) -> web.Response:
        body = await request.json()
        recorded.append(("/find_in_page", body))
        return web.json_response(
            {
                "found": True,
                "url": body.get("url", ""),
                "pattern": body.get("pattern", ""),
                "total_matches": 1,
                "matches": [
                    {
                        "line_number": 3,
                        "char_offset": 42,
                        "excerpt": "...relies entirely on self-attention mechanisms...",
                    }
                ],
            }
        )

    app.add_routes(
        [
            web.post("/search", handle_search),
            web.post("/fetch", handle_fetch),
            web.post("/find_in_page", handle_find),
        ]
    )
    return app


@pytest.mark.asyncio
async def test_offline_web_toolset_registers_and_roundtrips():
    recorded: list[tuple[str, dict]] = []
    async with TestServer(_make_stub_daemon_app(recorded)) as srv:
        endpoint = str(srv.make_url("")).rstrip("/")
        cfg = OfflineWebToolsetConfig(endpoint=endpoint, as_of="2026-10-01")
        toolset = OfflineWebToolset(cfg)

        # Native Toolset.register discovers all three @tool methods.
        mcp = MCPServer("offline-web-test")
        toolset.register(mcp)
        registered = {t.name for t in await mcp.list_tools()}
        assert registered == {"web_search", "web_fetch", "find_in_page"}

        await toolset.setup()
        try:
            search_out = await toolset.web_search(
                "transformer attention", num_results=5
            )
            assert "Attention Is All You Need" in search_out
            assert (
                "URL: https://en.wikipedia.org/wiki/Attention_Is_All_You_Need"
                in search_out
            )
            assert recorded[-1] == (
                "/search",
                {
                    "query": "transformer attention",
                    "num_results": 5,
                    "domain": None,
                    "as_of": "2026-10-01",
                },
            )

            empty_out = await toolset.web_search("empty query")
            assert "No offline results found" in empty_out

            fetch_out = await toolset.web_fetch(
                "https://en.wikipedia.org/wiki/Attention_Is_All_You_Need",
                max_chars=1000,
                offset=0,
            )
            assert "# Attention Is All You Need" in fetch_out
            assert "Showing chars 0.." in fetch_out
            assert recorded[-1][1]["as_of"] == "2026-10-01"

            miss_out = await toolset.web_fetch("https://missing.example.com/page")
            assert "Fetch failed" in miss_out
            assert "offline web snapshot" in miss_out

            find_out = await toolset.find_in_page(
                "https://en.wikipedia.org/wiki/Attention_Is_All_You_Need",
                "self-attention",
            )
            assert "Found 1 match(es)" in find_out
            assert "line 3" in find_out
        finally:
            await toolset.teardown()


@pytest.mark.asyncio
async def test_offline_web_toolset_requires_endpoint(monkeypatch):
    monkeypatch.delenv("OFFLINE_WEB_URL", raising=False)
    toolset = OfflineWebToolset(OfflineWebToolsetConfig())
    with pytest.raises(ValueError, match="OFFLINE_WEB_URL"):
        await toolset.setup()


def test_core_run_search_offline_backend_and_network_block(monkeypatch):
    """Test core.run_search against a live local HTTP server in offline mode."""

    class _Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            assert self.path == "/search"
            payload = {
                "query": body["query"],
                "results": [
                    {
                        "title": "Good Offline Doc",
                        "url": "https://docs.python.org/3/library/asyncio.html",
                        "snippet": "asyncio is a library to write concurrent code.",
                    },
                    {
                        "title": "Blocked Site",
                        "url": "https://leak.secret.org/answer",
                        "snippet": "blocked content",
                    },
                ],
            }
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, format, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), _Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        # Provide network_rule_matches (bundled into core.py at runtime by launch.py).
        from verifiers.v1.utils.network import network_rule_matches

        monkeypatch.setattr(
            core_utils, "network_rule_matches", network_rule_matches, raising=False
        )
        # Set an unreachable proxy to verify offline search bypasses env proxies (trust_env=False).
        monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:1")
        monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:1")
        monkeypatch.setenv("NO_PROXY", "")
        out = core_utils.run_search(
            "python asyncio",
            api_key="",  # no SERPER_API_KEY needed in offline mode
            num_results=5,
            network_block=["secret.org"],
            backend="offline",
            offline_url=f"http://127.0.0.1:{port}",
        )
        assert "Good Offline Doc" in out
        assert "URL: https://docs.python.org/3/library/asyncio.html" in out
        assert "Blocked Site" not in out
        assert "URL: https://leak.secret.org/answer" not in out
    finally:
        server.shutdown()
        server.server_close()


def test_offline_web_module_main_invokes_run(monkeypatch):
    import runpy

    from verifiers.v1.mcp.toolset import Toolset

    served: list[object] = []

    def fake_serve(self):
        served.append(self)

    monkeypatch.setenv("VF_CONFIG", '{"endpoint": "http://127.0.0.1:8765"}')
    monkeypatch.setattr(Toolset, "_serve", fake_serve)
    runpy.run_module("verifiers.v1.mcp.offline_web", run_name="__main__")
    assert len(served) == 1
    assert served[0].config.endpoint == "http://127.0.0.1:8765"  # type: ignore[attr-defined]


@pytest.mark.asyncio
async def test_bash_harness_offline_search_does_not_require_serper_key(monkeypatch):
    monkeypatch.delenv("SERPER_API_KEY", raising=False)
    monkeypatch.delenv("OFFLINE_WEB_URL", raising=False)

    captured_args: list[str] = []
    captured_envs: list[dict[str, str]] = []

    async def fake_launch(*args, **kwargs):
        captured_args.extend(kwargs.get("extra_args", []))
        captured_envs.append(dict(kwargs.get("env", {})))
        return SimpleNamespace(exit_code=0)

    monkeypatch.setattr(
        "verifiers.v1.harnesses.bash.harness.launch_chat_program",
        AsyncMock(side_effect=fake_launch),
    )

    runtime = SimpleNamespace(
        config=SubprocessConfig(),
        host_url=lambda url: url.replace("127.0.0.1", "host.docker.internal"),
    )
    harness = BashHarness(
        BashHarnessConfig(
            search=True,
            search_backend="offline",
            offline_search_url="http://127.0.0.1:8765/",
            env={
                "SERPER_API_KEY": "must-not-leak",
                "OFFLINE_WEB_URL": "http://127.0.0.1:9999",
                "KEEP_ME": "ok",
            },
        )
    )
    await harness.launch(
        ctx=SimpleNamespace(),  # type: ignore[arg-type]
        trace=SimpleNamespace(id="t1"),  # type: ignore[arg-type]
        runtime=runtime,  # type: ignore[arg-type]
        endpoint="http://127.0.0.1:9999/v1",
        secret="sec",
        mcp_urls={},
        data=TaskData(idx=0, prompt="find asyncio docs"),
    )
    assert "--search" in captured_args
    assert "--search-backend=offline" in captured_args
    assert "--offline-search-url=http://host.docker.internal:8765" in captured_args
    assert not any(a.startswith("--serper-key") for a in captured_args)
    assert "SERPER_API_KEY" not in captured_envs[-1]
    assert "OFFLINE_WEB_URL" not in captured_envs[-1]
    assert captured_envs[-1]["KEEP_ME"] == "ok"

    # When resolved from env["OFFLINE_WEB_URL"] (no explicit offline_search_url),
    # OFFLINE_WEB_URL is passed via argv and stripped from the child bash env.
    captured_args.clear()
    env_url_harness = BashHarness(
        BashHarnessConfig(
            search=True,
            search_backend="offline",
            env={"OFFLINE_WEB_URL": "http://127.0.0.1:8766/", "KEEP_ME": "yes"},
        )
    )
    await env_url_harness.launch(
        ctx=SimpleNamespace(),  # type: ignore[arg-type]
        trace=SimpleNamespace(id="t1-env"),  # type: ignore[arg-type]
        runtime=runtime,  # type: ignore[arg-type]
        endpoint="http://127.0.0.1:9999/v1",
        secret="sec",
        mcp_urls={},
        data=TaskData(idx=0, prompt="find asyncio docs"),
    )
    assert "--offline-search-url=http://host.docker.internal:8766" in captured_args
    assert "OFFLINE_WEB_URL" not in captured_envs[-1]
    assert captured_envs[-1]["KEEP_ME"] == "yes"

    # Explicit empty OFFLINE_WEB_URL in harness env masks the host env (matching SERPER_API_KEY).
    monkeypatch.setenv("OFFLINE_WEB_URL", "http://127.0.0.1:8767")
    masked_harness = BashHarness(
        BashHarnessConfig(
            search=True,
            search_backend="offline",
            env={"OFFLINE_WEB_URL": ""},
        )
    )
    with pytest.raises(ValueError, match="OFFLINE_WEB_URL"):
        await masked_harness.launch(
            ctx=SimpleNamespace(),  # type: ignore[arg-type]
            trace=SimpleNamespace(id="t1-masked"),  # type: ignore[arg-type]
            runtime=runtime,  # type: ignore[arg-type]
            endpoint="http://127.0.0.1:9999/v1",
            secret="sec",
            mcp_urls={},
            data=TaskData(idx=0, prompt="find asyncio docs"),
        )
    monkeypatch.delenv("OFFLINE_WEB_URL", raising=False)

    # Air-gapped allow=[] normalizes to block=["*"]; offline mode omits the wildcard
    # so daemon search hits are not all discarded, while preserving explicit block rules.
    captured_args.clear()
    airgapped_runtime = SimpleNamespace(
        config=DockerConfig(allow=[]),
        host_url=lambda url: url.replace("127.0.0.1", "host.docker.internal"),
    )
    await harness.launch(
        ctx=SimpleNamespace(),  # type: ignore[arg-type]
        trace=SimpleNamespace(id="t1b"),  # type: ignore[arg-type]
        runtime=airgapped_runtime,  # type: ignore[arg-type]
        endpoint="http://127.0.0.1:9999/v1",
        secret="sec",
        mcp_urls={},
        data=TaskData(idx=0, prompt="find asyncio docs"),
    )
    assert not any(a.startswith("--search-block=") for a in captured_args)

    captured_args.clear()
    blocked_runtime = SimpleNamespace(
        config=DockerConfig(block=["secret.org"]),
        host_url=lambda url: url.replace("127.0.0.1", "host.docker.internal"),
    )
    await harness.launch(
        ctx=SimpleNamespace(),  # type: ignore[arg-type]
        trace=SimpleNamespace(id="t1c"),  # type: ignore[arg-type]
        runtime=blocked_runtime,  # type: ignore[arg-type]
        endpoint="http://127.0.0.1:9999/v1",
        secret="sec",
        mcp_urls={},
        data=TaskData(idx=0, prompt="find asyncio docs"),
    )
    assert '--search-block=["secret.org"]' in captured_args

    # Missing offline_search_url / OFFLINE_WEB_URL fails loudly
    bad_harness = BashHarness(BashHarnessConfig(search=True, search_backend="offline"))
    with pytest.raises(ValueError, match="OFFLINE_WEB_URL"):
        await bad_harness.launch(
            ctx=SimpleNamespace(),  # type: ignore[arg-type]
            trace=SimpleNamespace(id="t2"),  # type: ignore[arg-type]
            runtime=runtime,  # type: ignore[arg-type]
            endpoint="http://127.0.0.1:9999/v1",
            secret="sec",
            mcp_urls={},
            data=TaskData(idx=0, prompt="find asyncio docs"),
        )


def test_offline_search_tool_schema_matches_offline_backend():
    from verifiers.v1.harnesses.utils.launch import CHAT_PROGRAM_SOURCE

    program: dict[str, object] = {"__name__": "chat_program"}
    exec(  # noqa: S102 - bundled program is this repo's own code
        compile(CHAT_PROGRAM_SOURCE, "chat_program.py", "exec"), program
    )
    parse_args = program["parse_args"]
    build_local_tools = program["build_local_tools"]
    base = ["--base-url=http://127.0.0.1:9999/v1", "--api-key=sec", "--model=m"]

    offline_args = parse_args([*base, "--bash", "--search", "--search-backend=offline"])
    offline_tools, offline_reserved = build_local_tools(offline_args)
    assert "search" in offline_reserved
    offline_search = next(t for t in offline_tools if t["function"]["name"] == "search")
    assert offline_search == core_utils.OFFLINE_SEARCH_TOOL
    desc = offline_search["function"]["description"].lower()
    assert "offline" in desc
    assert "serper" not in desc
    assert "google" not in desc
    assert "curl" not in desc

    live_args = parse_args([*base, "--bash", "--search", "--search-backend=live"])
    live_tools, _ = build_local_tools(live_args)
    live_search = next(t for t in live_tools if t["function"]["name"] == "search")
    assert live_search == core_utils.SEARCH_TOOL


def test_autoworld_sidecar_config_services_spec_and_client_env():
    cfg = AutoworldSidecarConfig(
        port=8080,
        as_of="2026-10-01",
        offline_web_url="http://10.0.0.5:8765",
    )
    spec = cfg.build_services_spec()
    assert set(spec.services) == {"autoworld"}
    assert "autoworld" in spec.internal
    assert spec.networks == {"offline_web": ["main", "autoworld"]}
    assert spec.services["autoworld"].network_restricted is True
    assert spec.services["autoworld"].allow == []

    spec_with_extra = cfg.build_services_spec(
        extra_services={"offline_web": PrimeConfig(allow=[])},
        extra_internal={"offline_web"},
    )
    assert spec_with_extra.networks == {
        "offline_web": ["main", "autoworld", "offline_web"]
    }
    assert spec_with_extra.internal == {"autoworld", "offline_web"}

    cmd = cfg.proxy_start_command()
    assert "OFFLINE_WEB_URL=http://10.0.0.5:8765" in cmd
    assert "autoworld proxy" in cmd
    assert "--as-of 2026-10-01" in cmd

    env = cfg.client_env({"main": "main.lan", "autoworld": "autoworld.lan"})
    assert env["HTTP_PROXY"] == "http://autoworld.lan:8080"
    assert env["HTTPS_PROXY"] == "http://autoworld.lan:8080"
    assert "SSL_CERT_FILE" not in env
    assert "REQUESTS_CA_BUNDLE" not in env
    assert "NODE_EXTRA_CA_CERTS" not in env

    env_with_ca = cfg.client_env(
        {"main": "main.lan", "autoworld": "autoworld.lan"},
        ca_cert_path="/tmp/autoworld-ca.pem",
    )
    assert env_with_ca["SSL_CERT_FILE"] == "/tmp/autoworld-ca.pem"
    assert env_with_ca["REQUESTS_CA_BUNDLE"] == "/tmp/autoworld-ca.pem"
    assert env_with_ca["NODE_EXTRA_CA_CERTS"] == "/tmp/autoworld-ca.pem"
