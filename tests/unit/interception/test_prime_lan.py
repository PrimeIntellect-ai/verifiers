"""Unit tests for Prime LAN interception server, pool scaling, and routing."""

from __future__ import annotations

import asyncio
import sys
from contextlib import asynccontextmanager
from types import SimpleNamespace

import httpx
from aiohttp import web

import verifiers.v1 as vf
from verifiers.v1.clients import EvalClientConfig, ModelContext, ModelRoute
from verifiers.v1.configs.interception import (
    CustomTunnelConfig,
    ElasticInterceptionPoolConfig,
    InterceptionServerConfig,
)
from verifiers.v1.configs.runtime import PrimeConfig
from verifiers.v1.interception import (
    ElasticInterceptionPool,
    InterceptionServer,
    PrimeLanInterceptionServer,
    make_interception,
    requires_tunnel,
)
from verifiers.v1.interception import pool as pool_mod
from verifiers.v1.interception import prime_lan as prime_lan_mod
from verifiers.v1.interception.tunnel.base import HEALTH_PATH
from verifiers.v1.runtimes.backends import prime as prime_backend_mod
from verifiers.v1.runtimes.backends.subprocess import (
    SubprocessBackend,
    SubprocessConfig,
)
from verifiers.v1.session import RolloutSession
from verifiers.v1.state import State


class CounterState(State):
    count: int = 0


def _make_session(client_url: str = "http://127.0.0.1:1/v1") -> RolloutSession:
    trace = vf.Trace(
        agent=vf.AgentInfo(config=vf.AgentConfig()),
        task=vf.TraceTask(
            type="Task", data=vf.TaskData(idx=0, prompt="hi"), key="ds/0", hash="h"
        ),
        state=CounterState(),
    )
    route = ModelRoute(
        ModelContext(
            model="test-model",
            client=EvalClientConfig(base_url=client_url, api_key_var="TEST_KEY"),
        )
    )
    return RolloutSession(route=route, trace=trace)


def test_prime_lan_interception_selection_and_tunnel_requirements():
    assert requires_tunnel(False, uses_prime_lan=True) is False
    assert requires_tunnel(False, uses_prime_lan=False) is True
    assert (
        requires_tunnel(
            False, [vf.ToolsetConfig(runtime=PrimeConfig())], uses_prime_lan=True
        )
        is False
    )
    remote_shared = SimpleNamespace(external=False, local=False)
    assert requires_tunnel(False, [], [remote_shared], uses_prime_lan=True) is True

    pool = make_interception(
        ElasticInterceptionPoolConfig(multiplex=16),
        requires_tunnel=False,
        use_prime_lan=True,
    )
    assert isinstance(pool, ElasticInterceptionPool)
    assert pool.use_prime_lan is True and pool.multiplex == 16

    custom = make_interception(
        InterceptionServerConfig(
            tunnel=CustomTunnelConfig(url="https://proxy.example", port=9000)
        ),
        requires_tunnel=False,
        use_prime_lan=True,
    )
    assert isinstance(custom, InterceptionServer)


async def test_prime_lan_server_bridges_http_and_mcp_over_framed_rpc(monkeypatch):
    """Run the real VM bootstrap locally to verify LAN HTTP <-> binary FramedRPC <-> host."""

    async def upstream_chat(request: web.Request) -> web.Response:
        body = await request.json()
        return web.json_response(
            {
                "id": "chatcmpl-1",
                "object": "chat.completion",
                "created": 1,
                "model": body["model"],
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "ok"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 2,
                    "completion_tokens": 1,
                    "total_tokens": 3,
                },
            }
        )

    async def fake_mcp(request: web.Request) -> web.Response:
        assert request.headers["Authorization"] == "Bearer mcp-secret"
        return web.json_response({"echo": await request.text()})

    app = web.Application()
    app.router.add_post("/v1/chat/completions", upstream_chat)
    app.router.add_post("/mcp", fake_mcp)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    upstream_port = site._server.sockets[0].getsockname()[1]

    lan_events: list[tuple] = []

    class FakeLanClient:
        async def _join_lan(self, net, sb, tags):
            lan_events.append(("join", net, sb, list(tags)))

        async def remove_lan_member(self, net, sb):
            lan_events.append(("leave", net, sb))

    @asynccontextmanager
    async def fake_leased_client():
        yield FakeLanClient()

    class FakePrimeBackend(prime_lan_mod.PrimeBackend):
        def __init__(self, config, name=None):
            self.config, self.name, self.stopped = config, name or "vm", False
            self.info = SimpleNamespace(id="sb-intercept-1")
            self._sub = SubprocessBackend(SubprocessConfig(), name=self.name)

        async def start(self):
            await self._sub.start()

        async def stop(self):
            self.stopped = True
            await self._sub.stop()

        def bind(self, *, env=None):
            return self._sub.bind(env=env)

    orig_exec = SubprocessBackend.exec

    async def exec_venv(self, runtime, argv, env):
        if argv and argv[:2] == ["sh", "-c"] and "exec python3 -u" in argv[2]:
            script_path = argv[2].rsplit("exec python3 -u ", 1)[1]
            argv = [sys.executable, "-u", script_path]
        return await orig_exec(self, runtime, argv, env)

    monkeypatch.setattr(prime_backend_mod, "ensure_prime_auth", lambda: None)
    monkeypatch.setattr(prime_lan_mod, "leased_client", fake_leased_client)
    monkeypatch.setattr(
        prime_lan_mod,
        "make_backend",
        lambda cfg, name=None: FakePrimeBackend(cfg, name),
    )
    monkeypatch.setattr(SubprocessBackend, "exec", exec_venv)

    try:
        server = PrimeLanInterceptionServer()
        async with server:
            assert (
                server.base_url
                == f"http://sb-intercept-1.sandbox.internal:{server.port}"
            )
            vm_url = f"http://127.0.0.1:{server.port}"
            session = _make_session(f"http://127.0.0.1:{upstream_port}/v1")
            async with server.acquire(session, lan_network_id="lan-1") as (
                base_url,
                model_secret,
                state_secret,
            ):
                assert base_url == server.base_url
                assert (
                    "join",
                    "lan-1",
                    "sb-intercept-1",
                    ["vf-interception"],
                ) in lan_events
                async with httpx.AsyncClient() as client:
                    health = await client.get(f"{vm_url}{HEALTH_PATH}")
                    assert (
                        health.status_code == 200
                        and health.headers["x-vf-interception"] == "1"
                    )

                    # Model turn + session.hold()/resume() gating over FramedRPC
                    session.hold()
                    turn = asyncio.create_task(
                        client.post(
                            f"{vm_url}/v1/chat/completions",
                            headers={"Authorization": f"Bearer {model_secret}"},
                            json={
                                "model": "x",
                                "messages": [{"role": "user", "content": "hi"}],
                            },
                        )
                    )
                    await asyncio.sleep(0.1)
                    assert not turn.done()
                    session.resume()
                    resp = await turn
                    assert (
                        resp.status_code == 200
                        and resp.headers["x-vf-interception"] == "1"
                    )
                    assert session.trace.num_turns == 1

                    # State over LAN + host loopback local_state_base
                    put = await client.put(
                        f"{vm_url}/state",
                        headers={"Authorization": f"Bearer {state_secret}"},
                        json={"count": 7},
                    )
                    assert put.status_code == 200 and session.trace.state.count == 7
                    local = await client.get(
                        f"{session.local_state_base}/state",
                        headers={"Authorization": f"Bearer {state_secret}"},
                    )
                    assert local.status_code == 200 and local.json()["count"] == 7

                    # MCP streaming proxy through VM
                    async with session.proxy_mcp(
                        f"http://127.0.0.1:{upstream_port}/mcp", "mcp-secret"
                    ) as mcp_url:
                        path = mcp_url.removeprefix(server.base_url)
                        mcp = await client.post(
                            f"{vm_url}{path}",
                            headers={"Authorization": "Bearer mcp-secret"},
                            content=b"ping",
                        )
                        assert mcp.status_code == 200 and mcp.json() == {"echo": "ping"}
            assert ("leave", "lan-1", "sb-intercept-1") in lan_events
    finally:
        await runner.cleanup()


async def test_prime_lan_pool_scales_across_lan_cap(monkeypatch):
    created: list[PrimeLanInterceptionServer] = []

    class FakeServer(PrimeLanInterceptionServer):
        def __init__(self, config=None, state_service_secrets=()):
            super().__init__(config, state_service_secrets)
            self.sandbox_id = f"vm-{len(created)}"
            self.base_url = f"http://{self.sandbox_id}.sandbox.internal:8000"
            created.append(self)

        async def start(self):
            pass

        async def stop(self):
            pass

        async def attach_lan(self, network_id: str) -> None:
            self._joined_lans[network_id] = self._joined_lans.get(network_id, 0) + 1

        async def detach_lan(self, network_id: str) -> None:
            self._joined_lans.pop(network_id, None)

    monkeypatch.setattr(pool_mod, "PrimeLanInterceptionServer", FakeServer)

    async with ElasticInterceptionPool(
        ElasticInterceptionPoolConfig(multiplex=2), use_prime_lan=True
    ) as pool:
        s1, s2, s3 = _make_session(), _make_session(), _make_session()
        async with (
            pool.acquire(s1, lan_network_id="lan-a") as slot1,
            pool.acquire(s2, lan_network_id="lan-b") as slot2,
            pool.acquire(s3, lan_network_id="lan-c") as slot3,
        ):
            assert slot1[0] == slot2[0] and slot3[0] != slot1[0]
            assert len(created) == 2
            assert set(created[0]._joined_lans) == {"lan-a", "lan-b"}
            assert set(created[1]._joined_lans) == {"lan-c"}
        assert not created[0]._joined_lans and not created[1]._joined_lans
