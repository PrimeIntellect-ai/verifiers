"""Unit tests for Prime LAN interception server, pool, and routing."""

from __future__ import annotations

import asyncio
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
            type="Task",
            data=vf.TaskData(idx=0, prompt="hi"),
            key="ds/0",
            hash="h",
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
    # A Prime tool VM joins the rollout LAN, so no tunnel is required.
    assert (
        requires_tunnel(
            False,
            [vf.ToolsetConfig(runtime=PrimeConfig())],
            uses_prime_lan=True,
        )
        is False
    )
    # A remote shared tool server sits outside the rollout LAN and still needs a tunnel.
    remote_shared = SimpleNamespace(external=False, local=False)
    assert requires_tunnel(False, [], [remote_shared], uses_prime_lan=True) is True

    # Default elastic config on Prime chooses ElasticInterceptionPool with use_prime_lan=True.
    pool = make_interception(
        ElasticInterceptionPoolConfig(multiplex=16),
        requires_tunnel=False,
        use_prime_lan=True,
    )
    assert isinstance(pool, ElasticInterceptionPool)
    assert pool.use_prime_lan is True
    assert pool.multiplex == 16

    # Explicit custom tunnel overrides Prime LAN VM selection.
    custom = make_interception(
        InterceptionServerConfig(
            tunnel=CustomTunnelConfig(url="https://proxy.example", port=9000)
        ),
        requires_tunnel=False,
        use_prime_lan=True,
    )
    assert isinstance(custom, InterceptionServer)


async def test_prime_lan_server_serves_health_state_task_tool_mcp_and_model(
    monkeypatch, tmp_path
):
    """Run the real VM bootstrap script as a local subprocess to verify every HTTP
    endpoint end to end through the framed stdio RPC bridge."""
    # Start a tiny upstream OpenAI-compatible server and a tiny host MCP server.
    upstream_requests = []

    async def upstream_chat(request: web.Request) -> web.Response:
        body = await request.json()
        upstream_requests.append(body)
        return web.json_response(
            {
                "id": "chatcmpl-1",
                "object": "chat.completion",
                "created": 1,
                "model": body["model"],
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "hello from model"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 3,
                    "completion_tokens": 4,
                    "total_tokens": 7,
                },
            }
        )

    async def fake_mcp(request: web.Request) -> web.Response:
        assert request.headers["Authorization"] == "Bearer mcp-secret"
        return web.json_response({"echo": (await request.text())})

    upstream_app = web.Application()
    upstream_app.router.add_post("/v1/chat/completions", upstream_chat)
    upstream_app.router.add_post("/mcp", fake_mcp)
    upstream_runner = web.AppRunner(upstream_app)
    await upstream_runner.setup()
    upstream_site = web.TCPSite(upstream_runner, "127.0.0.1", 0)
    await upstream_site.start()
    upstream_port = upstream_site._server.sockets[0].getsockname()[1]

    lan_events = []

    class FakeLanClient:
        async def _join_lan(self, network_id, sandbox_id, tags):
            lan_events.append(("join", network_id, sandbox_id, list(tags)))

        async def remove_lan_member(self, network_id, sandbox_id):
            lan_events.append(("leave", network_id, sandbox_id))

    @asynccontextmanager
    async def fake_leased_client():
        yield FakeLanClient()

    # Fake PrimeBackend backed by a local SubprocessBackend so the VM bootstrap runs locally.
    class FakePrimeBackend(prime_lan_mod.PrimeBackend):
        def __init__(self, config, name=None):
            self.config = config
            self.name = name or "fake-vm"
            self.info = SimpleNamespace(id="sb-intercept-1")
            self.stopped = False
            self._sub = SubprocessBackend(SubprocessConfig(), name=self.name)

        async def start(self):
            await self._sub.start()

        async def stop(self):
            self.stopped = True
            await self._sub.stop()

        def bind(self, *, env=None):
            return self._sub.bind(env=env)

    monkeypatch.setattr(prime_backend_mod, "ensure_prime_auth", lambda: None)
    monkeypatch.setattr(prime_lan_mod, "leased_client", fake_leased_client)
    monkeypatch.setattr(
        prime_lan_mod,
        "make_backend",
        lambda cfg, name=None: FakePrimeBackend(cfg, name=name),
    )

    try:
        server = PrimeLanInterceptionServer()
        async with server:
            assert (
                server.base_url
                == f"http://sb-intercept-1.sandbox.internal:{server.port}"
            )
            vm_http_url = f"http://127.0.0.1:{server.port}"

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
                    # 1. Health check (including x-vf-interception mark for Relay)
                    health = await client.get(f"{vm_http_url}{HEALTH_PATH}")
                    assert health.status_code == 200
                    assert health.text == "ok"
                    assert health.headers.get("x-vf-interception") == "1"

                    # 2. Model call via VM HTTP -> binary FramedRPC -> host InterceptionServer -> upstream
                    resp = await client.post(
                        f"{vm_http_url}/v1/chat/completions",
                        headers={"Authorization": f"Bearer {model_secret}"},
                        json={
                            "model": "ignored",
                            "messages": [{"role": "user", "content": "hi"}],
                        },
                    )
                    assert resp.status_code == 200
                    assert resp.headers.get("x-vf-interception") == "1"
                    assert (
                        resp.json()["choices"][0]["message"]["content"]
                        == "hello from model"
                    )
                    assert upstream_requests[-1]["model"] == "test-model"
                    assert session.trace.num_turns == 1

                    # 2b. Verify session.flowing hold blocks replies until resumed
                    session.hold()
                    held_task = asyncio.create_task(
                        client.post(
                            f"{vm_http_url}/v1/chat/completions",
                            headers={"Authorization": f"Bearer {model_secret}"},
                            json={
                                "model": "ignored",
                                "messages": [
                                    {"role": "user", "content": "hi"},
                                    {
                                        "role": "assistant",
                                        "content": "hello from model",
                                    },
                                    {"role": "user", "content": "second"},
                                ],
                            },
                        )
                    )
                    await asyncio.sleep(0.15)
                    assert not held_task.done()
                    session.resume()
                    held_resp = await held_task
                    assert held_resp.status_code == 200
                    assert held_resp.headers.get("x-vf-interception") == "1"
                    assert session.trace.num_turns == 2

                    # 3. State GET/PUT over both VM LAN endpoint and host loopback endpoint
                    put = await client.put(
                        f"{vm_http_url}/state",
                        headers={"Authorization": f"Bearer {state_secret}"},
                        json={"count": 7},
                    )
                    assert put.status_code == 200
                    assert session.trace.state.count == 7

                    get_local = await client.get(
                        f"{session.local_state_base}/state",
                        headers={"Authorization": f"Bearer {state_secret}"},
                    )
                    assert get_local.status_code == 200
                    assert get_local.json()["count"] == 7

                    # 4. Task fetch
                    task_resp = await client.get(
                        f"{vm_http_url}/task",
                        headers={"Authorization": f"Bearer {state_secret}"},
                    )
                    assert task_resp.status_code == 200
                    assert "TaskData" in task_resp.json()["cls"]

                    # 5. Host MCP proxy through the VM server
                    assert session.proxy_mcp is not None
                    async with session.proxy_mcp(
                        f"http://127.0.0.1:{upstream_port}/mcp", "mcp-secret"
                    ) as mcp_url:
                        assert mcp_url.startswith(f"{server.base_url}/mcp/")
                        cap_path = mcp_url.removeprefix(server.base_url)
                        mcp_resp = await client.post(
                            f"{vm_http_url}{cap_path}",
                            headers={"Authorization": "Bearer mcp-secret"},
                            content=b"ping",
                        )
                        assert mcp_resp.status_code == 200
                        assert mcp_resp.json() == {"echo": "ping"}

            assert ("leave", "lan-1", "sb-intercept-1") in lan_events
    finally:
        await upstream_runner.cleanup()


async def test_prime_lan_pool_scales_across_lan_cap(monkeypatch):
    created = []

    class FakeServer:
        def __init__(self, vm_config=None, state_service_secrets=()):
            self.id = f"vm-{len(created)}"
            self.healthy = True
            self.sessions = {}
            self.joined = set()
            self.base_url = f"http://{self.id}.sandbox.internal:8000"
            created.append(self)

        @property
        def load(self):
            return len(self.sessions)

        @property
        def lan_count(self):
            return len(self.joined)

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            pass

        async def stop(self):
            pass

        async def attach_lan(self, network_id):
            self.joined.add(network_id)

        async def detach_lan(self, network_id):
            self.joined.discard(network_id)

        def register(self, session):
            secret = f"s-{len(self.sessions)}"
            self.sessions[secret] = session
            return secret, f"st-{secret}"

        def unregister(self, model_secret, state_secret):
            self.sessions.pop(model_secret, None)

        @asynccontextmanager
        async def acquire(self, session, *, lan_network_id=None):
            if lan_network_id is not None:
                await self.attach_lan(lan_network_id)
            secret, state_secret = self.register(session)
            try:
                yield self.base_url, secret, state_secret
            finally:
                self.unregister(secret, state_secret)
                if lan_network_id is not None:
                    await self.detach_lan(lan_network_id)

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
            assert slot1[0] == slot2[0]
            assert slot3[0] != slot1[0]
            assert len(created) == 2
            assert created[0].joined == {"lan-a", "lan-b"}
            assert created[1].joined == {"lan-c"}
        assert created[0].joined == set()
        assert created[1].joined == set()
