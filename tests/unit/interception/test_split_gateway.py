"""Unit tests for the split InterceptionServer (Host Gateway + HarnessSessionServer + ScopedPrimeBackend)."""

from __future__ import annotations

import asyncio
import base64
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pytest
from aiohttp import web

from verifiers.v1.clients import Client, ModelContext, ModelRoute
from verifiers.v1.configs.agent import AgentConfig
from verifiers.v1.configs.client import EvalClientConfig
from verifiers.v1.configs.interception import InterceptionServerConfig
from verifiers.v1.dialects import Dialect
from verifiers.v1.errors import SandboxError
from verifiers.v1.interception.harness_session import (
    GatewayClient,
    HarnessSessionServer,
)
from verifiers.v1.interception.launcher import HarnessSessionHandle
from verifiers.v1.interception.server import InterceptionServer
from verifiers.v1.runtimes.backends.scoped_prime import (
    ScopedPrimeBackend,
    _ScopedAuthCache,
    fetch_workspace_auth_via_gateway,
)
from verifiers.v1.session import RolloutLimits, RolloutSession
from verifiers.v1.task import Task, TaskData
from verifiers.v1.trace import AgentInfo, Trace, TraceTask
from verifiers.v1.types import (
    AssistantMessage,
    Response,
    ToolCall,
    ToolMessage,
    TurnTokens,
    Usage,
)


class _FakeTrainClient(Client):
    """Emits deterministic responses with numpy token_ids and routed_experts."""

    def __init__(self, responses: list[Response]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    async def get_response(
        self,
        dialect: Dialect,
        body: dict,
        sampling,
        session_id: str | None = None,
        turn=None,
        headers=None,
    ) -> Response:
        self.calls.append({"body": body, "turn": turn, "session_id": session_id})
        resp = self._responses.pop(0)
        return resp


def _make_trace() -> Trace:
    return Trace(
        task=TraceTask.from_task(Task(TaskData(prompt="hi"))),
        agent=AgentInfo(config=AgentConfig(model="fake-model")),
    )


def _make_session(trace: Trace | None = None, **kwargs: Any) -> RolloutSession:
    t = trace or _make_trace()
    route = ModelRoute(
        ModelContext(
            model="fake-model", client=EvalClientConfig(base_url="http://127.0.0.1:9")
        )
    )
    return RolloutSession(route=route, trace=t, **kwargs)


async def test_scoped_auth_cache_refreshes_and_scopes():
    calls = 0
    future = (datetime.now(UTC) + timedelta(minutes=10)).isoformat()
    expired = (datetime.now(UTC) - timedelta(seconds=10)).isoformat()

    async def fetch() -> dict[str, Any]:
        nonlocal calls
        calls += 1
        return {
            "sandbox_id": "ws-1",
            "gateway_url": "https://gw.example",
            "user_ns": "u1",
            "job_id": "j1",
            "token": f"tok-{calls}",
            "expires_at": future,
        }

    cache = _ScopedAuthCache(
        "ws-1",
        fetch,
        initial={
            "sandbox_id": "ws-1",
            "gateway_url": "https://gw.example",
            "user_ns": "u1",
            "job_id": "j1",
            "token": "stale",
            "expires_at": expired,
        },
    )
    # Expired initial blob triggers exactly one refresh.
    a1 = await cache.get_or_refresh("ws-1")
    assert a1["token"] == "tok-1"
    assert calls == 1

    # Fresh cached blob does not re-fetch.
    a2 = await cache.get_or_refresh("ws-1")
    assert a2["token"] == "tok-1"
    assert calls == 1

    # Invalidate forces a refresh.
    await cache.invalidate("ws-1")
    a3 = await cache.get_or_refresh("ws-1")
    assert a3["token"] == "tok-2"
    assert calls == 2

    # Refuses any other sandbox ID.
    with pytest.raises(SandboxError, match="refused access"):
        await cache.get_or_refresh("ws-other")


async def test_gateway_workspace_auth_endpoint_and_scoped_backend():
    host_server = InterceptionServer(InterceptionServerConfig(), requires_tunnel=False)
    await host_server.start()
    try:
        minted: list[int] = []

        async def provider() -> dict[str, Any]:
            minted.append(1)
            return {
                "sandbox_id": "ws-42",
                "gateway_url": "https://gw.prime.example",
                "user_ns": "ns",
                "job_id": "job",
                "token": f"scoped-token-{len(minted)}",
                "expires_at": (datetime.now(UTC) + timedelta(minutes=15)).isoformat(),
            }

        session = _make_session(workspace_auth_provider=provider)
        secret, _ = host_server.register(session)

        # Rejects wrong bearer token.
        async with httpx.AsyncClient() as client:
            bad = await client.post(
                f"{host_server.base_url}/gateway/workspace-auth",
                headers={"Authorization": "Bearer wrong"},
            )
            assert bad.status_code == 401

        auth = await fetch_workspace_auth_via_gateway(host_server.base_url, secret)
        assert auth["sandbox_id"] == "ws-42"
        assert auth["token"] == "scoped-token-1"

        backend = ScopedPrimeBackend(
            "ws-42",
            fetcher=lambda: fetch_workspace_auth_via_gateway(
                host_server.base_url, secret
            ),
            initial_auth=auth,
        )
        # Ensure the internal client never holds an org API client.
        client_sdk = backend._ensure_client()
        with pytest.raises(SandboxError, match="no Prime API credentials"):
            await client_sdk.client.request("GET", "/sandbox")
        await backend.teardown()
    finally:
        await host_server.stop()


async def test_split_turn_keeps_tokens_on_host_and_runs_tools_locally(tmp_path: Path):
    """End-to-end split flow:
    - Model turn crosses Host Gateway once; numpy token_ids & routed_experts stay on host Trace.
    - Response @intercept rewrites the assistant message locally and syncs outcome to host
      without losing host training tokens / routed_experts.
    - /tool gate & remote tool execution run 100% locally in HarnessSessionServer (0 host /tool calls).
    """
    prompt_ids = np.array([10, 11, 12], dtype=np.int32)
    comp_ids = np.array([20, 21], dtype=np.int32)
    routed_arr = np.arange(5 * 2 * 1, dtype=np.uint8).reshape(5, 2, 1)
    routed = {
        "data": base64.b64encode(routed_arr.tobytes()).decode("ascii"),
        "shape": [5, 2, 1],
        "dtype": "uint8",
        "start": 0,
    }

    turn1_resp = Response(
        id="resp-1",
        created=1,
        model="fake-model",
        finish_reason="tool_calls",
        message=AssistantMessage(
            content="",
            tool_calls=[
                ToolCall(
                    id="call-1",
                    name="bash",
                    arguments=json.dumps({"command": "echo hello"}),
                )
            ],
        ),
        usage=Usage(prompt_tokens=3, completion_tokens=2, total_tokens=5),
        tokens=TurnTokens(
            prompt_ids=prompt_ids,
            completion_ids=comp_ids,
            completion_logprobs=np.array([-0.1, -0.2], dtype=np.float32),
            message_spans=[(0, 2)],
            routed_experts=routed,
        ),
        raw={
            "id": "resp-1",
            "object": "chat.completion",
            "created": 1,
            "model": "fake-model",
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "call-1",
                                "type": "function",
                                "function": {
                                    "name": "bash",
                                    "arguments": '{"command":"echo hello"}',
                                },
                            }
                        ],
                    },
                    "finish_reason": "tool_calls",
                }
            ],
            "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5},
        },
    )
    turn2_resp = Response(
        id="resp-2",
        created=2,
        model="fake-model",
        finish_reason="stop",
        message=AssistantMessage(content="DETERMINISTIC_BLOCK"),
        usage=Usage(prompt_tokens=6, completion_tokens=2, total_tokens=8),
        tokens=TurnTokens(
            prompt_ids=np.array([10, 11, 12, 20, 21, 30], dtype=np.int32),
            completion_ids=np.array([40, 41], dtype=np.int32),
            completion_logprobs=np.array([-0.3, -0.4], dtype=np.float32),
            message_spans=[(0, 2), (2, 5), (5, 6)],
        ),
        raw={
            "id": "resp-2",
            "object": "chat.completion",
            "created": 2,
            "model": "fake-model",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "DETERMINISTIC_BLOCK"},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 6, "completion_tokens": 2, "total_tokens": 8},
        },
    )
    fake_client = _FakeTrainClient([turn1_resp, turn2_resp])

    host_server = InterceptionServer(InterceptionServerConfig(), requires_tunnel=False)
    host_server._client = lambda _cfg: fake_client  # type: ignore[method-assign]
    await host_server.start()

    # Local tool handler in the harness session server (implements RemoteToolHandler).
    executed_locally: list[str] = []

    class _LocalToolHandler:
        native_tools: frozenset[str] | None = frozenset({"bash"})
        read_only_tools: frozenset[str] = frozenset()
        defer_until_gate: bool = False

        async def __call__(self, call: ToolCall) -> ToolMessage:
            executed_locally.append(call.name)
            return ToolMessage(
                tool_call_id=call.id, name=call.name, content="hello-from-workspace"
            )

        async def checkpoint(self) -> dict[str, Any] | None:
            return None

        async def reattach(self) -> None:
            return None

        async def restore(self, state: dict[str, Any]) -> None:
            del state

        async def aclose(self, *, abandon: bool = False) -> None:
            del abandon

    local_remote_tool = _LocalToolHandler()

    def rewrite_resp(response: Response) -> Response | None:
        if response.message.content == "DETERMINISTIC_BLOCK":
            return response.model_copy(
                update={"message": AssistantMessage(content="Blocked locally")}
            )
        return None

    host_trace = _make_trace()
    host_session = _make_session(host_trace)
    gw_secret, _ = host_server.register(host_session)

    local_trace = _make_trace()
    local_session = _make_session(
        local_trace,
        gates_tools=True,
        remote_tool_handler=local_remote_tool,
        response_interceptors=[rewrite_resp],
        limits=RolloutLimits(max_turns=10),
    )

    sock_path = str(tmp_path / "control.sock")
    gateway_client = GatewayClient(host_server.base_url, gw_secret)
    harness_server = HarnessSessionServer(
        local_session,
        box_secret="box-secret",
        gateway=gateway_client,
        control_socket_path=sock_path,
    )
    local_url = await harness_server.start()

    try:
        async with httpx.AsyncClient() as http:
            # Turn 1: model proposes bash tool call.
            r1 = await http.post(
                f"{local_url}/v1/chat/completions",
                headers={"Authorization": "Bearer box-secret"},
                json={
                    "model": "fake-model",
                    "messages": [{"role": "user", "content": "run echo hello"}],
                },
            )
            assert r1.status_code == 200
            body1 = r1.json()
            assert body1["choices"][0]["message"]["tool_calls"][0]["id"] == "call-1"

            # Host Trace has real numpy tokens + routed_experts; local Trace has NO tokens.
            host_assistant_1 = host_trace.nodes[-1]
            assert len(host_assistant_1.token_ids) > 0
            assert host_assistant_1.routed_experts is not None
            assert len(local_trace.nodes[-1].token_ids) == 0

            # Tool execution hits HarnessSessionServer locally — zero host /tool traffic.
            t_resp = await http.post(
                f"{local_url}/tool",
                headers={"Authorization": "Bearer box-secret"},
                json={
                    "tool_call_id": "call-1",
                    "name": "bash",
                    "arguments": {"command": "echo hello"},
                },
            )
            assert t_resp.status_code == 200
            assert t_resp.json()["message"]["content"] == "hello-from-workspace"
            assert executed_locally == ["bash"]

            # Turn 2: model returns DETERMINISTIC_BLOCK -> local @intercept rewrites it.
            r2 = await http.post(
                f"{local_url}/v1/chat/completions",
                headers={"Authorization": "Bearer box-secret"},
                json={
                    "model": "fake-model",
                    "messages": [
                        {"role": "user", "content": "run echo hello"},
                        body1["choices"][0]["message"],
                        {
                            "role": "tool",
                            "tool_call_id": "call-1",
                            "content": "hello-from-workspace",
                        },
                    ],
                },
            )
            assert r2.status_code == 200
            assert r2.json()["choices"][0]["message"]["content"] == "Blocked locally"

        # Finalize via the local Unix control socket: flushes pending outcome to host.
        transport = httpx.AsyncHTTPTransport(uds=sock_path)
        async with httpx.AsyncClient(transport=transport) as ctrl:
            fin = await ctrl.post("http://localhost/finalize")
            assert fin.status_code == 200

        # Host Trace reflects the local response rewrite AND preserved training tokens.
        assert host_trace.nodes[-1].message.content == "Blocked locally"
        assert len(host_trace.nodes[-1].token_ids) > 0
        assert [r.handler for r in host_trace.response_rewrites] == ["rewrite_resp"]
        assert len(fake_client.calls) == 2
    finally:
        await harness_server.stop()
        await host_server.stop()


async def test_gateway_client_recovers_on_tunnel_edge_error_and_failover():
    """GatewayClient retries tunnel-edge 502 (missing x-vf-interception) and follows
    `configure(gateway_url=new_url, abort_inflight=True)` with the same Idempotency-Key."""
    seen_keys: list[str] = []

    async def edge_502(_request: web.Request) -> web.Response:
        # Missing x-vf-interception -> looks like a dead Prime Tunnel edge.
        return web.Response(text="Tunnel Not Found", status=502)

    async def live_gateway(request: web.Request) -> web.Response:
        seen_keys.append(request.headers.get("Idempotency-Key", ""))
        return web.json_response({"ok": True}, headers={"x-vf-interception": "1"})

    app_bad = web.Application()
    app_bad.router.add_post("/gateway/turn", edge_502)
    r_bad = web.AppRunner(app_bad)
    await r_bad.setup()
    s_bad = web.TCPSite(r_bad, "127.0.0.1", 0)
    await s_bad.start()
    bad_port = s_bad._server.sockets[0].getsockname()[1]

    app_good = web.Application()
    app_good.router.add_post("/gateway/turn", live_gateway)
    r_good = web.AppRunner(app_good)
    await r_good.setup()
    s_good = web.TCPSite(r_good, "127.0.0.1", 0)
    await s_good.start()
    good_port = s_good._server.sockets[0].getsockname()[1]

    gw = GatewayClient(
        f"http://127.0.0.1:{bad_port}",
        "tok",
        retry_seconds=10.0,
        backoff_initial=0.05,
        backoff_cap=0.1,
    )
    try:
        call_task = asyncio.create_task(
            gw.post_json("/gateway/turn", {"hello": 1}, idempotency_key="idem-123")
        )
        await asyncio.sleep(0.12)
        assert not call_task.done()
        await gw.configure(
            gateway_url=f"http://127.0.0.1:{good_port}",
            abort_inflight=True,
        )
        status, data = await call_task
        assert status == 200
        assert data == {"ok": True}
        assert seen_keys == ["idem-123"]
    finally:
        await gw.close()
        await r_bad.cleanup()
        await r_good.cleanup()


async def test_harness_session_handle_subprocess_lifecycle(tmp_path: Path):
    """Launch the real `python -m verifiers.v1.interception.harness_session` daemon via
    `HarnessSessionHandle` on a local subprocess runtime, drive a model turn + control
    socket `register_worker`/`quiesce`/`resume`/`configure`/`finalize`/`stop`."""
    from verifiers.v1.configs.runtime import SubprocessConfig
    from verifiers.v1.harnesses.null.harness import NullHarness, NullHarnessConfig
    from verifiers.v1.runtimes import make_backend

    resp = Response(
        id="resp-daemon",
        created=10,
        model="fake-model",
        finish_reason="stop",
        message=AssistantMessage(content="daemon-ok"),
        usage=Usage(prompt_tokens=2, completion_tokens=2, total_tokens=4),
        tokens=TurnTokens(
            prompt_ids=np.array([1, 2], dtype=np.int32),
            completion_ids=np.array([3, 4], dtype=np.int32),
            completion_logprobs=np.array([-0.1, -0.2], dtype=np.float32),
            message_spans=[(0, 2)],
        ),
        raw={
            "id": "resp-daemon",
            "object": "chat.completion",
            "created": 10,
            "model": "fake-model",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "daemon-ok"},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 2, "completion_tokens": 2, "total_tokens": 4},
        },
    )
    fake_client = _FakeTrainClient([resp])
    host_server = InterceptionServer(InterceptionServerConfig(), requires_tunnel=False)
    host_server._client = lambda _cfg: fake_client  # type: ignore[method-assign]
    await host_server.start()

    backend = make_backend(SubprocessConfig(), name=f"test-hss-{tmp_path.name}")
    await backend.start()
    runtime = backend.bind()
    host_trace = _make_trace()
    host_session = _make_session(host_trace)
    gw_secret, _ = host_server.register(host_session)
    task = Task(TaskData(prompt="ping"))
    harness = NullHarness(NullHarnessConfig())

    handle = HarnessSessionHandle(runtime, f"test-{tmp_path.name}")
    try:
        local_url = await handle.start(
            gateway_url=host_server.base_url,
            gateway_token=gw_secret,
            box_secret="box-secret-daemon",
            workspace=runtime,
            workspace_auth={
                "sandbox_id": runtime.info.id,
                "gateway_url": "https://ws-gw.example",
                "user_ns": "u",
                "job_id": "j",
                "token": "ws-tok",
                "expires_at": (datetime.now(UTC) + timedelta(minutes=15)).isoformat(),
            },
            harness=harness,
            task=task,
            session=host_session,
            workers={},
        )
        assert local_url.startswith("http://127.0.0.1:")

        # Register a worker dynamically over the Unix control socket.
        await handle.register_worker("w1", ["echo", "hi"], {"K": "V"})

        # Send a real chat completion through the spawned daemon -> Host Gateway.
        async with httpx.AsyncClient() as http:
            r = await http.post(
                f"{local_url}/v1/chat/completions",
                headers={"Authorization": "Bearer box-secret-daemon"},
                json={
                    "model": "fake-model",
                    "messages": [{"role": "user", "content": "ping"}],
                },
            )
            assert r.status_code == 200
            assert r.json()["choices"][0]["message"]["content"] == "daemon-ok"

        # Host Trace received the turn with numpy tokens intact.
        assert host_trace.nodes[-1].message.content == "daemon-ok"
        assert host_trace.nodes[-1].token_ids.tolist() == [3, 4]

        # Quiesce -> configure (re-point) -> resume -> finalize over Unix control socket.
        q = await handle.quiesce()
        assert q["settled"] is True
        await handle.configure(
            gateway_url=host_server.base_url,
            gateway_token=gw_secret,
            abort_inflight=False,
        )
        await handle.resume()
        fin = await handle.finalize()
        assert fin["error"] is None
    finally:
        await handle.stop()
        await backend.stop()
        await host_server.stop()


async def test_gateway_judge_proxy_from_harness_session():
    """`Judge.complete()` inside `HarnessSessionServer` proxies through `/gateway/judge`
    without needing provider API keys inside the harness sandbox."""
    from verifiers.v1.configs.judge import JudgeConfig
    from verifiers.v1.judge import Judge

    seen_judge_calls: list[dict[str, Any]] = []

    async def fake_gateway_judge(request: web.Request) -> web.Response:
        body = await request.json()
        seen_judge_calls.append(body)
        return web.json_response(
            {
                "text": "BLOCK",
                "refusal": None,
                "finish_reason": "stop",
                "usage": {
                    "prompt_tokens": 5,
                    "completion_tokens": 1,
                    "total_tokens": 6,
                },
            },
            headers={"x-vf-interception": "1"},
        )

    gw_app = web.Application()
    gw_app.router.add_post("/gateway/judge", fake_gateway_judge)
    gw_runner = web.AppRunner(gw_app)
    await gw_runner.setup()
    gw_site = web.TCPSite(gw_runner, "127.0.0.1", 0)
    await gw_site.start()
    gw_port = gw_site._server.sockets[0].getsockname()[1]

    local_trace = _make_trace()
    local_session = _make_session(local_trace)
    gw_client = GatewayClient(f"http://127.0.0.1:{gw_port}", "gw-secret")
    server = HarnessSessionServer(
        local_session, box_secret="box-secret", gateway=gw_client
    )
    await server.start()
    try:
        # Calling Judge inside the server's context routes through /gateway/judge
        # without touching build_async_openai or reading any API key env var.
        judge = Judge(
            JudgeConfig(model="judge-model", api_key_var="NONEXISTENT_KEY_VAR")
        )
        result = await judge.complete("Check this response", trace=local_trace)
        assert result.text == "BLOCK"
        assert len(seen_judge_calls) == 1
        assert seen_judge_calls[0]["judge_config"]["model"] == "judge-model"
    finally:
        await server.stop()
        await gw_runner.cleanup()
