"""A reply the agent never received stays replayable until the agent moves past it.

The server commits a turn once inference returns. If the reply is lost on its way to the
agent, the agent's SDK retries the same request (`x-stainless-retry-count`). The retry
must get the committed reply back, however late it comes: a second inference would commit
a second turn under the same parent, and the lost reply would end its own branch."""

import asyncio
from typing import Self
from unittest.mock import AsyncMock

import aiohttp
import pytest
from aiohttp import web

import verifiers.v1 as vf
import verifiers.v1.interception.server as server_module
from verifiers.v1.clients import EvalClientConfig
from verifiers.v1.interception import InterceptionServer
from verifiers.v1.interception.harness_session import (
    GatewayClient,
    HarnessSessionServer,
)
from verifiers.v1.session import ModelContext, ModelRoute, RolloutSession
from verifiers.v1.types import Response


class ScriptedModel:
    """A chat-completions model that answers turn n with `a{n}`, counting requests per turn."""

    def __init__(self) -> None:
        self.requests: dict[int, int] = {}
        self.url = ""
        self.runner: web.AppRunner | None = None

    async def answer(self, request: web.Request) -> web.Response:
        body = await request.json()
        turn = sum(1 for m in body["messages"] if m["role"] == "assistant") + 1
        self.requests[turn] = self.requests.get(turn, 0) + 1
        return web.json_response(
            {
                "id": f"chatcmpl-{turn}-{self.requests[turn]}",
                "object": "chat.completion",
                "created": 0,
                "model": body.get("model", "scripted"),
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": f"a{turn}"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 1,
                    "completion_tokens": 1,
                    "total_tokens": 2,
                },
            }
        )

    async def __aenter__(self) -> Self:
        app = web.Application()
        app.router.add_post("/{tail:.*}", self.answer)
        self.runner = web.AppRunner(app)
        await self.runner.setup()
        site = web.TCPSite(self.runner, "127.0.0.1", 0)
        await site.start()
        self.url = f"http://127.0.0.1:{site._server.sockets[0].getsockname()[1]}/v1"
        return self

    async def __aexit__(self, *exc) -> None:
        assert self.runner is not None
        await self.runner.cleanup()


def _messages(turns: int) -> list[dict]:
    """The prompt of turn `turns + 1`: u1, a1, u2, a2, ..., u{turns + 1}."""
    messages = []
    for n in range(1, turns + 1):
        messages += [
            {"role": "user", "content": f"u{n}"},
            {"role": "assistant", "content": f"a{n}"},
        ]
    return [*messages, {"role": "user", "content": f"u{turns + 1}"}]


@pytest.fixture
def expired(monkeypatch):
    """Every completed reply is past the cache's lifetime, as a retry that comes after a
    long client timeout sees it."""
    monkeypatch.setattr(server_module, "IDEMPOTENCY_CACHE_TTL_SECONDS", 0)


def _session(url: str) -> RolloutSession:
    trace = vf.Trace(
        agent=vf.AgentInfo(config=vf.AgentConfig()),
        task=vf.TraceTask(type="Task", data=vf.TaskData(idx=0, prompt="x")),
    )
    ctx = ModelContext(model="scripted", client=EvalClientConfig(base_url=url))
    return RolloutSession(ModelRoute(ctx), trace)


@pytest.fixture
async def gateway(tmp_path, unused_tcp_port):
    async with (
        ScriptedModel() as model,
        InterceptionServer() as host,
        aiohttp.ClientSession() as http,
    ):
        evaluator, harness = _session(model.url), _session("http://127.0.0.1:9/v1")
        evaluator.workspace_auth_provider = AsyncMock()
        slot = host.register(evaluator)
        sock = str(tmp_path / "control.sock")
        server = HarnessSessionServer(
            harness,
            box_secret="box",
            gateway=GatewayClient(host.base_url, slot.model_secret),
            control_socket_path=sock,
            upstreams={},
        )
        await server.start(unused_tcp_port)

        async def send(messages, **headers):
            return await http.post(
                f"http://127.0.0.1:{unused_tcp_port}/v1/chat/completions",
                json={"model": "scripted", "messages": messages},
                headers={"Authorization": "Bearer box", **headers},
            )

        try:
            async with aiohttp.ClientSession(
                connector=aiohttp.UnixConnector(path=sock)
            ) as ctrl:
                yield evaluator, harness, send, ctrl
        finally:
            evaluator.resume()
            harness.resume()
            await server.stop()
            host.unregister(slot)


async def test_split_session_distinguishes_repeated_prompts_from_retries(gateway):
    evaluator, harness, send, _ = gateway
    prompt = _messages(0)
    first = await send(prompt)
    second = await send(prompt)
    assert await first.json() != await second.json()
    retry = await send(prompt, **{"x-stainless-retry-count": "1"})
    assert await retry.json() == await second.json()
    keyed = {"Idempotency-Key": "next"}
    a, b = await asyncio.gather(
        send(_messages(1), **keyed), send(_messages(1), **keyed)
    )
    assert await a.json() == await b.json()
    assert (await send(prompt, **keyed)).status == 400
    assert len(evaluator.trace.calls) == len(harness.trace.calls) == 3


@pytest.mark.parametrize("stop", [False, True])
async def test_prepared_user_rewrite_follows_its_node_once(gateway, stop, monkeypatch):
    evaluator, harness, send, ctrl = gateway

    def edit(request: vf.Request):
        request.messages[-1].content += " edited"
        return request

    def done(request: vf.Request):
        return True

    harness.request_interceptors.append(edit)
    if stop:
        harness.request_stops.append(done)
    response = await ctrl.post(
        "http://localhost/prepare_users", json={"messages": _messages(0)}
    )
    prompt = (await response.json())["messages"]
    assert prompt[0]["content"] == "u1 edited"
    headers = {"Idempotency-Key": "turn"}
    assert (await send(prompt, **headers)).status == (400 if stop else 200)
    if stop:
        assert evaluator.trace.stop_condition == "done", evaluator.aborted
    else:
        assert (await send(prompt, **headers)).status == 200
        # The next turn carries the prior outcome, even across a disconnect.
        messages = [*prompt, *_messages(1)[1:]]
        with monkeypatch.context() as patch:
            post = AsyncMock(side_effect=asyncio.CancelledError)
            patch.setattr(GatewayClient, "post_json", post)
            with pytest.raises(aiohttp.ServerDisconnectedError):
                await send(messages)
            assert post.await_args.args[1]["prev_outcomes"]
        assert (await send(messages)).status == 200
    (record,) = evaluator.trace.request_rewrites
    assert record.handler == "edit" and record.node == 0
    assert evaluator.trace.nodes[record.node].message.content == "u1 edited"


async def test_concurrent_hooks_keep_their_trace_nodes(gateway):
    evaluator, harness, send, _ = gateway
    started, finish = asyncio.Event(), asyncio.Event()

    def edit(request: vf.Request):
        message = request.messages[-1]
        message.content += " edited"
        return request, {"text": message.content}

    async def rewrite(response: Response):
        if not started.is_set():
            started.set()
            await finish.wait()
            response.message.content = "first reply"
        else:
            response.message.content = "second reply"
        return response, {"text": response.message.content}

    harness.request_interceptors.append(edit)
    harness.response_interceptors.append(rewrite)
    async with asyncio.timeout(5):
        first = asyncio.create_task(send([{"role": "user", "content": "first"}]))
        await started.wait()
        try:
            assert (await send([{"role": "user", "content": "second"}])).status == 200
        finally:
            finish.set()
        assert (await first).status == 200
        # The evaluator committed first then second. The daemon did the reverse.
        assert (await send(_messages(0))).status == 200

    trace = evaluator.trace
    assert len(trace.request_rewrites) == len(trace.response_rewrites) == 2
    for record in [*trace.request_rewrites, *trace.response_rewrites]:
        assert trace.nodes[record.node].message.content == record.info["text"]


async def test_split_stop_can_quiesce_while_the_gateway_is_held(gateway):
    evaluator, harness, send, ctrl = gateway
    waiting = asyncio.Event()

    def rewrite(response: Response):
        response.message.content = "rewritten"
        return response

    def stop(response: Response):
        evaluator.hold()
        waiting.set()
        return True

    harness.response_interceptors.append(rewrite)
    assert (await send(_messages(0))).status == 200
    harness.response_stops.append(stop)
    messages = _messages(1)
    messages[1]["content"] = "rewritten"
    async with asyncio.timeout(5):
        pending = asyncio.create_task(send(messages))
        await waiting.wait()
        paused = await ctrl.post("http://localhost/quiesce")
        assert (await paused.json())["settled"] and not pending.done()
        assert len(evaluator.trace.nodes) == len(harness.trace.nodes) == 4
        assert evaluator.trace.num_branches == 1
        evaluator.resume()
        await ctrl.post("http://localhost/resume", json={})
        assert (await pending).status == 400
        assert evaluator.trace.stop_condition == "stop"


async def test_retried_score_leaves_the_agent_trace_closed():
    async with ScriptedModel() as model, InterceptionServer() as server:
        session = _session(model.url)
        session.judge_only = True
        trace = session.trace
        trace.stop("finished")
        async with (
            server.acquire(session) as slot,
            aiohttp.ClientSession(
                headers={
                    "Authorization": f"Bearer {slot.model_secret}",
                    "Idempotency-Key": "grade",
                }
            ) as http,
        ):
            for _ in range(2):
                async with http.post(
                    f"{server.base_url}/v1/chat/completions",
                    json={"model": "scripted", "messages": _messages(0)},
                ) as reply:
                    assert reply.status == 200
            async with http.post(f"{server.base_url}/tool", json={}) as reply:
                assert reply.status == 401
        assert model.requests == {1: 1}
        assert (
            trace.stop_condition == "finished" and not trace.nodes and not trace.calls
        )
        assert len(trace.info["judge_calls"]) == len(trace.extra_usage) == 1


async def _rollout(retry_turn_2: bool, *, continue_after: bool):
    async with ScriptedModel() as model, InterceptionServer() as server:
        session = _session(model.url)
        trace = session.trace
        slot = server.register(session)
        url = f"{server.base_url}/v1/chat/completions"

        async def send(turns: int, retry: int = 0) -> str:
            headers = {"Authorization": f"Bearer {slot.model_secret}"}
            if retry:
                headers["x-stainless-retry-count"] = str(retry)
            body = {"model": "scripted", "messages": _messages(turns)}
            async with (
                aiohttp.ClientSession() as http,
                http.post(url, json=body, headers=headers) as response,
            ):
                assert response.status == 200, await response.text()
                return (await response.json())["choices"][0]["message"]["content"]

        assert await send(0) == "a1"
        await send(1)  # the agent never receives this reply
        if retry_turn_2:
            assert await send(1, retry=1) == "a2"
        if continue_after:
            assert await send(2) == "a3"
        cached = list(session.idempotent_requests.values())
        server.unregister(slot)
        return trace, model.requests, cached


@pytest.mark.parametrize("continue_after", [True, False])
async def test_a_late_retry_replays_the_lost_reply(expired, continue_after):
    trace, requests, _ = await _rollout(True, continue_after=continue_after)

    assert requests[2] == 1  # the retry reached no model
    assert trace.num_branches == 1
    assert trace.num_turns == (3 if continue_after else 2)
    assert [m.content for m in trace.messages if m.role == "assistant"] == (
        ["a1", "a2", "a3"] if continue_after else ["a1", "a2"]
    )


async def test_a_consumed_reply_leaves_the_cache(expired):
    """Once a later turn builds on a reply, its retry cannot come any more: the cache's
    lifetime applies to it again."""
    trace, _, cached = await _rollout(False, continue_after=True)

    assert {request.node for request in cached} == {
        len(trace.nodes) - 1
    }  # only the last turn's reply


async def test_a_prompt_retry_replays_the_lost_reply():
    trace, requests, _ = await _rollout(True, continue_after=True)

    assert requests[2] == 1
    assert trace.num_branches == 1
