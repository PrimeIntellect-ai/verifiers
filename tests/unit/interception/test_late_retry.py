"""A reply the agent never received stays replayable until the agent moves past it.

The server commits a turn once inference returns. If the reply is lost on its way to the
agent, the agent's SDK retries the same request (`x-stainless-retry-count`). The retry
must get the committed reply back, however late it comes: a second inference would commit
a second turn under the same parent, and the lost reply would end its own branch."""

import asyncio
import contextlib
import json
import socket
from typing import Self

import httpx
import pytest
import uvicorn

import verifiers.v1 as vf
import verifiers.v1.interception.server as server_module
from verifiers.v1.clients import EvalClientConfig
from verifiers.v1.interception import InterceptionServer
from verifiers.v1.session import ModelContext, ModelRoute, RolloutSession


class ScriptedModel:
    """A chat-completions model that answers turn n with `a{n}`, counting requests per turn."""

    def __init__(self) -> None:
        self.requests: dict[int, int] = {}
        self.url = ""
        self._server: uvicorn.Server | None = None
        self._task: asyncio.Task[None] | None = None

    async def app(self, scope, receive, send) -> None:
        if scope["type"] != "http":
            return
        chunks = []
        while True:
            msg = await receive()
            chunks.append(msg.get("body", b""))
            if not msg.get("more_body", False):
                break
        body = json.loads(b"".join(chunks))
        turn = sum(1 for m in body["messages"] if m["role"] == "assistant") + 1
        self.requests[turn] = self.requests.get(turn, 0) + 1
        payload = json.dumps(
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
        ).encode()
        await send(
            {
                "type": "http.response.start",
                "status": 200,
                "headers": [
                    (b"content-type", b"application/json"),
                    (b"content-length", str(len(payload)).encode()),
                ],
            }
        )
        await send({"type": "http.response.body", "body": payload})

    async def __aenter__(self) -> Self:
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM, socket.IPPROTO_TCP)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]

        class _NoSignalServer(uvicorn.Server):
            @contextlib.contextmanager
            def capture_signals(self):
                yield

        server = _NoSignalServer(
            uvicorn.Config(
                self.app,
                host="127.0.0.1",
                port=port,
                access_log=False,
                log_level="critical",
                lifespan="off",
                interface="asgi3",
                http="h11",
            )
        )
        self._server = server
        self._task = asyncio.create_task(server.serve(sockets=[sock]))
        while not server.started and not self._task.done():
            await asyncio.sleep(0.005)
        self.url = f"http://127.0.0.1:{port}/v1"
        return self

    async def __aexit__(self, *exc) -> None:
        assert self._server is not None and self._task is not None
        self._server.should_exit = True
        await self._task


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


async def _rollout(retry_turn_2: bool, *, continue_after: bool):
    async with ScriptedModel() as model, InterceptionServer() as server:
        trace = vf.Trace(
            agent=vf.AgentInfo(config=vf.AgentConfig()),
            task=vf.TraceTask(type="Task", data=vf.TaskData(idx=0, prompt="x")),
        )
        session = RolloutSession(
            ModelRoute(
                ModelContext(
                    model="scripted", client=EvalClientConfig(base_url=model.url)
                )
            ),
            trace,
        )
        model_secret, state_secret = server.register(session)
        url = f"{server.base_url}/v1/chat/completions"

        async def send(turns: int, retry: int = 0) -> str:
            headers = {"Authorization": f"Bearer {model_secret}"}
            if retry:
                headers["x-stainless-retry-count"] = str(retry)
            body = {"model": "scripted", "messages": _messages(turns)}
            async with httpx.AsyncClient() as http:
                response = await http.post(url, json=body, headers=headers)
                assert response.status_code == 200, response.text
                return response.json()["choices"][0]["message"]["content"]

        assert await send(0) == "a1"
        await send(1)  # the agent never receives this reply
        if retry_turn_2:
            assert await send(1, retry=1) == "a2"
        if continue_after:
            assert await send(2) == "a3"
        cached = list(session.idempotent_requests.values())
        server.unregister(model_secret, state_secret)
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
