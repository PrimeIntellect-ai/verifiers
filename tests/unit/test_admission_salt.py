"""Forwarding of engine admission_version and per-session cache_salt retention."""

from collections.abc import Mapping
from typing import Any

import aiohttp
import numpy as np
import pytest

import verifiers.v1 as vf
from verifiers.v1.clients import Client, TrainClientConfig
from verifiers.v1.clients.train import response_from_generate
from verifiers.v1.configs.sampling import SamplingConfig
from verifiers.v1.dialects import Dialect
from verifiers.v1.graph import PendingTurn
from verifiers.v1.interception import InterceptionServer
from verifiers.v1.session import ModelContext, ModelRoute, RolloutSession
from verifiers.v1.types import (
    AssistantMessage,
    Response,
    SamplerSupport,
    TurnTokens,
    Usage,
)


def _stub_config() -> TrainClientConfig:
    return TrainClientConfig(base_url="http://stub-salt:8000/v1")


class _ScriptedSaltClient(Client):
    """Fake upstream client that records received cache_salt and returns scripted metadata."""

    def __init__(self, turns: list[tuple[str | None, str | None]]) -> None:
        self._turns = iter(turns)
        self.received_salts: list[str | None] = []
        self.session_ids: list[str | None] = []
        self.turn_num = 0

    async def get_response(
        self,
        dialect: Dialect,
        body: dict,
        sampling: SamplingConfig,
        session_id: str | None = None,
        turn: PendingTurn | None = None,
        headers: Mapping[str, str] | None = None,
    ) -> Response:
        self.turn_num += 1
        self.received_salts.append(getattr(sampling, "cache_salt", None))
        self.session_ids.append(session_id)
        admission_version, returned_salt = next(self._turns)
        content = f"a{self.turn_num}"
        response = Response(
            id=f"chatcmpl-{self.turn_num}",
            created=0,
            model=body.get("model", "stub"),
            message=AssistantMessage(content=content),
            finish_reason="stop",
            usage=Usage(prompt_tokens=2, completion_tokens=1),
            tokens=TurnTokens.model_construct(
                prompt_ids=np.array([1, 2], dtype=np.int32),
                completion_ids=np.array([3], dtype=np.int32),
                completion_logprobs=np.array([-0.1], dtype=np.float32),
                admission_version=admission_version,
                cache_salt=returned_salt,
            ),
            raw={
                "id": f"chatcmpl-{self.turn_num}",
                "object": "chat.completion",
                "created": 0,
                "model": body.get("model", "stub"),
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": content},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 2,
                    "completion_tokens": 1,
                    "total_tokens": 3,
                },
            },
        )
        return response

    async def close(self) -> None:
        return None


def test_response_from_generate_forwards_admission_version_and_cache_salt():
    result: dict[str, Any] = {
        "request_id": "req-1",
        "prompt_ids": [1, 2],
        "completion_ids": [3, 4],
        "completion_logprobs": np.array([-0.1, -0.2], dtype=np.float32),
        "content": "hello",
        "reasoning_content": None,
        "tool_calls": [],
        "finish_reason": "stop",
        "usage": {"prompt_tokens": 2, "completion_tokens": 2, "total_tokens": 4},
        "admission_version": "1:5",
        "cache_salt": "boot-a:1:5",
    }
    response = response_from_generate(result, "test-model", None, None)
    assert response.tokens is not None
    assert response.tokens.admission_version == "1:5"
    assert response.tokens.cache_salt == "boot-a:1:5"
    # Transient carriers stay excluded from serialized Response/TurnTokens JSON.
    dumped = response.model_dump()
    assert "admission_version" not in dumped["tokens"]
    assert "cache_salt" not in dumped["tokens"]


def _messages(turns: int) -> list[dict[str, str]]:
    messages: list[dict[str, str]] = []
    for n in range(1, turns + 1):
        messages.append({"role": "user", "content": f"u{n}"})
        messages.append({"role": "assistant", "content": f"a{n}"})
    messages.append({"role": "user", "content": f"u{turns + 1}"})
    return messages


@pytest.mark.asyncio
async def test_session_retains_cache_salt_updates_on_move_and_commits_admission_version():
    # Turn 1: engine A assigns boot-a:1:3.
    # Turn 2: engine A keeps boot-a:1:3 while serving 1:4.
    # Turn 3: move to engine B; engine B replaces foreign boot-a salt with boot-b:1:5.
    # Turn 4: worker sends boot-b:1:5 to engine B.
    stub = _ScriptedSaltClient(
        [
            ("1:3", "boot-a:1:3"),
            ("1:4", "boot-a:1:3"),
            ("1:5", "boot-b:1:5"),
            ("1:5", "boot-b:1:5"),
        ]
    )
    async with InterceptionServer() as server:
        config = _stub_config()
        server.clients[config.model_dump_json()] = stub
        trace = vf.Trace(
            agent=vf.AgentInfo(config=vf.AgentConfig()),
            task=vf.TraceTask(type="Task", data=vf.TaskData(idx=0, prompt="x")),
        )
        session = RolloutSession(
            ModelRoute(ModelContext(model="stub", client=config)),
            trace,
        )
        model_secret, _ = server.register(session)
        url = f"{server.base_url}/v1/chat/completions"
        headers = {"Authorization": f"Bearer {model_secret}"}
        async with aiohttp.ClientSession() as http:
            for turn_idx in range(4):
                body = {"model": "stub", "messages": _messages(turn_idx)}
                async with http.post(url, json=body, headers=headers) as resp:
                    assert resp.status == 200, await resp.text()
                    data = await resp.json()
                    assert (
                        data["choices"][0]["message"]["content"] == f"a{turn_idx + 1}"
                    )

        assert stub.received_salts == [None, "boot-a:1:3", "boot-a:1:3", "boot-b:1:5"]
        assert session.cache_salts[trace.id] == "boot-b:1:5"

        # Checkpoint and restore preserve retained cache_salts.
        ckpt = session.checkpoint()
        restored = RolloutSession(
            ModelRoute(ModelContext(model="stub", client=config)),
            trace,
        )
        restored.restore(ckpt)
        assert restored.cache_salts == {trace.id: "boot-b:1:5"}

        sampled_nodes = [node for node in trace.nodes if node.sampled]
        assert [node.admission_version for node in sampled_nodes] == [
            "1:3",
            "1:4",
            "1:5",
            "1:5",
        ]


@pytest.mark.asyncio
async def test_session_preserves_explicit_caller_cache_salt():
    stub = _ScriptedSaltClient(
        [
            ("1:3", "explicit-salt"),
            ("1:4", "explicit-salt"),
        ]
    )
    async with InterceptionServer() as server:
        config = _stub_config()
        server.clients[config.model_dump_json()] = stub
        trace = vf.Trace(
            agent=vf.AgentInfo(config=vf.AgentConfig()),
            task=vf.TraceTask(type="Task", data=vf.TaskData(idx=0, prompt="x")),
        )
        session = RolloutSession(
            ModelRoute(
                ModelContext(
                    model="stub",
                    client=config,
                    sampling=SamplingConfig(cache_salt="explicit-salt"),
                )
            ),
            trace,
        )
        model_secret, _ = server.register(session)
        url = f"{server.base_url}/v1/chat/completions"
        headers = {"Authorization": f"Bearer {model_secret}"}
        async with aiohttp.ClientSession() as http:
            for turn_idx in range(2):
                body = {"model": "stub", "messages": _messages(turn_idx)}
                async with http.post(url, json=body, headers=headers) as resp:
                    assert resp.status == 200, await resp.text()

        assert stub.received_salts == ["explicit-salt", "explicit-salt"]
        assert session.cache_salts == {}


@pytest.mark.asyncio
async def test_rejected_commit_does_not_retain_cache_salt_for_retry():
    """A turn rejected at commit must not leave its salt in session.cache_salts."""

    class _RejectThenInstallClient(Client):
        def __init__(self) -> None:
            self.version = "1:3"
            self.received_salts: list[str | None] = []
            self.attempts = 0

        async def get_response(
            self,
            dialect: Dialect,
            body: dict,
            sampling: SamplingConfig,
            session_id: str | None = None,
            turn: PendingTurn | None = None,
            headers: Mapping[str, str] | None = None,
        ) -> Response:
            self.attempts += 1
            self.received_salts.append(getattr(sampling, "cache_salt", None))
            # First attempt returns a response that fails commit validation (mismatched sampler_support).
            bad_support = (
                SamplerSupport(
                    ids=np.array([3], dtype=np.int32),
                    counts=np.array([1, 1], dtype=np.int32),
                    replayed=np.array([True, True], dtype=np.bool_),
                )
                if self.attempts == 1
                else None
            )
            salt = f"engine-b:{self.version}"
            content = f"a{self.attempts}"
            return Response(
                id=f"chatcmpl-{self.attempts}",
                created=0,
                model=body.get("model", "stub"),
                message=AssistantMessage(content=content),
                finish_reason="stop",
                usage=Usage(prompt_tokens=2, completion_tokens=1),
                tokens=TurnTokens.model_construct(
                    prompt_ids=np.array([1, 2], dtype=np.int32),
                    completion_ids=np.array([3], dtype=np.int32),
                    completion_logprobs=np.array([-0.1], dtype=np.float32),
                    sampler_support=bad_support,
                    admission_version=self.version,
                    cache_salt=salt,
                ),
                raw={
                    "id": f"chatcmpl-{self.attempts}",
                    "object": "chat.completion",
                    "created": 0,
                    "model": body.get("model", "stub"),
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": content},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {
                        "prompt_tokens": 2,
                        "completion_tokens": 1,
                        "total_tokens": 3,
                    },
                },
            )

        async def close(self) -> None:
            return None

    stub = _RejectThenInstallClient()
    async with InterceptionServer() as server:
        config = _stub_config()
        server.clients[config.model_dump_json()] = stub
        trace = vf.Trace(
            agent=vf.AgentInfo(config=vf.AgentConfig()),
            task=vf.TraceTask(type="Task", data=vf.TaskData(idx=0, prompt="x")),
        )
        session = RolloutSession(
            ModelRoute(ModelContext(model="stub", client=config)),
            trace,
        )
        model_secret, _ = server.register(session)
        url = f"{server.base_url}/v1/chat/completions"
        headers = {"Authorization": f"Bearer {model_secret}"}
        first_body = {"model": "stub", "messages": [{"role": "user", "content": "u1"}]}

        async with aiohttp.ClientSession() as http:
            # First attempt returns salt engine-b:1:3, then fails commit validation with 502.
            async with http.post(url, json=first_body, headers=headers) as resp:
                assert resp.status == 502
            assert session.cache_salts == {}
            assert [node for node in trace.nodes if node.sampled] == []

            # Engine installs version 1:4 before the SDK retries turn 1.
            stub.version = "1:4"
            retry_headers = {**headers, "x-stainless-retry-count": "1"}
            async with http.post(url, json=first_body, headers=retry_headers) as resp:
                assert resp.status == 200, await resp.text()
                reply1 = (await resp.json())["choices"][0]["message"]["content"]

            # Turn 2 sends the committed retry's salt, not the rejected attempt's salt.
            second_body = {
                "model": "stub",
                "messages": [
                    {"role": "user", "content": "u1"},
                    {"role": "assistant", "content": reply1},
                    {"role": "user", "content": "u2"},
                ],
            }
            async with http.post(url, json=second_body, headers=headers) as resp:
                assert resp.status == 200, await resp.text()

        assert stub.received_salts == [None, None, "engine-b:1:4"]
        assert session.cache_salts == {trace.id: "engine-b:1:4"}
        sampled_nodes = [node for node in trace.nodes if node.sampled]
        assert [node.admission_version for node in sampled_nodes] == ["1:4", "1:4"]
