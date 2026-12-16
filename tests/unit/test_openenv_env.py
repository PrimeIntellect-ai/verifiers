"""`OpenEnvEnv.run` against a fake OpenEnv server and a scripted player, so the
handling of the model's replies is checked without a model or a Space."""

from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import Self

import httpx
import openenv
import pytest

from verifiers.v1.tasksets import OpenEnvEnv
from verifiers.v1.utils.loaders import resolve_env_config

ALL_OPTIONAL = {
    "title": "ToolAction",
    "properties": {"tool_name": {"type": "string"}, "answer": {"type": "string"}},
    "required": [],
}
TWO_REQUIRED = ALL_OPTIONAL | {"required": ["tool_name", "answer"]}


class FakeClient:
    """An OpenEnv server that never finishes and records each action stepped."""

    _base_url = "ws://openenv.test"

    def __init__(self) -> None:
        self.actions: list[dict] = []

    @classmethod
    async def from_env(cls, *args, **kwargs) -> "FakeClient":
        return CLIENT

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *exc) -> None:
        return None

    async def reset(self, **kwargs):
        return SimpleNamespace(observation={"text": "start"}, reward=None, done=False)

    async def step(self, action: dict):
        self.actions.append(action)
        return SimpleNamespace(observation={"text": "next"}, reward=1.0, done=False)


CLIENT = FakeClient()


def schema_server(action_schema: dict) -> type:
    class SchemaServer:
        def __init__(self, **kwargs) -> None:
            pass

        async def __aenter__(self) -> Self:
            return self

        async def __aexit__(self, *exc) -> None:
            return None

        async def get(self, url: str) -> httpx.Response:
            request = httpx.Request("GET", url)
            return httpx.Response(200, json={"action": action_schema}, request=request)

    return SchemaServer


class ScriptedPlayer:
    """A player whose every turn replies with the same text."""

    def __init__(self, reply: str, trace) -> None:
        self.reply = reply
        self.trace = trace

    @asynccontextmanager
    async def interaction(self, task):
        yield self

    async def turn(self, message: str):
        return SimpleNamespace(terminated=False, last_reply=self.reply)


@pytest.mark.parametrize("action_schema", [ALL_OPTIONAL, TWO_REQUIRED])
@pytest.mark.parametrize("reply", ["Let me look up the customer first.", "[1, 2]"])
async def test_a_reply_that_is_no_action_is_a_format_violation(
    monkeypatch, make_trace, action_schema, reply
):
    """A reply that cannot be read as an action of this schema ends the trace as a
    format violation, so the scoring config's penalty applies, instead of failing
    the whole episode with an error."""
    CLIENT.actions.clear()
    monkeypatch.setattr(openenv, "GenericEnvClient", FakeClient)
    monkeypatch.setattr(httpx, "AsyncClient", schema_server(action_schema))
    config = resolve_env_config(
        {"id": "openenv-wordle", "taskset": {"id": "openenv-wordle"}}
    )
    env = OpenEnvEnv(config)
    task = next(iter(env.taskset.load()))
    player = ScriptedPlayer(reply, make_trace())

    await env.run(task, SimpleNamespace(player=player))

    assert player.trace.stop_condition == "format_violation"
    assert player.trace.is_format_violation
    assert CLIENT.actions == []
