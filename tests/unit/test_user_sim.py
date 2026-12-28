"""The `user-sim` env's relay: when the modeled user ends the conversation."""

from contextlib import asynccontextmanager
from types import SimpleNamespace

import pytest

import verifiers.v1 as vf
from verifiers.v1.envs.user_sim import UserSimEnv, UserSimEnvConfig


class ScriptedAgent:
    """Answers each turn with the next scripted reply and records what it was sent."""

    def __init__(self, *replies: str) -> None:
        self.replies = list(replies)
        self.received: list[str] = []

    @asynccontextmanager
    async def interaction(self, task):
        yield self

    async def turn(self, message: str):
        self.received.append(message)
        return SimpleNamespace(last_reply=self.replies.pop(0), terminated=False)


@pytest.mark.parametrize(
    "closing",
    ["###DONE###", " ###DONE###\n", "Thanks, that's all! ###DONE###", "**###DONE###**"],
)
async def test_done_marker_ends_the_conversation(closing):
    # A modeled user often signs off in the same message as the marker. Relaying that
    # message would make the assistant answer again, after its real final reply.
    user = ScriptedAgent("What is 6 * 7?", closing)
    assistant = ScriptedAgent("42")
    env = UserSimEnv.__new__(UserSimEnv)
    env.config = UserSimEnvConfig()
    task = vf.Task(vf.TaskData(idx=0, prompt="Find out what 6 * 7 is."))
    await env.run(task, SimpleNamespace(user=user, assistant=assistant))
    assert assistant.received == ["What is 6 * 7?"]
