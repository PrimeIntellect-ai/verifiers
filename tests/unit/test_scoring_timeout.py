"""A scoring deadline that expires fails the rollout, with or without `on_score`."""

import asyncio
import shutil
import subprocess

import pytest

import verifiers.v1 as vf
from verifiers.v1.configs.agent import TimeoutConfig


class EchoHarness(vf.Harness):
    """Runs one command instead of a model, so the rollout reaches scoring."""

    NEEDS_CONTAINER = False

    async def launch(self, ctx, trace, runtime, endpoint, secret, mcp_urls, data):
        return await runtime.run(["python3", "-c", "print('done')"], {})


class SlowGrader(vf.Task):
    @vf.reward
    async def solved(self, trace) -> float:
        await asyncio.sleep(60)
        return 1.0


def docker_available() -> bool:
    return (
        shutil.which("docker") is not None
        and subprocess.run(
            ["docker", "info"], capture_output=True, check=False
        ).returncode
        == 0
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("runtime", "mode", "deadline"),
    [
        (vf.SubprocessConfig(), "shared", 0.5),
        (vf.DockerConfig(image="python:3.11-slim"), "isolated", 15),
    ],
    ids=["shared-subprocess", "isolated-docker"],
)
async def test_scoring_timeout_fails_the_rollout(runtime, mode, deadline) -> None:
    if runtime.type == "docker" and not docker_available():
        pytest.skip("needs a reachable Docker daemon")
    agent = vf.Agent(
        vf.AgentConfig(
            model="unused",
            runtime=runtime,
            timeout=TimeoutConfig(scoring=deadline),
            scoring=vf.ScoringConfig(mode=mode),
        )
    )
    agent.harness = EchoHarness(vf.HarnessConfig())

    trace = await agent.run(SlowGrader(vf.TaskData(idx=0, prompt="go")))

    assert trace.is_timeout and trace.stop_condition == "scoring_timeout"
    assert not trace.ok
    assert [e.type for e in trace.errors] == ["TaskError"]
