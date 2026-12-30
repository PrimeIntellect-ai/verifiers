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


class SlowStaging(vf.Task):
    """A verifier whose staging outlasts its setup limit."""

    async def stage_verifier(self, trace, runtime) -> None:
        await asyncio.sleep(60)

    @vf.reward
    async def solved(self, trace) -> float:
        return 1.0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("setup", "scoring", "scoring_timeout"),
    [(5, None, False), (30, 5, True)],
    ids=["setup-limit-first", "scoring-deadline-first"],
)
async def test_verifier_setup_timeout_is_not_a_scoring_timeout(
    setup, scoring, scoring_timeout
) -> None:
    if not docker_available():
        pytest.skip("needs a reachable Docker daemon")
    agent = vf.Agent(
        vf.AgentConfig(
            model="unused",
            runtime=vf.DockerConfig(image="python:3.11-slim"),
            timeout=TimeoutConfig(setup=setup, scoring=scoring),
            scoring=vf.ScoringConfig(
                mode="isolated", retries=vf.RetryConfig(max_retries=0)
            ),
        )
    )
    agent.harness = EchoHarness(vf.HarnessConfig())

    trace = await agent.run(SlowStaging(vf.TaskData(idx=0, prompt="go")))

    assert not trace.ok
    assert (trace.stop_condition == "scoring_timeout") is scoring_timeout
    assert [e.message for e in trace.errors] == [
        "verification exceeded its scoring deadline"
        if scoring_timeout
        else "verifier setup exceeded its timeout"
    ]
