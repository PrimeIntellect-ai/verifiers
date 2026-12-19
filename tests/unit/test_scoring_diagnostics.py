"""Scoring records each command it runs, with its output, on the trace."""

from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import cast

import pytest

import verifiers.v1 as vf
from verifiers.v1 import grading
from verifiers.v1.configs.retries import RetryConfig
from verifiers.v1.grading import (
    MAX_SCORING_OUTPUT_CHARS,
    grade_task,
    score_shared,
    scoring_transaction,
)
from verifiers.v1.runtimes.base import ProgramResult, RuntimeBackend
from verifiers.v1.runtimes.runtime import Runtime


class Backend:
    SUPPORTS_USER_SWITCHING = False
    network_restricted = False
    config = vf.DockerConfig()

    async def run(self, runtime, argv, env):
        if argv[0] == "boom":
            raise ConnectionError("box gone")
        if argv[0] == "env":
            return ProgramResult(0, runtime.env.get("TOKEN", ""), "")
        if argv[0] == "flood":
            return ProgramResult(1, "x" * (MAX_SCORING_OUTPUT_CHARS + 1) + "end", "")
        return ProgramResult(0, "ok", "warn")

    async def prepare_setup(self):
        pass


class ScriptedTask(vf.Task):
    commands: tuple[list[str], ...] = ()

    async def score(self, trace, runtime=None, deployment=None):
        for argv in self.commands:
            await runtime.run(argv, {})
        await runtime.with_env({"TOKEN": "secret"}).run(["env"], {})


def make(commands):
    task = ScriptedTask(vf.TaskData(prompt=""))
    task.commands = tuple(commands)
    trace = vf.Trace(
        agent=vf.AgentInfo(config=vf.AgentConfig()),
        task=vf.TraceTask(type="Task", data=task.data),
    )
    return task, trace


def runs(trace):
    return trace.info["scoring_diagnostics"]["runs"]


async def test_shared_scoring_records_commands_output_and_derived_views():
    task, trace = make([["pytest", "-q"], ["flood"]])

    async def on_score(trace, runtime):
        await runtime.run(["on-score"], {})

    runtime = Runtime(cast(RuntimeBackend, Backend()))
    await score_shared(
        task,
        trace,
        runtime,
        vf.DockerConfig(),
        vf.ScoringConfig(),
        None,
        on_score=on_score,
    )
    pytest_run, flood, env, after = runs(trace)
    assert {k: v for k, v in pytest_run.items() if k != "duration_s"} == {
        "command": ["pytest", "-q"],
        "exit_code": 0,
        "stdout": "ok",
        "stderr": "warn",
        "stdout_truncated": False,
        "stderr_truncated": False,
    }
    assert isinstance(pytest_run["duration_s"], float)
    assert flood["exit_code"] == 1 and flood["stdout_truncated"]
    assert len(flood["stdout"]) == MAX_SCORING_OUTPUT_CHARS
    assert flood["stdout"].endswith("end")
    assert env["stdout"] == "secret"
    assert after["command"] == ["on-score"]


async def test_failed_shared_scoring_keeps_the_failing_command():
    task, trace = make([["pytest"], ["boom"]])
    runtime = Runtime(cast(RuntimeBackend, Backend()))
    with pytest.raises(ConnectionError), scoring_transaction(trace):
        await score_shared(
            task, trace, runtime, vf.DockerConfig(), vf.ScoringConfig(), None
        )
    ok, failed = runs(trace)
    assert ok["exit_code"] == 0
    assert failed["exit_code"] is None and "stdout" not in failed
    assert failed["error"] == {"type": "ConnectionError", "message": "box gone"}


async def test_isolated_grading_keeps_runs_of_failed_attempts(monkeypatch):
    monkeypatch.setattr(grading, "backoff", lambda attempt: 0)
    task, trace = make([])
    attempts = []

    class FlakyTask(ScriptedTask):
        async def score(self, trace, runtime=None, deployment=None):
            await runtime.run(["attempt", str(len(attempts))], {})
            attempts.append(None)
            if len(attempts) == 1:
                raise RuntimeError("flaky grader")

    task = FlakyTask(task.data)

    class Deployment:
        async def prepare_verifier(self):
            pass

        @asynccontextmanager
        async def verifier(self, config, env):
            yield Runtime(cast(RuntimeBackend, Backend()))

    await grade_task(
        task,
        trace,
        vf.SubprocessConfig(),
        SimpleNamespace(scoring=None, setup=None),
        vf.ScoringConfig(retries=RetryConfig(max_retries=1)),
        Deployment(),
        staged=True,
    )
    assert [run["command"] for run in runs(trace)] == [
        ["attempt", "0"],
        ["attempt", "1"],
    ]


async def test_harbor_keeps_every_verifier_score(tmp_path):
    pytest.importorskip("harbor")
    from verifiers.v1.tasksets.harbor.taskset import (
        HarborConfig,
        HarborTask,
        parse_task,
    )

    (tmp_path / "instruction.md").write_text("Do nothing.")
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test.sh").write_text("true\n")
    (tmp_path / "task.toml").write_text(
        'version = "1.0"\n[environment]\ndocker_image = "python:3.11-slim"\n'
    )
    config = HarborConfig()
    task = HarborTask(parse_task(tmp_path, 0, config), config.task)

    class RewardBackend(Backend):
        async def read(self, runtime, path, max_bytes=None):
            return b'{"reward": 0.5, "test_a": 1.0, "test_b": 0.0}'

    _, trace = make([])
    runtime = Runtime(cast(RuntimeBackend, RewardBackend()))
    assert await task.run_verifier(runtime, trace) == {"reward": 0.5}
    assert trace.info["scoring_diagnostics"]["harbor"] == {
        "scores": {"reward": 0.5, "test_a": 1.0, "test_b": 0.0}
    }


async def test_scoring_max_output_chars_default_and_configurable():
    from verifiers.v1.grading import scoring_session

    assert vf.ScoringConfig().max_output_chars >= 1024 * 1024
    _, trace = make([])
    runtime = Runtime(cast(RuntimeBackend, Backend()))
    policy = vf.ScoringConfig(max_output_chars=2)
    async with scoring_session(trace, runtime, policy) as scoring_runtime:
        await scoring_runtime.run(["pytest"], {})
    run = trace.info["scoring_diagnostics"]["runs"][0]
    assert run["stdout"] == "ok" and run["stdout_truncated"] is False
    assert run["stderr"] == "rn" and run["stderr_truncated"] is True
