"""Scoring's declared network: how agent and task policies combine, how it combines with
the runtime's own rules (in `grade_submission`, the agent's), and what the runtime asks
its provider for."""

import asyncio
from typing import cast
from unittest.mock import AsyncMock

import pytest

import verifiers.v1 as vf
from verifiers.v1 import grading
from verifiers.v1.configs.scoring import resolve_scoring
from verifiers.v1.errors import SandboxError, TaskError
from verifiers.v1.grading import grade_submission, scoring_network
from verifiers.v1.runtimes import DockerBackend
from verifiers.v1.runtimes.base import RuntimeBackend
from verifiers.v1.runtimes.runtime import Runtime
from verifiers.v1.utils.compile import resolve_runtime_config

PYPI = vf.NetworkPolicyConfig(allow=["pypi.org"])


def test_agent_network_replaces_the_tasks():
    task = vf.ScoringConfig(network=PYPI)
    assert resolve_scoring(task, vf.ScoringConfig()).network == PYPI
    agent = vf.ScoringConfig(network=vf.NetworkPolicyConfig())
    assert resolve_scoring(task, agent).network == vf.NetworkPolicyConfig()


def test_scoring_network_combines_with_the_runtimes_rules():
    assert scoring_network(vf.DockerConfig(), PYPI).allow == ["pypi.org"]
    narrowed = vf.DockerConfig(allow=["pypi.org", "example.com"])
    opened = scoring_network(narrowed, vf.NetworkPolicyConfig())
    assert opened.allow == ["pypi.org", "example.com"]
    # As for `TaskData.network`, a concrete allowlist can't sit beside a blocklist.
    with pytest.raises(ValueError):
        scoring_network(vf.DockerConfig(block=["example.com"]), PYPI)


def test_scoring_network_needs_a_runtime_with_policies():
    with pytest.raises(TaskError):
        scoring_network(vf.SubprocessConfig(), PYPI)
    open_network = vf.NetworkPolicyConfig()
    assert scoring_network(vf.SubprocessConfig(), open_network) is open_network


class Backend:
    SUPPORTS_USER_SWITCHING = False
    name = "fake"

    def __init__(self, config, restricted=True):
        self.config = config
        self.network_restricted = restricted
        self.calls = []
        self._workspace_network_lock = asyncio.Lock()
        self._workspace_routes = {}
        self._started_restricted = None

    async def prepare_execution(self, routes, network=None):
        self.calls.append((routes, None if network is None else network.allow))


async def test_workspace_wildcard_keeps_control_plane_blocked(monkeypatch):
    backend = DockerBackend(vf.DockerConfig())
    monkeypatch.setattr(backend, "prepare_execution", AsyncMock())
    policy = vf.NetworkPolicyConfig(allow=["example.com", "*"], block=["blocked.org"])
    assert policy.allow == ["*"]
    # A caller can extend a validated list before using the workspace.
    policy.allow.append("example.com")
    routes = ["https://api.example.org", "http://worker.sandbox.internal:8000"]
    async with backend.workspace_network(policy, routes, borrowed=False):
        assert backend.info.allow == ["*"]
        assert backend.info.block == ["blocked.org", "api.example.org"]
    with pytest.raises(SandboxError, match="framework endpoint"):
        async with backend.workspace_network(
            PYPI, ["https://pypi.org"], borrowed=False
        ):
            pytest.fail("a concrete allowlist must exclude the evaluator")


async def test_borrower_restores_live_network_override(monkeypatch):
    backend = DockerBackend(vf.DockerConfig(allow=["pypi.org", "example.org"]))
    prepare = AsyncMock()
    monkeypatch.setattr(backend, "prepare_execution", prepare)
    runtime = backend.bind()
    await runtime.set_network(PYPI)
    async with backend.workspace_network(
        vf.NetworkPolicyConfig(), ["https://api.example.net"], borrowed=True
    ):
        await runtime.set_network(vf.NetworkPolicyConfig(allow=["example.org"]))
    assert prepare.await_args.args[1].allow == PYPI.allow
    assert backend.active_network == PYPI


async def test_failed_workspace_restore_fails_borrower_cleanup(monkeypatch):
    backend = DockerBackend(vf.DockerConfig(allow=[]))
    prepare = AsyncMock(side_effect=[None, None, SandboxError("policy update failed")])
    monkeypatch.setattr(backend, "prepare_execution", prepare)
    routes = ["https://api.example.org"]
    async with backend.workspace_network(PYPI, routes, borrowed=False):
        borrower = backend.deploy(borrowed_runtime=backend.bind())
        await borrower.resources.enter_async_context(
            backend.workspace_network(vf.NetworkPolicyConfig(), routes, borrowed=True)
        )
        with pytest.raises(SandboxError, match="policy update failed"):
            await borrower.close()
        assert prepare.await_args.args[1].allow == PYPI.allow


async def test_set_network_enforces_a_policy_or_lifts_it():
    backend = Backend(vf.DockerConfig(allow=[]))
    runtime = Runtime(cast(RuntimeBackend, backend))
    await runtime.set_network(PYPI)
    await runtime.set_network(vf.NetworkPolicyConfig())
    assert backend.calls == [([], ["pypi.org"]), (None, None)]


async def test_set_network_cannot_restrict_a_runtime_that_started_open():
    backend = Backend(vf.DockerConfig(), restricted=False)
    runtime = Runtime(cast(RuntimeBackend, backend))
    with pytest.raises(SandboxError):
        await runtime.set_network(PYPI)
    await runtime.set_network(vf.NetworkPolicyConfig())
    assert backend.calls == [(None, None)]


async def test_grade_submission_widens_from_the_agents_runtime(monkeypatch):
    graded = []

    async def grade_task(task, trace, config, *args, **kwargs):
        graded.append(config)

    monkeypatch.setattr(grading, "grade_task", grade_task)
    task = vf.Task(
        vf.TaskData(
            prompt="",
            image="python:3.11-slim",
            network=vf.NetworkPolicyConfig(allow=[]),
            scoring=vf.ScoringConfig(mode="isolated", network=PYPI),
        )
    )
    agent_runtime = vf.DockerConfig()
    # The solver's resolved config carries the task's framework-only policy.
    solver = Runtime(
        cast(RuntimeBackend, Backend(resolve_runtime_config(agent_runtime, task)))
    )
    trace = vf.Trace(
        agent=vf.AgentInfo(config=vf.AgentConfig(runtime=agent_runtime)),
        task=vf.TraceTask(type="Task", data=task.data),
    )
    await grade_submission(task, trace, solver)
    [config] = graded
    assert config.allow == ["pypi.org"]
