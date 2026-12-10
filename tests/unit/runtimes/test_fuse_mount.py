"""Unit tests for workspace FUSE gating, bounds, error mapping, and POSIX semantics."""

from __future__ import annotations

import pytest

from verifiers.v1.configs.deployment import DeploymentConfig
from verifiers.v1.configs.runtime import DockerConfig, PrimeConfig
from verifiers.v1.errors import SandboxError
from verifiers.v1.harnesses.bash.harness import BashHarness, BashHarnessConfig
from verifiers.v1.harnesses.browser_use.harness import (
    BrowserUseHarness,
    BrowserUseHarnessConfig,
)
from verifiers.v1.harnesses.claude_code.harness import (
    ClaudeCodeHarness,
    ClaudeCodeHarnessConfig,
)
from verifiers.v1.harnesses.codex.harness import CodexHarness, CodexHarnessConfig
from verifiers.v1.harnesses.mini_swe_agent.harness import (
    MiniSWEAgentHarness,
    MiniSWEAgentHarnessConfig,
)
from verifiers.v1.harnesses.null.harness import NullHarness, NullHarnessConfig
from verifiers.v1.harnesses.prime_agent.harness import (
    PrimeAgentHarness,
    PrimeAgentHarnessConfig,
)
from verifiers.v1.harnesses.rlm.harness import RLMHarness, RLMHarnessConfig
from verifiers.v1.runtimes.backends.docker import DockerBackend
from verifiers.v1.runtimes.deployment import Deployment, HarnessSpec
from verifiers.v1.runtimes.strategies import _prepare_harness_backend


def test_harness_needs_workspace_fs_classification() -> None:
    """Only harnesses that execute local file tools in the harness sandbox mount workspace FS."""
    assert not NullHarness(NullHarnessConfig()).needs_workspace_fs
    assert not CodexHarness(CodexHarnessConfig()).needs_workspace_fs
    assert not RLMHarness(RLMHarnessConfig()).needs_workspace_fs
    assert not PrimeAgentHarness(PrimeAgentHarnessConfig()).needs_workspace_fs
    assert not MiniSWEAgentHarness(MiniSWEAgentHarnessConfig()).needs_workspace_fs
    assert not BrowserUseHarness(BrowserUseHarnessConfig()).needs_workspace_fs
    assert not BashHarness(BashHarnessConfig(edit=False)).needs_workspace_fs

    assert BashHarness(BashHarnessConfig(edit=True)).needs_workspace_fs
    assert ClaudeCodeHarness(ClaudeCodeHarnessConfig()).needs_workspace_fs


def test_docker_skips_shared_volume_when_harness_does_not_need_workspace_fs() -> None:
    ws = DockerBackend(DockerConfig(image="python:3.13-slim", workdir="/workspace"))
    d_no_fs = Deployment(
        ws,
        config=DeploymentConfig(),
        harness=HarnessSpec(needs_workspace_fs=False),
    )
    d_no_fs.execution_backend = ws
    harness_no_fs = _prepare_harness_backend(d_no_fs)
    assert isinstance(harness_no_fs, DockerBackend)
    assert ws._workspace_volume is None
    assert harness_no_fs._workspace_volume is None

    ws_with_fs = DockerBackend(
        DockerConfig(image="python:3.13-slim", workdir="/workspace")
    )
    d_with_fs = Deployment(
        ws_with_fs,
        config=DeploymentConfig(),
        harness=HarnessSpec(needs_workspace_fs=True),
    )
    d_with_fs.execution_backend = ws_with_fs
    harness_with_fs = _prepare_harness_backend(d_with_fs)
    assert isinstance(harness_with_fs, DockerBackend)
    assert ws_with_fs._workspace_volume is not None
    assert harness_with_fs._workspace_volume == ws_with_fs._workspace_volume


async def test_root_workdir_rejected_for_workspace_fs_harness() -> None:
    from verifiers.v1.clients import EvalClientConfig, ModelContext, ModelRoute
    from verifiers.v1.configs.agent import AgentConfig
    from verifiers.v1.rollout import Rollout, RolloutTimeouts
    from verifiers.v1.session import RolloutLimits
    from verifiers.v1.task import Task, TaskData

    harness = ClaudeCodeHarness(ClaudeCodeHarnessConfig())
    cfg = PrimeConfig(workdir="/")
    rollout = Rollout(
        task=Task(TaskData(prompt="hi")),
        agent_config=AgentConfig(model="test", runtime=cfg),
        harness=harness,
        route=ModelRoute(ModelContext(model="test", client=EvalClientConfig())),
        runtime_config=cfg,
        timeouts=RolloutTimeouts(),
        limits=RolloutLimits(),
    )
    ws_backend = DockerBackend(DockerConfig(image="python:3.13-slim", workdir="/"))
    harness_backend = DockerBackend(DockerConfig(image="python:3.13-slim", workdir="/"))
    rollout.deployment = Deployment(
        ws_backend,
        harness=HarnessSpec(needs_workspace_fs=True),
    )
    rollout.deployment.execution_backend = ws_backend
    rollout.deployment.harness_backend = harness_backend
    rollout._agent_runtime = ws_backend.bind()

    with pytest.raises(SandboxError, match="non-root workspace workdir"):
        await rollout._setup_harness()

