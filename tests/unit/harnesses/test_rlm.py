"""The rlm harness's runtime contract and stop-reason mapping."""

from contextlib import aclosing
from pathlib import Path
from types import SimpleNamespace

import pytest
from test_prompt_transport import RecordingRuntime, make_exec_env

import verifiers.v1 as vf
from verifiers.v1.configs.runtime import DockerConfig, NetworkPolicyConfig
from verifiers.v1.harnesses.rlm.harness import (
    RLM_RUNTIME_METADATA_KEY,
    RLM_SESSION_METADATA_KEY,
    RLMHarness,
    RLMHarnessConfig,
)


def _trace() -> vf.Trace:
    return vf.Trace(
        agent=vf.AgentInfo(config=vf.AgentConfig()),
        task=vf.TraceTask(type="Task", data=vf.TaskData(idx=0, prompt="q")),
    )


@pytest.mark.parametrize(
    "reason,condition",
    [
        ("max_total_tokens", "max_total_tokens"),
        ("max_total_turns", "max_turns"),
        ("token_budget", "max_output_tokens"),
        ("compaction_failed", "compaction_failed"),
        ("format_violation", "format_violation"),
        ("done", "agent_completed"),
        (None, "agent_completed"),
    ],
)
def test_rlm_stop_reason_survives_completion_and_serialization(reason, condition):
    trace = _trace()
    harness = RLMHarness(RLMHarnessConfig(id="rlm"))
    metadata = {
        RLM_SESSION_METADATA_KEY: {
            "session_id": trace.id,
            "metrics": {"turns": 1},
            "last_stop_reason": reason,
        }
    }
    harness.acp_turn_result(
        trace, vf.ACPTurn(reply="partial", response_metadata=metadata)
    )
    trace.stop("agent_completed")
    harness.acp_close_result(trace, metadata)

    restored = vf.WireTrace.model_validate_json(trace.model_dump_json())
    assert restored.stop_condition == condition
    assert restored.is_truncated is (
        condition not in ("agent_completed", "format_violation")
    )
    assert restored.is_format_violation is (condition == "format_violation")


async def _sent_contract(config: RLMHarnessConfig, runtime_config) -> dict:
    workspace = RecordingRuntime()
    workspace.config = runtime_config
    env = make_exec_env(RecordingRuntime(), workspace=workspace)
    acp = await RLMHarness(config).prepare_acp(env)
    return acp.session_meta[RLM_RUNTIME_METADATA_KEY]


async def test_rlm_skills_use_the_baked_agent(tmp_path):
    skill = tmp_path / "sample"
    skill.mkdir()
    (skill / "SKILL.md").write_text("Use sample()")
    (skill / "pyproject.toml").write_text('[project]\nname = "rlm-skill-sample"')
    runtime, workspace = RecordingRuntime(), RecordingRuntime()
    env = make_exec_env(runtime, workspace=workspace)
    harness = RLMHarness(RLMHarnessConfig(id="rlm", skills=[skill]))

    config = await harness.prepare_acp(env)
    path = f"{config.env['RLM_HOME']}/skills/sample/SKILL.md"
    assert runtime.files[path] == workspace.files[path] == b"Use sample()"
    assert (
        config.command
        == (await RLMHarness(RLMHarnessConfig()).prepare_acp(env)).command
    )
    assert not runtime.argvs  # No builds or package discovery in the harness.


@pytest.mark.parametrize("max_retries", [None, 0, 30])
async def test_rlm_sends_provider_max_retries_when_set(max_retries):
    config = RLMHarnessConfig(id="rlm", provider_max_retries=max_retries)
    provider = (await _sent_contract(config, DockerConfig()))["provider"]
    if max_retries is None:
        assert "max_retries" not in provider
    else:
        assert provider["max_retries"] == max_retries


@pytest.mark.parametrize(
    ("runtime_config", "default"),
    [
        (DockerConfig(allow=[]), False),
        (DockerConfig().with_task_network_policy(NetworkPolicyConfig(allow=[])), False),
        (DockerConfig(), None),
        (DockerConfig(allow=["pypi.org"]), None),
        (SimpleNamespace(type="local"), None),
    ],
)
@pytest.mark.parametrize("override", [None, True, False])
async def test_network_guidance(runtime_config, default, override):
    config = RLMHarnessConfig(id="rlm", network_guidance=override)
    policy = (await _sent_contract(config, runtime_config))["policy"]
    expected = default if override is None else override
    if expected is None:
        assert "network_guidance" not in policy
    else:
        assert policy["network_guidance"] is expected


async def test_rlm_policy_preserves_explicit_overrides():
    default = await _sent_contract(RLMHarnessConfig(id="rlm"), DockerConfig())
    enabled = await _sent_contract(
        RLMHarnessConfig(
            id="rlm", vision=True, compaction={"max_attempts": 2}, max_total_tokens=0
        ),
        DockerConfig(),
    )
    assert "vision" not in default["policy"]
    assert enabled["policy"] == {
        "vision": True,
        "compaction": True,
        "max_compaction_attempts": 2,
        "max_total_tokens": None,
    }


async def test_runtime_skills_leave_the_shared_worker_unchanged(tmp_path, monkeypatch):
    from verifiers.v1.harnesses.rlm import harness
    from verifiers.v1.runtimes import SubprocessConfig, provision_runtime

    bundle = tmp_path / "cached"
    tools = bundle / "venv/bin"
    tools.mkdir(parents=True)
    (bundle / "py").mkdir()
    for name, script in {
        "uv": 'touch "$(dirname "$0")/installed"',
        "python": "echo sample",
    }.items():
        tool = tools / name
        tool.write_text(f"#!/bin/sh\n{script}\n")
        tool.chmod(0o755)

    async def install(*args, **kwargs):
        return ["sh", "-ec", 'exec "$0/bin/python" "$@"', str(bundle / "venv")]

    monkeypatch.setattr(harness, "install_python_worker_bundle", install)
    monkeypatch.setattr(harness, "EXECUTOR_DIR", str(bundle))
    agent = RLMHarness(RLMHarnessConfig(id="rlm", skills=[{"runtime": "skill"}]))
    async with provision_runtime(SubprocessConfig()) as workspace:
        await workspace.write("skill/pyproject.toml", b"")
        async with aclosing(vf.ExecutionConnection(workspace)) as bridge:
            await agent.setup_worker(bridge)
            home = Path(bridge.worker_home)
            assert (home / "venv/bin/installed").is_file()
            assert not (tools / "installed").exists()
        assert not home.exists()
