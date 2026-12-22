"""Tests for PrimeAgentHarness settings.json (rlm_max_depth, compaction) and subagent_effort."""

import json
from types import SimpleNamespace

from verifiers.v1.clients import ModelContext
from verifiers.v1.configs.client import EvalClientConfig
from verifiers.v1.configs.sampling import SamplingConfig
from verifiers.v1.harnesses.prime_agent.harness import (
    PrimeAgentHarness,
    PrimeAgentHarnessConfig,
)
from verifiers.v1.runtimes.base import ProgramResult
from verifiers.v1.task import TaskData


class FakeRuntime:
    def __init__(self) -> None:
        self.files: dict[str, bytes] = {}
        self.commands: list[list[str]] = []

    async def run(
        self, command: list[str], env: dict[str, str], **kwargs
    ) -> ProgramResult:
        self.commands.append(command)
        return ProgramResult(exit_code=0, stdout="", stderr="")

    async def write(self, path: str, content: bytes) -> None:
        self.files[path] = content


async def test_prime_agent_writes_settings_json_and_subagent_effort():
    cfg = PrimeAgentHarnessConfig(
        rlm_max_depth=1,
        subagent_effort="low",
        compaction={"enabled": True, "reserveTokens": 32768},
        settings={"autoRefine": False, "compaction": {"keepRecentTokens": 12000}},
    )
    harness = PrimeAgentHarness(cfg)
    runtime = FakeRuntime()
    ctx = ModelContext(
        model="prime-inference/deepseek/deepseek-v4.1-flash",
        client=EvalClientConfig(),
        sampling=SamplingConfig(),
    )
    acp = await harness.prepare_acp(
        ctx=ctx,
        trace=SimpleNamespace(id="trace-1"),  # type: ignore[arg-type]
        runtime=runtime,  # type: ignore[arg-type]
        endpoint="http://127.0.0.1:8000/v1",
        secret="sec",
        mcp_urls={},
        data=TaskData(prompt="solve it"),
    )

    settings_files = [k for k in runtime.files if k.endswith("/settings.json")]
    assert len(settings_files) == 1
    written = json.loads(runtime.files[settings_files[0]])
    assert written == {
        "autoRefine": False,
        "rlmMaxDepth": 1,
        "compaction": {
            "keepRecentTokens": 12000,
            "enabled": True,
            "reserveTokens": 32768,
        },
    }
    assert "--subagent-effort" in acp.command
    assert acp.command[acp.command.index("--subagent-effort") + 1] == "low"


async def test_prime_agent_omits_settings_json_when_unset():
    harness = PrimeAgentHarness(PrimeAgentHarnessConfig())
    runtime = FakeRuntime()
    ctx = ModelContext(
        model="openai/gpt-4.1-mini",
        client=EvalClientConfig(),
        sampling=SamplingConfig(),
    )
    acp = await harness.prepare_acp(
        ctx=ctx,
        trace=SimpleNamespace(id="trace-1"),  # type: ignore[arg-type]
        runtime=runtime,  # type: ignore[arg-type]
        endpoint="http://127.0.0.1:8000/v1",
        secret="sec",
        mcp_urls={},
        data=TaskData(prompt="hi"),
    )
    assert not any(k.endswith("/settings.json") for k in runtime.files)
    assert "--subagent-effort" not in acp.command


def test_prime_agent_multi_version_resolution():
    import pytest

    from verifiers.v1.harnesses.prime_agent.harness import PRIME_AGENT_RELEASES

    for ver, (commit, shas) in PRIME_AGENT_RELEASES.items():
        cfg = PrimeAgentHarnessConfig(version=ver)  # type: ignore[arg-type]
        assert cfg.commit == commit
        assert set(shas) == {"linux-x64", "linux-arm64", "darwin-x64", "darwin-arm64"}
        # Resolving by commit alone still works for backwards compatibility
        cfg_by_commit = PrimeAgentHarnessConfig(commit=commit)
        assert cfg_by_commit.version == ver

    with pytest.raises(ValueError, match="does not match"):
        PrimeAgentHarnessConfig(
            version="0.9.8",
            commit=PRIME_AGENT_RELEASES["0.10.10"][0],
        )


async def test_prime_agent_and_pi_write_context_window_and_pi_compaction():
    from verifiers.v1.harnesses.pi.harness import PiHarness, PiHarnessConfig

    ctx = ModelContext(
        model="openai/gpt-4.1-mini",
        client=EvalClientConfig(),
        sampling=SamplingConfig(),
    )

    pa_rt = FakeRuntime()
    await PrimeAgentHarness(
        PrimeAgentHarnessConfig(
            version="0.10.10",
            context_window=80384,
            compaction={"enabled": True, "reserveTokens": 16384},
        )
    ).prepare_acp(
        ctx=ctx,
        trace=SimpleNamespace(id="trace-pa"),  # type: ignore[arg-type]
        runtime=pa_rt,  # type: ignore[arg-type]
        endpoint="http://127.0.0.1:8000/v1",
        secret="sec",
        mcp_urls={},
        data=TaskData(prompt="hi"),
    )
    pa_models = json.loads(pa_rt.files[next(k for k in pa_rt.files if k.endswith("/models.json"))])
    assert pa_models["providers"]["openai"]["models"][0]["contextWindow"] == 80384

    pi_rt = FakeRuntime()
    await PiHarness(
        PiHarnessConfig(
            context_window=144384,
            compaction={"enabled": True, "reserveTokens": 16384},
            settings={"compaction": {"keepRecentTokens": 12000}},
        )
    ).prepare_acp(
        ctx=ctx,
        trace=SimpleNamespace(id="trace-pi"),  # type: ignore[arg-type]
        runtime=pi_rt,  # type: ignore[arg-type]
        endpoint="http://127.0.0.1:8000/v1",
        secret="sec",
        mcp_urls={},
        data=TaskData(prompt="hi"),
    )
    pi_models = json.loads(pi_rt.files[next(k for k in pi_rt.files if k.endswith("/models.json"))])
    assert pi_models["providers"]["openai"]["models"][0]["contextWindow"] == 144384
    pi_settings = json.loads(pi_rt.files[next(k for k in pi_rt.files if k.endswith("/settings.json"))])
    assert pi_settings == {
        "compaction": {
            "keepRecentTokens": 12000,
            "enabled": True,
            "reserveTokens": 16384,
        }
    }

    pi_default_rt = FakeRuntime()
    await PiHarness(PiHarnessConfig()).prepare_acp(
        ctx=ctx,
        trace=SimpleNamespace(id="trace-pi-default"),  # type: ignore[arg-type]
        runtime=pi_default_rt,  # type: ignore[arg-type]
        endpoint="http://127.0.0.1:8000/v1",
        secret="sec",
        mcp_urls={},
        data=TaskData(prompt="hi"),
    )
    assert not any(k.endswith("/settings.json") for k in pi_default_rt.files)
    pi_def_models = json.loads(
        pi_default_rt.files[next(k for k in pi_default_rt.files if k.endswith("/models.json"))]
    )
    assert "contextWindow" not in pi_def_models["providers"]["openai"]["models"][0]
