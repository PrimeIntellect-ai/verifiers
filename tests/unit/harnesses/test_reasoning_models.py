"""`PiHarness` and `PrimeAgentHarness` mark OpenAI reasoning models (including `gpt-6*`)
with `reasoning: true` in their generated `models.json`."""

import json
from types import SimpleNamespace

import pytest

import verifiers.v1 as vf
from verifiers.v1.clients import EvalClientConfig, ModelContext
from verifiers.v1.harnesses import (
    PiHarness,
    PiHarnessConfig,
    PrimeAgentHarness,
    PrimeAgentHarnessConfig,
)
from verifiers.v1.runtimes import ProgramResult


class _RecordingRuntime:
    def __init__(self) -> None:
        self.config = SimpleNamespace(type="docker", workdir="/app")
        self.files: dict[str, bytes] = {}

    async def run(self, argv, env, *, program=None):
        return ProgramResult(exit_code=0, stdout="", stderr="")

    async def write(self, path: str, data: bytes) -> None:
        self.files[path] = data


@pytest.mark.parametrize(
    ("harness_cls", "config_cls"),
    [
        (PiHarness, PiHarnessConfig),
        (PrimeAgentHarness, PrimeAgentHarnessConfig),
    ],
    ids=["pi", "prime_agent"],
)
@pytest.mark.parametrize(
    ("model", "expected_reasoning"),
    [
        ("gpt-6-luna", True),
        ("openai/gpt-6-luna", True),
        ("internal/gpt-6-luna", True),
        ("gpt-4.1", False),
    ],
)
async def test_acp_harnesses_mark_openai_reasoning_models(
    harness_cls, config_cls, model: str, expected_reasoning: bool
):
    harness = harness_cls(config_cls())
    runtime = _RecordingRuntime()
    data = vf.TaskData(idx=0, prompt="solve")
    trace = vf.Trace(
        agent=vf.AgentInfo(config=vf.AgentConfig()),
        task=vf.TraceTask(type="Task", data=data),
    )
    ctx = ModelContext(model=model, client=EvalClientConfig())

    await harness.prepare_acp(
        ctx, trace, runtime, "http://127.0.0.1:1/v1", "secret", {}, data
    )

    models_json = next(
        json.loads(payload)
        for path, payload in runtime.files.items()
        if path.endswith("/models.json")
    )
    provider = next(iter(models_json["providers"].values()))
    assert provider["models"][0]["reasoning"] is expected_reasoning
