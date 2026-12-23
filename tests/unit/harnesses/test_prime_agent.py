"""Contract tests for the Prime Agent harness's model config."""

import json

import pytest
from test_prompt_transport import RecordingRuntime

import verifiers.v1 as vf
from verifiers.v1.clients import EvalClientConfig, ModelContext
from verifiers.v1.harnesses import PrimeAgentHarness, PrimeAgentHarnessConfig


@pytest.mark.parametrize(
    "config,expected",
    [
        (PrimeAgentHarnessConfig(), ["text", "image"]),
        (PrimeAgentHarnessConfig(model_input=["text"]), ["text"]),
        (
            PrimeAgentHarnessConfig(model_input=["text", "image", "video"]),
            ["text", "image", "video"],
        ),
    ],
)
async def test_prime_agent_declares_model_input(
    config: PrimeAgentHarnessConfig, expected: list[str]
) -> None:
    harness = PrimeAgentHarness(config)
    runtime = RecordingRuntime()
    data = vf.TaskData(idx=0, prompt="task")
    trace = vf.Trace(
        agent=vf.AgentInfo(config=vf.AgentConfig()),
        task=vf.TraceTask(type="Task", data=data),
    )
    ctx = ModelContext(model="openai/test-model", client=EvalClientConfig())

    await harness.prepare_acp(
        ctx, trace, runtime, "http://127.0.0.1:9999/v1", "secret", {}, data
    )

    [models_json] = [
        content
        for path, content in runtime.files.items()
        if path.endswith("/models.json")
    ]
    [model] = json.loads(models_json)["providers"]["openai"]["models"]
    assert model["input"] == expected
