"""Codex enables its native `web_search` tool in `"cached"` mode by default (matching
Codex itself), and lets callers switch it to `"live"` or `"disabled"`."""

import tomllib

import pytest
from test_prompt_transport import RecordingRuntime

import verifiers.v1 as vf
from verifiers.v1.clients import EvalClientConfig, ModelContext
from verifiers.v1.harnesses import CodexHarness, CodexHarnessConfig


@pytest.mark.parametrize(
    "config,expected",
    [
        ({}, "cached"),
        ({"web_search": "live"}, "live"),
        ({"web_search": "disabled"}, "disabled"),
    ],
    ids=["default", "live", "disabled"],
)
async def test_codex_web_search_default_on_and_toggle(config, expected):
    harness = CodexHarness(CodexHarnessConfig(**config))
    runtime = RecordingRuntime()
    data = vf.TaskData(idx=0, prompt="task")
    trace = vf.Trace(
        agent=vf.AgentInfo(config=vf.AgentConfig()),
        task=vf.TraceTask(type="Task", data=data),
    )
    ctx = ModelContext(model="openai/test-model", client=EvalClientConfig())
    await harness.build_env(ctx, trace, runtime, "http://127.0.0.1:1/v1", "secret", {})
    written = runtime.files[f"{harness.trace_home(trace)}/config.toml"]
    assert tomllib.loads(written.decode())["web_search"] == expected
