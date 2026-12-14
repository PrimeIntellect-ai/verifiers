"""Codex sends its native `web_search` tool only when asked: self-hosted providers
(vLLM, Dynamo) do not serve it, and Dynamo refuses a request that carries it."""

import tomllib

import pytest
from test_prompt_transport import RecordingRuntime, make_exec_env

from verifiers.v1.harnesses import CodexHarness, CodexHarnessConfig


@pytest.mark.parametrize(
    "config,expected",
    [({}, "disabled"), ({"web_search": "live"}, "live")],
    ids=["default", "live"],
)
async def test_codex_web_search_is_off_unless_asked(config, expected):
    harness = CodexHarness(CodexHarnessConfig(**config))
    runtime = RecordingRuntime()
    env = make_exec_env(runtime)
    await harness.build_env(env)
    written = runtime.files[f"{harness.trace_home(env.trace)}/config.toml"]
    assert tomllib.loads(written.decode())["web_search"] == expected
