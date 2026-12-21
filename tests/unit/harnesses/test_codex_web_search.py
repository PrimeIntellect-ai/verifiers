"""Codex enables its native `web_search` tool in `"cached"` mode by default (matching
Codex itself), and lets callers switch it to `"live"` or `"disabled"`."""

import tomllib

import pytest
from test_prompt_transport import RecordingRuntime, make_exec_env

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
    env = make_exec_env(runtime)
    await harness.build_env(env)
    written = runtime.files[f"{env.agent_dir}/config.toml"]
    assert tomllib.loads(written.decode())["web_search"] == expected
