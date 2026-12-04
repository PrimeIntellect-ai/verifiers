"""Contract tests for the Antigravity harness configuration and setup."""

import json

import pytest
from test_prompt_transport import RecordingRuntime

import verifiers.v1 as vf
from verifiers.v1.acp import ACPTurn
from verifiers.v1.clients import EvalClientConfig, ModelContext
from verifiers.v1.errors import InterceptionError
from verifiers.v1.harnesses import AntigravityHarness, AntigravityHarnessConfig
from verifiers.v1.harnesses.antigravity.harness import DISABLED_UTILITY_MODEL
from verifiers.v1.trace import Error, ModelCall


@pytest.mark.parametrize(
    "dialect,expected_wire",
    [
        ("chat_completions", "openai"),
        ("gemini_generate_content", "genai"),
    ],
)
async def test_antigravity_gateway_wire_protocol_and_title_suppression(
    dialect: str, expected_wire: str
) -> None:
    harness = AntigravityHarness(AntigravityHarnessConfig(dialect=dialect))
    runtime = RecordingRuntime()
    data = vf.TaskData(idx=0, prompt="task", system_prompt="Be concise.")
    trace = vf.Trace(
        agent=vf.AgentInfo(config=vf.AgentConfig()),
        task=vf.TraceTask(type="Task", data=data),
    )

    non_gemini = ModelContext(model="openai/test-model", client=EvalClientConfig())
    acp = await harness.prepare_acp(
        non_gemini, trace, runtime, "http://127.0.0.1:9999/v1", "secret", {}, data
    )
    assert acp.command[:2] == [harness._bin(), "acp"]
    assert acp.env["AGY_LLM_GATEWAY_URL"] == "http://127.0.0.1:9999"
    assert acp.env["AGY_LLM_GATEWAY_API_KEY"] == "secret"
    assert acp.env["AGY_LLM_GATEWAY_WIRE_PROTOCOL"] == expected_wire
    assert acp.env["AGY_LLM_GATEWAY_MODELS"] == "gemini-4-neon"
    assert acp.env["AGY_LLM_GATEWAY_TIER_FLASH_LITE"] == DISABLED_UTILITY_MODEL
    assert acp.env["GEMINI_API_KEY"] == ""
    assert acp.env["GOOGLE_API_KEY"] == ""
    assert acp.session_meta == {
        "antigravity": {"systemPrompt": {"append": "Be concise."}}
    }

    gemini = ModelContext(model="google/gemini-3.8-flash", client=EvalClientConfig())
    acp_gemini = await harness.prepare_acp(
        gemini, trace, runtime, "http://127.0.0.1:9999/v1", "secret", {}, data
    )
    assert acp_gemini.env["AGY_LLM_GATEWAY_MODELS"] == "google/gemini-3.8-flash"


async def test_antigravity_web_search_default_on_and_toggle() -> None:
    runtime = RecordingRuntime()
    data = vf.TaskData(idx=0, prompt="task")
    trace = vf.Trace(
        agent=vf.AgentInfo(config=vf.AgentConfig()),
        task=vf.TraceTask(type="Task", data=data),
    )
    ctx = ModelContext(model="google/gemini-3.8-flash", client=EvalClientConfig())

    default_harness = AntigravityHarness(AntigravityHarnessConfig())
    await default_harness.prepare_acp(
        ctx, trace, runtime, "http://127.0.0.1:9999/v1", "secret", {}, data
    )
    state_dir = default_harness.state_dir(trace)
    hooks = json.loads(runtime.files[f"{state_dir}/gemini/config/hooks.json"].decode())
    assert "vf-disabled-tools" not in hooks

    disabled_harness = AntigravityHarness(AntigravityHarnessConfig(web_search=False))
    await disabled_harness.prepare_acp(
        ctx, trace, runtime, "http://127.0.0.1:9999/v1", "secret", {}, data
    )
    hooks_disabled = json.loads(
        runtime.files[f"{state_dir}/gemini/config/hooks.json"].decode()
    )
    assert (
        hooks_disabled["vf-disabled-tools"]["PreToolUse"][0]["matcher"]
        == "^(search_web)$"
    )


async def test_antigravity_disabled_tools_and_tool_gate_hooks() -> None:
    harness = AntigravityHarness(
        AntigravityHarnessConfig(disabled_tools=["run_command"])
    )
    runtime = RecordingRuntime()
    data = vf.TaskData(idx=0, prompt="task")
    trace = vf.Trace(
        agent=vf.AgentInfo(config=vf.AgentConfig()),
        task=vf.TraceTask(type="Task", data=data),
    )
    ctx = ModelContext(model="google/gemini-3.8-flash", client=EvalClientConfig())
    acp = await harness.prepare_acp(
        ctx, trace, runtime, "http://127.0.0.1:9999/v1", "secret", {}, data
    )
    await harness.gate_tools(acp, runtime, "http://127.0.0.1:9999/tool", "secret")

    state_dir = harness.state_dir(trace)
    hooks = json.loads(runtime.files[f"{state_dir}/gemini/config/hooks.json"].decode())
    assert hooks["vf-disabled-tools"]["PreToolUse"][0]["matcher"] == "^(run_command)$"
    assert hooks["vf-tool-gate"]["PreToolUse"][0]["matcher"] == "*"
    assert acp.env["VF_AGY_GATE_URL"] == "http://127.0.0.1:9999/tool"
    assert acp.env["VF_AGY_GATE_SECRET"] == "secret"

    both_harness = AntigravityHarness(
        AntigravityHarnessConfig(disabled_tools=["run_command"], web_search=False)
    )
    await both_harness.prepare_acp(
        ctx, trace, runtime, "http://127.0.0.1:9999/v1", "secret", {}, data
    )
    hooks_both = json.loads(
        runtime.files[f"{state_dir}/gemini/config/hooks.json"].decode()
    )
    assert (
        hooks_both["vf-disabled-tools"]["PreToolUse"][0]["matcher"]
        == "^(run_command|search_web)$"
    )


def test_antigravity_acp_turn_result_surfaces_model_and_transport_errors() -> None:
    harness = AntigravityHarness(AntigravityHarnessConfig())
    data = vf.TaskData(idx=0, prompt="task")
    trace = vf.Trace(
        agent=vf.AgentInfo(config=vf.AgentConfig()),
        task=vf.TraceTask(type="Task", data=data),
    )

    # Normal reply passes cleanly.
    harness.acp_turn_result(trace, ACPTurn(reply="OK", stop_reason="end_turn"))

    # Transport error warning raises InterceptionError.
    with pytest.raises(InterceptionError, match="network issue"):
        harness.acp_turn_result(
            trace,
            ACPTurn(
                reply="\n⚠ There was a network issue connecting to the server, please try again.\n",
                stop_reason="end_turn",
            ),
        )

    # Failed last call without a stop condition raises RuntimeError.
    trace.calls.append(
        ModelCall(
            model="test",
            error=Error(type="ProviderError", message="upstream 500"),
        )
    )
    with pytest.raises(RuntimeError, match="upstream 500"):
        harness.acp_turn_result(
            trace, ACPTurn(reply="\n⚠ upstream 500\n", stop_reason="end_turn")
        )

    # When a stop condition ended the run (e.g. max_turns), do not raise.
    trace.stop("max_turns")
    harness.acp_turn_result(
        trace, ACPTurn(reply="\n⚠ max_turns\n", stop_reason="end_turn")
    )
