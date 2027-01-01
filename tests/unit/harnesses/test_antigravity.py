"""Contract tests for the Antigravity harness configuration and setup."""

import io
import json
import shlex
import shutil
import zipfile
from dataclasses import replace
from pathlib import Path

import httpx
import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer
from test_prompt_transport import RecordingRuntime, make_exec_env

import verifiers.v1 as vf
from verifiers.v1 import graph
from verifiers.v1.acp import ACPTurn
from verifiers.v1.clients import EvalClientConfig, ModelContext, ModelRoute
from verifiers.v1.configs.runtime import NetworkPolicyConfig
from verifiers.v1.errors import InterceptionError
from verifiers.v1.harnesses import AntigravityHarness, AntigravityHarnessConfig
from verifiers.v1.harnesses.antigravity.harness import DISABLED_UTILITY_MODEL
from verifiers.v1.interception import InterceptionServer
from verifiers.v1.runtimes import SubprocessBackend, provision_runtime
from verifiers.v1.session import RolloutSession
from verifiers.v1.trace import Error, ModelCall
from verifiers.v1.types import (
    AssistantMessage,
    Response,
    ToolCall,
    ToolMessage,
    UserMessage,
)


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
    env = make_exec_env(runtime, data=data)
    acp = await harness.prepare_acp(env)
    with zipfile.ZipFile(io.BytesIO(runtime.files[acp.command[-1]])) as supervisor:
        policy = json.loads(supervisor.read("policy.json"))
    assert policy["command"][:2] == [harness._bin(), "acp"]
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

    acp_gemini = await harness.prepare_acp(
        make_exec_env(runtime, model="google/gemini-3.8-flash", data=data)
    )
    assert acp_gemini.env["AGY_LLM_GATEWAY_MODELS"] == "google/gemini-3.8-flash"

    with_mcp = await harness.prepare_acp(
        replace(env, mcp={"echo": vf.MCPEndpoint("http://127.0.0.1:9998/mcp")})
    )
    assert with_mcp.session_meta == {
        "antigravity": {
            "systemPrompt": {"append": "Be concise."},
            "eagerMcpServers": ["echo"],
        }
    }


async def _disabled_tools(**options) -> list[str]:
    harness = AntigravityHarness(AntigravityHarnessConfig(**options))
    runtime = RecordingRuntime()
    env = make_exec_env(runtime, model="google/gemini-3.8-flash")
    await harness.prepare_acp(env)
    root = env.agent_dir
    hooks = json.loads(runtime.files[f"{root}/gemini/config/hooks.json"])
    (hook,) = hooks["vf-tool-gate"]["PreToolUse"]
    assert hook["matcher"] == "*"
    command = hook["hooks"][0]["command"]
    config = json.loads(runtime.files[shlex.split(command)[-1]])
    assert config["gate_url"] == env.gate_url and config["api_key"] == env.secret
    return config["disabled"]


async def test_antigravity_web_search_default_on_and_toggle() -> None:
    assert await _disabled_tools() == ["run_workflow"]
    assert await _disabled_tools(web_search=False) == ["run_workflow", "search_web"]


async def test_antigravity_disabled_tools_and_tool_gate_hooks() -> None:
    disabled = ["run_command"]
    assert await _disabled_tools(disabled_tools=disabled) == [
        "run_command",
        "run_workflow",
    ]
    assert await _disabled_tools(disabled_tools=disabled, web_search=False) == [
        "run_command",
        "run_workflow",
        "search_web",
    ]


@pytest.mark.parametrize(
    "settings,restricted,expected_engine",
    [
        ({"openrouter_search_engine": "native"}, False, "native"),
        ({"openrouter_search_engine": "auto"}, False, "auto"),
        ({}, False, None),
        ({"openrouter_search_engine": "native"}, True, None),
        ({"openrouter_search_engine": "native", "web_search": False}, False, None),
        (
            {"openrouter_search_engine": "native", "disabled_tools": ["search_web"]},
            False,
            None,
        ),
    ],
)
async def test_openrouter_grounding_only_on_search_web(
    settings, restricted, expected_engine
):
    requests = []

    async def complete(request):
        body = await request.json()
        requests.append(body)
        message = {"role": "assistant", "content": "ok"}
        choice = {"index": 0, "finish_reason": "stop", "message": message}
        return web.json_response(
            {
                "id": "chatcmpl-test",
                "created": 0,
                "object": "chat.completion",
                "model": body["model"],
                "choices": [choice],
            }
        )

    app = web.Application()
    app.router.add_post("/api/v1/chat/completions", complete)
    config = AntigravityHarnessConfig(id="antigravity", **settings)
    harness = AntigravityHarness(config)
    data = vf.TaskData(idx=0, prompt="task")
    trace = vf.Trace(
        agent=vf.AgentInfo(config=vf.AgentConfig(harness=config)),
        task=vf.TraceTask(type="Task", data=data),
    )
    async with TestServer(app) as provider, InterceptionServer() as server:
        ctx = ModelContext(
            model="google/gemini-4-neon",
            client=EvalClientConfig(
                base_url=str(provider.make_url("/api/v1")), api_key_var="TEST_CHAT_KEY"
            ),
        )
        policy = NetworkPolicyConfig(allow=[] if restricted else ["*"])
        session = RolloutSession(ModelRoute(ctx), trace, network_policy=policy)
        async with server.acquire(session) as slot:
            runtime = RecordingRuntime()
            env = vf.ExecutionEnv(
                harness=runtime,  # type: ignore[arg-type]
                bridge=vf.ExecutionConnection(RecordingRuntime()),  # type: ignore[arg-type]
                ctx=ctx,
                trace=trace,
                data=data,
                base_url=slot.server.base_url,
                secret=slot.model_secret,
            )
            acp = await harness.prepare_acp(env)
            async with httpx.AsyncClient(
                base_url=acp.env["AGY_LLM_GATEWAY_URL"],
                headers={
                    "Authorization": f"Bearer {acp.env['AGY_LLM_GATEWAY_API_KEY']}"
                },
                trust_env=False,
            ) as client:
                for tier in (
                    "AGY_LLM_GATEWAY_MODELS",
                    "AGY_LLM_GATEWAY_TIER_FLASH_LITE",
                ):
                    response = await client.post(
                        "/v1/chat/completions",
                        json={
                            "model": acp.env[tier],
                            "messages": [
                                {"role": "user", "content": "search for today's news"}
                            ],
                            "stream_options": {"include_usage": True},
                        },
                    )
                    response.raise_for_status()
    main, search = requests
    assert main["model"] == search["model"] == ctx.model
    assert not main.get("tools")
    if expected_engine:
        assert search["tools"] == [
            {"type": "openrouter:web_search", "parameters": {"engine": expected_engine}}
        ]
        assert "stream_options" not in search
    else:
        assert not search.get("tools")


async def test_antigravity_tool_gate_survives_uv_cache_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def decide(request: web.Request) -> web.Response:
        assert request.headers["Authorization"] == "Bearer secret"
        if (await request.json())["name"] == "read_file":
            return web.json_response({"action": "allow"})
        return web.json_response({"action": "stop", "reason": "blocked"})

    app = web.Application()
    app.router.add_post("/tool", decide)
    cache = tmp_path / "uv-cache"
    cache.mkdir()
    monkeypatch.setattr(SubprocessBackend, "scripts_dir", str(tmp_path / "vf scripts"))
    async with (
        TestServer(app) as server,
        provision_runtime(
            vf.SubprocessConfig(), env={"UV_CACHE_DIR": str(cache)}
        ) as harness_rt,
        provision_runtime(vf.SubprocessConfig()) as workspace_rt,
    ):
        harness = AntigravityHarness(AntigravityHarnessConfig())
        data = vf.TaskData(idx=0, prompt="task")
        trace = vf.Trace(
            agent=vf.AgentInfo(config=vf.AgentConfig()),
            task=vf.TraceTask(type="Task", data=data),
        )
        env = vf.ExecutionEnv(
            harness=harness_rt,
            bridge=vf.ExecutionConnection(workspace_rt),
            ctx=ModelContext(model="google/gemini-4-neon", client=EvalClientConfig()),
            trace=trace,
            data=data,
            base_url=str(server.make_url("")).rstrip("/"),
            secret="secret",
        )
        acp = await harness.prepare_acp(env)
        hooks = json.loads(
            (
                await harness_rt.read(f"{env.agent_dir}/gemini/config/hooks.json")
            ).decode()
        )
        command = hooks["vf-tool-gate"]["PreToolUse"][0]["hooks"][0]["command"]

        async def invoke(name: str) -> dict:
            event = json.dumps({"toolCall": {"name": name}})
            result = await harness_rt.run(
                ["sh", "-c", f"echo '{event}' | {command}"], acp.env
            )
            assert result.exit_code == 0, result.stderr
            return json.loads(result.stdout)

        assert await invoke("read_file") == {"decision": "allow"}
        shutil.rmtree(cache)
        assert await invoke("run_command") == {"decision": "deny", "reason": "blocked"}
        assert await invoke("read_file") == {"decision": "allow"}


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


def test_antigravity_gemini_replay_view_keeps_one_branch() -> None:
    """`agy` 1.5.23 drops `functionCall.id` and `thought: true` summary parts when
    replaying a Gemini `generateContent` turn; `replay_view` keeps the trace on one
    branch while preserving the sampled reasoning and call IDs on the stored node."""
    harness = AntigravityHarness(
        AntigravityHarnessConfig(dialect="gemini_generate_content")
    )
    data = vf.TaskData(idx=0, prompt="go")
    trace = vf.Trace(
        agent=vf.AgentInfo(config=vf.AgentConfig()),
        task=vf.TraceTask(type="Task", data=data),
    )
    trace._replay_view = harness.replay_view

    user = UserMessage(content="go")
    sampled = AssistantMessage(
        reasoning_content="Checking files",
        tool_calls=[
            ToolCall(
                id="call_15796500631874799817",
                name="run_command",
                arguments='{"toolSummary": "List", "CommandLine": "ls"}',
            )
        ],
        provider_state=[
            {"text": "Checking files", "thought": True},
            {
                "functionCall": {
                    "id": "call_15796500631874799817",
                    "name": "run_command",
                    "args": {"toolSummary": "List", "CommandLine": "ls"},
                },
                "thoughtSignature": "sig-abc",
            },
        ],
    )
    replayed = AssistantMessage(
        tool_calls=[
            ToolCall(
                id="run_command_0",
                name="run_command",
                arguments='{"CommandLine": "ls", "toolSummary": "List"}',
            )
        ],
        provider_state=[
            {
                "functionCall": {
                    "name": "run_command",
                    "args": {"CommandLine": "ls", "toolSummary": "List"},
                },
                "thoughtSignature": "sig-abc",
            },
        ],
    )
    tool_result = ToolMessage(
        tool_call_id="run_command_0", name="run_command", content="ok"
    )

    graph.prepare_turn(trace, [user], dialect="gemini_generate_content").commit(
        Response(
            id="r1",
            created=0,
            model="gemini-4-neon",
            message=sampled,
            finish_reason="tool_calls",
        )
    )
    graph.prepare_turn(
        trace, [user, replayed, tool_result], dialect="gemini_generate_content"
    ).commit(
        Response(
            id="r2",
            created=1,
            model="gemini-4-neon",
            message=AssistantMessage(content="done"),
            finish_reason="stop",
        )
    )

    assert trace.num_branches == 1
    sampled_assistant = trace.nodes[1].message
    assert isinstance(sampled_assistant, AssistantMessage)
    assert sampled_assistant.reasoning_content == "Checking files"
    assert sampled_assistant.tool_calls is not None
    assert sampled_assistant.tool_calls[0].id == "call_15796500631874799817"

    # A different thoughtSignature still forks (replay_view does not erase it).
    different_sig = replayed.model_copy(
        update={
            "provider_state": [
                {
                    "functionCall": {
                        "name": "run_command",
                        "args": {"CommandLine": "ls", "toolSummary": "List"},
                    },
                    "thoughtSignature": "sig-other",
                }
            ]
        }
    )
    assert graph.replay_message_hash(
        trace, sampled, "gemini_generate_content"
    ) != graph.replay_message_hash(trace, different_sig, "gemini_generate_content")

    # Distinct tool results with identical text still hash differently (tool_call_id preserved).
    other_tool_result = ToolMessage(
        tool_call_id="read_file_0", name="read_file", content="ok"
    )
    assert graph.replay_message_hash(
        trace, tool_result, "gemini_generate_content"
    ) != graph.replay_message_hash(trace, other_tool_result, "gemini_generate_content")

    # Under chat_completions, reasoning_content and tool_call ids are not stripped.
    assert graph.replay_message_hash(
        trace, sampled, "chat_completions"
    ) != graph.replay_message_hash(trace, replayed, "chat_completions")
