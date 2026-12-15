"""Stirrup discovers skills and checks outputs on the mounted workspace."""

import json
from contextlib import aclosing
from pathlib import Path

import pytest

import verifiers.v1 as vf
from verifiers.v1 import graph
from verifiers.v1.clients import EvalClientConfig, ModelContext, ModelRoute
from verifiers.v1.harnesses import StirrupHarness, StirrupHarnessConfig
from verifiers.v1.harnesses.utils.gate_client import workspace_file
from verifiers.v1.runtimes import SubprocessConfig, provision_runtime
from verifiers.v1.session import RolloutSession


async def test_skills_staged_once_in_workspace(tmp_path: Path) -> None:
    host_skill = tmp_path / "lookup"
    host_skill.mkdir()
    (host_skill / "SKILL.md").write_text(
        "---\nname: lookup\ndescription: Lookup\n---\n"
    )
    script = host_skill / "run.sh"
    script.write_text("#!/bin/sh\ncat workspace-only.txt\n")
    script.chmod(0o755)
    harness = StirrupHarness(
        StirrupHarnessConfig(skills=[host_skill, {"runtime": "bundled"}])
    )
    data = vf.TaskData(idx=0, prompt="task")
    trace = vf.Trace(
        agent=vf.AgentInfo(config=vf.AgentConfig()),
        task=vf.TraceTask(type="Task", data=data),
    )
    async with (
        provision_runtime(SubprocessConfig()) as supervisor,
        provision_runtime(SubprocessConfig()) as workspace,
        aclosing(vf.ExecutionConnection(workspace)) as bridge,
    ):
        await workspace.write("workspace-only.txt", b"worker\n")
        await workspace.write(
            "bundled/extra/SKILL.md", b"---\nname: extra\ndescription: Extra\n---\n"
        )
        env = vf.ExecutionEnv(
            harness=supervisor,
            bridge=bridge,
            base_url="http://test",
            secret="secret",
            ctx=ModelContext(model="test", client=EvalClientConfig()),
            trace=trace,
            data=data,
        )
        acp = await harness.prepare_acp(env)

        assert not bridge.commands
        assert not (Path(supervisor.info.id) / "skills").exists()
        discovery = json.loads(await supervisor.read(acp.command[-1]))["skills_dir"]
        for name in ("lookup", "extra"):
            assert (
                f"name: {name}"
                in (await workspace.read(f"{discovery}/{name}/SKILL.md")).decode()
            )

        tools = harness.remote_tools(bridge)
        assert tools is not None
        async with aclosing(tools):
            result = await tools(
                vf.ToolCall(
                    id="run",
                    name="code_exec",
                    arguments=json.dumps({"cmd": "skills/lookup/run.sh"}),
                )
            )
        assert result.content == "worker\n"


def test_finish_only_accepts_files_in_mount(tmp_path: Path, monkeypatch) -> None:
    root = tmp_path / "workspace"
    root.mkdir()
    monkeypatch.chdir(root)
    output = root / "out\tput"
    output.touch()
    (root / "link").symlink_to(output)
    private = tmp_path / "private"
    private.touch()
    (root / "escape").symlink_to(private)
    for file in (str(output), output.name, "link"):
        assert workspace_file(file)
    for file in (".", "missing", "nul\x00byte", str(private), "../private", "escape"):
        assert not workspace_file(file)
    output.unlink()
    assert not workspace_file("link")


@pytest.mark.parametrize(
    ("name", "gated"),
    [("code_exec", True), ("fetch_web_page", True), ("docs__search", False)],
)
async def test_denied_call_ends_rollout_unless_program_gates_it(
    name: str, gated: bool
) -> None:
    def deny(request: vf.Request) -> vf.Request:
        request.messages[-1].content = "Blocked by policy."
        return request

    harness = StirrupHarness(StirrupHarnessConfig())
    session = RolloutSession(
        ModelRoute(ModelContext(model="test", client=EvalClientConfig())),
        vf.Trace(
            agent=vf.AgentInfo(config=vf.AgentConfig()),
            task=vf.TraceTask(type="Task", data=vf.TaskData(idx=0, prompt=None)),
        ),
        request_interceptors=[deny],
        gates_tools=harness.SUPPORTS_TOOL_INTERCEPTION,
        tool_gate_can_deny=harness.can_gate_tool,
    )
    call = vf.ToolCall(id="call", name=name, arguments="{}")
    turn = graph.prepare_turn(
        session.trace, [vf.UserMessage(content="go")], dialect="chat_completions"
    )
    node = turn.commit(
        vf.Response(
            id="",
            created=0,
            model="test",
            message=vf.AssistantMessage(tool_calls=[call]),
            finish_reason="stop",
        )
    )
    stopped = await session.gate_tool_calls(node, "chat_completions")
    assert (stopped is None) is gated
    if gated:
        verdict = await session.decide_tool("call", name, {})
        assert verdict["action"] == "deny"
