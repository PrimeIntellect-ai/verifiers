"""Stirrup discovers skills in the supervisor and runs them in the workspace."""

import json
from contextlib import aclosing
from pathlib import Path
from unittest.mock import AsyncMock

import verifiers.v1 as vf
from verifiers.v1.clients import EvalClientConfig, ModelContext
from verifiers.v1.harnesses import StirrupHarness, StirrupHarnessConfig
from verifiers.v1.runtimes import SubprocessConfig, provision_runtime


async def test_skills_in_separate_workdirs(tmp_path: Path, monkeypatch) -> None:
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
    monkeypatch.setattr(harness, "_prepare_runner", AsyncMock(return_value=["stirrup"]))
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
        for runtime in (supervisor, workspace):
            # Expose the two real cwd paths as Docker and Prime do.
            runtime.backend.info = runtime.info.model_copy(
                update={"workdir": runtime.info.id}
            )
        await workspace.write("workspace-only.txt", b"worker\n")
        await workspace.write(
            "bundled/extra/SKILL.md", b"---\nname: extra\ndescription: Extra\n---\n"
        )
        env = vf.ExecutionEnv(
            harness=supervisor,
            workspace=workspace,
            bridge=bridge,
            gate_url="http://test/tool",
        )
        acp = await harness.prepare_acp(
            ModelContext(model="test", client=EvalClientConfig()),
            trace,
            env,
            "http://test/v1",
            "secret",
            data,
        )

        assert acp.cwd == supervisor.info.id
        discovery = next(
            a.split("=", 1)[1] for a in acp.command if a.startswith("--skills-dir=")
        )
        for name in ("lookup", "extra"):
            local = Path(acp.cwd) / discovery / name / "SKILL.md"
            assert f"name: {name}" in local.read_text()
            assert await workspace.read(f"skills/{name}/SKILL.md") == local.read_bytes()

        tools = await harness.remote_tools(workspace, data)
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
