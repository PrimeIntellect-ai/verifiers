"""Stirrup discovers skills and checks outputs on the mounted workspace."""

import ast
import asyncio
import json
from contextlib import aclosing
from pathlib import Path

import verifiers.v1 as vf
from verifiers.v1.clients import EvalClientConfig, ModelContext
from verifiers.v1.harnesses import StirrupHarness, StirrupHarnessConfig
from verifiers.v1.harnesses.stirrup.harness import PROGRAM_SOURCE
from verifiers.v1.runtimes import SubprocessConfig, provision_runtime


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
        discovery = next(
            a.split("=", 1)[1] for a in acp.command if a.startswith("--skills-dir=")
        )
        for name in ("lookup", "extra"):
            assert (
                f"name: {name}"
                in (await workspace.read(f"{discovery}/{name}/SKILL.md")).decode()
            )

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


async def test_finish_only_accepts_files_in_mount(tmp_path: Path, monkeypatch) -> None:
    # The provider's dependencies live in the Stirrup image.
    tree = ast.parse(PROGRAM_SOURCE)
    tree.body = [
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "RuntimeCodeExecToolProvider"
    ]
    ns = {"LocalCodeExecToolProvider": object, "Path": Path, "asyncio": asyncio}
    exec(compile(tree, "<stirrup-program>", "exec"), ns)  # noqa: S102
    provider = ns["RuntimeCodeExecToolProvider"]()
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
        assert await provider.file_exists(file)
    for file in (".", "missing", "nul\x00byte", str(private), "../private", "escape"):
        assert not await provider.file_exists(file)
    output.unlink()
    assert not await provider.file_exists("link")
