"""Split deployment: the harness on a VM of its own, its tools in the workspace."""

import asyncio
import os
import secrets
import shlex
import shutil
from contextlib import asynccontextmanager

import pytest
from conftest import _eval_config, scripted_chat_reply, serve_scripted_model
from grid import HARNESSES, grid, runtimes_grid

import verifiers.v1 as vf
from verifiers.v1.cli.run import run_episodes
from verifiers.v1.dialects.chat import ChatDialect
from verifiers.v1.harnesses.bash.harness import BashHarness, BashHarnessConfig
from verifiers.v1.interception.tunnel.base import HEALTH_PATH
from verifiers.v1.runtimes.deployment import Deployment
from verifiers.v1.tasksets.harbor.toolset import HarborMCPAdapter, HarborMCPConfig
from verifiers.v1.types import ToolMessage
from verifiers.v1.utils.prime import load_prime_config

TIMEOUTS = {"setup": 900, "rollout": 300, "scoring": 60}
_NAMESPACE = "cat /proc/sys/kernel/random/boot_id; readlink /proc/self/ns/pid"


@pytest.mark.parametrize(
    "harness_runtime", runtimes_grid(("subprocess", "prime")), indirect=True
)
async def test_harbor_mcp_runs_in_borrowed_workspace(harness_runtime):
    if harness_runtime["type"] == "prime":
        if not (os.environ.get("PRIME_API_KEY") or load_prime_config().get("api_key")):
            pytest.skip("Prime sandbox credentials unavailable")
        harness_runtime = {**harness_runtime, "labels": ["vf-ci"]}

    class HarborTask(vf.Task):
        @classmethod
        def toolsets(cls, config):
            return [
                HarborMCPAdapter(
                    HarborMCPConfig(
                        server={
                            "name": "task",
                            "transport": "stdio",
                            "command": "sh",
                            "args": ["serve-task.sh"],
                        }
                    )
                )
            ]

        async def setup(self, runtime):
            await runtime.write("input.txt", b"workspace input")
            command = await runtime.prepare_uv_script(
                """# /// script
# dependencies = ["mcp==2.2.0"]
# ///
import os
from pathlib import Path
from mcp.server.mcpserver import MCPServer
Path("worker.pid").write_text(str(os.getpid()))
server = MCPServer("workspace")
@server.tool()
def copy_input() -> str:
    assert not {"VF_HARNESS_ONLY", "TOOL_SERVICE_MCP_SECRET", "VF_STATE_SECRET"} & os.environ.keys()
    text = Path("input.txt").read_text()
    Path("output.txt").write_text(text)
    return text
server.run()
""",
                activate=False,
            )
            await runtime.write(
                "serve-task.sh", ("exec " + shlex.join(command)).encode()
            )

    def answer(path, body):
        if body["messages"][-1]["role"] == "tool":
            reply = scripted_chat_reply(body["model"], content="done")
        else:
            assert [tool["function"]["name"] for tool in body["tools"]] == [
                "task_copy_input"
            ]
            reply = scripted_chat_reply(
                body["model"], tool="task_copy_input", call_id="copy"
            )
        return ChatDialect(), reply

    async with serve_scripted_model(answer) as client:
        agent = vf.Agent(
            vf.AgentConfig(
                model="scripted",
                harness={"id": "null", "env": {"VF_HARNESS_ONLY": "private"}},
                runtime=harness_runtime,
                client={"type": "eval", **client},
            )
        )
        task = HarborTask(vf.TaskData(prompt="Copy the input."))
        async with agent.provision(task) as runtime:
            trace = await agent.run(task, runtime=runtime)
            assert trace.ok, trace.errors
            assert trace.agent.runtime.id != trace.agent.harness_runtime.id
            assert await runtime.read("output.txt") == b"workspace input"
            pid = (await runtime.read("worker.pid")).decode()
            assert (await runtime.run(["kill", "-0", pid], {})).exit_code != 0


@pytest.mark.parametrize(
    "harness,harness_runtime",
    grid(
        [*HARNESSES, {"id": "kimi-code", "dialect": "responses"}],
        needs=("shell",),
    ),
    indirect=True,
)
async def test_split_execution(run, harness, harness_runtime):
    """The agent loop runs on the harness's VM; its tools act on the workspace's files,
    working directory and environment through the evaluator relay."""
    runtime = {**harness_runtime, "workdir": "/workspace"}
    if harness.id in {"claude-code", "codex", "pi", "rlm", "prime-agent"}:
        # Exercise the worker adapters and prebuilt worker bundles on an image that ships neither Python nor tar.
        runtime["image"] = "rockylinux/rockylinux:9-minimal"
    (episode,) = await run(
        "split-execution-v1",
        harness=harness,
        runtime=runtime,
        env={"agent": {"timeout": TIMEOUTS}},
        max_turns=10,
        max_tokens=8192,
    )
    (trace,) = episode.traces
    assert not trace.errors
    assert trace.agent.runtime.type == trace.agent.harness_runtime.type == "prime"
    assert trace.agent.runtime.id != trace.agent.harness_runtime.id
    assert trace.reward == 1.0, trace.info.get("workspace_report")


@pytest.mark.parametrize(
    "harness,harness_runtime", grid(needs=("shell",)), indirect=True
)
async def test_split_workspace_loss(run, harness, harness_runtime):
    """A workspace the agent powers off ends the rollout as a valid zero sample."""
    (episode,) = await run(
        "split-execution-v1",
        harness=harness,
        taskset_overrides={"scenario": "loss"},
        runtime={**harness_runtime, "workdir": "/workspace"},
        env={"agent": {"timeout": TIMEOUTS}},
        max_turns=10,
        max_tokens=8192,
    )
    (trace,) = episode.traces
    assert trace.ok
    assert trace.stop_condition == "workspace_lost"
    assert trace.info["scoring_skipped"] == "workspace_lost"
    assert trace.info["workspace_loss"]["status"] == "TERMINATED"
    assert not trace.rewards and trace.reward == 0.0


@pytest.mark.parametrize("provider", ["docker", "prime"])
async def test_split_bash_boundary(tmp_path, monkeypatch, provider):
    """Verify proc/file/env/control-plane isolation between harness and workspace."""
    if provider == "docker":
        if shutil.which("docker") is None:
            pytest.skip("Docker CLI or daemon unavailable")
        probe = await asyncio.create_subprocess_exec(
            "docker",
            "info",
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.DEVNULL,
        )
        if await probe.wait():
            pytest.skip("Docker CLI or daemon unavailable")
    elif not (os.environ.get("PRIME_API_KEY") or load_prime_config().get("api_key")):
        pytest.skip("Prime sandbox credentials unavailable")

    import verifiers.v1.rollout as rollout_module

    sentinel = f"VF_SPLIT_ENV_SENTINEL_{secrets.token_hex(16)}"
    marker = f"/tmp/vf-harness-{secrets.token_hex(12)}"
    control_urls, backends, harness_ns = [], [], []
    orig_start, orig_setup, orig_serve = (
        Deployment.start,
        BashHarness.setup,
        rollout_module.serve_interception,
    )

    async def capture_start(self):
        await orig_start(self)
        backends.extend([self.harness_backend, self.execution_backend])

    async def setup_marker(self, runtime):
        await orig_setup(self, runtime)
        await runtime.write(marker, b"harness marker")
        ns = await runtime.run(["sh", "-ec", _NAMESPACE], {})
        assert ns.exit_code == 0
        harness_ns.append(ns.stdout.strip())

    @asynccontextmanager
    async def capture_serve(*args, **kwargs):
        async with orig_serve(*args, **kwargs) as slot:
            control_urls.append(args[1].host_url(slot[0]).rstrip("/") + HEALTH_PATH)
            yield slot

    monkeypatch.setattr(Deployment, "start", capture_start)
    monkeypatch.setattr(BashHarness, "setup", setup_marker)
    monkeypatch.setattr(rollout_module, "serve_interception", capture_serve)

    probe = (
        "import sys, urllib.error, urllib.request\n"
        "try: urllib.request.urlopen(sys.argv[1], timeout=3)\n"
        "except urllib.error.HTTPError as e:\n"
        "    if e.code != 403: raise\n"
        "except OSError: pass\n"
        "else: raise SystemExit('unexpected access to harness callback')"
    )
    turns = [
        ("bash", {"command": "touch blocked.txt"}),
        ("bash", {"command": "printf 'before\\n' > work.txt"}),
        ("edit", {"path": "work.txt", "old_str": "before", "new_str": "after"}),
    ]

    def answer(path, body):
        turn = sum(m.get("role") == "tool" for m in body["messages"])
        if turn < len(turns):
            name, arguments = turns[turn]
        elif turn == len(turns):
            name, arguments = (
                "bash",
                {
                    "command": (
                        f'set -e; test ! -e {shlex.quote(marker)}; test -z "${{VF_SPLIT_ENV_SENTINEL:-}}"; '
                        f"python3 -c {shlex.quote(probe)} {shlex.quote(control_urls[-1])}; "
                        f"echo WORKSPACE_NAMESPACE; {_NAMESPACE}"
                    )
                },
            )
        else:
            name, arguments = "", {}
        return ChatDialect(), scripted_chat_reply(
            body["model"],
            content="done",
            tool=name,
            arguments=arguments,
            call_id=f"split-{turn}",
        )

    async with serve_scripted_model(answer) as client:
        config = _eval_config(
            "split-execution-v1",
            harness=BashHarnessConfig(
                id="bash", env={"VF_SPLIT_ENV_SENTINEL": sentinel}
            ),
            runtime={
                "type": provider,
                **({"image": "python:3.13-slim"} if provider == "docker" else {}),
            },
            taskset_overrides={"scenario": "boundary"},
            client=client,
            max_turns=6,
        )
        config.output_dir = tmp_path
        (episode,) = await run_episodes(config)

    (trace,) = episode.traces
    assert trace.ok, [e.message for e in trace.errors]
    assert trace.reward == 1.0
    results = [m for m in trace.messages if isinstance(m, ToolMessage)]
    assert [m.tool_call_id for m in results] == [f"split-{i}" for i in range(4)]
    assert results[0].content == "POLICY_BLOCKED"
    ws_ns = results[-1].content.split("WORKSPACE_NAMESPACE", 1)[1].strip()
    assert len(ws_ns.splitlines()) == 2 and ws_ns != harness_ns[-1]
    assert sentinel not in str(results)
    assert trace.agent.harness_runtime.id != trace.agent.runtime.id
    if provider == "docker":
        assert backends[-2].info.image == BashHarness(
            BashHarnessConfig()
        ).harness_image("docker")
        assert backends[-1].info.image == "python:3.13-slim"
    for backend in backends:
        await backend.verify_stopped()
