"""Split deployment: the harness on a VM of its own, its tools in the workspace."""

import hashlib
import json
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
from verifiers.v1.runtimes.backends.docker import cli
from verifiers.v1.runtimes.deployment import Deployment
from verifiers.v1.tasksets.harbor.toolset import HarborMCPAdapter, HarborMCPConfig
from verifiers.v1.types import ToolMessage
from verifiers.v1.utils.prime import load_prime_config

TIMEOUTS = {"setup": 900, "rollout": 300, "scoring": 60}
# Run the same network and namespace checks in both sandboxes. The scripted
# command can enter the trace, so pass only fingerprints to the workspace.
_BOUNDARY_PROBE = r"""
import glob, hashlib, json, os, sys, urllib.error, urllib.request
base, health, marker, *checks = sys.argv[1:]
assert os.path.exists(marker) == (not checks)
for path in (health, "/tool", "/execution"):
    req = urllib.request.Request(base + path, data=None if path == health else b"{}")
    try:
        with urllib.request.urlopen(req, timeout=5) as reply:
            status = reply.status
    except urllib.error.HTTPError as e:
        status = e.code
    except OSError:
        status = None
    if checks:
        assert status in (None, 403), (path, status)
    else:
        assert status == (200 if path == health else 401), (path, status)
if checks:
    assert "VF_SPLIT_ENV_SENTINEL" not in os.environ
    for path in glob.glob("/proc/*/environ"):
        try:
            data = open(path, "rb").read()
        except OSError:
            continue
        for check in checks:
            size, digest = check.split(":")
            n = int(size)
            for i in range(len(data) - n + 1):
                if hashlib.sha256(data[i:i+n]).hexdigest() == digest:
                    raise SystemExit(f"leaked secret in {path}")
print(json.dumps([open("/proc/sys/kernel/random/boot_id").read().strip(), os.readlink("/proc/self/ns/pid")]))
"""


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
    assert not {"VF_HARNESS_ONLY", "TOOL_SERVICE_MCP_SECRET", "VF_STATE_SECRET", "MCP_READY_FD"} & os.environ.keys()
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
    """The harness VM runs the agent. Its tools use the workspace's files and environment."""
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
async def test_split_bash_boundary(tmp_path, monkeypatch, provider, models):
    """Verify namespace, file, credential and network isolation end to end."""
    if provider == "docker":
        if shutil.which("docker") is None or (await cli("docker", "info")).exit_code:
            pytest.skip("Docker CLI or daemon unavailable")
    elif not (os.environ.get("PRIME_API_KEY") or load_prime_config().get("api_key")):
        pytest.skip("Prime sandbox credentials unavailable")

    import verifiers.v1.rollout as rollout_module

    sentinel = f"VF_SPLIT_ENV_SENTINEL_{secrets.token_hex(16)}"
    marker = f"/tmp/vf-harness-{secrets.token_hex(12)}"
    backends, harness_ns, credentials = [], [], [sentinel]
    orig_start, orig_serve = Deployment.start, rollout_module.serve_interception

    async def capture_start(self, harness):
        await orig_start(self, harness)
        backends.extend([self.harness_backend, self.execution_backend])

    @asynccontextmanager
    async def capture_serve(interception, harness, *args):
        async with orig_serve(interception, harness, *args) as slot:
            await harness.write(marker, b"harness marker")
            base = harness.host_url(slot[0]).rstrip("/")
            probe = ["python3", "-I", "-c", _BOUNDARY_PROBE, base, HEALTH_PATH, marker]
            checked = await harness.run(probe, {})
            assert checked.exit_code == 0, checked.stderr
            harness_ns.append(json.loads(checked.stdout))
            credentials.extend(s for s in slot[1:] if s)
            fingerprints = [
                f"{len(s)}:{hashlib.sha256(s.encode()).hexdigest()}"
                for s in credentials
            ]
            models.scripts["scripted"] = [
                ("bash", {"command": "touch blocked.txt"}),
                ("bash", {"command": "printf 'before\\n' > work.txt"}),
                ("edit", {"path": "work.txt", "old_str": "before", "new_str": "after"}),
                (
                    "edit",
                    {"path": "private.txt", "old_str": "before", "new_str": "after"},
                ),
                ("bash", {"command": shlex.join([*probe, *fingerprints])}),
            ]
            yield slot

    monkeypatch.setattr(Deployment, "start", capture_start)
    monkeypatch.setattr(rollout_module, "serve_interception", capture_serve)
    config = _eval_config(
        "split-execution-v1",
        harness=BashHarnessConfig(id="bash", env={"VF_SPLIT_ENV_SENTINEL": sentinel}),
        runtime={
            "type": provider,
            **({"image": "python:3.13-slim"} if provider == "docker" else {}),
        },
        taskset_overrides={"scenario": "boundary"},
        model="scripted",
        client=models.client,
        max_turns=6,
    )
    config.output_dir = tmp_path
    (episode,) = await run_episodes(config)
    (trace,) = episode.traces
    assert trace.ok, [e.message for e in trace.errors]
    assert trace.reward == 1.0
    assert len(credentials) > 1
    assert all(secret not in str(trace.messages) for secret in credentials)
    results = [m for m in trace.messages if isinstance(m, ToolMessage)]
    assert [m.tool_call_id for m in results] == [f"call_{i}" for i in range(1, 6)]
    assert results[0].content == "POLICY_BLOCKED"
    assert "Edited work.txt" in results[2].content
    assert "error:" in results[3].content
    (namespace,) = harness_ns
    assert json.loads(results[-1].content) != namespace
    assert trace.agent.harness_runtime.id != trace.agent.runtime.id
    if provider == "docker":
        assert backends[-2].info.image == BashHarness(
            BashHarnessConfig()
        ).harness_image("docker")
        assert backends[-1].info.image == "python:3.13-slim"
        assert "fuse_stats" not in trace.info
    else:
        assert trace.info["workspace_direct_lan"]
        assert trace.info["fuse_stats"]["ops"]["write"] > 0
    for backend in backends:
        await backend.verify_stopped()
