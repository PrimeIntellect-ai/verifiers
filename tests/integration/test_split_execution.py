"""Split deployment: the harness on a VM of its own, its tools in the workspace."""

import hashlib
import json
import os
import re
import secrets
import shlex
import shutil
from contextlib import asynccontextmanager

import pytest
from conftest import (
    ENGINE_MODEL,
    _eval_config,
    scripted_chat_reply,
    serve_scripted_model,
)
from grid import grid, runtimes_grid

import verifiers.v1 as vf
from verifiers.v1.cli.run import run_episodes
from verifiers.v1.dialects.anthropic import AnthropicDialect
from verifiers.v1.dialects.chat import ChatDialect
from verifiers.v1.dialects.responses import ResponsesDialect
from verifiers.v1.harnesses.bash.harness import BashHarness, BashHarnessConfig
from verifiers.v1.harnesses.pi.harness import PiHarnessConfig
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
    grid(needs=("shell",)),
    indirect=True,
)
async def test_split_execution(run, harness, harness_runtime):
    """The harness VM runs the agent. Its tools use the workspace's files and environment."""
    await _check_split_execution(run, harness, harness_runtime)


@pytest.mark.parametrize(
    "harness,harness_runtime",
    grid(
        [
            {"id": "claude-code", "process_proxy": True},
            {"id": "pi", "process_proxy": True},
        ],
        needs=("shell",),
    ),
    indirect=True,
)
async def test_split_alternate_launchers(run, harness, harness_runtime):
    await _check_split_execution(run, harness, harness_runtime)


async def _check_split_execution(run, harness, harness_runtime):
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


@pytest.mark.prime
@pytest.mark.pi
@pytest.mark.parametrize("process_proxy", [True, "syscall"])
async def test_split_workspace_loss_keeps_training_tokens(run, tmp_path, process_proxy):
    """Only the vLLM replies are scripted. The final action powers off the Prime workspace."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(ENGINE_MODEL)
    # Pi kills its shell with SIGKILL on timeout. Verify the guest also stops
    # before powering it off with the last tool still in flight.
    commands = [
        {"command": "touch started; sleep 7; touch late", "timeout": 2},
        {
            "command": 'sleep 7; test -n "$VF_EXEC_ID" && test -f started && test ! -f late && cat input.txt'
        },
        {"command": "touch vf-poweroff; sleep 10"},
    ]
    samples = []

    def generate(path, body):
        assert path == "/inference/v1/generate"
        turn = len(samples)
        call = {"name": "bash", "arguments": commands[turn]}
        reply = f"<tool_call>\n{json.dumps(call)}\n</tool_call>"
        prompt = body["token_ids"]
        ids = tokenizer.encode(reply, add_special_tokens=False)
        ids.append(body["sampling_params"]["stop_token_ids"][0])
        # Distinct per position and exactly representable at trace JSON precision.
        logprobs = [-turn - (i + 1) / 16 for i in range(len(ids))]
        samples.append((prompt, ids, logprobs))
        choice = {
            "token_ids": ids,
            "logprobs": {
                "content": [
                    {"token": f"token_id:{token}", "logprob": lp}
                    for token, lp in zip(ids, logprobs, strict=True)
                ]
            },
            "finish_reason": "stop",
        }
        return ChatDialect(), {
            "request_id": f"gen-{turn}",
            "choices": [choice],
            "usage": {
                "prompt_tokens": len(prompt),
                "completion_tokens": len(ids),
                "total_tokens": len(prompt) + len(ids),
            },
        }

    async with serve_scripted_model(generate) as endpoint:
        (episode,) = await run(
            "split-execution-v1",
            harness=PiHarnessConfig(id="pi", process_proxy=process_proxy),
            taskset_overrides={"scenario": "loss"},
            runtime={"type": "prime", "workdir": "/workspace", "idle_timeout": 300},
            env={
                "retries": {},
                "agent": {"retries": {}, "timeout": {"setup": 180, "rollout": 90}},
            },
            model=ENGINE_MODEL,
            client={"type": "train", "api_key_var": "", **endpoint},
            reasoning_effort=None,
            max_turns=len(commands),
            max_tokens=128,
        )

    (saved,) = tmp_path.glob("*/traces.jsonl")
    for result in (episode, vf.WireEpisode.model_validate_json(saved.read_bytes())):
        (trace,) = result.traces
        assert result.ok and trace.ok and not trace.is_dropped, trace.errors
        assert trace.agent.runtime.type == trace.agent.harness_runtime.type == "prime"
        assert trace.agent.runtime.id != trace.agent.harness_runtime.id
        assert trace.stop_condition == trace.info["scoring_skipped"] == "workspace_lost"
        assert trace.info["workspace_loss"]["status"] == "TERMINATED"
        assert not trace.rewards and trace.reward == 0.0
        assert "timed out" in trace.tool_messages[0].content
        assert "workspace-only-input" in trace.tool_messages[1].content
        (branch,) = trace.branches
        assert trace.agent.trainable and branch.trainable
        sampled = [node for node in branch.nodes if node.sampled]
        assert len(samples) == len(sampled) == len(commands)
        for node, command, (prompt, ids, logprobs) in zip(
            sampled, commands, samples, strict=True
        ):
            (call,) = node.message.tool_calls
            assert call.name == "bash" and json.loads(call.arguments) == command
            assert node.token_ids[node.mask].tolist() == ids
            assert node.logprobs.tolist() == logprobs
            start = len(prompt)
            end = start + len(ids)
            assert branch.token_ids[:end].tolist() == prompt + ids
            assert branch.sampled_mask[start:end].all()
            assert branch.logprobs[start:end].tolist() == logprobs
        assert branch.sampled_mask.sum() == sum(len(ids) for _, ids, _ in samples)


@pytest.mark.prime
@pytest.mark.usefixtures("live_ctx")
async def test_native_child_inherits_workspace_files():
    agent = vf.Agent(
        vf.AgentConfig(
            model="scripted",
            harness={"id": "file-handoff"},
            runtime=vf.PrimeConfig(
                workdir="/workspace", idle_timeout=300, labels=["vf-ci"]
            ),
            client=vf.EvalClientConfig(api_key_var=""),
            checkpoint=None,
            retries={"max_retries": 0},
        )
    )
    trace = await agent.run(vf.Task(vf.TaskData(prompt="Check file handoff.")))
    assert trace.ok, trace.errors
    assert trace.agent.runtime.id != trace.agent.harness_runtime.id
    assert trace.info["fuse_stats"]["ops"]["handoff"] == 5


@pytest.mark.parametrize(
    "harness,harness_runtime",
    grid(["rlm", {"id": "prime-agent", "api": "openai-completions"}]),
    indirect=True,
)
async def test_workspace_kernel_keeps_state_without_harness_secrets(
    run, harness, harness_runtime, models
):
    """A second cell must see the first cell's state, even across a denial."""
    tool = "ipython" if harness.id == "rlm" else "python_repl"
    cells = [
        (
            "import os\nfrom pathlib import Path\n"
            "assert 'VF_HARNESS_ONLY' not in os.environ\n"
            "assert 'PRIME_AGENT_INTERCEPT_KEY' not in os.environ\n"
            "probe = os.environ['VF_WORKSPACE_PROBE']"
        )
    ]
    if harness.id == "rlm":
        cells += [
            "Path('blocked.txt').touch()",
            (
                "history = await rlm.history()\n"
                "assert any(m['role'] == 'tool' and m['content'] == 'POLICY_BLOCKED' "
                "for m in history.messages)\nprobe += '-checked'"
            ),
        ]
    expected = "workspace-value-checked" if harness.id == "rlm" else "workspace-value"
    cells.append(
        f"assert probe == {expected!r}\nPath('work.txt').write_text('after\\n')"
    )
    models.scripts["scripted"] = [(tool, {"code": code}) for code in cells]
    (episode,) = await run(
        "split-execution-v1",
        harness=harness.model_copy(update={"env": {"VF_HARNESS_ONLY": "private"}}),
        taskset_overrides={"scenario": "boundary"},
        runtime=harness_runtime,
        env={"agent": {"timeout": TIMEOUTS}},
        model="scripted",
        client=models.client,
        max_turns=len(cells) + 1,
    )
    (trace,) = episode.traces
    assert trace.ok and not trace.is_timeout, trace.errors
    assert trace.reward == 1.0, trace.tool_messages


@pytest.mark.prime
@pytest.mark.codex
@pytest.mark.usefixtures("live_ctx")
@pytest.mark.parametrize(
    "model,enabled", [("scripted", True), ("gpt-6.3-astra", False)]
)
async def test_codex_code_mode_runs_in_workspace(model, enabled):
    """Model metadata can select Code Mode independently of the explicit switch."""

    class ToolStream(ResponsesDialect):
        def stream_events(self, raw):
            item = raw["output"][0]
            if item["type"] == "message":
                return super().stream_events(raw)
            events = [
                (
                    "response.created",
                    {"response": {**raw, "status": "in_progress", "output": []}},
                ),
                (
                    "response.output_item.added",
                    {"output_index": 0, "item": {**item, "input": ""}},
                ),
                (
                    "response.custom_tool_call_input.delta",
                    {"output_index": 0, "item_id": item["id"], "delta": item["input"]},
                ),
                ("response.output_item.done", {"output_index": 0, "item": item}),
                ("response.completed", {"response": raw}),
            ]
            return [
                f"data: {json.dumps({'type': kind, 'sequence_number': i, **data})}\n\n".encode()
                for i, (kind, data) in enumerate(events)
            ]

    class Example(vf.Task):
        def runtime_env(self):
            return {"WHERE": "workspace"}

    # The nested shell and the JS host must see the same PID namespace. A
    # shared file alone would also be visible to a host running in the harness.
    command = r"""for f in /proc/[0-9]*/exe; do
        case $(readlink "$f") in */codex-code-mode-host) echo "host:$WHERE"; exit;; esac
    done; exit 1"""
    replies = []

    def sample(path, body):
        results = [i for i in body["input"] if i["type"] == "custom_tool_call_output"]
        if results:
            replies.append(results[-1]["output"])
            item = {
                "type": "message",
                "id": "msg_done",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "done", "annotations": []}],
            }
        else:
            item = {
                "type": "custom_tool_call",
                "id": "ctc_test",
                "call_id": "call_test",
                "name": "exec",
                "input": f"text(await tools.exec_command({json.dumps({'cmd': command})}))",
            }
            if not enabled:
                item["namespace"] = "functions"
        return ToolStream(), {
            "id": f"resp_{len(replies)}",
            "object": "response",
            "created_at": 0,
            "model": model,
            "status": "completed",
            "output": [{**item, "status": "completed"}],
            "parallel_tool_calls": True,
            "tool_choice": "auto",
            "tools": [],
            "usage": {"input_tokens": 100, "output_tokens": 8, "total_tokens": 108},
        }

    async with serve_scripted_model(sample) as endpoint:
        agent = vf.Agent(
            vf.AgentConfig(
                model=model,
                harness={"id": "codex", "code_mode": enabled, "web_search": "disabled"},
                runtime=vf.PrimeConfig(
                    workdir="/workspace", idle_timeout=300, labels=["vf-ci"]
                ),
                client=vf.EvalClientConfig(**endpoint, api_key_var=""),
                max_turns=3,
                checkpoint=None,
                timeout=TIMEOUTS,
                retries={"max_retries": 0},
            )
        )
        trace = await agent.run(Example(vf.TaskData(prompt="Check Code Mode.")))
    assert trace.ok and not trace.is_timeout, trace.errors
    assert trace.agent.runtime.id != trace.agent.harness_runtime.id
    assert "host:workspace" in json.dumps(replies), replies


@pytest.mark.prime
@pytest.mark.claude_code
@pytest.mark.usefixtures("live_ctx")
@pytest.mark.parametrize("process_proxy", [True, "syscall"])
async def test_native_shell_keeps_cwd_and_cancels_workspace_command(process_proxy):
    """Observe what the model actually receives through Claude's native tools."""

    class Example(vf.Task):
        async def setup(self, runtime):
            await runtime.write("marker", b"root-decoy")
            await runtime.write("sub/marker", b"relative-content")

        def runtime_env(self):
            return {"WHERE": "workspace"}

    steps = [
        ("Bash", {"command": "cd sub"}),
        ("Read", {"file_path": "marker"}),
        ("Bash", {"command": "cd nonexistent"}),
        ("Bash", {"command": 'pwd; echo "$WHERE:${ANTHROPIC_API_KEY+present}"'}),
        (
            "Bash",
            {"command": "sleep 1; echo finished > done", "run_in_background": True},
        ),
        (
            "Bash",
            {
                "command": "touch started; sleep 8; touch late",
                "run_in_background": True,
            },
        ),
        ("Bash", {"command": "sleep 1; test -f started && cat done"}),
        ("TaskStop", {}),
        ("Bash", {"command": "sleep 8; test ! -f late && echo cancelled"}),
    ]
    replies = await _run_native_tools(
        Example(vf.TaskData(prompt="Check the workspace.")),
        {"id": "claude-code", "process_proxy": process_proxy},
        steps,
    )
    assert "relative-content" in replies[1]["content"]
    assert replies[2]["is_error"]
    assert replies[3]["content"].splitlines()[:2] == ["/workspace/sub", "workspace:"]
    assert "background" in replies[4]["content"]
    assert replies[6]["content"].splitlines()[0] == "finished", replies[6:]
    assert not replies[7].get("is_error"), replies[7:]
    assert replies[8]["content"].splitlines()[0] == "cancelled", replies[7:]


@pytest.mark.prime
@pytest.mark.deepseek
@pytest.mark.usefixtures("live_ctx")
async def test_deepseek_waits_for_remote_shell_prompt():
    # The wrapped command exceeds the canonical terminal line limit. A second
    # call checks the persistent shell after the relay has polled a quiet PTY.
    commands = [
        "mkdir sub && cd sub && printf %s " + "x" * 5000 + " > data && wc -c < data",
        'sleep 1; echo "$PWD:$GIT_PAGER:${DEEPSEEK_API_KEY+present}"',
    ]
    replies = await _run_native_tools(
        vf.Task(vf.TaskData(prompt="Check the workspace.")),
        {"id": "deepseek", "process_proxy": "syscall"},
        [("bash", {"command": cmd}) for cmd in commands],
    )
    for reply, expected in zip(replies, ["5000", "/workspace/sub:cat:"], strict=True):
        (block,) = reply["content"]
        assert block["text"].splitlines() == [
            expected,
            "[Command finished with exit code 0]",
        ]


async def _run_native_tools(task, harness, steps):
    replies = []

    class ToolStream(AnthropicDialect):
        def stream_events(self, raw):
            block = raw["content"][0]
            if block["type"] == "text":
                return super().stream_events(raw)

            def event(kind, **fields):
                data = json.dumps({"type": kind, **fields})
                return f"event: {kind}\ndata: {data}\n\n".encode()

            return [
                event(
                    "message_start", message={**raw, "content": [], "stop_reason": None}
                ),
                event(
                    "content_block_start", index=0, content_block={**block, "input": {}}
                ),
                event(
                    "content_block_delta",
                    index=0,
                    delta={
                        "type": "input_json_delta",
                        "partial_json": json.dumps(block["input"]),
                    },
                ),
                event("content_block_stop", index=0),
                event(
                    "message_delta",
                    delta={"stop_reason": "tool_use", "stop_sequence": None},
                    usage={"output_tokens": 8},
                ),
                event("message_stop"),
            ]

    def sample(path, body):
        index = sum(m["role"] == "assistant" for m in body["messages"])
        if index:
            replies.append(
                next(
                    b
                    for b in body["messages"][-1]["content"]
                    if b["type"] == "tool_result"
                )
            )
        if index < len(steps):
            tool, args = steps[index]
            if tool == "TaskStop":
                match = re.search(r"background with ID: (\w+)", replies[5]["content"])
                assert match, replies[5]
                args = {"task_id": match[1]}
            block = {
                "type": "tool_use",
                "id": f"toolu_{index}",
                "name": tool,
                "input": args,
            }
        else:
            block = {"type": "text", "text": "done"}
        return ToolStream(), {
            "id": f"msg_{index}",
            "type": "message",
            "role": "assistant",
            "model": body["model"],
            "content": [block],
            "stop_reason": "tool_use" if index < len(steps) else "end_turn",
            "stop_sequence": None,
            "usage": {"input_tokens": 100, "output_tokens": 8},
        }

    async with serve_scripted_model(sample) as endpoint:
        agent = vf.Agent(
            vf.AgentConfig(
                model="claude-sonnet-4-6",
                harness=harness,
                runtime=vf.PrimeConfig(
                    workdir="/workspace", idle_timeout=300, labels=["vf-ci"]
                ),
                client=vf.EvalClientConfig(**endpoint, api_key_var=""),
                max_turns=len(steps) + 2,
                checkpoint=None,
                timeout={"setup": 180, "rollout": 90},
                retries={"max_retries": 0},
            )
        )
        trace = await agent.run(task)
    assert trace.ok and not trace.is_timeout, trace.errors
    assert trace.agent.runtime.id != trace.agent.harness_runtime.id
    assert len(replies) == len(steps)
    return replies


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
            base = slot.url(harness)
            probe = ["python3", "-I", "-c", _BOUNDARY_PROBE, base, HEALTH_PATH, marker]
            checked = await harness.run(probe, {})
            assert checked.exit_code == 0, checked.stderr
            harness_ns.append(json.loads(checked.stdout))
            credentials.extend((slot.model_secret, slot.state_secret))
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
