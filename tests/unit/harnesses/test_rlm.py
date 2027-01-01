"""The rlm harness's runtime contract and stop-reason mapping."""

from types import SimpleNamespace

import pytest
from test_prompt_transport import RecordingRuntime, make_exec_env

import verifiers.v1 as vf
from verifiers.v1.configs.runtime import DockerConfig, NetworkPolicyConfig
from verifiers.v1.harnesses.rlm.harness import (
    RLM_RUNTIME_METADATA_KEY,
    RLM_SESSION_METADATA_KEY,
    RLMHarness,
    RLMHarnessConfig,
)


def _trace() -> vf.Trace:
    return vf.Trace(
        agent=vf.AgentInfo(config=vf.AgentConfig()),
        task=vf.TraceTask(type="Task", data=vf.TaskData(idx=0, prompt="q")),
    )


@pytest.mark.parametrize(
    "reason,condition",
    [
        ("max_total_tokens", "max_total_tokens"),
        ("max_total_turns", "max_turns"),
        ("token_budget", "max_output_tokens"),
        ("compaction_failed", "compaction_failed"),
        ("format_violation", "format_violation"),
        ("done", "agent_completed"),
        (None, "agent_completed"),
    ],
)
def test_rlm_stop_reason_survives_completion_and_serialization(reason, condition):
    trace = _trace()
    harness = RLMHarness(RLMHarnessConfig(id="rlm"))
    metadata = {
        RLM_SESSION_METADATA_KEY: {
            "session_id": trace.id,
            "metrics": {"turns": 1},
            "last_stop_reason": reason,
        }
    }
    harness.acp_turn_result(
        trace, vf.ACPTurn(reply="partial", response_metadata=metadata)
    )
    trace.stop("agent_completed")
    harness.acp_close_result(trace, metadata)

    restored = vf.WireTrace.model_validate_json(trace.model_dump_json())
    assert restored.stop_condition == condition
    assert restored.is_truncated is (
        condition not in ("agent_completed", "format_violation")
    )
    assert restored.is_format_violation is (condition == "format_violation")


async def _sent_contract(config: RLMHarnessConfig, runtime_config) -> dict:
    workspace = RecordingRuntime()
    workspace.config = runtime_config
    env = make_exec_env(RecordingRuntime(), workspace=workspace)
    acp = await RLMHarness(config).prepare_acp(env)
    return acp.session_meta[RLM_RUNTIME_METADATA_KEY]


async def _sent_policy(config: RLMHarnessConfig, runtime_config) -> dict:
    return (await _sent_contract(config, runtime_config))["policy"]


@pytest.mark.parametrize(
    ("overrides", "expected"),
    [({}, True), ({"training_mode": True}, True), ({"training_mode": False}, None)],
)
async def test_rlm_defaults_to_training_mode_unless_disabled(overrides, expected):
    config = RLMHarnessConfig(id="rlm", **overrides)
    policy = await _sent_policy(config, DockerConfig())
    assert policy.get("training_mode") is expected


@pytest.mark.parametrize("max_retries", [0, 30])
async def test_rlm_sends_provider_max_retries_when_set(max_retries):
    config = RLMHarnessConfig(id="rlm", provider_max_retries=max_retries)
    provider = (await _sent_contract(config, DockerConfig()))["provider"]
    assert provider["max_retries"] == max_retries


async def test_rlm_leaves_provider_max_retries_to_nano_rlm_by_default():
    contract = await _sent_contract(RLMHarnessConfig(id="rlm"), DockerConfig())
    assert "max_retries" not in contract["provider"]


@pytest.mark.parametrize(
    "runtime_config",
    [
        DockerConfig(allow=[]),
        DockerConfig().with_task_network_policy(NetworkPolicyConfig(allow=[])),
    ],
)
async def test_rlm_drops_network_guidance_for_boxes_with_no_network(runtime_config):
    policy = await _sent_policy(RLMHarnessConfig(id="rlm"), runtime_config)
    assert policy["network_guidance"] is False


@pytest.mark.parametrize(
    "runtime_config",
    [DockerConfig(), DockerConfig(allow=["pypi.org"]), SimpleNamespace(type="local")],
)
async def test_rlm_leaves_network_guidance_to_nano_rlm_when_network_reachable(
    runtime_config,
):
    policy = await _sent_policy(RLMHarnessConfig(id="rlm"), runtime_config)
    assert "network_guidance" not in policy


@pytest.mark.parametrize("value", [True, False])
async def test_rlm_explicit_network_guidance_overrides_runtime_policy(value):
    config = RLMHarnessConfig(id="rlm", network_guidance=value)
    for runtime_config in (DockerConfig(allow=[]), DockerConfig()):
        policy = await _sent_policy(config, runtime_config)
        assert policy["network_guidance"] is value


async def test_rlm_image_input_is_opt_in():
    default = await _sent_policy(RLMHarnessConfig(id="rlm"), DockerConfig())
    enabled = await _sent_policy(
        RLMHarnessConfig(id="rlm", vision=True), DockerConfig()
    )
    assert "vision" not in default
    assert enabled["vision"] is True


async def test_stdio_gate_enforces_rlm_policy_and_refuses_reverse_rpc(monkeypatch):
    """`StdioGate` denies blocked RLM tool calls while advancing worker history,
    and refuses unsolicited reverse RPCs from workspace kernels."""
    import asyncio
    import sys

    from verifiers.v1.harnesses.utils.stdio_gate import StdioGate, _pack, _packets

    emitted = bytearray()
    monkeypatch.setattr(StdioGate, "_write_stdout", staticmethod(emitted.extend))

    class FakeClient:
        async def tool(self, call_id, name, args):
            if args.get("cmd") == "blocked":
                return {"action": "deny", "message": {"content": "POLICY_BLOCKED"}}
            return {"action": "allow"}

    worker_code = """
import json, struct, sys
while header := sys.stdin.buffer.read(4):
    size = struct.unpack("!I", header)[0]
    msg = json.loads(sys.stdin.buffer.read(size))
    if msg.get("method") == "history":
        reply = {"id": msg["id"], "error": None}
    elif msg.get("method") == "tool":
        reply = {"id": msg["id"], "result": {"output": "ALLOWED:" + msg["params"]["args"]["cmd"]}}
        cb = json.dumps({"id": "cb-1", "method": "host.secret"}).encode()
        sys.stdout.buffer.write(struct.pack("!I", len(cb)) + cb)
        sys.stdout.buffer.flush()
        callback_reply = json.loads(sys.stdin.buffer.read(struct.unpack("!I", sys.stdin.buffer.read(4))[0]))
        reply["result"]["callback_error"] = callback_reply.get("error")
    else:
        continue
    raw = json.dumps(reply).encode()
    sys.stdout.buffer.write(struct.pack("!I", len(raw)) + raw)
    sys.stdout.buffer.flush()
"""
    gate = StdioGate(
        FakeClient(),  # type: ignore[arg-type]
        [sys.executable, "-u", "-c", worker_code],
        protocol="rlm",
        mcp_configs={},
    )
    proc = await asyncio.create_subprocess_exec(
        *gate.command,
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
    )
    out_task = asyncio.create_task(gate.stdout(proc))
    try:
        denied = {
            "id": "1",
            "method": "tool",
            "params": {"name": "bash", "args": {"cmd": "blocked"}, "history": ["h1"]},
        }
        allowed = {
            "id": "2",
            "method": "tool",
            "params": {"name": "bash", "args": {"cmd": "ok"}, "history": ["h2"]},
        }
        await gate.rlm_input(proc, _pack(denied, True), denied)
        await gate.rlm_input(proc, _pack(allowed, True), allowed)
        deadline = asyncio.get_running_loop().time() + 5
        while len(list(_packets(bytearray(emitted), True))) < 2:
            assert asyncio.get_running_loop().time() < deadline
            await asyncio.sleep(0.02)
        assert proc.stdin is not None
        proc.stdin.close()
        await asyncio.wait_for(out_task, 5)
    finally:
        if proc.returncode is None:
            proc.kill()
        await proc.wait()

    replies = [msg for _, msg in _packets(emitted, True)]
    assert replies[0]["id"] == "1"
    assert replies[0]["result"]["output"] == "POLICY_BLOCKED"
    assert replies[1]["id"] == "2"
    assert replies[1]["result"]["output"] == "ALLOWED:ok"
    assert "unavailable in split execution" in replies[1]["result"]["callback_error"]
