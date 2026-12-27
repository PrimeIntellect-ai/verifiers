"""Unit and integration tests for verifiers v1 KV-cache weight-space programming."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from typing import Any, ClassVar
from unittest.mock import AsyncMock

import pytest

from verifiers.v1.clients.client import ModelContext, ModelRoute, resolve_client
from verifiers.v1.configs.client import TrainClientConfig
from verifiers.v1.harnesses.rlm.harness import (
    KV_SYSTEM_PROMPT,
    RLMHarnessConfig,
)
from verifiers.v1.interception.server import InterceptionServer
from verifiers.v1.kv import (
    KV_MUTATION_PROGRAM_INFO_KEY,
    KV_SKILL_DIR,
    KVSessionController,
    KVTrainClient,
    MutationProgram,
    StagedOp,
    compile_staged_ops,
)
from verifiers.v1.session import RolloutSession
from verifiers.v1.task import TaskData
from verifiers.v1.trace import Trace

# Ensure the bundled pure-Python `kv` RLM skill package is importable directly in tests
_KV_SKILL_SRC = str(KV_SKILL_DIR / "src")
if _KV_SKILL_SRC not in sys.path:
    sys.path.insert(0, _KV_SKILL_SRC)

from kv.client import KVApiError, KVClient, Span


# ---------------------------------------------------------------------------
# 1. Op Coalescer & Lowering Compiler (`compile_staged_ops`)
# ---------------------------------------------------------------------------
def test_affine_fusion_and_identity_elimination():
    staged = [
        StagedOp(kind="scale", positions=[10, 11, 12], k_scale=2.0, v_scale=0.5, scope="full_attn"),
        StagedOp(
            kind="affine",
            positions=[10, 11],
            k_scale=0.5,
            k_bias=0.25,
            v_scale=2.0,
            v_bias=0.0,
            scope="full_attn",
        ),
        # Position 12 scaled back to identity -> should be completely eliminated!
        StagedOp(kind="scale", positions=[12], k_scale=0.5, v_scale=2.0, scope="full_attn"),
    ]
    res = compile_staged_ops(staged, live_len=64, unit_block_size=64)
    # Only positions [10, 11] survive with effective k_scale=1.0, k_bias=0.25, v_scale=1.0, v_bias=0.0
    assert len(res.ops) == 1
    op = res.ops[0]
    assert op.op == "affine_kv"
    assert op.positions == [10, 11]
    assert pytest.approx(op.k_scale) == 1.0
    assert pytest.approx(op.k_bias) == 0.25
    assert pytest.approx(op.v_scale) == 1.0
    assert pytest.approx(op.v_bias) == 0.0
    assert res.fused_affine_ops == 2


def test_block_aligned_zero_copy_eviction_and_partial_remap():
    # Live length = 160, unit_block_size = 64 -> blocks 0 ([0..64)) and 1 ([64..128)) are full blocks.
    # Evict full block 1 ([64..128)) PLUS partial positions [10, 130, 131].
    evict_pos = list(range(64, 128)) + [10, 130, 131]
    res = compile_staged_ops([StagedOp(kind="evict", positions=evict_pos)], live_len=160, unit_block_size=64)

    assert res.zero_copy_blocks_freed == 1
    assert res.compacted_tokens_evicted == 3
    assert len(res.ops) == 2
    assert res.ops[0].op == "evict_blocks"
    assert res.ops[0].blocks == [1]
    # After block 1 (64 tokens) is dropped, pos 10 stays 10; pos 130, 131 shift left by 64 -> 66, 67!
    assert res.ops[1].op == "evict_and_compact_tokens"
    assert res.ops[1].positions == [10, 66, 67]


def test_pin_protection_and_dead_write_elimination():
    staged = [
        # Write on position 20 (evicted below, not read as copy source -> eliminated!)
        StagedOp(kind="scale", positions=[20], k_scale=3.0),
        # Write on position 5 (pinned, so NOT evicted -> kept!)
        StagedOp(kind="scale", positions=[5], k_scale=1.5),
        # Write on position 30 (read as copy source into 6 before eviction -> MUST be kept!)
        StagedOp(kind="scale", positions=[30], k_scale=2.0),
        StagedOp(kind="copy", src_positions=[30], positions=[6], alpha=0.5),
        StagedOp(kind="evict", positions=[5, 20, 30]),
    ]
    res = compile_staged_ops(staged, live_len=64, pinned_positions={5}, unit_block_size=64)

    assert res.protected_pinned_count == 1
    assert res.evicted_positions == [20, 30]
    # Verify pos 20 write was eliminated, while pos 5 & pos 30 writes + copy + evict survived
    scale_positions = [p for o in res.ops if o.op == "scale_kv" for p in (o.positions or [])]
    assert 20 not in scale_positions
    assert 5 in scale_positions
    assert 30 in scale_positions
    assert any(o.op == "copy_span_kv" and o.src_positions == [30] and o.positions == [6] for o in res.ops)
    assert res.ops[-1].op == "evict_and_compact_tokens"
    assert res.ops[-1].positions == [20, 30]


def test_merge_lowering_weights_and_source_eviction():
    # Merge two 4-token spans [10..14) and [20..24) into dst [0..4) with weights [0.5, 0.25, 0.25]
    staged = [
        StagedOp(
            kind="merge",
            src_groups=[[10, 11, 12, 13], [20, 21, 22, 23]],
            positions=[0, 1, 2, 3],
            weights=[0.5, 0.25, 0.25],
            evict_sources=True,
            scope="full_attn",
        )
    ]
    res = compile_staged_ops(staged, live_len=64, unit_block_size=64)
    copies = [o for o in res.ops if o.op == "copy_span_kv"]
    assert len(copies) == 2
    # Step 1: dst <- (2/3)*dst + (1/3)*src0 -> alpha = 0.25 / (0.5 + 0.25) = 1/3
    assert pytest.approx(copies[0].alpha) == 1.0 / 3.0
    # Step 2: dst <- (3/4)*dst + (1/4)*src1 -> alpha = 0.25 / (0.75 + 0.25) = 0.25
    assert pytest.approx(copies[1].alpha) == 0.25
    assert res.evicted_positions == [10, 11, 12, 13, 20, 21, 22, 23]


# ---------------------------------------------------------------------------
# 2. Controller Span Tracking, Remapping & InterceptionServer `/kv/{cap}` E2E
# ---------------------------------------------------------------------------
def _make_dummy_trace() -> Trace:
    from verifiers.v1.configs.agent import AgentConfig
    from verifiers.v1.trace import AgentInfo, TraceTask

    return Trace(
        id="tr-kv-test-001",
        task=TraceTask(type="KVTestTask", data=TaskData(prompt="hi")),
        agent=AgentInfo(config=AgentConfig(harness=RLMHarnessConfig(id="rlm", kv_programming=True))),
    )


@pytest.mark.asyncio
async def test_controller_span_remapping_and_interception_http_roundtrip():
    trace = _make_dummy_trace()
    ctrl = KVSessionController(
        trace=trace,
        vllm_base_url="http://127.0.0.1:8000/v1",
        unit_block_size=8,
        auto_pin_system=True,
    )
    # Mock vLLM RPCs so we test the full HTTP stack without a live GPU
    vocab = [f"tok{i} " for i in range(64)]
    vocab[12] = "SECRET_CODE "
    vocab[13] = "9942 "
    ctrl.bind_decoder(lambda toks: "".join(vocab[t % len(vocab)] for t in toks))
    rpc_calls: list[tuple[str, dict[str, Any]]] = []

    async def fake_rpc(op: str, payload: dict[str, Any] | None = None) -> Any:
        rpc_calls.append((op, payload or {}))
        if op == "anatomy":
            return {
                "num_blocks": 256,
                "groups": [
                    {"group_id": 0, "kind": "full_attn", "block_size": 8, "sliding_window": None},
                    {"group_id": 1, "kind": "swa_attn", "block_size": 8, "sliding_window": 16},
                ],
            }
        if op == "pool_stats":
            return {"num_blocks": 256, "free_blocks": 240, "unit_block_size": 8}
        if op == "kv_stats":
            n = len(payload["positions"])
            return {
                "positions": payload["positions"],
                "layers": [],
                "per_position_k_norm": [1.0 + 0.1 * i for i in range(n)],
                "per_position_v_norm": [0.5 + 0.05 * i for i in range(n)],
            }
        if op == "probe_attention":
            n = len(payload["key_positions"])
            return {
                "query_positions": payload["query_positions"],
                "key_positions": payload["key_positions"],
                "metric": payload.get("metric", "softmax"),
                "layers": [],
                "mean_over_layers": [1.0 / max(n, 1)] * n,
            }
        if op == "apply_batch":
            return {"records": [{"op": item["op"]} for item in payload["mutation_ops"]], "free_blocks": 241}
        raise AssertionError(f"Unexpected RPC {op}")

    ctrl._rpc = fake_rpc  # type: ignore[method-assign]
    ctrl._http.post = AsyncMock()  # type: ignore[method-assign]

    # Simulate Turn 0: 24 prompt tokens ([0..8)=system, [8..16)=user with SECRET_CODE 9942, [16..24)=tool distractor) + 5 gen tokens
    ctrl.record_turn(
        turn_idx=0,
        vllm_input_token_ids=list(range(24)),
        completion_ids=[30, 31, 32, 33, 34],
        completion_logprobs=[-0.1, -0.2, -0.3, -0.4, -0.5],
        message_spans=[("system", 0, 8), ("user", 8, 16), ("tool", 16, 24)],
        free_blocks=240,
    )
    # 24 input + 4 computed gen tokens (trailing token 34 is pending)
    assert len(ctrl.live_tokens) == 28

    # Mount on real InterceptionServer and exercise the actual pure-Python `kv` skill SDK over HTTP!
    server = InterceptionServer()
    await server.start()
    try:
        client_cfg = TrainClientConfig(base_url="http://127.0.0.1:8000/v1", kv_programming=True)
        route = ModelRoute(ModelContext(model="inkling2", client=client_cfg))
        session = RolloutSession(route=route, trace=trace)
        session.kv_controller = ctrl
        model_secret, state_secret = server.register(session)
        kv_url, kv_token = server.register_kv(model_secret)

        sdk = KVClient(base_url=kv_url, token=kv_token)
        bad_sdk = KVClient(base_url=kv_url, token="wrong-token")

        # Run blocking urllib SDK calls off the event loop (just like an external IPython kernel process)
        def exercise_sdk() -> dict[str, Any]:
            # Bad token must be rejected with 401
            with pytest.raises(KVApiError, match="401"):
                bad_sdk.info()

            info0 = sdk.info()
            assert info0["live_tokens"] == 28
            assert info0["pinned_tokens"] == 8  # system message auto-pinned!

            msgs = sdk.messages()
            assert [m.role for m in msgs] == ["system", "user", "tool"]
            assert msgs[0].pinned is True
            assert msgs[2].block_aligned is True  # [16..24) is block 2 (size 8)!

            hits = sdk.find("SECRET_CODE 9942")
            assert len(hits) == 1
            assert hits[0].start == 12 and hits[0].end == 14
            sdk.tag("needle", hits[0])
            sdk.pin("needle")

            st = sdk.stats(msgs[1])
            assert len(st["per_position_k_norm"]) == 8
            att = sdk.probe_attention(sdk.turns()[-1], msgs[1], value_weighted=True)
            assert len(att["mean_over_layers"]) == 8

            # Stage: scale needle twice (fuses to 1 op!), try evicting system (pinned -> protected!) + tool block (block-aligned -> zero-copy!)
            sdk.scale("needle", k=1.5, v=1.0, scope="full_attn")
            sdk.scale("needle", k=2.0, v=1.2, scope="full_attn")
            sdk.evict(msgs[0])  # protected by auto-pin!
            sdk.evict(msgs[2])  # full block [16..24) -> zero-copy evict_blocks([2])!
            receipt = sdk.commit()

            # Verify live positions after eviction of [16..24): 28 -> 20 tokens!
            info1 = sdk.info()
            assert info1["live_tokens"] == 20
            # Needle tag [12..14) stays intact; Turn 0 gen span shifted from [24..28) -> [16..20)!
            turns_after = sdk.turns()
            gen_span = next(t for t in turns_after if t.id == "turn:0:gen")
            assert gen_span.start == 16 and gen_span.end == 20
            assert "SECRET_CODE 9942" in sdk.read_text("needle")
            return receipt

        receipt = await asyncio.to_thread(exercise_sdk)
        assert receipt["tokens_evicted"] == 8
        assert receipt["zero_copy_blocks_freed"] == 1
        assert receipt["protected_pinned_count"] == 8
        assert receipt["fused_affine_ops"] == 1
        assert receipt["ops"] == ["scale_kv", "evict_blocks"]

        # Verify authoritative MutationProgram was persisted onto trace.info
        prog_json = trace.info[KV_MUTATION_PROGRAM_INFO_KEY]
        prog = MutationProgram.from_json(prog_json)
        assert len(prog.segments) == 1
        assert [e.op for e in prog.segments[0].edits_after_turn] == ["scale_kv", "evict_blocks"]
        assert prog.segments[0].edits_after_turn[0].k_scale == pytest.approx(3.0)
        assert prog.segments[0].edits_after_turn[1].blocks == [2]

        server.unregister(model_secret, state_secret)
    finally:
        await ctrl.close()
        await server.stop()


def test_rlm_harness_kv_programming_config_and_client_resolution():
    cfg = RLMHarnessConfig(kv_programming=True, kv_subagent_mode="shared_dag")
    assert cfg.compaction is False
    assert any(isinstance(s, Path) and s.name == "kv" for s in cfg.skills)
    assert (KV_SKILL_DIR / "SKILL.md").is_file()
    assert (KV_SKILL_DIR / "pyproject.toml").is_file()
    assert "kv.probe_attention" in KV_SYSTEM_PROMPT

    client_cfg = TrainClientConfig(
        base_url="http://127.0.0.1:8000/v1",
        kv_programming=True,
        kv_subagent_mode="shared_dag",
    )
    client = resolve_client(client_cfg)
    assert isinstance(client, KVTrainClient)


@pytest.mark.asyncio
async def test_multiagent_registry_modes_editable_snapshot_and_import_span():
    from verifiers.v1.kv import KVRolloutRegistry, KVSubagentConfig

    # 1. Verify mode='isolated' cleanly rejects snapshot / cross-agent ops
    trace_iso = _make_dummy_trace()
    trace_iso.id = "trace-kv-iso"
    reg_iso = KVRolloutRegistry(
        trace=trace_iso,
        vllm_base_url="http://127.0.0.1:18999/v1",
        unit_block_size=8,
        subagent_config=KVSubagentConfig(mode="isolated"),
    )
    root_iso = await reg_iso.get_or_create_agent("root")
    root_iso.record_turn(
        turn_idx=0,
        vllm_input_token_ids=list(range(16)),
        completion_ids=[100, 101],
        completion_logprobs=[-0.1, -0.2],
        message_spans=[("user", 0, 16)],
    )
    with pytest.raises(PermissionError, match="mode='isolated'"):
        await reg_iso.handle_rpc("snapshot", {"_caller_id": "root"})
    await reg_iso.close()

    # 2. Full 'shared_dag' E2E through real InterceptionServer + pure-Python KVClient SDK
    trace = _make_dummy_trace()
    trace.id = "trace-kv-dag"
    reg = KVRolloutRegistry(
        trace=trace,
        vllm_base_url="http://127.0.0.1:18999/v1",
        unit_block_size=8,
        auto_pin_system=True,
        subagent_config=KVSubagentConfig(
            mode="shared_dag",
            max_parked_kv_sessions=4,
            detach_cross_agent_kv=False,
        ),
    )

    rpc_log: list[tuple[str, dict[str, Any]]] = []

    class _FakeResp:
        headers: ClassVar[dict] = {}

        def __init__(self, data: dict[str, Any]):
            self.status_code = 200
            self._data = data
            self.text = json.dumps(data)

        def json(self) -> dict[str, Any]:
            return self._data

        def raise_for_status(self) -> None:
            return None

    async def fake_http_post(path: str, json: dict[str, Any] | None = None, **kwargs: Any):
        payload = dict(json or {})
        op = payload.get("op", path)
        params = dict(payload.get("payload") or {})
        rpc_log.append((str(op), payload))
        if path == "/kv_lab/session/close":
            return _FakeResp({"ok": True, "result": {"closed": True}})
        if op == "inspect":
            return _FakeResp({"ok": True, "result": {"num_computed_tokens": 0, "num_tokens": 0, "free_blocks": 500}})
        if op == "clone_session":
            return _FakeResp({"ok": True, "result": {"snapshot_id": params["snapshot_id"], "num_computed_tokens": 25, "free_blocks": 500}})
        if op == "release_snapshot":
            return _FakeResp({"ok": True, "result": {"released": True, "free_blocks": 500}})
        if op == "apply_batch":
            return _FakeResp({"ok": True, "result": {"free_blocks": 502, "num_ops": len(params.get("ops") or [])}})
        if op == "kv_stats":
            return _FakeResp({"ok": True, "result": {"layers": [], "per_position_k_norm": [1.0] * len(params.get("positions") or [1])}})
        return _FakeResp({"ok": True, "result": {"ok": True}})

    reg._http.post = AsyncMock(side_effect=fake_http_post)

    vocab = {i: f"tok{i} " for i in range(400)}
    vocab[12] = "FACT_A "
    vocab[13] = "ALPHA "
    vocab[305] = "FACT_B "
    vocab[306] = "BRAVO "

    root_ctrl = await reg.get_or_create_agent("root")
    root_ctrl.bind_decoder(lambda toks: "".join(vocab.get(t, f"<{t}> ") for t in toks))
    root_ctrl.record_turn(
        turn_idx=0,
        vllm_input_token_ids=list(range(24)),
        completion_ids=[200, 201],
        completion_logprobs=[-0.1, -0.2],
        message_spans=[("system", 0, 8), ("user", 8, 24)],
        free_blocks=500,
    )
    reg.record_agent_branch("root", 0)

    server = InterceptionServer()
    await server.start()
    try:
        client_cfg = TrainClientConfig(base_url="http://127.0.0.1:18999/v1", kv_programming=True)
        route = ModelRoute(ModelContext(model="inkling2", client=client_cfg))
        session = RolloutSession(route=route, trace=trace)
        session.kv_controller = reg
        model_secret, state_secret = server.register(session)
        kv_url, kv_token = server.register_kv(model_secret)

        root_sdk = KVClient(base_url=kv_url, token=kv_token, caller_id="root")

        def step1_snapshot_and_edit():
            snap = root_sdk.snapshot()
            assert snap.snapshot_id.startswith("snap_")
            # Edit the CoW snapshot without mutating root! (Preserve final 3 sconv tail tokens [22..25))
            snap.scale(snap.slice(10, 14), k=1.5, v=1.2, scope="full_attn")
            snap.evict(snap.slice(14, 22))
            rec = snap.commit()
            assert rec["tokens_evicted"] == 8
            # Root live length is STILL 25 (24 + 1 computed gen token) untouched!
            assert root_sdk.info()["live_tokens"] == 25
            return snap

        snap = await asyncio.to_thread(step1_snapshot_and_edit)

        # Register spawn ticket & verify InterceptionServer ticket stripping on Turn 0 body
        reg_res = await reg.handle_rpc(
            "register_spawn",
            {"_caller_id": "root", "snapshot_id": snap.snapshot_id, "name": "worker_b", "keep_kv": True},
        )
        ticket = reg_res["ticket"]
        body = {"messages": [{"role": "user", "content": reg_res["prefix"] + "Find FACT_B"}]}
        stripped = reg.strip_and_bind_spawn_ticket("child-uuid-1", body)
        assert stripped == ticket
        assert body["messages"][0]["content"] == "Find FACT_B"

        # Boot child agent -> inherits edited snapshot tokens (len = 25 - 8 = 17!)
        child_ctrl = await reg.get_or_create_agent("child-uuid-1")
        assert child_ctrl.init_snapshot_id == snap.snapshot_id
        assert len(child_ctrl.live_tokens) == 17
        assert child_ctrl.fork_from is not None
        assert child_ctrl.fork_from.parent_agent_id == "root"
        assert len(child_ctrl.fork_from.fork_edits) == 2

        child_ctrl.bind_decoder(lambda toks: "".join(vocab.get(t, f"<{t}> ") for t in toks))
        child_ctrl.record_turn(
            turn_idx=0,
            vllm_input_token_ids=[300, 301, 302, 303, 304, 305, 306, 307],
            completion_ids=[350, 351],
            completion_logprobs=[-0.2, -0.3],
            message_spans=[("user", 0, 8)],
            free_blocks=495,
        )
        reg.record_agent_branch("child-uuid-1", 1)

        # While child is GENERATING, kv.of(child).evict() must raise AgentBusyError (HTTP 409)
        child_ctrl.state = "GENERATING"
        with pytest.raises(KVApiError, match="currently generating"):
            await asyncio.to_thread(lambda: root_sdk.of("worker_b").evict(Span.from_positions([17], agent_id="child-uuid-1")))
        child_ctrl.state = "IDLE_PARKED"

        def step2_inspect_import_and_chain():
            child_view = root_sdk.of("worker_b")
            hits = child_view.find("FACT_B")
            assert len(hits) == 1
            child_span = hits[0]
            assert child_span.agent_id == "child-uuid-1"

            # Passing foreign child_span directly to root_sdk.scale() must fail loudly!
            with pytest.raises(KVApiError, match="import_span"):
                root_sdk.scale(child_span, k=2.0)

            # Splice child_span into root (append=True) and chain scale() in the SAME commit!
            imported = root_sdk.import_span(child_span, dst=None, scope="all_attn")
            assert imported.agent_id == "root"
            assert imported.start == 25
            assert imported.length == child_span.length
            root_sdk.scale(imported, k=1.4, v=1.1, scope="full_attn")
            rec = root_sdk.commit()
            assert rec["ops"] == ["import_span_kv", "scale_kv"]
            assert root_sdk.info()["live_tokens"] == 25 + child_span.length

            # Verify children() & release()
            kids = root_sdk.children()
            assert len(kids) == 1 and kids[0]["name"] == "worker_b"
            child_view.release()
            snap.release()
            return rec

        await asyncio.to_thread(step2_inspect_import_and_chain)

        # Verify unified multi-agent DAG MutationProgram persisted onto trace.info
        prog = MutationProgram.from_json(trace.info[KV_MUTATION_PROGRAM_INFO_KEY])
        assert prog.is_multi_agent()
        assert len(prog.agents) == 2
        agent_map = {a.agent_id: a for a in prog.agents}
        assert agent_map["root"].branch_index == 0
        assert agent_map["child-uuid-1"].branch_index == 1
        assert agent_map["child-uuid-1"].fork_from is not None
        assert len(agent_map["child-uuid-1"].fork_from.fork_edits) == 2
        root_edits = agent_map["root"].segments[0].edits_after_turn
        assert [e.op for e in root_edits] == ["import_span_kv", "scale_kv"]
        assert root_edits[0].src_agent_id == "child-uuid-1"
        assert root_edits[0].append is True

        server.unregister(model_secret, state_secret)
    finally:
        await reg.close()
        await server.stop()


@pytest.mark.asyncio
async def test_text_compaction_controller_rotation_and_dag_pointer_rewrite():
    """Verify `KVRolloutRegistry.rotate_agent_controller` handles text-level RLM compaction:
    - Archives pre-compaction controller under `<agent_id>__seg0` and closes its vLLM session
    - Rewrites any pre-existing child `fork_from.parent_agent_id` to `<agent_id>__seg0`
    - Allocates a fresh post-compaction controller under `<agent_id>` with new `session_id`
    - Persists independent per-branch MutationPrograms on `trace.info` cleanly.
    """
    from verifiers.v1.kv.controller import KVRolloutRegistry
    from verifiers.v1.kv.types import (
        KV_MUTATION_PROGRAM_INFO_KEY,
        KV_MUTATION_PROGRAMS_INFO_KEY,
        KVSubagentConfig,
        MutationProgram,
    )

    trace = _make_dummy_trace()
    reg = KVRolloutRegistry(
        trace=trace,
        vllm_base_url="http://127.0.0.1:8000/v1",
        unit_block_size=8,
        auto_pin_system=False,
        subagent_config=KVSubagentConfig(mode="shared_dag"),
    )

    closed_sessions: list[str] = []

    async def _fake_post(path: str, json: dict | None = None, **kwargs):
        class _Resp:
            headers: ClassVar[dict] = {}
            status_code = 200
            text = "ok"

            def __init__(self, body):
                self._body = body

            def raise_for_status(self):
                pass

            def json(self):
                return self._body

        payload = json or {}
        if path == "/kv_lab/session/close":
            closed_sessions.append(str(payload.get("session_id")))
            return _Resp({"status": "ok", "result": {"closed": True}})
        if path == "/kv_lab_rpc":
            op = payload.get("op")
            p = payload.get("payload", {})
            if op == "clone_session":
                return _Resp({"status": "ok", "result": {"snapshot_id": p["snapshot_id"], "free_blocks": 100}})
            return _Resp({"status": "ok", "result": {"free_blocks": 100}})
        return _Resp({"status": "ok", "result": {}})

    reg._http.post = _fake_post  # type: ignore[method-assign]

    try:
        # 1. Pre-compaction Branch 0 on root + a KV edit + a snapshot/child forked before compaction
        root = await reg.get_or_create_agent("root")
        root.record_turn(
            turn_idx=0,
            vllm_input_token_ids=list(range(10, 22)),
            completion_ids=[100, 101, 102],
            completion_logprobs=[-0.1, -0.2, -0.3],
        )
        await reg.handle_rpc("stage", {"agent_id": "root", "kind": "scale", "target": [0, 1, 2], "k_scale": 1.5})
        await reg.handle_rpc("commit", {"agent_id": "root"})
        root.branch_index = 0

        snap_res = await reg.handle_rpc("snapshot", {"agent_id": "root"})
        snap_id = snap_res["snapshot_id"]
        tk = await reg.handle_rpc("register_spawn", {"agent_id": "root", "snapshot_id": snap_id, "name": "w1"})
        reg.strip_and_bind_spawn_ticket("child-1", {"messages": [{"role": "user", "content": tk["prefix"] + "go"}]})
        child = await reg.get_or_create_agent("child-1")
        child.record_turn(
            turn_idx=0,
            vllm_input_token_ids=[200, 201],
            completion_ids=[202, 203],
            completion_logprobs=[-0.1, -0.2],
        )
        child.branch_index = 1

        old_sess_id = root.session_id
        # 2. Text compaction fires! Rotate root onto a fresh post-compaction controller
        new_root = await reg.rotate_agent_controller("root")
        assert old_sess_id in closed_sessions, "Pre-compaction vLLM session must be closed immediately"
        assert new_root.session_id != old_sess_id
        assert new_root.session_started is False
        assert "root__seg0" in reg.agents
        assert child.fork_from is not None and child.fork_from.parent_agent_id == "root__seg0"

        # 3. Post-compaction Branch 2 on new_root + its own KV edit
        new_root.record_turn(
            turn_idx=0,
            vllm_input_token_ids=list(range(50, 58)),
            completion_ids=[300, 301],
            completion_logprobs=[-0.1, -0.2],
        )
        await reg.handle_rpc("stage", {"agent_id": "root", "kind": "scale", "target": [0, 1], "k_scale": 1.2})
        await reg.handle_rpc("commit", {"agent_id": "root"})
        new_root.branch_index = 2
        reg.sync_trace_info()

        prog = MutationProgram.from_json(trace.info[KV_MUTATION_PROGRAM_INFO_KEY])
        assert prog.is_multi_agent()
        by_aid = {a.agent_id: a for a in prog.agents}
        assert set(by_aid.keys()) == {"root__seg0", "child-1", "root"}
        assert by_aid["root__seg0"].branch_index == 0
        assert by_aid["child-1"].branch_index == 1
        assert by_aid["child-1"].fork_from is not None
        assert by_aid["child-1"].fork_from.parent_agent_id == "root__seg0"
        assert by_aid["root"].branch_index == 2
        assert by_aid["root"].fork_from is None
        assert [e.op for e in by_aid["root__seg0"].segments[0].edits_after_turn] == ["scale_kv"]
        assert [e.op for e in by_aid["root"].segments[0].edits_after_turn] == ["scale_kv"]
        assert set(trace.info[KV_MUTATION_PROGRAMS_INFO_KEY].keys()) == {"0", "1", "2"}
    finally:
        await reg.close()


@pytest.mark.asyncio
async def test_kv_sticky_replica_routing_and_cancellation_safe_close() -> None:
    """Verify sticky replica selection, KVTrainClient routing to ctrl.vllm_root, and cancellation-safe close()."""
    import httpx

    from verifiers.v1.configs.client import TrainClientConfig
    from verifiers.v1.kv.client import KVTrainClient
    from verifiers.v1.kv.controller import KVRolloutRegistry
    from verifiers.v1.kv.types import KVSubagentConfig
    from verifiers.v1.rollout import _select_kv_engine_url

    urls = ["http://engine0:8100/v1", "http://engine1:8101/v1"]
    picks = [_select_kv_engine_url(urls) for _ in range(4)]
    assert picks[:2] != [] and set(picks) == set(urls)
    assert picks[0] == picks[2] and picks[1] == picks[3]

    # Verify KVTrainClient creates and caches dedicated httpx clients per replica root
    cfg = TrainClientConfig(
        base_url="http://router:8000/v1",
        kv_programming=True,
        kv_engine_urls=urls,
    )
    client = KVTrainClient(cfg)
    try:
        c0 = client._get_kv_http("http://engine0:8100")
        c1 = client._get_kv_http("http://engine1:8101/v1")
        assert str(c0.base_url).rstrip("/") == "http://engine0:8100"
        assert str(c1.base_url).rstrip("/") == "http://engine1:8101"
        assert client._get_kv_http("http://engine0:8100/v1") is c0
    finally:
        await client.close()
        assert client._kv_http_by_root == {}

    # Verify KVRolloutRegistry.close() finishes remote session/snapshot cleanup even if cancelled!
    cleanup_started = asyncio.Event()
    cleanup_finished = asyncio.Event()
    closed_paths: list[tuple[str, dict]] = []

    async def slow_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode()) if request.content else {}
        if request.url.path == "/kv_lab/session/close":
            cleanup_started.set()
            await asyncio.sleep(0.05)
            closed_paths.append((request.url.path, body))
            cleanup_finished.set()
            return httpx.Response(200, json={"status": "ok", "result": {"closed": True}})
        if request.url.path == "/kv_lab_rpc":
            closed_paths.append((request.url.path, body))
            return httpx.Response(200, json={"status": "ok", "result": {"free_blocks": 100}})
        return httpx.Response(404)

    trace = _make_dummy_trace()
    reg = KVRolloutRegistry(
        trace=trace,
        vllm_base_url="http://mock-vllm:8000/v1",
        subagent_config=KVSubagentConfig(mode="shared_dag"),
    )
    await reg._http.aclose()
    reg._http = httpx.AsyncClient(
        base_url="http://mock-vllm:8000",
        transport=httpx.MockTransport(slow_handler),
    )
    root = await reg.get_or_create_agent("root")
    root.record_turn(
        turn_idx=0,
        vllm_input_token_ids=[1, 2, 3],
        completion_ids=[4, 5],
        completion_logprobs=[-0.1, -0.2],
        message_spans=[("system", 0, 3)],
        free_blocks=100,
    )

    close_task = asyncio.create_task(reg.close())
    await cleanup_started.wait()
    close_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await close_task

    assert cleanup_finished.is_set()
    assert any(p == "/kv_lab/session/close" for p, _ in closed_paths)


@pytest.mark.asyncio
async def test_kv_client_rotates_on_rerender_token_divergence(monkeypatch: pytest.MonkeyPatch) -> None:
    """When bridge_to_next_turn returns None and full render() diverges in BPE tokens,
    KVTrainClient must rotate the KVSessionController onto a fresh session with
    logical_re_start=0 so the forked branch gets complete routed_experts."""
    import base64
    from contextlib import asynccontextmanager
    from types import SimpleNamespace

    import httpx
    import numpy as np

    from verifiers.v1.configs.client import TrainClientConfig
    from verifiers.v1.configs.sampling import SamplingConfig
    from verifiers.v1.dialects import ChatDialect
    from verifiers.v1.kv.client import KVTrainClient
    from verifiers.v1.kv.controller import KVRolloutRegistry
    from verifiers.v1.kv.types import KV_MUTATION_PROGRAMS_INFO_KEY, KVSubagentConfig

    trace = _make_dummy_trace()
    turn_calls: list[dict] = []
    closed_sessions: list[str] = []

    def _fake_routed(n_rows: int) -> dict:
        arr = np.arange(n_rows * 4, dtype=np.uint8).reshape(n_rows, 2, 2)
        return {
            "data": base64.b64encode(arr.tobytes()).decode("ascii"),
            "shape": [n_rows, 2, 2],
            "dtype": "uint8",
        }

    async def mock_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode()) if request.content else {}
        if request.url.path == "/kv_lab/session/turn":
            turn_calls.append(body)
            comp = [50, 51, 52] if len(turn_calls) == 1 else [60, 61]
            n_in = len(body["token_ids"])
            return httpx.Response(
                200,
                json={
                    "status": "ok",
                    "result": {
                        "turn_idx": 0,
                        "completion_ids": comp,
                        "completion_logprobs": [-0.1] * len(comp),
                        "finish_reason": "stop",
                        "free_blocks": 500,
                        "routed_experts": _fake_routed(n_in + len(comp) - 1),
                    },
                },
            )
        if request.url.path == "/kv_lab/session/close":
            closed_sessions.append(body["session_id"])
            return httpx.Response(200, json={"status": "ok", "result": {"closed": True}})
        return httpx.Response(404)

    class _FakeRenderer:
        mm_token_type_id_map = None
        tokenizer = None

        def render(self, messages, tools=None, add_generation_prompt=True):
            # Turn 0: [1, 2, 3]; Turn 1 full re-render diverges in assistant BPE tokens ([50, 99, 52] vs [50, 51, 52])
            if len(messages) == 1:
                toks = [1, 2, 3]
            else:
                toks = [1, 2, 3, 50, 99, 52, 70, 71]
            return SimpleNamespace(token_ids=toks, message_spans=None, message_token_spans=lambda: None, is_content=None)

        def bridge_to_next_turn(self, prev_prompt, prev_comp, tail, tools=None, **kw):
            return None  # Force fallback to full render()

        def get_stop_token_ids(self):
            return [52]

        def parse_response(self, comp_ids, prompt_ids=None, tools=None):
            return SimpleNamespace(
                content="ok",
                reasoning_content=None,
                tool_calls=[],
                reasoning_complete=True,
            )

    class _FakePool:
        def __init__(self, *a, **kw):
            pass

        @asynccontextmanager
        async def acquire(self):
            r = _FakeRenderer()

            async def _run(fn):
                return fn()

            yield SimpleNamespace(renderer=r, run=_run)

    monkeypatch.setattr("verifiers.v1.kv.client.ElasticRendererPool", _FakePool)
    monkeypatch.setattr("verifiers.v1.kv.client.is_multimodal", lambda r: False)

    reg = KVRolloutRegistry(
        trace=trace,
        vllm_base_url="http://mock-vllm:8000/v1",
        subagent_config=KVSubagentConfig(mode="shared_dag"),
    )
    await reg._http.aclose()
    reg._http = httpx.AsyncClient(
        base_url="http://mock-vllm:8000",
        transport=httpx.MockTransport(mock_handler),
    )

    cfg = TrainClientConfig(base_url="http://mock-vllm:8000/v1", kv_programming=True)
    client = KVTrainClient(cfg)
    client._kv_http_by_root["http://mock-vllm:8000"] = httpx.AsyncClient(
        base_url="http://mock-vllm:8000",
        transport=httpx.MockTransport(mock_handler),
    )

    try:
        dialect = ChatDialect()
        sampling = SamplingConfig(temperature=0.6)

        # Turn 0
        resp0 = await client.get_response(
            dialect,
            {"model": "m", "messages": [{"role": "user", "content": "hi"}]},
            sampling,
            kv_controller=reg,
            agent_id="root",
        )
        assert len(turn_calls) == 1
        assert turn_calls[0]["token_ids"] == [1, 2, 3]
        assert resp0.tokens.routed_experts["start"] == 0

        # Turn 1: bridge declines AND re-render diverges ([50, 99, 52] != [50, 51, 52])
        resp1 = await client.get_response(
            dialect,
            {
                "model": "m",
                "messages": [
                    {"role": "user", "content": "hi"},
                    {"role": "assistant", "content": "ok"},
                    {"role": "user", "content": "next"},
                ],
            },
            sampling,
            kv_controller=reg,
            agent_id="root",
        )
        # Must have closed old session, rotated to new session, and prefilled from token 0!
        assert len(closed_sessions) == 1
        assert len(turn_calls) == 2
        assert turn_calls[1]["session_id"] != turn_calls[0]["session_id"]
        assert turn_calls[1]["token_ids"] == [1, 2, 3, 50, 99, 52, 70, 71]
        assert turn_calls[1]["snapshot_routed_experts_start"] == 0
        assert resp1.tokens.routed_experts["start"] == 0
        assert resp1.tokens.routed_experts["shape"][0] == 9  # 8 input + (2 - 1) comp
        assert len(reg.agents) == 2  # root__seg0 + root
        assert KV_MUTATION_PROGRAMS_INFO_KEY not in trace.info  # branch_index set by record_agent_leaf
    finally:
        await client.close()
        await reg.close()


@pytest.mark.asyncio
async def test_registry_propagates_discovered_unit_block_size() -> None:
    """When vLLM pool_stats reports unit_block_size=16 while KVRolloutRegistry defaulted to 64,
    sync_trace_info() must persist 16 (not 64) to trace.info and program.metadata across single-
    and multi-branch traces, and propagate 16 to newly spawned/rotated controllers."""
    from verifiers.v1.kv.controller import KVRolloutRegistry
    from verifiers.v1.kv.types import (
        KV_MUTATION_PROGRAM_INFO_KEY,
        KV_MUTATION_PROGRAMS_INFO_KEY,
        KV_UNIT_BLOCK_SIZE_INFO_KEY,
        KVSubagentConfig,
        MutationProgram,
    )

    trace = _make_dummy_trace()
    reg = KVRolloutRegistry(
        trace=trace,
        vllm_base_url="http://127.0.0.1:18999/v1",
        # Deliberately keep default unit_block_size=64
        auto_pin_system=False,
        subagent_config=KVSubagentConfig(mode="shared_dag"),
    )
    assert reg.unit_block_size == 64

    async def _fake_post(path: str, json: dict | None = None, **kwargs):
        class _Resp:
            headers: ClassVar[dict] = {}
            status_code = 200
            text = "ok"

            def __init__(self, body):
                self._body = body

            def raise_for_status(self):
                pass

            def json(self):
                return self._body

        payload = json or {}
        if path == "/kv_lab/session/close":
            return _Resp({"status": "ok", "result": {"closed": True}})
        if path == "/kv_lab_rpc":
            op = payload.get("op")
            if op == "pool_stats":
                return _Resp({"status": "ok", "result": {"free_blocks": 500, "unit_block_size": 16}})
            return _Resp({"status": "ok", "result": {"free_blocks": 500}})
        return _Resp({"status": "ok", "result": {}})

    reg._http.post = _fake_post  # type: ignore[method-assign]
    try:
        root = await reg.get_or_create_agent("root")
        root.record_turn(
            turn_idx=0,
            vllm_input_token_ids=list(range(64)),
            completion_ids=[200, 201],
            completion_logprobs=[-0.1, -0.2],
        )
        root.branch_index = 0

        # info() hits pool_stats -> discovers unit_block_size=16
        info = await reg.handle_rpc("info", {"agent_id": "root"})
        assert info["unit_block_size"] == 16
        assert root.unit_block_size == 16
        assert reg.unit_block_size == 16

        # Evicting 20 tokens [16..36) lowers to evict_blocks([1]) (16 tokens) + evict_and_compact_tokens([16..20))
        await reg.handle_rpc("stage", {"agent_id": "root", "kind": "evict", "target": list(range(16, 36))})
        await reg.handle_rpc("commit", {"agent_id": "root"})

        assert trace.info[KV_UNIT_BLOCK_SIZE_INFO_KEY] == 16
        prog_single = MutationProgram.from_json(trace.info[KV_MUTATION_PROGRAM_INFO_KEY])
        assert prog_single.metadata["unit_block_size"] == 16
        edits = prog_single.segments[0].edits_after_turn
        assert [e.op for e in edits] == ["evict_blocks", "evict_and_compact_tokens"]
        assert edits[0].blocks == [1]

        # Rotate onto post-compaction controller -> inherits unit_block_size=16 AND multi-branch sync persists 16
        new_root = await reg.rotate_agent_controller("root")
        assert new_root.unit_block_size == 16
        new_root.record_turn(
            turn_idx=0,
            vllm_input_token_ids=list(range(100, 116)),
            completion_ids=[300, 301],
            completion_logprobs=[-0.1, -0.2],
        )
        new_root.branch_index = 1
        reg.sync_trace_info()

        assert trace.info[KV_UNIT_BLOCK_SIZE_INFO_KEY] == 16
        prog_multi = MutationProgram.from_json(trace.info[KV_MUTATION_PROGRAM_INFO_KEY])
        assert prog_multi.metadata["unit_block_size"] == 16
        for b_str, raw in trace.info[KV_MUTATION_PROGRAMS_INFO_KEY].items():
            bp = MutationProgram.from_json(raw)
            assert bp.metadata["unit_block_size"] == 16, f"branch {b_str} had wrong unit_block_size"
    finally:
        await reg.close()


@pytest.mark.asyncio
async def test_kv_pressure_warning_and_live_limit_and_cached_tokens(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify soft KV pressure warning, hard live KV limit, and exact cached_tokens accounting."""
    from contextlib import asynccontextmanager
    from types import SimpleNamespace

    import httpx

    from verifiers.v1.configs.client import TrainClientConfig
    from verifiers.v1.configs.sampling import SamplingConfig
    from verifiers.v1.dialects.chat import ChatDialect
    from verifiers.v1.errors import ProviderError
    from verifiers.v1.kv.client import KVTrainClient
    from verifiers.v1.kv.controller import KVRolloutRegistry

    # 1) Harness auto-wires kv_max_trajectory_tokens -> max_total_tokens when unset
    hcfg = RLMHarnessConfig(
        kv_programming=True,
        kv_live_limit_tokens=32768,
        kv_warn_fraction=0.75,
        kv_max_trajectory_tokens=65536,
    )
    assert hcfg.max_total_tokens == 65536
    assert hcfg.kv_live_limit_tokens == 32768

    # 2) Controller pressure warning fires above 75% and clears after eviction
    trace = _make_dummy_trace()
    reg = KVRolloutRegistry(
        trace=trace,
        vllm_base_url="http://mock-vllm:8000/v1",
        auto_pin_system=False,
        kv_live_limit_tokens=100,
        kv_warn_fraction=0.75,
        kv_max_trajectory_tokens=200,
    )

    def mock_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode()) if request.content else {}
        if request.url.path == "/kv_lab_rpc":
            return httpx.Response(200, json={"status": "ok", "result": {"free_blocks": 500, "unit_block_size": 16}})
        if request.url.path == "/kv_lab/session/turn":
            comp = [500, 501]
            return httpx.Response(
                200,
                json={
                    "status": "ok",
                    "result": {
                        "turn_idx": body["expected_turn_idx"],
                        "completion_ids": comp,
                        "completion_logprobs": [-0.1, -0.1],
                        "finish_reason": "stop",
                        "free_blocks": 500,
                    },
                },
            )
        if request.url.path == "/kv_lab/session/close":
            return httpx.Response(200, json={"status": "ok", "result": {"closed": True}})
        return httpx.Response(404)

    await reg._http.aclose()
    reg._http = httpx.AsyncClient(
        base_url="http://mock-vllm:8000",
        transport=httpx.MockTransport(mock_handler),
    )

    class _FakeRenderer:
        mm_token_type_id_map = None
        tokenizer = None

        def render(self, messages, tools=None, add_generation_prompt=True):
            if len(messages) == 1:
                toks = list(range(80))
            elif len(messages) == 3:
                toks = list(range(80)) + [500, 501] + list(range(900, 910))
            else:
                toks = list(range(80)) + [500, 501] + list(range(900, 910)) + [500, 501] + list(range(950, 980))
            return SimpleNamespace(token_ids=toks, message_spans=None, message_token_spans=lambda: None, is_content=None)

        def bridge_to_next_turn(self, prev_prompt, prev_comp, tail, tools=None, **kw):
            return None

        def get_stop_token_ids(self):
            return [501]

        def parse_response(self, comp_ids, prompt_ids=None, tools=None):
            return SimpleNamespace(content="ok", reasoning_content=None, tool_calls=[], reasoning_complete=True)

    class _FakePool:
        def __init__(self, *a, **kw):
            pass

        @asynccontextmanager
        async def acquire(self):
            r = _FakeRenderer()

            async def _run(fn):
                return fn()

            yield SimpleNamespace(renderer=r, run=_run)

    monkeypatch.setattr("verifiers.v1.kv.client.ElasticRendererPool", _FakePool)
    monkeypatch.setattr("verifiers.v1.kv.client.is_multimodal", lambda r: False)

    cfg = TrainClientConfig(base_url="http://mock-vllm:8000/v1", kv_programming=True)
    client = KVTrainClient(cfg)
    client._kv_http_by_root["http://mock-vllm:8000"] = httpx.AsyncClient(
        base_url="http://mock-vllm:8000",
        transport=httpx.MockTransport(mock_handler),
    )

    try:
        dialect = ChatDialect()
        sampling = SamplingConfig(temperature=1.0, max_tokens=16384)

        # Turn 0: 80 prompt tokens + 2 gen -> live_tokens = 81 (>= 75 warn threshold!)
        resp0 = await client.get_response(
            dialect,
            {"model": "m", "messages": [{"role": "user", "content": "t0"}]},
            sampling,
            kv_controller=reg,
            agent_id="root",
        )
        assert resp0.usage.cached_input_tokens == 0
        assert resp0.raw["usage"]["prompt_tokens_details"]["cached_tokens"] == 0
        info0 = await reg.handle_rpc("info", {"agent_id": "root"})
        assert info0["live_tokens"] == 81
        assert info0["pressure_warning"] is not None
        assert "KV WARNING" in info0["pressure_warning"]

        # Turn 1: 92 full prompt tokens, only 11 delta sent -> cached_tokens = 81!
        resp1 = await client.get_response(
            dialect,
            {
                "model": "m",
                "messages": [
                    {"role": "user", "content": "t0"},
                    {"role": "assistant", "content": "ok"},
                    {"role": "user", "content": "t1"},
                ],
            },
            sampling,
            kv_controller=reg,
            agent_id="root",
        )
        assert resp1.usage.cached_input_tokens == 81
        assert resp1.raw["usage"]["prompt_tokens_details"]["cached_tokens"] == 81

        # Turn 2: +30 new tokens pushes live KV past 100 -> hard live limit exceeded!
        with pytest.raises(ProviderError, match="maximum context length"):
            await client.get_response(
                dialect,
                {
                    "model": "m",
                    "messages": [
                        {"role": "user", "content": "t0"},
                        {"role": "assistant", "content": "ok"},
                        {"role": "user", "content": "t1"},
                        {"role": "assistant", "content": "ok"},
                        {"role": "user", "content": "t2"},
                    ],
                },
                sampling,
                kv_controller=reg,
                agent_id="root",
            )
        assert reg.live_limit_exceeded is True
    finally:
        await client.close()
        await reg.close()


def test_context_overflow_provider_error_detection_and_clean_stop():
    from types import SimpleNamespace

    from verifiers.v1.errors import HarnessError, ProviderError
    from verifiers.v1.rollout import Rollout, _is_context_overflow_provider_error

    assert _is_context_overflow_provider_error(
        ProviderError("Prompt length (21042) exceeds maximum context length (20480)", status_code=400)
    )
    assert _is_context_overflow_provider_error(
        ProviderError("context_length_exceeded", status_code=400)
    )
    assert _is_context_overflow_provider_error(
        ProviderError("request_too_large", status_code=413)
    )
    assert not _is_context_overflow_provider_error(
        ProviderError("Internal server error", status_code=500)
    )
    assert not _is_context_overflow_provider_error(
        ProviderError("Invalid API key", status_code=401)
    )
    assert not _is_context_overflow_provider_error(
        ProviderError("Bad JSON payload", status_code=400)
    )

    # Verify Rollout.step converts a harness exit caused by context-overflow ProviderError
    # into a clean stop_condition="prompt_too_long" (ok=True, has_error=False).
    stopped_reasons: list[str] = []
    failed_errors: list[Exception] = []

    async def _fake_turn(_messages):
        raise HarnessError("harness exited after HTTP 400")

    class _FakeHarnessSession:
        pass

    fake_trace = SimpleNamespace(
        num_turns=3,
        root_reply=None,
        request_rewrites=[],
        stop=lambda reason: stopped_reasons.append(reason),
    )
    fake_session = SimpleNamespace(
        stopped=False,
        request_interceptors=[],
        on_turn_input=None,
        error=ProviderError(
            "Prompt length (21042) exceeds maximum context length (20480)",
            status_code=400,
        ),
    )
    fake_rollout = SimpleNamespace(
        _opened=True,
        _closed=False,
        ok=True,
        trace=fake_trace,
        _agent_time_remaining=None,
        deadline_at=None,
        _memory=None,
        _relay=None,
        _turn=_fake_turn,
        _snapshot_timer=None,
        _segment_agent_time=lambda: 0.0,
        _segment_start=None,
        _deadline=None,
        _hold_deadline=None,
        _held_time=0.0,
        _hold_started=None,
        _agent_time_spent=0.0,
        _harness_session=_FakeHarnessSession(),
        _session=fake_session,
        deployment=object(),
        fail=lambda err, **_kw: failed_errors.append(err),
        timeout=lambda _kind: None,
    )
    cont = asyncio.run(Rollout.step(fake_rollout))  # type: ignore[arg-type]
    assert cont is False
    assert stopped_reasons == ["prompt_too_long"]
    assert failed_errors == []
    assert fake_session.error is None


def test_response_from_generate_filters_unclosed_and_unknown_tool_calls():
    from renderers.base import ParsedToolCall, ToolCallParseStatus

    from verifiers.v1.clients.train import response_from_generate
    from verifiers.v1.harnesses.rlm.harness import RLMHarnessConfig

    result = {
        "finish_reason": "length",
        "content": "",
        "reasoning_content": None,
        "usage": {"prompt_tokens": 2, "completion_tokens": 2, "total_tokens": 4},
        "prompt_ids": [1, 2],
        "completion_ids": [3, 4],
        "tool_calls": [
            ParsedToolCall(
                id="call_ok",
                raw='{"code":"print(1)"}',
                name="ipython",
                arguments={"code": "print(1)"},
                status=ToolCallParseStatus.OK,
            ),
            ParsedToolCall(
                id="call_unclosed",
                raw='{"code":"print(1',
                name="ipython",
                arguments='{"code":"print(1',
                status=ToolCallParseStatus.UNCLOSED_BLOCK,
            ),
            ParsedToolCall(
                id="call_unknown",
                raw="{}",
                name="ghost",
                arguments={},
                status=ToolCallParseStatus.UNKNOWN_TOOL,
            ),
            ParsedToolCall(
                id="call_invalid_json",
                raw='{"code": }',
                name="ipython",
                arguments='{"code": }',
                status=ToolCallParseStatus.INVALID_JSON,
            ),
        ],
    }

    resp = response_from_generate(result, model="inkling2", bridged_turn=None)
    assert resp.finish_reason == "length"
    assert resp.message.tool_calls is not None
    assert [tc.id for tc in resp.message.tool_calls] == ["call_ok", "call_invalid_json"]

    # Truncated mid-tool-call turn with only UNCLOSED_BLOCK emits tool_calls=None
    truncated_only = dict(result, tool_calls=[result["tool_calls"][1]])
    resp_trunc = response_from_generate(truncated_only, model="inkling2", bridged_turn=None)
    assert resp_trunc.message.tool_calls is None
    assert resp_trunc.finish_reason == "length"

    # nano-rlm PR #263 (8f22831) is an ancestor of the default version.
    assert RLMHarnessConfig().version == "6befbd33a877f01193bbb1227f8346f811d1c13a"


@pytest.mark.asyncio
async def test_deferred_turn_commit_prevents_uncommitted_turn_leak_and_preserves_dropped_flag() -> None:
    """Bug 2A regression: if a turn completes at vLLM (`defer_program_commit=True`) and is
    aborted before `turn.commit()` (e.g. `session.released` / `session.stopped`), `MutationProgram`
    and `prev.dropped_trailing_token` must remain strictly aligned with committed `Trace`, even
    if teardown calls `sync_trace_info()` before `discard_agent_turn()`."""
    import numpy as np

    from verifiers.v1 import graph
    from verifiers.v1.kv.controller import KVRolloutRegistry
    from verifiers.v1.kv.types import KV_MUTATION_PROGRAM_INFO_KEY, MutationProgram
    from verifiers.v1.types import AssistantMessage, Response, TurnTokens, UserMessage

    trace = _make_dummy_trace()
    reg = KVRolloutRegistry(trace=trace, vllm_base_url="http://127.0.0.1:1/v1")
    try:
        ctrl = await reg.get_or_create_agent("root")

        # Turn 0: record with defer_program_commit=True, then commit on Trace + record_agent_leaf
        p0 = np.array([10, 11, 12, 13], dtype=np.int32)
        g0 = np.array([20, 21, 22], dtype=np.int32)
        lp0 = np.array([-0.1, -0.2, -0.3], dtype=np.float32)
        ctrl.state = "GENERATING"
        ctrl.record_turn(
            turn_idx=0,
            vllm_input_token_ids=p0.tolist(),
            completion_ids=g0.tolist(),
            completion_logprobs=lp0.tolist(),
            defer_program_commit=True,
        )
        # Before record_agent_leaf: program is still empty (uncommitted) and state stays GENERATING
        assert ctrl.program.segments == []
        assert ctrl.state == "GENERATING"

        t0 = graph.prepare_turn(trace, [UserMessage(content="u0")], None, "chat_completions")
        n0 = t0.commit(
            Response(
                id="r0",
                created=0,
                model="m",
                message=AssistantMessage(content="a0"),
                finish_reason="stop",
                tokens=TurnTokens(prompt_ids=p0, completion_ids=g0, completion_logprobs=lp0),
            )
        )
        reg.record_agent_leaf("root", n0)
        assert ctrl.state == "IDLE_PARKED"
        assert len(ctrl.program.segments) == 1
        assert ctrl.program.segments[0].dropped_trailing_token is False

        # Turn 1: finishes at vLLM (`defer_program_commit=True`), then rollout stops before turn.commit()
        ctrl.state = "GENERATING"
        ctrl.record_turn(
            turn_idx=1,
            vllm_input_token_ids=[22, 30, 31, 32],
            completion_ids=[40, 41, 42, 43],
            completion_logprobs=[-0.1] * 4,
            defer_program_commit=True,
        )
        # Even if teardown calls sync_trace_info() concurrently before discard, Turn 1 MUST NOT leak!
        reg.sync_trace_info()
        prog_during_teardown = MutationProgram.from_json(trace.info[KV_MUTATION_PROGRAM_INFO_KEY])
        assert len(prog_during_teardown.segments) == 1
        assert prog_during_teardown.metadata["parked_excludes_last_sample"] is True
        assert prog_during_teardown.metadata["agent_id"] == "root"
        assert prog_during_teardown.segments[0].dropped_trailing_token is False
        assert len(prog_during_teardown.segments[0].input_token_ids) + len(
            prog_during_teardown.segments[0].generated_token_ids
        ) == len(trace.branches[0].token_ids)

        # InterceptionServer finally block discards the uncommitted turn
        reg.discard_agent_turn("root")
        assert ctrl.state == "IDLE_PARKED"
        assert ctrl._needs_rotation is True
        assert len(ctrl.program.segments) == 1
        assert ctrl.program.segments[0].dropped_trailing_token is False
    finally:
        await reg.close()


@pytest.mark.asyncio
async def test_commit_prompt_after_leaf_preserves_branch_index_in_sync_trace_info() -> None:
    """Bug 2B regression: `turn.commit_prompt()` on request-boundary stops appends empty
    non-sampled messages after `a.leaf_node_id`. `KVRolloutRegistry.sync_trace_info()` must
    still map each agent to its Trace branch_index and populate `kv_mutation_programs`."""
    import numpy as np

    from verifiers.v1 import graph
    from verifiers.v1.kv.controller import KVRolloutRegistry
    from verifiers.v1.kv.types import KV_MUTATION_PROGRAMS_INFO_KEY, MutationProgram
    from verifiers.v1.types import AssistantMessage, Response, TurnTokens, UserMessage

    trace = _make_dummy_trace()
    reg = KVRolloutRegistry(trace=trace, vllm_base_url="http://127.0.0.1:1/v1")
    try:
        # Branch 0: root
        c0 = await reg.get_or_create_agent("root")
        p0 = np.array([1, 2, 3, 4], dtype=np.int32)
        g0 = np.array([10, 11], dtype=np.int32)
        t0 = graph.prepare_turn(trace, [UserMessage(content="root_u0")], None, "chat_completions")
        n0 = t0.commit(
            Response(
                id="r0",
                created=0,
                model="m",
                message=AssistantMessage(content="root_a0"),
                finish_reason="stop",
                tokens=TurnTokens(prompt_ids=p0, completion_ids=g0, completion_logprobs=np.array([-0.1, -0.2], dtype=np.float32)),
            )
        )
        c0.record_turn(turn_idx=0, vllm_input_token_ids=p0.tolist(), completion_ids=g0.tolist(), completion_logprobs=[-0.1, -0.2])
        reg.record_agent_leaf("root", n0)

        # Branch 1: child
        c1 = await reg.get_or_create_agent("child_1")
        p1 = np.array([5, 6, 7], dtype=np.int32)
        g1 = np.array([20, 21, 22], dtype=np.int32)
        t1 = graph.prepare_turn(trace, [UserMessage(content="child_u0")], None, "chat_completions")
        n1 = t1.commit(
            Response(
                id="c0",
                created=0,
                model="m",
                message=AssistantMessage(content="child_a0"),
                finish_reason="stop",
                tokens=TurnTokens(prompt_ids=p1, completion_ids=g1, completion_logprobs=np.array([-0.1, -0.2, -0.3], dtype=np.float32)),
            )
        )
        c1.record_turn(turn_idx=0, vllm_input_token_ids=p1.tolist(), completion_ids=g1.tolist(), completion_logprobs=[-0.1, -0.2, -0.3])
        reg.record_agent_leaf("child_1", n1)

        # Simulate max_total_tokens stop calling `turn.commit_prompt()` on root's branch!
        t_stop = graph.prepare_turn(
            trace,
            [UserMessage(content="root_u0"), AssistantMessage(content="root_a0"), UserMessage(content="tool_output_after_stop")],
            None,
            "chat_completions",
        )
        t_stop.commit_prompt()
        # Extending root's leaf moves root to branches[1] (newest leaf), ending on non-sampled user node!
        assert any(not br.nodes[-1].sampled for br in trace.branches)

        reg.sync_trace_info()
        by_branch = trace.info.get(KV_MUTATION_PROGRAMS_INFO_KEY) or {}
        assert set(by_branch.keys()) == {"0", "1"}
        p_b0 = MutationProgram.from_json(by_branch["0"])
        p_b1 = MutationProgram.from_json(by_branch["1"])
        assert len(p_b0.segments[0].input_token_ids) + len(p_b0.segments[0].generated_token_ids) == len(trace.branches[0].token_ids)
        assert len(p_b1.segments[0].input_token_ids) + len(p_b1.segments[0].generated_token_ids) == len(trace.branches[1].token_ids)
    finally:
        await reg.close()


@pytest.mark.asyncio
async def test_invalid_merge_weights_rejected_at_stage_and_empty_src_group_filters_weights() -> None:
    """Audit Bug #4 regression: bad merge weights raise immediately at stage() without poisoning
    staged_ops, and filtering an empty src_group filters weights in lockstep."""
    from verifiers.v1.kv.controller import KVSessionController
    from verifiers.v1.kv.optimizer import StagedOp, compile_staged_ops

    trace = _make_dummy_trace()
    ctrl = KVSessionController(trace=trace, vllm_base_url="http://127.0.0.1:1/v1")
    try:
        ctrl.live_tokens = list(range(20))
        with pytest.raises(ValueError, match="merge weights length 2"):
            ctrl.stage(
                {
                    "kind": "merge",
                    "positions": [0, 1],
                    "src_groups": [[2, 3], [4, 5], [6, 7]],
                    "weights": [0.5, 0.5],
                }
            )
        # Staged buffer must remain clean (not poisoned for prepare_next_turn)
        assert ctrl.staged_ops == []

        # Empty/out-of-range src_group must filter weight in lockstep without raising
        compiled = compile_staged_ops(
            [
                StagedOp(
                    kind="merge",
                    positions=[0, 1],
                    src_groups=[[2, 3], [], [6, 7]],
                    weights=[0.2, 0.3, 0.5],
                )
            ],
            live_len=20,
            pinned_positions=set(),
            unit_block_size=8,
        )
        copy_ops = [op for op in compiled.ops if op.op == "copy_span_kv"]
        assert len(copy_ops) == 2
        assert len(compiled.ops) == 3  # 2 copy_span_kv + 1 evict_and_compact_tokens (evict_sources=True)
    finally:
        await ctrl.close()


def test_ergonomic_commit_warnings_pinned_and_length_mismatch() -> None:
    """Verify compile_staged_ops emits clear diagnostic warnings when pinned tokens are
    skipped during eviction/merge and when copy/merge/import_span lengths differ."""
    from verifiers.v1.kv.optimizer import StagedOp, compile_staged_ops

    # 1. merge(..., evict_sources=True) with pinned sources + mismatched lengths
    res = compile_staged_ops(
        [
            StagedOp(
                kind="merge",
                positions=[10, 11, 12, 13],
                src_groups=[[0, 1], [4, 5, 6]],
                evict_sources=True,
                force=False,
            )
        ],
        live_len=20,
        pinned_positions={0, 1, 4, 5, 6},
        unit_block_size=8,
    )
    assert res.protected_pinned_count == 5
    assert res.evicted_positions == []
    assert any("Skipped 5 pinned token(s)" in w and "force=True" in w for w in res.warnings)
    assert any("merge length mismatch" in w and "[2, 3]" in w for w in res.warnings)

    # 2. copy with mismatched lengths warns clearly
    res_copy = compile_staged_ops(
        [StagedOp(kind="copy", src_positions=[0, 1, 2], positions=[10, 11], alpha=0.5)],
        live_len=20,
        pinned_positions=set(),
        unit_block_size=8,
    )
    assert any("copy length mismatch: src (3) vs dst (2)" in w for w in res_copy.warnings)


@pytest.mark.asyncio
async def test_scoped_find_within_and_span_getitem() -> None:
    """Verify `kv.find(..., within=...)`, `span.find(...)`, non-contiguous `within` gap
    safety, `Span[a:b]` / `Span[i]`, and `reduce` forwarding on stats/probe_attention."""

    from verifiers.v1.kv.controller import KVSessionController, SpanRecord
    from verifiers.v1.kv.skills.kv.src.kv.client import KVClient, Span

    vocab = {
        1: "HEADER ",
        2: "ALPHA ",
        3: "TARGET ",
        4: "TAIL ",
        5: "NOISE ",
        6: "TARGET ",
        7: "END",
    }
    trace = _make_dummy_trace()
    ctrl = KVSessionController(
        trace=trace,
        vllm_base_url="http://127.0.0.1:1/v1",
    )
    ctrl._decode_tokens = lambda ids: "".join(vocab[i] for i in ids)  # type: ignore[method-assign]
    recorded_rpcs: list[tuple[str, dict[str, Any]]] = []

    async def _fake_rpc(op: str, payload: dict[str, Any]) -> dict[str, Any]:
        recorded_rpcs.append((op, dict(payload)))
        if op == "kv_stats":
            return {
                "positions": payload["positions"],
                "reduce": payload.get("reduce", "summary"),
                "layers": [],
                "per_position_k_norm": [1.0] * len(payload["positions"]),
                "per_position_v_norm": [0.5] * len(payload["positions"]),
            }
        if op == "probe_attention":
            return {
                "query_positions": payload["query_positions"],
                "key_positions": payload["key_positions"],
                "metric": payload.get("metric", "softmax"),
                "reduce": payload.get("reduce", "auto"),
                "layers": [],
                "mean_over_layers": [0.25] * len(payload["key_positions"]),
            }
        return {}

    ctrl._rpc = _fake_rpc  # type: ignore[method-assign]
    ctrl._session_started = True
    try:
        # Tokens: [0:HEADER, 1:ALPHA, 2:TARGET, 3:TAIL, 4:NOISE, 5:TARGET, 6:END]
        ctrl.live_tokens = [1, 2, 3, 4, 5, 6, 7]
        ctrl._spans = [
            SpanRecord(id="msg:0", kind="message", role="tool", turn_idx=0, positions=[0, 1, 2, 3]),
            SpanRecord(id="msg:1", kind="message", role="tool", turn_idx=1, positions=[4, 5, 6]),
        ]

        # Global find sees both TARGET occurrences (pos 2 and pos 5)
        all_hits = ctrl.find_text("TARGET")
        assert [(h["start"], h["end"]) for h in all_hits] == [(2, 3), (5, 6)]

        # Scoped find restricted to msg:1 sees ONLY pos 5
        scoped_hits = ctrl.find_text("TARGET", within={"start": 4, "end": 7})
        assert [(h["start"], h["end"]) for h in scoped_hits] == [(5, 6)]

        # Non-contiguous `within` must NOT bridge across gap ([1:ALPHA, 3:TAIL] must not match "ALPHA TAIL")
        gap_hits = ctrl.find_text("ALPHA TAIL", within=[1, 3])
        assert gap_hits == []

        # Span.__getitem__ slicing & indexing (zero RPCs)
        sp = Span(id="msg:0", start=10, end=16, length=6, contiguous=True, role="tool", agent_id="root")
        sub = sp[1:4]
        assert sub.start == 11 and sub.end == 14 and len(sub) == 3 and sub.agent_id == "root"
        tail = sp[-2:]
        assert tail.start == 14 and tail.end == 16 and len(tail) == 2
        single = sp[0]
        assert single.start == 10 and single.end == 11 and len(single) == 1
        last = sp[-1]
        assert last.start == 15 and last.end == 16 and len(last) == 1

        # Exercise handle_rpc forwarding for find(within=...), stats(reduce=...), probe_attention(reduce=...)
        rpc_find = await ctrl.handle_rpc("find", {"query": "TARGET", "within": {"start": 0, "end": 4}})
        assert [(m["start"], m["end"]) for m in rpc_find["matches"]] == [(2, 3)]

        st = await ctrl.handle_rpc("stats", {"target": {"start": 0, "end": 4}, "reduce": "mean_heads"})
        assert st["reduce"] == "mean_heads"
        assert recorded_rpcs[-1][0] == "kv_stats" and recorded_rpcs[-1][1]["reduce"] == "mean_heads"

        att = await ctrl.handle_rpc(
            "probe_attention",
            {"query_target": {"start": 5, "end": 7}, "key_target": {"start": 0, "end": 4}, "reduce": "summary"},
        )
        assert att["reduce"] == "summary"
        assert recorded_rpcs[-1][0] == "probe_attention" and recorded_rpcs[-1][1]["reduce"] == "summary"

        # Exercise Span.find via mocked KVClient._call
        sdk = KVClient(base_url="http://127.0.0.1:1/kv")
        captured: list[tuple[str, dict[str, Any]]] = []

        def _mock_call(op: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
            captured.append((op, dict(payload or {})))
            if op == "find":
                return {"matches": ctrl.find_text(payload["query"], within=payload.get("within"))}
            return {}

        sdk._call = _mock_call  # type: ignore[method-assign]
        m1 = Span(id="msg:1", start=4, end=7, length=3, contiguous=True, role="tool", agent_id="root", _client=sdk)
        m1_hits = m1.find("TARGET")
        assert len(m1_hits) == 1 and m1_hits[0].start == 5 and m1_hits[0].end == 6
        assert captured[-1][0] == "find" and captured[-1][1]["within"] == {"start": 4, "end": 7}
    finally:
        await ctrl.close()


def test_span_set_algebra_probe_projection_and_merge_symmetry() -> None:
    """Verify Span set ops (-, |, &), KVProbeResult.for_span/mean_for/sum_for, and merge(dst=None)."""
    from verifiers.v1.kv.skills.kv.src.kv.client import KVClient, KVProbeResult, Span

    a = Span(id="a", start=10, end=20, length=10, contiguous=True, agent_id="root")
    b = Span(id="b", start=12, end=15, length=3, contiguous=True, agent_id="root")
    c = Span(id="c", start=18, end=22, length=4, contiguous=True, agent_id="root")

    diff = a - b
    assert diff.to_positions() == [10, 11, 15, 16, 17, 18, 19]
    diff_multi = a - [b, c]
    assert diff_multi.to_positions() == [10, 11, 15, 16, 17]
    union = b | c
    assert union.to_positions() == [12, 13, 14, 18, 19, 20, 21]
    inter = a & c
    assert inter.to_positions() == [18, 19]

    foreign = Span(id="f", start=10, end=12, length=2, contiguous=True, agent_id="child_1")
    with pytest.raises(ValueError, match="different agents"):
        _ = a - foreign

    # KVProbeResult span projection (probe_attention)
    att = KVProbeResult(
        {
            "query_positions": [50, 51],
            "key_positions": [10, 11, 12, 13, 14, 18, 19],
            "mean_over_layers": [0.1, 0.2, 0.3, 0.4, 0.5, 0.05, 0.15],
            "layers": [],
        },
        kind="probe_attention",
    )
    assert att.for_span(b) == [0.3, 0.4, 0.5]
    assert abs(att.mean_for(b) - 0.4) < 1e-9
    assert abs(att.sum_for(b) - 1.2) < 1e-9
    assert att.for_span(c) == [0.05, 0.15]
    assert abs(att.mean_for(c) - 0.1) < 1e-9

    # KVProbeResult span projection (stats)
    st = KVProbeResult(
        {
            "positions": [12, 13, 14],
            "per_position_k_norm": [2.0, 4.0, 6.0],
            "per_position_v_norm": [1.0, 3.0, 5.0],
            "layers": [],
        },
        kind="stats",
    )
    assert st.for_span(b) == [2.0, 4.0, 6.0]
    assert abs(st.mean_for(b) - 4.0) < 1e-9
    assert abs(st.mean_for(b, key="per_position_v_norm") - 3.0) < 1e-9

    # Same-agent merge with dst=None uses sources[0] as dst and sources[1:] as src_targets
    sdk = KVClient(base_url="http://127.0.0.1:1/kv")
    staged_calls: list[dict[str, Any]] = []

    def _mock_call(op: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        staged_calls.append({"op": op, **(payload or {})})
        return {"staged_count": len(staged_calls)}

    sdk._call = _mock_call  # type: ignore[method-assign]
    s0 = Span(id="s0", start=0, end=4, length=4, contiguous=True, agent_id="root", _client=sdk)
    s1 = Span(id="s1", start=4, end=8, length=4, contiguous=True, agent_id="root", _client=sdk)
    s2 = Span(id="s2", start=8, end=12, length=4, contiguous=True, agent_id="root", _client=sdk)

    sdk.merge([s0, s1, s2], weights=[0.5, 0.25, 0.25])
    assert staged_calls[-1]["kind"] == "merge"
    assert staged_calls[-1]["target"] == {"start": 0, "end": 4}
    assert staged_calls[-1]["src_targets"] == [{"start": 4, "end": 8}, {"start": 8, "end": 12}]
    assert staged_calls[-1]["weights"] == [0.5, 0.25, 0.25]

    with pytest.raises(ValueError, match="at least 2 source spans"):
        sdk.merge([s0])
    with pytest.raises(ValueError, match="weights length"):
        sdk.merge([s0, s1, s2], weights=[0.5, 0.5])


@pytest.mark.asyncio
async def test_merge_preserve_norm_emits_and_journals_scale_kv() -> None:
    """Verify `kv.merge(..., preserve_norm=True)` restores per-(layer, pass) K/V norms
    via MVCC-journaled `scale_kv` ops before eviction, and `preserve_norm=False` skips it."""
    from verifiers.v1.kv.controller import KVSessionController
    from verifiers.v1.kv.types import TurnSegment

    trace = _make_dummy_trace()
    ctrl = KVSessionController(trace=trace, vllm_base_url="http://127.0.0.1:1/kv")
    ctrl._session_started = True
    ctrl._anatomy = {}
    ctrl.live_tokens = list(range(32))
    ctrl.program.segments.append(
        TurnSegment(turn_idx=0, input_token_ids=list(range(32)), generated_token_ids=[], rollout_logprobs=[])
    )

    rpc_log: list[tuple[str, dict[str, Any]]] = []
    stats_calls = 0

    async def _fake_rpc(op: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        nonlocal stats_calls
        p = dict(payload or {})
        rpc_log.append((op, p))
        if op == "kv_stats":
            stats_calls += 1
            if stats_calls == 1:
                # Pre-merge manifold norms
                return {
                    "layers": [
                        {"layer_id": 5, "pass_idx": 0, "kind": "full_attn", "k_norm_mean": 22.0, "v_norm_mean": 11.31},
                        {"layer_id": 11, "pass_idx": 2, "kind": "full_attn", "k_norm_mean": 22.6, "v_norm_mean": 11.31},
                    ]
                }
            # Post-merge shrunk norms (L5 barely shrank, L11 p2 shrank ~25%/35%)
            return {
                "layers": [
                    {"layer_id": 5, "pass_idx": 0, "kind": "full_attn", "k_norm_mean": 22.0, "v_norm_mean": 11.31},
                    {"layer_id": 11, "pass_idx": 2, "kind": "full_attn", "k_norm_mean": 16.95, "v_norm_mean": 7.40},
                ]
            }
        if op == "apply_batch":
            return {"free_blocks": 100}
        return {}

    ctrl._rpc = _fake_rpc  # type: ignore[method-assign]

    try:
        # 1. Default preserve_norm=True -> emits copy_span_kv, then scale_kv for L11 p2 only, then eviction!
        ctrl.stage(
            {
                "kind": "merge",
                "target": {"start": 0, "end": 8},
                "src_targets": [{"start": 8, "end": 16}],
                "evict_sources": True,
                "scope": "full_attn",
            }
        )
        rec = await ctrl.commit()
        assert rec["ops"][0] == "copy_span_kv"
        assert "scale_kv" in rec["ops"]
        assert rec["ops"][-1] in ("evict_blocks", "evict_and_compact_tokens")

        stats_rpcs = [p for op, p in rpc_log if op == "kv_stats"]
        assert len(stats_rpcs) == 2
        assert stats_rpcs[0]["positions"] == list(range(8, 16))
        assert stats_rpcs[1]["positions"] == list(range(8))

        journal = ctrl.program.segments[-1].edits_after_turn
        scale_ops = [op for op in journal if op.op == "scale_kv"]
        assert len(scale_ops) == 1
        assert scale_ops[0].layer_ids == [11] and scale_ops[0].passes == [2]
        assert scale_ops[0].positions == list(range(8))
        expected_ks = round((22.6 / 16.95) ** 0.8, 6)
        expected_vs = round((11.31 / 7.40) ** 0.8, 6)
        assert abs(scale_ops[0].k_scale - expected_ks) < 1e-5
        assert abs(scale_ops[0].v_scale - expected_vs) < 1e-5

        # 2. Explicit preserve_norm=False -> ZERO kv_stats RPCs, ZERO scale_kv ops!
        rpc_log.clear()
        ctrl.stage(
            {
                "kind": "merge",
                "target": {"start": 0, "end": 4},
                "src_targets": [{"start": 4, "end": 8}],
                "evict_sources": False,
                "preserve_norm": False,
                "scope": "full_attn",
            }
        )
        rec2 = await ctrl.commit()
        assert rec2["ops"] == ["copy_span_kv"]
        assert all(op != "kv_stats" for op, _ in rpc_log)
    finally:
        await ctrl.close()












@pytest.mark.parametrize("block_size", [0, 1, 3, 8, 17, 64])
def test_mixed_eviction_remaps_partial_positions_after_whole_blocks(block_size):
    live = list(range(258))
    drop = [p for p in live if p % 64 < 32 or p % 3 == 0] + [254, 255, 256, 257, -1, 300]
    compiled = compile_staged_ops(
        [StagedOp("evict", positions=drop)],
        live_len=len(live),
        unit_block_size=block_size,
        pinned_positions={5, 35},
    )
    for op in compiled.ops:
        if op.op == "evict_blocks":
            assert all((b + 1) * block_size <= len(live) - 4 for b in op.blocks)
            live = [p for p in live if p // block_size not in op.blocks]
        else:
            live = [p for i, p in enumerate(live) if i not in op.positions]
    expected = sorted({p for p in drop if 0 <= p < 255} - {5, 35})
    assert compiled.evicted_positions == expected
    assert live == [p for p in range(258) if p not in expected]


def test_affine_fusion_respects_overlapping_head_and_layer_selectors():
    shift = StagedOp("affine", positions=[3], k_bias=1)
    scale = StagedOp("scale", positions=[3], heads=[0], layer_ids=[4], k_scale=2)
    ops = compile_staged_ops([shift, scale, shift], live_len=8).ops
    # Head 0 on layer 4 sees (x + 1) * 2 + 1. Other heads see x + 2.
    assert [(o.heads, o.k_bias, o.k_scale) for o in ops] == [
        (None, 1, 1), ([0], 0, 2), (None, 1, 1)
    ]
    for disjoint in (
        StagedOp("affine", positions=[3], heads=[1], k_bias=1),
        StagedOp("affine", positions=[3], layer_ids=[2], k_bias=1),
        StagedOp("affine", positions=[2], k_bias=1),
    ):
        result = compile_staged_ops([disjoint, scale, disjoint], live_len=8)
        assert len(result.ops) == 2
        assert result.ops[0].k_bias == 2
        assert result.fused_affine_ops == 1


def test_keep_only_does_not_drop_future_appends_and_empty_merge_keeps_sources():
    ops = [
        StagedOp("keep_only", positions=[0, 2, 3]),
        StagedOp("import_span", append=True, src_positions=[0, 1, 3, 7], src_tokens=[11, 12, 13, 14]),
        StagedOp("scale", positions=[4, 5], k_scale=0.75),
        StagedOp("merge", positions=[], src_groups=[[0, 2, 3]]),
    ]
    result = compile_staged_ops(ops, live_len=4)
    assert result.appended_tokens == [11, 12, 13, 14]
    assert result.evicted_positions == [1]
    assert [o.op for o in result.ops] == ["import_span_kv", "scale_kv", "evict_and_compact_tokens"]
    assert result.ops[1].positions == [4, 5]


@pytest.mark.parametrize("weights", [[-1.0, 2.0], [0.0, 0.0], [1.0, float("nan")], [float("inf"), 1.0]])
def test_merge_invalid_weights_fail_before_source_eviction(weights):
    with pytest.raises(ValueError, match="merge weights"):
        compile_staged_ops([StagedOp("merge", [0], src_groups=[[1]], weights=weights)], live_len=12)


def test_ragged_weighted_merge_tracks_coverage_and_overlapping_sources():
    result = compile_staged_ops(
        [StagedOp("merge", [0, 1, 2], src_groups=[[5], [6, 7, 8]], weights=[1.0, 2.0, 3.0])],
        live_len=12,
    )
    assert [(o.src_positions, o.alpha) for o in result.ops[:2]] == [
        ([6, 7, 8], pytest.approx(3 / 4)), ([5], pytest.approx(2 / 6))
    ]
    assert result.merge_norm_anchors[0].ref_positions == [6, 7, 8]

    # Moving [0, 1, 2] one place to the right must read position 1 before
    # the first copy writes it. The two prefixes have different weights.
    result = compile_staged_ops(
        [StagedOp("merge", [1, 2, 3], src_groups=[[5], [0, 1, 2]], evict_sources=False)], live_len=12
    )
    values = [float(x) for x in range(12)]
    for op in result.ops:
        src = [values[x] for x in op.src_positions]
        for pos, value in zip(op.positions, src):
            values[pos] = (1 - op.alpha) * values[pos] + op.alpha * value
    assert values[1:4] == pytest.approx([2.0, 2.5, 2.5])


def test_routes_tail_preserves_byte_alignment_and_reuses_turn_data():
    import base64

    import numpy as np

    from verifiers.v1.kv.client import _slice_routed_experts_tail

    for dtype in (np.uint8, np.uint16, np.int32):
        for width in (1, 2, 3, 7, 32):
            rows = np.arange(17 * width, dtype=dtype).reshape(17, 1, width)
            wire = {"data": base64.b64encode(rows).decode("ascii"), "dtype": rows.dtype.name, "shape": list(rows.shape)}
            for n in range(1, len(rows) + 1):
                result = _slice_routed_experts_tail(wire, tail_rows=n, logical_start=123)
                assert result["start"] == 123 and result["shape"] == [n, 1, width]
                assert base64.b64decode(result["data"]) == rows[-n:].tobytes()
                if n == len(rows):
                    assert result["data"] is wire["data"]
                assert wire["shape"] == [17, 1, width]
                raw = {**wire, "encoding": "raw", "data": rows.tobytes()}
                sliced = _slice_routed_experts_tail(raw, tail_rows=n, logical_start=123)
                assert sliced == {**result, "encoding": "raw", "data": rows[-n:].tobytes()}
                if n == len(rows):
                    assert sliced["data"] is raw["data"]


@pytest.mark.asyncio
async def test_commit_journals_physical_windows_and_quarantines_interrupted_batches():
    from verifiers.v1.kv.types import MutationOp

    ctrl = KVSessionController(trace=_make_dummy_trace(), vllm_base_url="http://unused/v1")
    cuts = [1024, 64, 64]
    record = {"op": "copy_span_kv(alpha=1)", "details": {"swa_starts": cuts, "sconv_starts": [1088, 128, 128]}}
    ctrl._rpc = AsyncMock(side_effect=[{"records": [record], "free_blocks": 52}, {"records": []}])
    try:
        op = MutationOp("copy_span_kv", scope="all", positions=[66], src_positions=[1027])
        assert "swa_starts" not in op.to_dict()
        await ctrl._apply_batch([op])
        cuts[0] = 1
        snapshot = MutationOp.from_dict(op.to_dict())
        assert snapshot.swa_starts == [1024, 64, 64]
        assert snapshot.sconv_starts == [1088, 128, 128]
        assert ctrl._free_blocks == 52
        with pytest.raises(ValueError):
            await ctrl._apply_batch([op])
        assert ctrl._needs_rotation
        with pytest.raises(RuntimeError, match="interrupted"):
            await ctrl._apply_batch([op])
        assert ctrl._rpc.await_count == 2
    finally:
        await ctrl.close()


@pytest.mark.asyncio
async def test_staged_import_requires_live_source_and_stable_checkpoint():
    from verifiers.v1.kv.controller import AgentBusyError

    def agent(name):
        ctrl = KVSessionController(trace=_make_dummy_trace(), vllm_base_url="http://unused/v1", agent_id=name)
        ctrl.record_turn(turn_idx=0, vllm_input_token_ids=[1, 2, 3, 4], completion_ids=[5], completion_logprobs=[-0.2])
        ctrl._anatomy = {}
        ctrl._http.post = AsyncMock()
        ctrl._rpc = AsyncMock(return_value={"free_blocks": 10})
        return ctrl

    src, dst = agent("src"), agent("dst")
    try:
        with pytest.raises(ValueError, match="live source"):
            dst.stage_import(src_ctrl=src, src_positions=[0, 4])
        with pytest.raises(ValueError, match="scope"):
            dst.stage_import(src_ctrl=src, src_positions=[1], scope="typo")
        assert dst._pending_append_count == 0
        dst.stage_import(src_ctrl=src, src_positions=[0, 3])
        src.stage({"kind": "scale", "positions": [0], "k_scale": 0.5})
        await src.commit()  # same live length but another checkpoint
        with pytest.raises(ValueError, match="changed after staging"):
            await dst.commit()
        assert not dst.staged_ops and dst._pending_append_count == 0
        dst._rpc.assert_not_awaited()

        entered, resume = asyncio.Event(), asyncio.Event()

        async def wait_for_import(op, payload):
            entered.set()
            await resume.wait()
            return {"records": [{"op": "import_span_kv(append=True)"}]}

        dst._rpc = wait_for_import
        dst.stage_import(src_ctrl=src, src_positions=[0, 3])
        pending = asyncio.create_task(dst.commit())
        await asyncio.wait_for(entered.wait(), 2)
        for ctrl in (src, dst):
            with pytest.raises(AgentBusyError):
                ctrl.stage({"kind": "evict", "positions": [1]})
        releasing = asyncio.create_task(src.close())
        await asyncio.sleep(0)
        assert not releasing.done()
        resume.set()
        await asyncio.wait_for(asyncio.gather(pending, releasing), 2)
        assert dst.live_tokens == [1, 2, 3, 4, 1, 4]
        assert dst.program.segments[-1].edits_after_turn[0].src_edit_idx == 1
    finally:
        await src.close()
        await dst.close()


@pytest.mark.asyncio
async def test_controller_rejects_unknown_scopes_and_unresolved_imports_before_staging():
    ctrl = KVSessionController(trace=_make_dummy_trace(), vllm_base_url="http://unused/v1")
    try:
        for invalid in (
            {"kind": "scale", "scope": "swaa_attn"},
            {"kind": "affine", "heads": [1, -1]},
            {"kind": "bogus"},
            {"kind": "import_span", "src_positions": [1]},
        ):
            with pytest.raises(ValueError):
                ctrl.stage(invalid)
        assert ctrl.staged_ops == []
    finally:
        await ctrl.close()


@pytest.mark.parametrize("values", [None, [], [-0.2], [-0.2, None], [-0.2, float("nan")], [0, 0, 0]])
def test_kv_client_never_invents_a_missing_policy_logprob(values):
    from verifiers.v1.errors import ProviderError
    from verifiers.v1.kv.client import _checked_completion_logprobs

    with pytest.raises(ProviderError, match="sampled-token"):
        _checked_completion_logprobs(values, 2)
    assert _checked_completion_logprobs([-0.2, 0.0], 2) == [-0.2, 0.0]


@pytest.mark.parametrize("change", [
    {"shape": [1, 1, 2], "data": "AQI="},
    {"shape": [2, 2]},
    {"shape": [2, 1, 1.5]},
    {"shape": [2, 1, -2]},
    {"data": "AAAA"},
    {"data": "AAAAAAE="},
    {"dtype": "object"},
    {"dtype": "float32"},
    {"encoding": "raw", "data": b"short"},
    {"encoding": "raw"},
    {"encoding": "unknown"},
])
def test_bad_route_sidecars_cannot_be_restamped_as_complete_turns(change):
    from verifiers.v1.errors import ProviderError
    from verifiers.v1.kv.client import _slice_routed_experts_tail

    wire = {"shape": [2, 1, 2], "data": "AQIDBA=="}
    sliced = _slice_routed_experts_tail(wire, tail_rows=2, logical_start=3)
    assert sliced["start"] == 3 and sliced["dtype"] == "uint8"
    assert _slice_routed_experts_tail(None, tail_rows=2, logical_start=3) is None
    with pytest.raises(ProviderError, match="router replay"):
        _slice_routed_experts_tail(wire | change, tail_rows=2, logical_start=3)


@pytest.mark.asyncio
async def test_search_and_eviction_respect_role_gaps_utf8_boundaries_tags_and_pins():
    ctrl = KVSessionController(trace=_make_dummy_trace(), vllm_base_url="http://unused/v1")
    try:
        ctrl.bind_decoder(lambda ids: bytes(ids).decode("utf-8", errors="replace"))
        tokens = list("aXb😀 café!".encode())
        ctrl.record_turn(
            turn_idx=0, vllm_input_token_ids=tokens,
            completion_ids=[68], completion_logprobs=[-0.5], message_spans=[("user", 0, len(tokens))],
        )
        ctrl.tag("gap", [0, 2])
        ctrl.tag("remove", [1])
        ctrl.pin([0, 2, 3])
        assert ctrl.find_text("ab", within="gap", role="user") == []
        assert ctrl.find_text(".", regex=True, max_matches=0) == []
        for query in ("😀", "b😀", "café", "é!", "aXb😀 café!"):
            hit, = ctrl.find_text(query, role="user")
            assert ctrl.read_text({"start": hit["start"], "end": hit["end"]})["text"] == query
        ctrl._apply_local_eviction([1, 1, -1, 99])
        assert ctrl.resolve_positions("gap") == [0, 1]
        assert ctrl._pinned == {0, 1, 2}
        assert "remove" not in ctrl._tags
        assert ctrl.resolve_positions("msg:0") == list(range(len(tokens) - 1))
        assert ctrl.find_text("ab", within="gap", role="user")[0]["length"] == 2
        assert ctrl.find_text("😀")[0]["length"] == 4
    finally:
        await ctrl.close()


@pytest.mark.asyncio
async def test_measured_merge_restores_scales_in_order_and_rejects_cursor_drift():
    ctrl = KVSessionController(trace=_make_dummy_trace(), vllm_base_url="http://unused/v1")
    ctrl.record_turn(turn_idx=0, vllm_input_token_ids=list(range(32)), completion_ids=[55], completion_logprobs=[-2.0])
    calls = []
    drift = False

    async def rpc(op, payload):
        calls.append((op, payload))
        if op == "anatomy":
            return {"measured_merges": True, "unit_block_size": 4}
        ops = payload["mutation_ops"]
        result = {
            "records": [{"op": x["op"], "details": {"swa_starts": [4, 4, 4]}} for x in ops],
            "new_num_computed_tokens": 33 if drift else 32,
        }
        if op == "apply_measured_batch":
            norm = {"layer_id": 1, "pass_idx": 2, "kind": "swa_attn", "k_norm_mean": 1.0, "v_norm_mean": 1.0}
            return {**result, "pre_norms": [norm], "post_norms": [norm | {"k_norm_mean": 0.5}]}
        assert op == "apply_batch"
        return result

    ctrl._rpc = rpc
    try:
        for start in (0, 16):
            ctrl.stage({"kind": "merge", "positions": [start, start + 1], "src_groups": [[8, 9]], "evict_sources": False})
        await ctrl.commit()
        assert [op for op, _ in calls] == ["anatomy", "apply_measured_batch", "apply_measured_batch", "apply_batch"]
        assert [p["measure"]["offset"] for op, p in calls if op == "apply_measured_batch"] == [0, 1]
        recorded = ctrl.program.segments[0].edits_after_turn
        assert [op.op for op in recorded] == ["copy_span_kv", "scale_kv"] * 2
        assert all(op.swa_starts == [4, 4, 4] for op in recorded)
        assert recorded[1].k_scale == round(2**0.8, 6) and recorded[3].positions == [16, 17]
        drift = True
        ctrl.stage({"kind": "scale", "positions": [0, 1], "k_scale": 0.5})
        with pytest.raises(ValueError, match="KV length"):
            await ctrl.commit()
        assert ctrl._needs_rotation and len(recorded) == 4
    finally:
        await ctrl.close()


@pytest.mark.asyncio
async def test_undiscovered_block_size_uses_token_eviction_and_is_retried():
    ctrl = KVSessionController(trace=_make_dummy_trace(), vllm_base_url="http://unused/v1", unit_block_size=4)
    ctrl.record_turn(turn_idx=0, vllm_input_token_ids=list(range(32)), completion_ids=[55], completion_logprobs=[-2.0])
    calls = []

    async def rpc(op, payload):
        calls.append(op)
        if op == "anatomy":
            if calls.count("anatomy") == 1:
                raise TimeoutError()
            return {"unit_block_size": 8}
        return {}

    ctrl._rpc = rpc
    try:
        ctrl.stage({"kind": "evict", "positions": list(range(8))})
        rec = await ctrl.commit()
        assert rec["ops"] == ["evict_and_compact_tokens"]
        ctrl.stage({"kind": "evict", "positions": list(range(8))})
        rec = await ctrl.commit()
        assert rec["ops"] == ["evict_blocks"] and ctrl.unit_block_size == 8
    finally:
        await ctrl.close()


@pytest.mark.asyncio
async def test_trajectory_budget_counts_sampled_bridge_once_even_with_empty_completion():
    from verifiers.v1.kv.controller import KVRolloutRegistry

    reg = KVRolloutRegistry(trace=_make_dummy_trace(), vllm_base_url="http://unused/v1")
    reg._http.post = AsyncMock()
    try:
        root = await reg.get_or_create_agent("root")
        root.record_turn(turn_idx=0, vllm_input_token_ids=[1, 2], completion_ids=[3, 4], completion_logprobs=[0.0] * 2)
        root.record_turn(turn_idx=1, vllm_input_token_ids=[4, 5], completion_ids=[], completion_logprobs=[],
                         defer_program_commit=True)
        assert root.cumulative_tokens == reg._total_copacked_tokens() == 4
        root.commit_pending_turn()
        assert root.cumulative_tokens == reg._total_copacked_tokens() == 5
        root.record_turn(turn_idx=2, vllm_input_token_ids=[6], completion_ids=[7], completion_logprobs=[0.0])
        assert root.cumulative_tokens == reg._total_copacked_tokens() == 7
        assert root.live_tokens == list(range(1, 7))
    finally:
        await reg.close()


@pytest.mark.asyncio
async def test_concurrent_forks_share_one_snapshot_but_never_share_a_session():
    from verifiers.v1.kv.controller import AgentBusyError, KVRolloutRegistry
    from verifiers.v1.kv.types import KVSubagentConfig

    reg = KVRolloutRegistry(trace=_make_dummy_trace(), vllm_base_url="http://unused/v1",
                            subagent_config=KVSubagentConfig(mode="shared_dag", max_parked_kv_sessions=6))
    reg._http.post = AsyncMock()
    try:
        root = await reg.get_or_create_agent("root")
        root._rpc = AsyncMock(return_value={"num_computed_tokens": 3})
        root.record_turn(turn_idx=0, vllm_input_token_ids=[1, 2, 3], completion_ids=[4], completion_logprobs=[0.0])
        sid = (await reg.handle_rpc("snapshot"))["snapshot_id"]
        snap = reg.snapshots[sid]
        snap._rpc = AsyncMock(return_value={"free_blocks": 32})
        children = []
        for suffix in ("a", "b", "c"):
            name = "shared-prefix-000-" + suffix
            ticket = await reg.handle_rpc("register_spawn", {"snapshot_id": sid})
            reg.strip_and_bind_spawn_ticket(name, {"messages": [{"content": ticket["prefix"] + "go"}]})
            children.append(await reg.get_or_create_agent(name))
        assert len({c.session_id for c in children}) == 3
        with pytest.raises(AgentBusyError):
            children[0].stage({"kind": "scale", "positions": [0]})
        with children[0]._turn_request(), children[1]._turn_request():
            assert len(snap._turn_users) == 2
            with pytest.raises(AgentBusyError):
                snap.stage({"kind": "scale", "positions": [0]})
        snap.stage({"kind": "scale", "positions": [0], "k_scale": 1.5})
        await snap.commit()
        with pytest.raises(ValueError, match="snapshot changed"), children[2]._turn_request():
            pytest.fail("A child must never read a later snapshot than its journal")
        assert not children[2]._turn_sent
        # No first response arrived. Remote sessions may already exist.
        await reg.close()
        closed = [call.kwargs["json"]["session_id"] for call in reg._http.post.await_args_list]
        assert set(closed) == {root.session_id, children[0].session_id, children[1].session_id}
    finally:
        await reg.close()


@pytest.mark.asyncio
async def test_cancelled_snapshot_unwinds_remote_clone_before_unlocking_parent():
    from verifiers.v1.kv.controller import AgentBusyError, KVRolloutRegistry
    from verifiers.v1.kv.types import KVSubagentConfig

    reg = KVRolloutRegistry(trace=_make_dummy_trace(), vllm_base_url="http://unused/v1",
                            subagent_config=KVSubagentConfig(mode="fork"))
    started, finish = asyncio.Event(), asyncio.Event()
    events = []

    async def clone(op, payload):
        assert op == "clone_session"
        started.set()
        await finish.wait()
        events.append(("clone", payload["snapshot_id"]))
        return {"num_computed_tokens": 2}

    async def post(path, json):
        import httpx

        if path == "/kv_lab_rpc":
            events.append((json["op"], json["payload"]["snapshot_id"]))
        return httpx.Response(200, request=httpx.Request("POST", "http://unused/"), json={"result": {}})

    reg._http.post = post
    try:
        parent = await reg.get_or_create_agent("root")
        parent._rpc = clone
        parent.record_turn(turn_idx=0, vllm_input_token_ids=[1, 2], completion_ids=[], completion_logprobs=[])
        task = asyncio.create_task(reg.handle_rpc("snapshot"))
        await asyncio.wait_for(started.wait(), 2)
        with pytest.raises(AgentBusyError):
            parent.stage({"kind": "evict", "positions": [1]})
        task.cancel()
        await asyncio.sleep(0)
        finish.set()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 2)
        assert [k for k, _ in events] == ["clone", "release_snapshot"]
        assert events[0][1] == events[1][1]
        assert not reg.snapshots and reg._active_parked_count() == 1
        assert not parent._lock.locked()
    finally:
        finish.set()
        await reg.close()


@pytest.mark.asyncio
async def test_rotation_preserves_pending_turn_and_publishes_replacement_before_remote_close():
    from verifiers.v1.kv.controller import AgentBusyError, KVRolloutRegistry

    reg = KVRolloutRegistry(trace=_make_dummy_trace(), vllm_base_url="http://unused/v1")
    started, finish = asyncio.Event(), asyncio.Event()

    async def close_old(path, json):
        if not old._needs_rotation:
            pytest.fail("rotated a busy session")
        assert json["session_id"] == old.session_id
        started.set()
        await finish.wait()

    reg._http.post = close_old
    try:
        old = await reg.get_or_create_agent("root")
        old.record_turn(turn_idx=0, vllm_input_token_ids=[1, 2], completion_ids=[3], completion_logprobs=[0.0])
        old.state = "GENERATING"
        with pytest.raises(AgentBusyError):
            await reg.rotate_agent_controller("root")
        old.state = "IDLE_PARKED"
        async with old._lock:
            with pytest.raises(AgentBusyError):
                await reg.rotate_agent_controller("root")
        assert reg.agent_order == ["root"] and old.agent_id == "root"
        old._needs_rotation = True
        task = asyncio.create_task(reg.rotate_agent_controller("root"))
        await asyncio.wait_for(started.wait(), 1)
        fresh = reg.agents["root"]
        assert fresh is not old and reg.agents["root__seg0"] is old
        with pytest.raises(AgentBusyError):
            await reg.rotate_agent_controller("root")
        task.cancel()
        await asyncio.sleep(0)
        finish.set()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert await reg.get_or_create_agent("root") is fresh
        assert reg.agent_order == ["root__seg0", "root"]
        fresh._require_parked()
    finally:
        finish.set()
        await reg.close()


@pytest.mark.asyncio
async def test_broken_trace_does_not_prevent_remote_cleanup():
    from verifiers.v1.kv.controller import KVRolloutRegistry

    reg = KVRolloutRegistry(trace=_make_dummy_trace(), vllm_base_url="http://unused/v1")
    reg._http.post = AsyncMock()
    agents = [await reg.get_or_create_agent(name) for name in ("root", "sibling")]
    for agent in agents:
        agent.record_turn(turn_idx=0, vllm_input_token_ids=[1, 2], completion_ids=[3], completion_logprobs=[0.0])

    def broken():
        raise ValueError("cannot serialize trace")

    reg.sync_trace_info = broken
    for agent in agents:
        agent._on_sync = broken
    with pytest.raises(ValueError, match="cannot serialize trace"):
        await reg.close()
    assert {call.kwargs["json"]["session_id"] for call in reg._http.post.await_args_list} == {
        agent.session_id for agent in agents
    }
    assert reg._http.is_closed


def test_journal_rechecks_earlier_tokens_edits_and_fork_rewrites():
    from verifiers.v1.kv.controller import _JournalEncoder
    from verifiers.v1.kv.types import (
        AgentTraceProgram,
        ForkSpec,
        MutationOp,
        TurnSegment,
    )

    edit = MutationOp("import_span_kv", src_agent_id="parent", src_turn_idx=0, src_positions=[0], positions=[1])
    first = TurnSegment(0, [10, 11], [12], [-1e-8], False, [edit])
    second = TurnSegment(1, [12, 13], [14], [-0.0], False)
    child = AgentTraceProgram("child", 1, ForkSpec("parent", 0), [first, second])
    chain = MutationProgram("child", segments=[first, second])
    dag = MutationProgram('r"⚡', agents=[child], metadata={"agents": [{"segments": ["x", "é"]}]})
    encoder = _JournalEncoder()

    def check():
        for program in (chain, dag):
            assert encoder.encode(program) == program.to_json()

    check()
    first.dropped_trailing_token = True
    check()
    first.input_token_ids[0] = 999
    check()
    first.rollout_logprobs[0] = -0.125
    check()
    edit.src_positions[0] = 1
    check()
    edit.src_agent_id = child.fork_from.parent_agent_id = "parent__seg0"
    child.branch_index = 3
    dag.detach_cross_agent_kv = True
    check()
    first.edits_after_turn.clear()
    check()
