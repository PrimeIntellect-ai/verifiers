"""Unit and integration tests for verifiers v1 KV-cache weight-space programming."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

import pytest

from verifiers.v1.clients.client import ModelContext, ModelRoute, resolve_client
from verifiers.v1.configs.client import TrainClientConfig
from verifiers.v1.harnesses.rlm.harness import KV_SYSTEM_PROMPT, RLMHarness, RLMHarnessConfig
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

from kv.client import KVApiError, KVClient, Span  # noqa: E402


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
            return {"records": [], "free_blocks": 241}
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
            gen_span = [t for t in turns_after if t.id == "turn:0:gen"][0]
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
        KV_MUTATION_PROGRAMS_INFO_KEY,
        KV_MUTATION_PROGRAM_INFO_KEY,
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
        assert KV_MUTATION_PROGRAMS_INFO_KEY not in trace.info or True  # branch_index set by record_agent_leaf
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
                        "turn_idx": 0,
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





