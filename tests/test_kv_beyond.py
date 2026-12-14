"""Unit tests for `kv-beyond` single-agent `evict_only`-hard taskset and toolset."""

from __future__ import annotations

import json
import pytest

from verifiers.v1.tasksets.kv_beyond import (
    ALL_ARCHETYPES,
    BeyondToolset,
    BeyondToolsetConfig,
    KVBeyondTaskset,
    KVBeyondTasksetConfig,
    generate_beyond_episode,
    score_dict_answer,
)
from verifiers.v1.utils.loaders import import_taskset


def test_kv_beyond_plugin_loads_all_archetypes() -> None:
    mod = import_taskset("kv-beyond")
    assert hasattr(mod, "KVBeyondTaskset")
    ts = KVBeyondTaskset(KVBeyondTasksetConfig(id="kv-beyond", split="eval", num_tasks=6))
    tasks = ts.load()
    assert len(tasks) == 6
    assert {t.data.archetype for t in tasks} == set(ALL_ARCHETYPES)


def test_probe_bulk_triage_has_no_header_leak() -> None:
    ep = generate_beyond_episode(archetype="probe_bulk_triage", split="eval", idx=3)
    all_bodies = "\n".join(it["body"] for it in ep.items)
    # Every dossier (needles + distractors) shares the exact same Operations Archive Record header
    assert all_bodies.count("Operations Archive Record") == ep.metadata["num_dossiers"]
    assert "Field Incident Report" not in all_bodies
    assert "Administrative Filing" not in all_bodies
    assert ep.final_payload and "AUDIT_CODE=" in ep.final_payload


@pytest.mark.asyncio
async def test_beyond_toolset_state_machines() -> None:
    # 1. Multi-turn steering submit_turn flow
    ts_scale = KVBeyondTaskset(
        KVBeyondTasksetConfig(id="kv-beyond", split="eval", archetype="scale_steering_multiturn", num_tasks=1)
    ).load()[0]
    toolset = BeyondToolset(BeyondToolsetConfig())
    await toolset.setup_task(ts_scale.data)
    for _ in range(len(ts_scale.data.items)):
        out = toolset.next_item()
        assert "OPERATIONAL DOSSIER:" in out
    q1 = toolset.next_item()
    assert "QUERY TURN 1" in q1
    for t_i, qt in enumerate(ts_scale.data.query_turns):
        resp = toolset.submit_turn(json.dumps(qt["expected"]))
        if t_i + 1 < len(ts_scale.data.query_turns):
            assert f"QUERY TURN {t_i + 2}" in resp
        else:
            assert '"done": true' in resp.lower()
    exact, frac, _ = score_dict_answer(toolset.state.submitted_answers, ts_scale.data.expected)
    assert exact == 1.0 and frac == 1.0

    # 2. Bulk probe triage fetch_payload gating
    ts_probe = KVBeyondTaskset(
        KVBeyondTasksetConfig(id="kv-beyond", split="eval", archetype="probe_bulk_triage", num_tasks=1)
    ).load()[0]
    tp = BeyondToolset(BeyondToolsetConfig())
    await tp.setup_task(ts_probe.data)
    assert "error" in tp.fetch_payload().lower()
    for _ in range(len(ts_probe.data.items)):
        assert "ARCHIVE BATCH" in tp.next_item()
    assert "DELAYED SEMANTIC TRIAGE QUERY" in tp.next_item()
    pay = tp.fetch_payload()
    assert "FINAL CROSS-REFERENCE AUDIT LEDGER" in pay
    assert "already been delivered" in tp.fetch_payload()
