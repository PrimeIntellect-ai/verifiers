"""Shared exact KV-program efficiency and primitive-usage telemetry helpers for verifiers v1 tasksets."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping
from typing import Any

from verifiers.v1.kv.types import KV_MUTATION_PROGRAM_INFO_KEY

_PROBE_RE = re.compile(r"\bkv\.probe_attention\s*\(")
_MERGE_RE = re.compile(r"\bkv\.merge\s*\(")
_SCALE_RE = re.compile(r"\bkv\.scale\s*\(")


def _extract_ipython_cells(trace: Any) -> list[str]:
    """Extract Python cell strings from a verifiers v1 Trace safely across all branches/nodes."""
    cells: list[str] = []
    msgs: list[Any] = []
    branches = getattr(trace, "branches", None) or []
    if branches:
        try:
            seen_ids: set[int] = set()
            for br in branches:
                for node in getattr(br, "nodes", None) or []:
                    nid = getattr(node, "id", None)
                    if nid is not None and nid in seen_ids:
                        continue
                    if nid is not None:
                        seen_ids.add(nid)
                    m = getattr(node, "message", None)
                    if m is not None:
                        msgs.append(m)
        except Exception:
            msgs = []
    if not msgs:
        for node in getattr(trace, "nodes", None) or []:
            m = getattr(node, "message", None)
            if m is not None:
                msgs.append(m)

    for m in msgs:
        role = m.get("role") if isinstance(m, dict) else getattr(m, "role", None)
        if role != "assistant":
            continue
        tcs = (m.get("tool_calls") if isinstance(m, dict) else getattr(m, "tool_calls", None)) or []
        for tc in tcs:
            if isinstance(tc, dict):
                fn = tc.get("function") or {}
                name = tc.get("name") or (fn.get("name") if isinstance(fn, dict) else None)
                raw_args = tc.get("arguments") if "arguments" in tc else (fn.get("arguments") if isinstance(fn, dict) else "")
            else:
                fn = getattr(tc, "function", None)
                name = getattr(tc, "name", None) or getattr(fn, "name", None)
                raw_args = getattr(tc, "arguments", None)
                if raw_args is None and fn is not None:
                    raw_args = getattr(fn, "arguments", "")
            if name != "ipython":
                continue
            code = ""
            if isinstance(raw_args, dict):
                code = str(raw_args.get("code") or "")
            else:
                try:
                    parsed = json.loads(str(raw_args))
                    code = str(parsed.get("code") or "") if isinstance(parsed, dict) else str(raw_args)
                except Exception:
                    code = str(raw_args or "")
            if code:
                cells.append(code)
    return cells


def extract_kv_telemetry(trace: Any) -> dict[str, float]:
    """Compute exact real vs naive KV attention cost (`c_kv`) and committed/API KV op counts.

    Purely read-only and exception-safe; returns zeros if no KV MutationProgram is attached.
    """
    zeros = {
        "kv_c_kv_savings": 0.0,
        "kv_cost_ratio": 1.0,
        "kv_real_c_kv": 0.0,
        "kv_naive_c_kv": 0.0,
        "kv_peak_live_tokens": 0.0,
        "kv_cumulative_tokens": 0.0,
        "kv_evicted_tokens": 0.0,
        "kv_commits": 0.0,
        "kv_compactions": 0.0,
        "kv_rotations": 0.0,
        "kv_evict_ops": 0.0,
        "kv_copy_span_ops": 0.0,
        "kv_scale_ops": 0.0,
        "kv_probe_calls": 0.0,
        "kv_merge_calls": 0.0,
        "kv_scale_calls": 0.0,
    }
    try:
        info = getattr(trace, "info", None) or {}
        raw_prog = info.get(KV_MUTATION_PROGRAM_INFO_KEY)
        if isinstance(raw_prog, str):
            prog = json.loads(raw_prog) if raw_prog.strip() else {}
        elif isinstance(raw_prog, dict):
            prog = raw_prog
        else:
            prog = {}
        if not isinstance(prog, dict):
            prog = {}

        agents = prog.get("agents") or []
        if agents:
            seg_groups = [list(a.get("segments") or []) for a in agents]
        else:
            seg_groups = [list(prog.get("segments") or [])]

        meta = prog.get("metadata") or {}
        unit_block_size = int(meta.get("unit_block_size") or 16)

        cum_len = 0
        peak_live = 0
        evicted_tokens = 0
        real_c_kv = 0.0
        naive_c_kv = 0.0

        commits = 0
        evict_ops = 0
        copy_span_ops = 0
        scale_ops = 0

        for g_idx, segs in enumerate(seg_groups):
            live_len = 0
            for s_idx, seg in enumerate(segs):
                inp = len(seg.get("input_token_ids") or [])
                gen = len(seg.get("generated_token_ids") or [])
                if g_idx == 0 or s_idx > 0:
                    cum_len += inp
                else:
                    # Compaction rotation re-prefills a compressed summary; naive baseline adds delta.
                    cum_len += min(inp, 1024)
                live_len += inp
                if live_len > peak_live:
                    peak_live = live_len
                if gen > 0:
                    tri = 0.5 * gen * (gen + 1)
                    real_c_kv += float(live_len) * float(gen) + tri
                    naive_c_kv += float(cum_len) * float(gen) + tri
                    cum_len += gen
                    live_len += gen
                    if live_len > peak_live:
                        peak_live = live_len

                edits = seg.get("edits_after_turn") or []
                if edits:
                    commits += 1
                for ed in edits:
                    op = str(ed.get("op") or "")
                    if op == "evict_blocks":
                        evict_ops += 1
                        n_ev = len(ed.get("blocks") or []) * unit_block_size
                        evicted_tokens += n_ev
                        live_len = max(0, live_len - n_ev)
                    elif op == "evict_and_compact_tokens":
                        evict_ops += 1
                        n_ev = len(ed.get("positions") or [])
                        evicted_tokens += n_ev
                        live_len = max(0, live_len - n_ev)
                    elif op == "copy_span_kv":
                        copy_span_ops += 1
                    elif op == "scale_kv":
                        scale_ops += 1

        rotations = max(0, len(seg_groups) - 1) if agents else 0
        trace_metrics = getattr(trace, "metrics", None)
        if isinstance(trace_metrics, Mapping) and "num_compactions" in trace_metrics:
            compactions = max(0, int(round(float(trace_metrics.get("num_compactions") or 0.0))))
        else:
            compactions = 0

        probe_calls = 0
        merge_calls = 0
        scale_calls = 0
        for code in _extract_ipython_cells(trace):
            probe_calls += len(_PROBE_RE.findall(code))
            merge_calls += len(_MERGE_RE.findall(code))
            scale_calls += len(_SCALE_RE.findall(code))

        if naive_c_kv > 0.0:
            cost_ratio = max(0.0, min(1.0, real_c_kv / naive_c_kv))
            c_kv_savings = max(0.0, min(1.0, 1.0 - cost_ratio))
        else:
            cost_ratio = 1.0
            c_kv_savings = 0.0

        return {
            "kv_c_kv_savings": float(c_kv_savings),
            "kv_cost_ratio": float(cost_ratio),
            "kv_real_c_kv": float(real_c_kv),
            "kv_naive_c_kv": float(naive_c_kv),
            "kv_peak_live_tokens": float(peak_live),
            "kv_cumulative_tokens": float(cum_len),
            "kv_evicted_tokens": float(evicted_tokens),
            "kv_commits": float(commits),
            "kv_compactions": float(compactions),
            "kv_rotations": float(rotations),
            "kv_evict_ops": float(evict_ops),
            "kv_copy_span_ops": float(copy_span_ops),
            "kv_scale_ops": float(scale_ops),
            "kv_probe_calls": float(probe_calls),
            "kv_merge_calls": float(merge_calls),
            "kv_scale_calls": float(scale_calls),
        }
    except Exception:
        return zeros


def efficiency_credit(trace: Any, telemetry: Mapping[str, float]) -> float:
    """Final-only credit. A fixed reference cannot be inflated by adding history."""
    cost = telemetry.get("kv_real_c_kv", 0.0)
    if (trace.stop_condition != "agent_completed" or trace.is_truncated
            or telemetry.get("kv_compactions", 0) or not math.isfinite(cost) or cost <= 0):
        return 0.0
    return 12_000_000.0 / (12_000_000.0 + cost)


__all__ = ["extract_kv_telemetry", "efficiency_credit"]
