"""Transactional KV-mutation coalescer and lowering compiler.

Compiles a sequence of expressive high-level agent edits (`evict`, `keep_only`,
`scale`, `affine`, `copy`, `merge`) staged within one turn into a minimal,
deterministic sequence of vLLM / MVCC `MutationOp`s:

  1. Pin enforcement: protects pinned positions from `evict` / `keep_only`
     unless `force=True`.
  2. Algebraic affine fusion: chains of `scale` / `affine` edits targeting the
     same `(scope, layer_ids, passes, heads)` group on overlapping positions
     compose into a single `(k_scale, k_bias, v_scale, v_bias)` per position,
     emitting one vectorized op per unique parameter tuple between barriers.
  3. Merge lowering: lowers `merge(src_groups, dst, weights)` into weighted
     `copy_span_kv` + optional `scale_kv` + source eviction.
  4. Dead-write elimination: strips pure value edits on positions that are
     immediately evicted in the same transaction (unless read as a copy source).
  5. Block-aligned eviction lowering: lowers full `unit_block_size`-aligned
     evicted blocks to zero-copy `evict_blocks`, and remaps any remaining
     partial positions into a single trailing `evict_and_compact_tokens`.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from graphlib import TopologicalSorter

from verifiers.v1.kv.types import MutationOp, StagedOp

_Selector = tuple[str, tuple[int, ...] | None, tuple[int, ...] | None, tuple[int, ...] | None]
_Params = tuple[float, float, float, float]
_IDENTITY: _Params = (1.0, 0.0, 1.0, 0.0)

_EPS = 1e-7
# Wide numerical-safety guardrails applied before both vLLM execution and MVCC
# journaling so accidental agent-loop compounding cannot cause bf16 overflow /
# Mismatch KL spikes or 10^6x 3-pass-loop gradient explosions while preserving
# full expressive freedom for legitimate KV scaling/shifting/blending.
_MAX_ABS_SCALE = 8.0
_MAX_ABS_BIAS = 4.0


def _clamp_finite(value: float, lo: float, hi: float, default: float) -> tuple[float, bool]:
    v = float(value)
    if not math.isfinite(v):
        return default, True
    clamped = max(lo, min(hi, v))
    return clamped, clamped != v


@dataclass
class MergeNormAnchor:
    """Slice of `CompileResult.ops` emitted by one `preserve_norm=True` merge op."""

    op_start: int
    op_end: int
    dst_positions: list[int]
    ref_positions: list[int]
    scope: str
    layer_ids: list[int] | None = None
    passes: list[int] | None = None
    heads: list[int] | None = None


@dataclass
class CompileResult:
    ops: list[MutationOp]
    evicted_positions: list[int]
    appended_tokens: list[int] = field(default_factory=list)
    protected_pinned_count: int = 0
    fused_affine_ops: int = 0
    zero_copy_blocks_freed: int = 0
    compacted_tokens_evicted: int = 0
    warnings: list[str] = field(default_factory=list)
    merge_norm_anchors: list[MergeNormAnchor] = field(default_factory=list)


def _norm_key(
    scope: str,
    layer_ids: list[int] | None,
    passes: list[int] | None,
    heads: list[int] | None,
) -> _Selector:
    return (
        str(scope),
        tuple(sorted({int(x) for x in layer_ids})) if layer_ids is not None else None,
        tuple(sorted({int(x) for x in passes})) if passes is not None else None,
        tuple(sorted({int(x) for x in heads})) if heads is not None else None,
    )


def _valid_pos(positions: Iterable[int], live_len: int) -> list[int]:
    return [p for p in map(int, positions) if 0 <= p < live_len]


def _is_identity_affine(ka: float, kb: float, va: float, vb: float) -> bool:
    return (
        abs(ka - 1.0) <= _EPS
        and abs(kb) <= _EPS
        and abs(va - 1.0) <= _EPS
        and abs(vb) <= _EPS
    )


def _can_overlap(a: _Selector, b: _Selector) -> bool:
    """Could two scopes modify the same channel? None selects all indices on that axis."""
    if {a[0], b[0]} == {"full_attn", "swa_attn"}:
        return False
    if "sconv" in (a[0], b[0]) and a[0] != b[0] and "all" not in (a[0], b[0]):
        return False
    return all(x is None or y is None or not set(x).isdisjoint(y) for x, y in zip(a[1:], b[1:]))


def _flush_affine_table(
    table: dict[
        _Selector,
        dict[int, _Params],
    ],
    out_ops: list[MutationOp],
    *,
    dead_positions: set[int],
) -> None:
    """Emit minimal vectorized `scale_kv` / `affine_kv` ops from accumulated affine state."""
    for (scope, layer_ids, passes, heads), pos_map in table.items():
        # Most edited spans share one transform. Quantize and classify it once.
        by_params: dict[_Params, list[int]] = defaultdict(list)
        buckets: dict[_Params, list[int] | None] = {}
        for pos in sorted(pos_map):
            if pos in dead_positions:
                continue
            params = pos_map[pos]
            if params not in buckets:
                ka, kb, va, vb = params
                rounded = (round(ka, 7), round(kb, 7), round(va, 7), round(vb, 7))
                buckets[params] = None if _is_identity_affine(*params) else by_params[rounded]
            bucket = buckets[params]
            if bucket is not None:
                bucket.append(pos)

        for (ka, kb, va, vb), positions in by_params.items():
            is_pure_scale = abs(kb) <= _EPS and abs(vb) <= _EPS
            out_ops.append(
                MutationOp(
                    op="scale_kv" if is_pure_scale else "affine_kv",
                    scope=scope,
                    positions=positions,
                    layer_ids=list(layer_ids) if layer_ids is not None else None,
                    passes=list(passes) if passes is not None else None,
                    heads=list(heads) if heads is not None else None,
                    k_scale=float(ka),
                    v_scale=float(va),
                    k_bias=0.0 if is_pure_scale else float(kb),
                    v_bias=0.0 if is_pure_scale else float(vb),
                )
            )
    table.clear()


def _lower_evictions(
    positions: list[int],
    live_len: int,
    unit_block_size: int,
) -> tuple[list[MutationOp], int, int]:
    """Partition sorted, distinct live positions into whole blocks and remapped partial drops."""
    bs = int(unit_block_size)
    aligned_blocks: list[int] = []
    remapped: list[int] = []
    i = 0
    while i < len(positions):
        pos = positions[i]
        # Distinct sorted positions fill an entire aligned block iff the last
        # position is exactly bs - 1 away. vLLM reserves the final four slots.
        if (
            bs > 0
            and pos % bs == 0
            and pos + bs <= live_len - 4
            and i + bs <= len(positions)
            and positions[i + bs - 1] == pos + bs - 1
        ):
            aligned_blocks.append(pos // bs)
            i += bs
        else:
            remapped.append(pos - len(aligned_blocks) * bs)
            i += 1

    ops: list[MutationOp] = []
    if aligned_blocks:
        ops.append(MutationOp(op="evict_blocks", blocks=aligned_blocks))
    if remapped:
        ops.append(MutationOp(op="evict_and_compact_tokens", positions=remapped))
    return ops, len(aligned_blocks), len(remapped)


def validate_merge_weights(raw: list[float] | None, source_count: int) -> list[float]:
    """Validate before staging and normalize the optional destination weight."""
    weights = [float(w) for w in raw] if raw is not None else [1.0] * (source_count + 1)
    if len(weights) == source_count:
        weights.insert(0, 0.0)
    if len(weights) != source_count + 1:
        raise ValueError(
            f"merge weights length {len(weights)} must equal len(src_groups)={source_count} "
            f"or len(src_groups)+1={source_count + 1}"
        )
    if any(not math.isfinite(w) or w < 0 for w in weights):
        raise ValueError("merge weights must be finite and nonnegative")
    if source_count and not any(weights):
        raise ValueError("merge weights must have a positive sum")
    return weights


def _merge_prefixes(
    dst: list[int], groups: list[tuple[list[int], float]], w_dst: float
) -> Iterator[tuple[list[int], list[int], float]]:
    """Yield copy batches normalized over just the contributors present at each position."""
    targets = set(dst)
    overlap = any(not targets.isdisjoint(src) for src, _ in groups)
    if not overlap:
        # Longest first makes the accumulated weight uniform on each next
        # prefix. This needs only one copy per source, even with ragged spans.
        groups.sort(key=lambda pair: min(len(pair[0]), len(dst)), reverse=True)
        mass = w_dst
        for src, weight in groups:
            n = min(len(src), len(dst))
            mass += weight
            yield src[:n], dst[:n], weight / mass
        return

    # Overlapping sources must observe preceding writes in caller order.
    # Each (end, mass) describes a contiguous run with equal accumulated weight.
    runs = [(len(dst), w_dst)]
    for src, weight in groups:
        n = min(len(src), len(dst))
        updated = []
        copies = []
        start = 0
        for end, mass in runs:
            if start < n:
                stop = min(end, n)
                copies.append((src[start:stop], dst[start:stop], weight / (mass + weight)))
                updated.append((stop, mass + weight))
            if end > n:
                updated.append((end, mass))
            start = end
        runs = updated
        if len(copies) > 1:
            # A copy reads all its sources before writing. Preserve that when
            # different alphas split a source into multiple batches. The span
            # resolver supplies sorted unique positions, so dependencies are acyclic.
            writers = {p: i for i, (_, positions, _) in enumerate(copies) for p in positions}
            order = TopologicalSorter()
            for i, (positions, _, _) in enumerate(copies):
                order.add(i)
                for p in positions:
                    if p in writers and writers[p] != i:
                        order.add(writers[p], i)
            yield from (copies[i] for i in order.static_order())
        else:
            yield from copies


def compile_staged_ops(
    staged_ops: list[StagedOp],
    *,
    live_len: int,
    pinned_positions: set[int] | None = None,
    unit_block_size: int = 64,
    preserve_tail_tokens: int = 3,
) -> CompileResult:
    """Compile staged high-level ops into a minimal coalesced list of `MutationOp`s."""
    if not staged_ops or live_len <= 0:
        return CompileResult(ops=[], evicted_positions=[])

    pinned = set(pinned_positions or ())
    warnings: list[str] = []

    # Defer the physical drops, but resolve each target at its own staging time.
    # A keep_only before an append cannot implicitly evict future imports.
    appended_tokens: list[int] = []
    max_live_len = live_len
    evict_set: set[int] = set()
    protected_pinned = 0
    read_as_source: set[int] = set()

    for op in staged_ops:
        if op.kind == "import_span" and op.src_positions:
            if any(int(p) < 0 for p in op.src_positions):
                raise ValueError("import_span requires nonnegative source positions")
            if op.append or not op.positions:
                n_app = len(op.src_positions)
                max_live_len += n_app
                if op.src_tokens is not None and len(op.src_tokens) == n_app:
                    appended_tokens.extend(map(int, op.src_tokens))
                else:
                    appended_tokens.extend([0] * n_app)
        elif op.kind == "evict":
            positions = _valid_pos(op.positions, max_live_len)
            if not pinned or op.force:
                evict_set.update(positions)
            else:
                for p in positions:
                    if p in pinned:
                        protected_pinned += 1
                    else:
                        evict_set.add(p)
        elif op.kind == "keep_only":
            keep = set(_valid_pos(op.positions, max_live_len))
            if not op.force:
                protected_pinned += sum(0 <= p < max_live_len and p not in keep for p in pinned)
                keep.update(pinned)
            evict_set.update(p for p in range(max_live_len) if p not in keep)
        elif op.kind == "copy":
            if op.src_positions:
                read_as_source.update(_valid_pos(op.src_positions, max_live_len))
        elif op.kind == "merge":
            dst_set = set(_valid_pos(op.positions, max_live_len))
            if not dst_set:
                continue  # An empty destination is a no-op, including source evictions.
            groups = op.src_groups or ([] if op.src_positions is None else [op.src_positions])
            for grp in groups:
                v_grp = _valid_pos(grp, max_live_len)
                read_as_source.update(v_grp)
                if op.evict_sources:
                    for p in v_grp:
                        if p in dst_set:
                            continue
                        if p in pinned and not op.force:
                            protected_pinned += 1
                        else:
                            evict_set.add(p)

    # Guard: preserve the final `preserve_tail_tokens` (default 3 = sconv_kernel_size - 1)
    # live tokens so short-convolution tail windows stay strictly sequential across turns
    # (allowing O(1) CP halo exchange during MVCC training) and vLLM never gets an empty KV cache.
    if protected_pinned > 0:
        warnings.append(
            f"Skipped {protected_pinned} pinned token(s) during eviction/merge "
            f"(pass force=True or call kv.unpin(...) to evict)."
        )
    tail_guard = max(1, int(preserve_tail_tokens))
    if max_live_len > 0:
        tail_start = max(0, max_live_len - tail_guard)
        removed_tail = [p for p in range(tail_start, max_live_len) if p in evict_set]
        if removed_tail:
            for p in removed_tail:
                evict_set.discard(p)
            warnings.append(
                f"Preserved final {len(removed_tail)} tail token(s) [{tail_start}..{max_live_len}) "
                f"to keep short-conv tail window intact."
            )

    dead_write_positions = evict_set - read_as_source if read_as_source else evict_set

    # Second pass: fuse affine/scale ops between data-dependent copy/import/merge barriers.
    out_ops: list[MutationOp] = []
    merge_norm_anchors: list[MergeNormAnchor] = []
    affine_table: dict[
        _Selector,
        dict[int, _Params],
    ] = defaultdict(dict)
    raw_affine_count = 0
    cur_live_len = live_len

    for op in staged_ops:
        if op.kind in ("evict", "keep_only"):
            continue

        if op.kind in ("scale", "affine"):
            raw_affine_count += 1
            key = _norm_key(op.scope, op.layer_ids, op.passes, op.heads)
            ak = float(op.k_scale)
            av = float(op.v_scale)
            bk = float(op.k_bias) if op.kind == "affine" else 0.0
            bv = float(op.v_bias) if op.kind == "affine" else 0.0
            positions = set(_valid_pos(op.positions, cur_live_len))
            if not positions:
                continue
            # Insertion order is execution order. Moving a second write to A
            # back across B can change (A, B, A) when B edits overlapping heads.
            if key in affine_table:
                for later, touched in reversed(affine_table.items()):
                    if later == key:
                        break
                    if not positions.isdisjoint(touched) and _can_overlap(key, later):
                        _flush_affine_table(affine_table, out_ops, dead_positions=dead_write_positions)
                        break
            pos_map = affine_table[key]
            clamped_any = False
            composed: dict[_Params, _Params] = {}
            for p in positions:
                prior = pos_map.get(p, _IDENTITY)
                if prior not in composed:
                    ka, kb, va, vb = prior
                    nka, c1 = _clamp_finite(ak * ka, -_MAX_ABS_SCALE, _MAX_ABS_SCALE, 1.0)
                    nkb, c2 = _clamp_finite(ak * kb + bk, -_MAX_ABS_BIAS, _MAX_ABS_BIAS, 0.0)
                    nva, c3 = _clamp_finite(av * va, -_MAX_ABS_SCALE, _MAX_ABS_SCALE, 1.0)
                    nvb, c4 = _clamp_finite(av * vb + bv, -_MAX_ABS_BIAS, _MAX_ABS_BIAS, 0.0)
                    composed[prior] = (nka, nkb, nva, nvb)
                    clamped_any |= c1 or c2 or c3 or c4
                pos_map[p] = composed[prior]
            if clamped_any:
                warnings.append(
                    f"Clamped extreme/non-finite scale/affine params into "
                    f"scale=[{-_MAX_ABS_SCALE:g}, {_MAX_ABS_SCALE:g}], "
                    f"bias=[{-_MAX_ABS_BIAS:g}, {_MAX_ABS_BIAS:g}] for numerical stability."
                )
            continue

        if op.kind == "import_span":
            _flush_affine_table(affine_table, out_ops, dead_positions=dead_write_positions)
            src = list(map(int, op.src_positions or []))
            if not src:
                continue
            safe_alpha, alpha_clamped = _clamp_finite(op.alpha, 0.0, 1.0, 1.0)
            if alpha_clamped:
                warnings.append(f"Clamped import_span alpha={op.alpha} into [0.0, 1.0].")
            if op.append or not op.positions:
                out_ops.append(
                    MutationOp(
                        op="import_span_kv",
                        scope=op.scope,
                        src_positions=src,
                        positions=None,
                        alpha=safe_alpha,
                        layer_ids=list(op.layer_ids) if op.layer_ids is not None else None,
                        passes=list(op.passes) if op.passes is not None else None,
                        heads=list(op.heads) if op.heads is not None else None,
                        src_agent_id=op.src_agent_id,
                        src_turn_idx=op.src_turn_idx,
                        src_edit_idx=op.src_edit_idx,
                        src_snapshot_id=op.src_snapshot_id,
                        append=True,
                    )
                )
                cur_live_len += len(src)
            else:
                dst = _valid_pos(op.positions, cur_live_len)
                n = min(len(src), len(dst))
                if n > 0:
                    if len(src) != len(dst):
                        warnings.append(
                            f"import_span length mismatch: src ({len(src)}) vs dst ({len(dst)}); blended prefix [:{n}]."
                        )
                    out_ops.append(
                        MutationOp(
                            op="import_span_kv",
                            scope=op.scope,
                            src_positions=src[:n],
                            positions=dst[:n],
                            alpha=safe_alpha,
                            layer_ids=list(op.layer_ids) if op.layer_ids is not None else None,
                            passes=list(op.passes) if op.passes is not None else None,
                            heads=list(op.heads) if op.heads is not None else None,
                            src_agent_id=op.src_agent_id,
                            src_turn_idx=op.src_turn_idx,
                            src_edit_idx=op.src_edit_idx,
                            src_snapshot_id=op.src_snapshot_id,
                            append=False,
                        )
                    )
            continue

        if op.kind == "copy":
            # Flush pending affine edits before cross-position copy so data dependencies are exact.
            _flush_affine_table(affine_table, out_ops, dead_positions=dead_write_positions)
            src = _valid_pos(op.src_positions or [], cur_live_len)
            dst = _valid_pos(op.positions, cur_live_len)
            safe_alpha, alpha_clamped = _clamp_finite(op.alpha, 0.0, 1.0, 1.0)
            if alpha_clamped:
                warnings.append(f"Clamped copy alpha={op.alpha} into [0.0, 1.0].")
            n = min(len(src), len(dst))
            if n > 0:
                if len(src) != len(dst):
                    warnings.append(
                        f"copy length mismatch: src ({len(src)}) vs dst ({len(dst)}); blended prefix [:{n}]."
                    )
                out_ops.append(
                    MutationOp(
                        op="copy_span_kv",
                        scope=op.scope,
                        src_positions=src[:n],
                        positions=dst[:n],
                        alpha=safe_alpha,
                        layer_ids=list(op.layer_ids) if op.layer_ids is not None else None,
                        passes=list(op.passes) if op.passes is not None else None,
                        heads=list(op.heads) if op.heads is not None else None,
                    )
                )
            continue

        if op.kind == "merge":
            # Lower merge(src_groups, dst, weights) into normalized sequential blend into dst.
            _flush_affine_table(affine_table, out_ops, dead_positions=dead_write_positions)
            dst = _valid_pos(op.positions, cur_live_len)
            raw_groups = [
                _valid_pos(g, cur_live_len)
                for g in (op.src_groups or ([] if op.src_positions is None else [op.src_positions]))
            ]
            # Weights correspond to [dst, src_0, src_1, ...] if len == len(raw_groups)+1,
            # or [src_0, src_1, ...] if len == len(raw_groups) or None.
            # Filter empty/evicted source groups in lockstep with their weights so evicting
            # one source span before merge doesn't cause a spurious weights length error.
            weights = validate_merge_weights(op.weights, len(raw_groups))
            kept = [(g, w) for g, w in zip(raw_groups, weights[1:]) if g]
            if not dst or not kept:
                continue
            total = weights[0] + sum(w for _, w in kept)
            if not math.isfinite(total) or total <= 0:
                raise ValueError("merge weights on live spans must have a positive finite sum")
            w_dst = weights[0] / total

            groups = [(g, w / total) for g, w in kept if w / total > 0]
            mismatched_src_lens = [len(g) for g, _ in groups if len(g) != len(dst)]
            merge_op_start = len(out_ops)
            for src, target, alpha in _merge_prefixes(dst, groups, w_dst):
                out_ops.append(
                    MutationOp(
                        op="copy_span_kv",
                        scope=op.scope,
                        src_positions=src,
                        positions=target,
                        alpha=alpha,
                        layer_ids=list(op.layer_ids) if op.layer_ids is not None else None,
                        passes=list(op.passes) if op.passes is not None else None,
                        heads=list(op.heads) if op.heads is not None else None,
                    )
                )
            merge_op_end = len(out_ops)
            if op.preserve_norm and groups:
                # Always anchor pre-merge reference norms on a fresh source span rather than
                # `dst`: in multi-batch streaming merges (`dst <- merge(dst, new_srcs)`), `dst`
                # may already carry damped post-merge norms from earlier batches, which would
                # cause compounding downward norm drift across batches.
                reference = max((g for g, _ in groups), key=lambda g: min(len(g), len(dst)))
                max_blended_n = min(len(reference), len(dst))
                ref_pos = reference[:max_blended_n]
                merge_norm_anchors.append(
                    MergeNormAnchor(
                        op_start=merge_op_start,
                        op_end=merge_op_end,
                        dst_positions=list(dst[:max_blended_n]),
                        ref_positions=ref_pos,
                        scope=str(op.scope),
                        layer_ids=list(op.layer_ids) if op.layer_ids is not None else None,
                        passes=list(op.passes) if op.passes is not None else None,
                        heads=list(op.heads) if op.heads is not None else None,
                    )
                )
            if mismatched_src_lens:
                warnings.append(
                    f"merge length mismatch: src len(s) {mismatched_src_lens} vs dst ({len(dst)}); "
                    f"each source blended over prefix [:min(len(src), len(dst))]."
                )
            continue

    # Flush remaining affine edits before eviction pass
    _flush_affine_table(affine_table, out_ops, dead_positions=dead_write_positions)

    emitted_affine_count = sum(1 for o in out_ops if o.op in ("scale_kv", "affine_kv"))
    fused_saved = max(0, raw_affine_count - emitted_affine_count)

    evicted_positions = sorted(evict_set)
    evict_ops, zc_blocks, compact_toks = _lower_evictions(
        evicted_positions, live_len=cur_live_len, unit_block_size=unit_block_size
    )
    out_ops.extend(evict_ops)

    return CompileResult(
        ops=out_ops,
        evicted_positions=evicted_positions,
        appended_tokens=appended_tokens,
        protected_pinned_count=protected_pinned,
        fused_affine_ops=fused_saved,
        zero_copy_blocks_freed=zc_blocks,
        compacted_tokens_evicted=compact_toks,
        warnings=list(dict.fromkeys(warnings)),
        merge_norm_anchors=merge_norm_anchors,
    )
