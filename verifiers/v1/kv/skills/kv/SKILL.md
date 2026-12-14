---
name: kv
description: Live KV-cache inspection, GPU probing, differentiable weight-space programming, and multi-agent KV snapshots/forking/splicing (`kv` module pre-imported in IPython).
---

# KV-Cache Weight-Space Programming (`kv`)

The `kv` module is pre-imported in your IPython kernel and controls your live GPU KV cache.
All writes are **staged transactionally**, automatically coalesced (algebraic affine fusion, zero-copy block eviction lowering, pin protection), and applied atomically on `kv.commit()` (or automatically before your next turn).

## 1. Inspect & Address Live Spans

```python
meta = kv.info()          # live_tokens, free_blocks, unit_block_size, sliding_window, anatomy
msgs = kv.messages()      # list[Span]: system / user / assistant / tool spans with start, end, preview
ts   = kv.turns()         # list[Span]: turn-level prompt/delta and generation spans
hits = kv.find("API_KEY", role="user")          # exact token Spans (pass role="user" or within=span!)
sub  = msgs[2].find("SECTION_B", regex=False)   # scoped search inside a single Span
s    = kv.slice(64, 128)  # explicit token range [start, end)
part = msgs[2][16:128]    # relative token slice inside a Span
diff = msgs[2] - sub      # pure position set algebra: `a - b`, `a | b`, `a & b`
txt  = kv.read_text(s)    # decode original token IDs to string (does NOT reflect in-place merge/scale KV tensor edits)
```

Tip: combine inspection, GPU probes, edits, and `kv.commit()` in a single Python cell rather than one small call per turn.

Every `Span` exposes `.start`, `.end`, `.length`, `.role`, `.agent_id`, `.pinned`, `.in_swa_window`, `.block_aligned`, `.preview`, `.text`, slicing (`span[a:b]`), set ops (`-`, `|`, `&`), `.find(...)`, and fluent helpers (`.pin()`, `.tag(name)`, `.evict()`, `.scale(...)`, `.affine(...)`, `.stats()`).

## 2. Protect & Label Critical Memory

```python
kv.pin(msgs[0])           # protect system prompt or key facts from eviction
kv.tag("needle", hits[0]) # tag survives compactions with auto-remapped coordinates
```

## 3. Fast GPU-Side Probes (Zero Training Overhead)

```python
st = kv.stats(msgs[2], scope="all_attn", reduce="summary")
# Keys: "positions", "per_position_k_norm", "per_position_v_norm", "layers"
# Helpers: st.for_span(sub, key="per_position_k_norm"), st.mean_for(sub, key="per_position_v_norm")

att = kv.probe_attention(
    query=ts[-1],         # e.g. latest query or generated tokens
    keys=msgs[1:-1],      # candidate history to score (Span or list[Span])
    scope="full_attn",
    metric="softmax",     # "softmax" | "dot" | "cosine"
    value_weighted=True,  # H2O-style ||V||-weighted salience
    reduce="auto",
)
# Keys: "query_positions", "key_positions", "mean_over_layers", "layers"
# Helpers: att.for_span(span), att.mean_for(span), att.sum_for(span)
```

## 4. Differentiable KV Mutations

```python
kv.evict(span_or_positions)                             # remove tokens (frees live_tokens)
kv.keep_only([msgs[0], hits[0], ts[-1]])                # retain only selected spans + pinned tokens
kv.scale(span, k=1.5, v=1.2, scope="full_attn")         # in-place K/V scaling (does NOT free tokens)
kv.affine(span, k_scale=1.2, v_scale=0.8, k_bias=0.05)  # in-place affine transform (does NOT free tokens)
kv.copy(src, dst, alpha=0.5, scope="full_attn")         # positional blend: dst[:n] <- (1-a)*dst[:n] + a*src[:n]
kv.merge([s0, s1, s2], weights=[0.5, 0.25, 0.25])       # fold s1, s2 into dst=s0 (or pass dst=s0 explicitly); evicts sources unless evict_sources=False

receipt = kv.commit()     # returns tokens_evicted, free_blocks, warnings (e.g. skipped pinned tokens or length mismatches)
```

Physics notes:
- `scale` and `affine` edit K/V tensors in place without changing `live_tokens`; only `evict`, `keep_only`, and `merge(..., evict_sources=True)` reduce `live_tokens`.
- `copy` and `merge` operate positionally over `[:min(len(src), len(dst))]`; same-agent `merge` stages an in-place blend into `dst` and returns a staging receipt dict (when `dst=None`, `sources[0]` is used as `dst` and `sources[1:]` are blended into it).
- Pinned tokens are skipped by eviction unless `force=True` (reported in `receipt["warnings"]`).

## 5. Multi-Agent KV Snapshots, Forking & Cross-Agent Splicing

When multi-agent KV mode is enabled (`fork` or `shared_dag`), you can create editable zero-copy CoW snapshots, fork subagents directly onto them, inspect/edit idle direct children, and splice child KV spans directly into your own KV cache:

```python
# 1. Editable zero-copy CoW snapshot (full KVView — edit without mutating self!)
snap = kv.snapshot()
snap.evict(irrelevant_span)
snap.scale(key_span, k=1.3, v=1.2, scope="full_attn")
snap.commit()

# 2. Fork sub-agents onto `snap` (zero re-prefill of inherited prefix!)
worker = await kv.spawn(
    "Extract secret key B.",
    name="worker_b",
    kv_init=snap,
    keep_kv=True,         # keep child's KV parked after it finishes so we can inspect/import
    persistent=False,     # or True to steer/send follow-up turns
)
res = await worker.result()

# 3. Inspect or steer an idle direct child's KV cache
child_kv = kv.of(worker)                  # full KVView (same ops as `kv.*`)
child_hits = child_kv.find("SECRET_B")
child_kv.stats(child_hits[0])

# 4. Splice a child KV span directly into your own KV cache (append if dst=None, blend if dst given)
imported = kv.import_span(child_hits[0], dst=None, scope="all_attn")
kv.scale(imported, k=1.4, v=1.2, scope="full_attn")
kv.commit()

# 5. Free parked GPU blocks once done
worker.release()
snap.release()
```

## 6. Efficiency Tips

- Batch all edits for a turn and call `kv.commit()` once (at most 1 epoch per turn).
- Block-aligned evictions (multiples of `kv.info()["unit_block_size"]`) run zero-copy.
- Use `scope="full_attn"` when steering long-range memory beyond `sliding_window`.
- Always call `.release()` on snapshots and `keep_kv=True` children once you're done with their KV caches to reclaim VRAM.
