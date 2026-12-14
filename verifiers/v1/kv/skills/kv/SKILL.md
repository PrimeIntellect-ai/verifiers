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
hits = kv.find("API_KEY", role="user")  # exact token Spans (pass role="user" to avoid matching your own code/tool output!)
s    = kv.slice(64, 128)  # explicit token range [start, end)
txt  = kv.read_text(s)    # decode live tokens back to string
```

Tip: combine inspection, GPU probes, edits, and `kv.commit()` in a single Python cell rather than one small call per turn.

Every `Span` exposes `.start`, `.end`, `.length`, `.role`, `.agent_id`, `.pinned`, `.in_swa_window`, `.block_aligned`, `.preview`, `.text`, and fluent helpers (`.pin()`, `.tag(name)`, `.evict()`, `.scale(...)`, `.affine(...)`, `.stats()`).

## 2. Protect & Label Critical Memory

```python
kv.pin(msgs[0])           # protect system prompt or key facts from eviction
kv.tag("needle", hits[0]) # tag survives compactions with auto-remapped coordinates
```

## 3. Fast GPU-Side Probes (Zero Training Overhead)

```python
st = kv.stats(msgs[2], scope="all_attn")
# st["per_position_k_norm"], st["per_position_v_norm"], st["layers"][i]["k_norm"]

att = kv.probe_attention(
    query=ts[-1],         # e.g. latest query or generated tokens
    keys=msgs[1],         # candidate history to score
    scope="full_attn",
    metric="softmax",     # "softmax" | "dot" | "cosine"
    value_weighted=True,  # H2O-style ||V||-weighted salience
)
scores = att["mean_over_layers"]  # salience per key position
```

## 4. Differentiable KV Mutations

```python
kv.evict(span_or_positions)                             # remove distracting / stale tokens
kv.keep_only([msgs[0], hits[0], ts[-1]])                # retain only selected spans + pinned tokens
kv.scale(span, k=1.5, v=1.2, scope="full_attn")         # amplify or damp attention / value salience
kv.affine(span, k_scale=1.2, v_scale=0.8, k_bias=0.05)  # full affine transform
kv.copy(src, dst, alpha=0.5, scope="full_attn")         # blend src KV into dst
kv.merge([s1, s2], dst=s0, weights=[0.5, 0.25, 0.25])   # weighted merge + evict redundant sources

receipt = kv.commit()     # coalesce + execute atomically on GPU; returns tokens_evicted & free_blocks
```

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
