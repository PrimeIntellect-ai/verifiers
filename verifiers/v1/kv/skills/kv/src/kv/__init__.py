"""`kv` — Live KV-cache inspection, GPU probing, differentiable weight-space programming,
and multi-agent KV snapshots/forking/splicing.

Pre-imported in the nano-rlm IPython kernel when KV-cache programming is enabled.
"""

from __future__ import annotations

import json
from typing import Any, Iterable, Sequence

from kv.client import (
    ChildKVView,
    KVAgentHandle,
    KVApiError,
    KVClient,
    KVInfoResult,
    KVProbeResult,
    KVView,
    SnapshotHandle,
    Span,
    get_default_client,
)


def info(*, verbose: bool = False) -> KVInfoResult:
    """Return live KV cache length, model anatomy, free blocks, pins, tags, and staged ops."""
    return get_default_client().info(verbose=verbose)


def turns() -> list[Span]:
    """Return all live turn-level Spans (`turn:i:input`, `turn:i:gen`)."""
    return get_default_client().turns()


def messages() -> list[Span]:
    """Return all live chat message Spans (`system`, `user`, `assistant`, `tool`)."""
    return get_default_client().messages()


def slice(start: int, end: int) -> Span:  # noqa: A001 - intentional ergonomic API name
    """Create a Span over live physical token indices `[start, end)`."""
    return get_default_client().slice(start, end)


def span(positions: Iterable[int], *, id: str = "custom") -> Span:  # noqa: A002
    """Create a Span from an arbitrary iterable of live physical token indices."""
    return get_default_client().span(positions, id=id)


def read_text(target: Any = None) -> str:
    """Decode live tokens in `target` (Span, tag, slice, or positions) back to text."""
    return get_default_client().read_text(target)


def find(
    query: str,
    *,
    regex: bool = False,
    role: str | None = None,
    within: Any = None,
    max_matches: int = 32,
) -> list[Span]:
    """Search live KV text for `query` (optionally scoped to `within`) and return exact matching token Spans."""
    return get_default_client().find(
        query, regex=regex, role=role, within=within, max_matches=max_matches
    )


def tag(name: str, target: Any) -> dict[str, Any]:
    """Attach a semantic tag name to a Span or position set (auto-remapped on compaction)."""
    return get_default_client().tag(name, target)


def untag(name: str) -> dict[str, Any]:
    """Remove a semantic tag name."""
    return get_default_client().untag(name)


def pin(target: Any) -> dict[str, Any]:
    """Pin tokens/spans so they are protected from eviction."""
    return get_default_client().pin(target)


def unpin(target: Any) -> dict[str, Any]:
    """Unpin previously pinned tokens/spans."""
    return get_default_client().unpin(target)


def stats(
    target: Any = None,
    *,
    scope: str = "all_attn",
    layers: Sequence[int] | None = None,
    passes: Sequence[int] | None = None,
    heads: Sequence[int] | None = None,
    reduce: str = "summary",
) -> dict[str, Any]:
    """Compute GPU-side K/V L2 norms, means, and stds (`reduce`: `'summary'`, `'mean_heads'`, or `'none'`)."""
    return get_default_client().stats(
        target, scope=scope, layers=layers, passes=passes, heads=heads, reduce=reduce
    )


def probe_attention(
    query: Any,
    keys: Any = None,
    *,
    scope: str = "full_attn",
    layers: Sequence[int] | None = None,
    passes: Sequence[int] | None = None,
    heads: Sequence[int] | None = None,
    metric: str = "softmax",
    temperature: float = 1.0,
    value_weighted: bool = False,
    reduce: str = "auto",
) -> dict[str, Any]:
    """Compute GPU-side attention affinity from `query` positions to `keys` positions."""
    return get_default_client().probe_attention(
        query,
        keys,
        scope=scope,
        layers=layers,
        passes=passes,
        heads=heads,
        metric=metric,
        temperature=temperature,
        value_weighted=value_weighted,
        reduce=reduce,
    )


def evict(
    target: Any = None,
    *,
    spans: Any = None,
    force: bool = False,
    commit: bool = False,
) -> dict[str, Any]:
    """Stage eviction of `target` (or `spans=...`) positions (block-aligned runs lower to zero-copy block drops)."""
    return get_default_client().evict(target, spans=spans, force=force, commit=commit)


def keep_only(target: Any, *, force: bool = False, commit: bool = False) -> dict[str, Any]:
    """Stage eviction of everything except `target` (respecting pinned tokens unless `force=True`)."""
    return get_default_client().keep_only(target, force=force, commit=commit)


def scale(
    target: Any,
    *,
    k: float = 1.0,
    v: float = 1.0,
    scope: str = "all_attn",
    layers: Sequence[int] | None = None,
    passes: Sequence[int] | None = None,
    heads: Sequence[int] | None = None,
    commit: bool = False,
) -> dict[str, Any]:
    """Stage multiplicative K/V scaling on `target` (coalesced algebraically on commit)."""
    return get_default_client().scale(
        target, k=k, v=v, scope=scope, layers=layers, passes=passes, heads=heads, commit=commit
    )


def affine(
    target: Any,
    *,
    k_scale: float = 1.0,
    v_scale: float = 1.0,
    k_bias: float = 0.0,
    v_bias: float = 0.0,
    scope: str = "all_attn",
    layers: Sequence[int] | None = None,
    passes: Sequence[int] | None = None,
    heads: Sequence[int] | None = None,
    commit: bool = False,
) -> dict[str, Any]:
    """Stage affine K/V transform (`K' = k_scale*K + k_bias`, `V' = v_scale*V + v_bias`)."""
    return get_default_client().affine(
        target,
        k_scale=k_scale,
        v_scale=v_scale,
        k_bias=k_bias,
        v_bias=v_bias,
        scope=scope,
        layers=layers,
        passes=passes,
        heads=heads,
        commit=commit,
    )


def copy(
    src: Any,
    dst: Any,
    *,
    alpha: float = 1.0,
    scope: str = "all_attn",
    layers: Sequence[int] | None = None,
    passes: Sequence[int] | None = None,
    heads: Sequence[int] | None = None,
    commit: bool = False,
) -> dict[str, Any]:
    """Stage cross-span KV copy/blend: `dst <- (1 - alpha) * dst + alpha * src`."""
    return get_default_client().copy(
        src, dst, alpha=alpha, scope=scope, layers=layers, passes=passes, heads=heads, commit=commit
    )


def import_span(
    src_span: Span,
    dst: Any = None,
    *,
    alpha: float = 1.0,
    scope: str = "all_attn",
    layers: Sequence[int] | None = None,
    passes: Sequence[int] | None = None,
    heads: Sequence[int] | None = None,
    commit: bool = False,
) -> Span:
    """Stage cross-agent KV import from `src_span` (appending if `dst=None`, blending if `dst` given)."""
    return get_default_client().import_span(
        src_span,
        dst=dst,
        alpha=alpha,
        scope=scope,
        layers=layers,
        passes=passes,
        heads=heads,
        commit=commit,
    )


def merge(
    sources: Sequence[Any],
    dst: Any = None,
    *,
    weights: Sequence[float] | None = None,
    evict_sources: bool = True,
    preserve_norm: bool = True,
    force: bool = False,
    scope: str = "all_attn",
    layers: Sequence[int] | None = None,
    passes: Sequence[int] | None = None,
    heads: Sequence[int] | None = None,
    commit: bool = False,
) -> Any:
    """Stage weighted merge of same-agent or cross-agent `sources` into `dst`."""
    return get_default_client().merge(
        sources,
        dst,
        weights=weights,
        evict_sources=evict_sources,
        preserve_norm=preserve_norm,
        force=force,
        scope=scope,
        layers=layers,
        passes=passes,
        heads=heads,
        commit=commit,
    )


def snapshot() -> SnapshotHandle:
    """Create an editable zero-copy CoW snapshot of this agent's current live KV cache."""
    return get_default_client().snapshot()


async def spawn(
    task: str,
    *,
    name: str | None = None,
    kv_init: SnapshotHandle | str | None = None,
    keep_kv: bool = False,
    persistent: bool = False,
) -> KVAgentHandle:
    """Spawn a sub-agent, optionally initialized with an editable CoW KV snapshot (`kv_init`)."""
    return await get_default_client().spawn(
        task, name=name, kv_init=kv_init, keep_kv=keep_kv, persistent=persistent
    )


def of(agent: Any) -> ChildKVView:
    """Return a `ChildKVView` for inspecting or mutating a direct child's KV cache."""
    return get_default_client().of(agent)


def children() -> list[dict[str, Any]]:
    """List direct child KV sessions (IDs, names, states, live lengths, fork info)."""
    return get_default_client().children()


def release(target: Any) -> dict[str, Any]:
    """Release parked GPU KV blocks for a snapshot or direct child agent."""
    return get_default_client().release(target)


def staged() -> list[dict[str, Any]]:
    """Inspect currently staged (uncommitted) KV mutations."""
    return get_default_client().staged()


def reset_staged() -> dict[str, Any]:
    """Discard all staged (uncommitted) KV mutations."""
    return get_default_client().reset_staged()


def commit() -> dict[str, Any]:
    """Coalesce, lower, and execute all staged KV mutations atomically on the live KV cache."""
    return get_default_client().commit()


async def run(action: str = "info") -> str:
    """Inspect or commit live KV-cache state from Python (`await kv()`) or CLI (`kv --action info`).

    Args:
        action: One of `"info"`, `"turns"`, `"messages"`, `"children"`, `"staged"`, `"commit"`, `"reset_staged"`.

    Returns:
        JSON-formatted status string from the KV control plane.
    """
    client = get_default_client()
    if action == "info":
        res: Any = client.info()
    elif action == "turns":
        res = [
            {
                "id": s.id,
                "role": s.role,
                "start": s.start,
                "end": s.end,
                "length": s.length,
                "preview": s.preview,
            }
            for s in client.turns()
        ]
    elif action == "messages":
        res = [
            {
                "id": s.id,
                "role": s.role,
                "start": s.start,
                "end": s.end,
                "length": s.length,
                "preview": s.preview,
            }
            for s in client.messages()
        ]
    elif action == "children":
        res = client.children()
    elif action == "staged":
        res = client.staged()
    elif action == "commit":
        res = client.commit()
    elif action == "reset_staged":
        res = client.reset_staged()
    else:
        raise ValueError(f"Unknown kv action: {action!r}")
    return json.dumps(res, indent=2)


__all__ = [
    "ChildKVView",
    "KVAgentHandle",
    "KVApiError",
    "KVClient",
    "KVInfoResult",
    "KVProbeResult",
    "KVView",
    "SnapshotHandle",
    "Span",
    "affine",
    "children",
    "commit",
    "copy",
    "evict",
    "find",
    "get_default_client",
    "import_span",
    "info",
    "keep_only",
    "merge",
    "messages",
    "of",
    "pin",
    "probe_attention",
    "read_text",
    "release",
    "reset_staged",
    "run",
    "scale",
    "slice",
    "snapshot",
    "span",
    "spawn",
    "staged",
    "stats",
    "tag",
    "turns",
    "unpin",
    "untag",
]


_PRESSURE_HOOK_REGISTERED = False


def _kv_post_run_cell_pressure_hook(_result: Any = None) -> None:
    """Print a concise warning after an IPython cell ONLY when live KV or trajectory budget nears its cap."""
    try:
        st = get_default_client().info(verbose=False)
        warn = st.get("pressure_warning") if isinstance(st, dict) else None
        if warn:
            print(f"\n{warn}")
    except Exception:
        pass


def _install_ipython_pressure_hook() -> None:
    global _PRESSURE_HOOK_REGISTERED
    if _PRESSURE_HOOK_REGISTERED:
        return
    try:
        from IPython import get_ipython  # type: ignore[import-not-found]

        ip = get_ipython()
        if ip is not None and hasattr(ip, "events"):
            ip.events.register("post_run_cell", _kv_post_run_cell_pressure_hook)
            _PRESSURE_HOOK_REGISTERED = True
    except Exception:
        pass


_install_ipython_pressure_hook()
