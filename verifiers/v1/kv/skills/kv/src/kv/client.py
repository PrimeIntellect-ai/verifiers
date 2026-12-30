"""Pure-Python client SDK for the verifiers v1 KV-cache control plane.

Uses only the Python standard library (`urllib.request`, `json`, `os`, `pathlib`) so it
runs inside any sandbox image (subprocess, Docker, Prime) without extra dependencies.

Supports:
- Single-agent inspection, GPU probing, and transactional differentiable KV edits (`kv.*`).
- Editable zero-copy CoW snapshots (`snap = kv.snapshot()`, `snap.evict(...)`, `snap.commit()`).
- Multi-agent KV-initialized spawning (`worker = await kv.spawn(task, kv_init=snap)`),
  direct-child inspection/control (`kv.of(worker)`), and cross-agent KV transfer
  (`imported = kv.import_span(child_span, dst=None)` / `kv.merge(...)`).
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence


class KVApiError(RuntimeError):
    """Raised when the KV control plane returns an error response."""


def _detect_caller_id() -> str:
    """Resolve the calling agent's session ID from `KV_AGENT_ID` or `RLM_SESSION_DIR/meta.json`."""
    explicit = os.environ.get("KV_AGENT_ID")
    if explicit:
        return str(explicit)
    session_dir = os.environ.get("RLM_SESSION_DIR")
    if session_dir:
        meta_path = Path(session_dir) / "meta.json"
        if meta_path.is_file():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                depth = int(meta.get("depth", 0))
                if depth == 0:
                    return "root"
                agent_id = meta.get("id")
                if agent_id:
                    return str(agent_id)
            except Exception:
                pass
    return "root"


@dataclass
class Span:
    """Handle representing a live semantic or token-range span in an agent's KV cache."""

    id: str
    start: int
    end: int
    length: int
    kind: str = "span"
    role: str = ""
    turn_idx: int = -1
    positions: list[int] | None = None
    contiguous: bool = True
    pinned: bool = False
    pinned_tokens: int = 0
    tags: list[str] = field(default_factory=list)
    in_swa_window: bool = True
    block_aligned: bool = False
    preview: str = ""
    agent_id: str | None = None
    _client: "KVView | None" = field(default=None, repr=False, compare=False)

    def __len__(self) -> int:
        return int(self.length)

    def __repr__(self) -> str:
        flags = []
        if self.agent_id and self.agent_id != "root":
            flags.append(f"agent={self.agent_id!r}")
        if self.pinned:
            flags.append("pinned")
        if self.in_swa_window:
            flags.append("swa")
        if self.block_aligned:
            flags.append("blk_aligned")
        if self.tags:
            flags.append(f"tags={self.tags}")
        flag_str = (", " + ", ".join(flags)) if flags else ""
        prev = self.preview if len(self.preview) <= 48 else self.preview[:45] + "..."
        return (
            f"Span([{self.start}:{self.end}], len={self.length}, "
            f"role={self.role!r}{flag_str}, preview={prev!r})"
        )

    def __bool__(self) -> bool:
        return self.length > 0

    def to_positions(self) -> list[int]:
        if self.positions is not None:
            return list(self.positions)
        if self.start < 0 or self.end <= self.start:
            return []
        return list(range(self.start, self.end))

    def to_target(self) -> dict[str, Any]:
        if self.positions is not None:
            return {"positions": list(self.positions)}
        return {"start": self.start, "end": self.end}

    def slice(self, rel_start: int, rel_end: int | None = None) -> "Span":
        pos = self.to_positions()
        sub = pos[rel_start:rel_end]
        return Span.from_positions(
            sub,
            client=self._client,
            id=f"{self.id}[{rel_start}:{rel_end}]",
            agent_id=self.agent_id,
        )

    def __getitem__(self, key: slice | int) -> "Span":
        """Relative token slicing/indexing on a Span (e.g., `span[:100]`, `span[-50:]`, `span[0]`)."""
        pos = self.to_positions()
        if isinstance(key, slice):
            sub = pos[key]
            return Span.from_positions(
                sub,
                client=self._client,
                id=f"{self.id}[{key.start}:{key.stop}]",
                agent_id=self.agent_id,
            )
        if isinstance(key, int):
            p = pos[key]
            return Span.from_positions(
                [p],
                client=self._client,
                id=f"{self.id}[{key}]",
                agent_id=self.agent_id,
            )
        raise TypeError(f"Span indices must be integers or slices, not {type(key).__name__}")

    def find(
        self,
        query: str,
        *,
        regex: bool = False,
        max_matches: int = 32,
    ) -> list["Span"]:
        """Search for `query` restricted to token positions within this Span."""
        return self._require_client().find(
            query,
            regex=regex,
            within=self,
            max_matches=max_matches,
        )

    def _other_positions(self, other: Any) -> list[int]:
        if isinstance(other, Span):
            if (
                self.agent_id is not None
                and other.agent_id is not None
                and self.agent_id != other.agent_id
            ):
                raise ValueError(
                    f"Cannot combine Spans from different agents ({self.agent_id!r} vs {other.agent_id!r})."
                )
            return other.to_positions()
        if isinstance(other, range):
            return list(other)
        if isinstance(other, (list, tuple, set)):
            out: list[int] = []
            for item in other:
                if isinstance(item, Span):
                    out.extend(self._other_positions(item))
                elif isinstance(item, range):
                    out.extend(item)
                else:
                    out.append(int(item))
            return out
        return NotImplemented

    def __sub__(self, other: Any) -> "Span":
        """Set difference of live token positions: `span_a - span_b` (also accepts list[Span|int])."""
        rhs = self._other_positions(other)
        if rhs is NotImplemented:
            return NotImplemented
        rhs_set = set(rhs)
        kept = [p for p in self.to_positions() if p not in rhs_set]
        return Span.from_positions(
            kept,
            client=self._client,
            id=f"({self.id}-sub)",
            agent_id=self.agent_id,
        )

    def __or__(self, other: Any) -> "Span":
        """Set union of live token positions: `span_a | span_b`."""
        rhs = self._other_positions(other)
        if rhs is NotImplemented:
            return NotImplemented
        merged = set(self.to_positions()) | set(rhs)
        return Span.from_positions(
            merged,
            client=self._client,
            id=f"({self.id}|union)",
            agent_id=self.agent_id,
        )

    def __and__(self, other: Any) -> "Span":
        """Set intersection of live token positions: `span_a & span_b`."""
        rhs = self._other_positions(other)
        if rhs is NotImplemented:
            return NotImplemented
        common = set(self.to_positions()) & set(rhs)
        return Span.from_positions(
            common,
            client=self._client,
            id=f"({self.id}&inter)",
            agent_id=self.agent_id,
        )

    @classmethod
    def from_dict(
        cls,
        d: dict[str, Any],
        *,
        client: "KVView | None" = None,
        agent_id: str | None = None,
    ) -> "Span":
        resolved_agent = d.get("agent_id")
        if resolved_agent is None:
            resolved_agent = agent_id
        return cls(
            id=str(d.get("id", "")),
            start=int(d.get("start", -1)),
            end=int(d.get("end", -1)),
            length=int(d.get("length", 0)),
            kind=str(d.get("kind", "span")),
            role=str(d.get("role", "")),
            turn_idx=int(d.get("turn_idx", -1)),
            positions=d.get("positions"),
            contiguous=bool(d.get("contiguous", True)),
            pinned=bool(d.get("pinned", False)),
            pinned_tokens=int(d.get("pinned_tokens", 0)),
            tags=list(d.get("tags") or []),
            in_swa_window=bool(d.get("in_swa_window", True)),
            block_aligned=bool(d.get("block_aligned", False)),
            preview=str(d.get("preview", "")),
            agent_id=str(resolved_agent) if resolved_agent is not None else None,
            _client=client,
        )

    @classmethod
    def from_positions(
        cls,
        positions: Iterable[int],
        *,
        client: "KVView | None" = None,
        id: str = "custom",
        agent_id: str | None = None,
    ) -> "Span":
        pos = sorted(set(int(p) for p in positions))
        if not pos:
            return cls(
                id=id,
                start=-1,
                end=-1,
                length=0,
                positions=[],
                agent_id=agent_id,
                _client=client,
            )
        contiguous = pos[-1] - pos[0] + 1 == len(pos)
        return cls(
            id=id,
            start=pos[0],
            end=pos[-1] + 1,
            length=len(pos),
            positions=None if contiguous else pos,
            contiguous=contiguous,
            agent_id=agent_id,
            _client=client,
        )

    # Convenience fluent helpers bound to the owning KVView
    def _require_client(self) -> "KVView":
        if self._client is None:
            return get_default_client()
        return self._client

    @property
    def text(self) -> str:
        return self._require_client().read_text(self)

    def pin(self) -> dict[str, Any]:
        return self._require_client().pin(self)

    def unpin(self) -> dict[str, Any]:
        return self._require_client().unpin(self)

    def tag(self, name: str) -> dict[str, Any]:
        return self._require_client().tag(name, self)

    def stats(self, **kwargs: Any) -> dict[str, Any]:
        return self._require_client().stats(self, **kwargs)

    def evict(self, *, force: bool = False, commit: bool = False) -> dict[str, Any]:
        return self._require_client().evict(self, force=force, commit=commit)

    def scale(
        self,
        *,
        k: float = 1.0,
        v: float = 1.0,
        scope: str = "all_attn",
        layers: Sequence[int] | None = None,
        passes: Sequence[int] | None = None,
        heads: Sequence[int] | None = None,
        commit: bool = False,
    ) -> dict[str, Any]:
        return self._require_client().scale(
            self,
            k=k,
            v=v,
            scope=scope,
            layers=layers,
            passes=passes,
            heads=heads,
            commit=commit,
        )

    def affine(
        self,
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
        return self._require_client().affine(
            self,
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


class KVProbeResult(dict):
    """Dict subclass returned by `kv.stats()` and `kv.probe_attention()`.

    Behaves identically to a plain `dict` for indexing, iteration, and JSON
    serialization, while rendering a concise 1-line summary in `repr()`,
    `str()`, and IPython auto-display so large per-layer / per-position float
    arrays do not flood the live KV context window.
    """

    def __init__(self, data: dict[str, Any], *, kind: str = "probe") -> None:
        super().__init__(data)
        self._kv_probe_kind = kind
        self._pos_to_idx: dict[int, int] | None = None

    def _position_index(self) -> dict[int, int]:
        if self._pos_to_idx is None:
            pos_key = "key_positions" if self._kv_probe_kind == "probe_attention" else "positions"
            pos_list = self.get(pos_key)
            if isinstance(pos_list, list):
                self._pos_to_idx = {int(p): i for i, p in enumerate(pos_list)}
            else:
                self._pos_to_idx = {}
        return self._pos_to_idx

    def _default_metric_key(self) -> str:
        if self._kv_probe_kind == "probe_attention":
            return "mean_over_layers"
        return "per_position_k_norm"

    def for_span(self, target: Any, *, key: str | None = None) -> list[float]:
        """Slice per-position probe values aligned to `target` (Span, range, or positions)."""
        metric_key = key or self._default_metric_key()
        vals = self.get(metric_key)
        if not isinstance(vals, list):
            raise KeyError(f"Probe result does not contain per-position list {metric_key!r}.")
        pos_idx = self._position_index()
        if isinstance(target, Span):
            positions = target.to_positions()
        elif isinstance(target, range):
            positions = list(target)
        elif isinstance(target, (list, tuple)):
            positions = []
            for item in target:
                if isinstance(item, Span):
                    positions.extend(item.to_positions())
                else:
                    positions.append(int(item))
        else:
            positions = [int(target)]
        out: list[float] = []
        n = len(vals)
        for p in positions:
            idx = pos_idx.get(int(p))
            if idx is not None and 0 <= idx < n and vals[idx] is not None:
                out.append(float(vals[idx]))
        return out

    def mean_for(self, target: Any, *, key: str | None = None) -> float:
        """Mean of per-position probe values over `target` (`0.0` if no overlapping positions)."""
        vals = self.for_span(target, key=key)
        return (sum(vals) / len(vals)) if vals else 0.0

    def sum_for(self, target: Any, *, key: str | None = None) -> float:
        """Sum of per-position probe values over `target` (e.g., total softmax mass on a Span)."""
        return sum(self.for_span(target, key=key))

    def _summary(self) -> str:
        layers = self.get("layers")
        n_layers = len(layers) if isinstance(layers, list) else 0
        keys = list(self.keys())
        if self._kv_probe_kind == "stats":
            positions = self.get("positions")
            n_pos = len(positions) if isinstance(positions, list) else 0
            k_norms = self.get("per_position_k_norm")
            v_norms = self.get("per_position_v_norm")
            parts = [f"n_pos={n_pos}", f"n_layers={n_layers}"]
            if isinstance(k_norms, list) and k_norms:
                vals = [float(x) for x in k_norms if x is not None]
                if vals:
                    parts.append(
                        f"k_norm=(mean={sum(vals) / len(vals):.3g}, "
                        f"min={min(vals):.3g}, max={max(vals):.3g})"
                    )
            if isinstance(v_norms, list) and v_norms:
                vals = [float(x) for x in v_norms if x is not None]
                if vals:
                    parts.append(
                        f"v_norm=(mean={sum(vals) / len(vals):.3g}, "
                        f"min={min(vals):.3g}, max={max(vals):.3g})"
                    )
            parts.append(f"keys={keys}")
            return f"KVStats({', '.join(parts)})"
        if self._kv_probe_kind == "probe_attention":
            q_pos = self.get("query_positions")
            k_pos = self.get("key_positions")
            n_q = len(q_pos) if isinstance(q_pos, list) else 0
            n_k = len(k_pos) if isinstance(k_pos, list) else 0
            metric = self.get("metric")
            mol = self.get("mean_over_layers")
            parts = [f"n_q={n_q}", f"n_k={n_k}", f"n_layers={n_layers}"]
            if metric is not None:
                parts.append(f"metric={metric!r}")
            if isinstance(mol, list) and mol:
                vals = [float(x) for x in mol if x is not None]
                if vals:
                    parts.append(
                        f"mean_over_layers=(mean={sum(vals) / len(vals):.4g}, "
                        f"min={min(vals):.4g}, max={max(vals):.4g})"
                    )
            parts.append(f"keys={keys}")
            return f"KVAttentionProbe({', '.join(parts)})"
        return f"KVProbeResult(keys={keys})"

    def __repr__(self) -> str:
        return self._summary()

    def __str__(self) -> str:
        return self._summary()

    def _repr_pretty_(self, p: Any, cycle: bool) -> None:
        p.text(self._summary() if not cycle else f"{type(self).__name__}(...)")


class KVInfoResult(dict):
    """Dict subclass returned by `kv.info()`.

    Behaves identically to a plain `dict`, while raising a `KeyError` listing all
    exact valid keys when an unknown key (e.g. `'live_kv_tokens'`) is indexed.
    """

    def __missing__(self, key: Any) -> Any:
        raise KeyError(f"{key!r} not found in kv.info(); valid keys: {list(self.keys())}")


def _normalize_target(target: Any) -> Any:
    """Convert Span, slice, range, list[Span|int], str, or dict into JSON target wire format."""
    if target is None:
        return None
    if isinstance(target, Span):
        return target.to_target()
    if isinstance(target, str):
        return target
    if isinstance(target, dict):
        return target
    if isinstance(target, slice):
        start = 0 if target.start is None else int(target.start)
        if target.stop is None:
            raise ValueError("Open-ended slice requires explicit stop index.")
        step = 1 if target.step is None else int(target.step)
        if step == 1:
            return {"start": start, "end": int(target.stop)}
        return list(range(start, int(target.stop), step))
    if isinstance(target, range):
        if target.step == 1:
            return {"start": target.start, "end": target.stop}
        return list(target)
    if isinstance(target, (list, tuple, set)):
        positions: list[int] = []
        for item in target:
            if isinstance(item, Span):
                positions.extend(item.to_positions())
            elif isinstance(item, range):
                positions.extend(item)
            else:
                positions.append(int(item))
        return sorted(set(positions))
    raise TypeError(f"Unsupported KV target type: {type(target).__name__}")


def _extract_span_agents(target: Any) -> set[str]:
    if isinstance(target, Span):
        return {target.agent_id} if target.agent_id else set()
    if isinstance(target, (list, tuple, set)):
        owners: set[str] = set()
        for item in target:
            if isinstance(item, Span) and item.agent_id:
                owners.add(item.agent_id)
        return owners
    return set()


def _opt_int_list(values: Sequence[int] | None) -> list[int] | None:
    return [int(v) for v in values] if values is not None else None


class KVView:
    """Uniform view over a KV cache session: self (`KVClient`), editable `SnapshotHandle`,
    or a direct child (`ChildKVView` returned by `kv.of(agent)`).
    """

    def __init__(
        self,
        base_url: str | None = None,
        token: str | None = None,
        timeout: float = 120.0,
        *,
        caller_id: str | None = None,
        target_id: str | None = None,
    ) -> None:
        self._explicit_url = base_url
        self._explicit_token = token
        self.timeout = float(timeout)
        self._explicit_caller_id = caller_id
        self._target_id = target_id
        self._canonical_agent_id: str | None = None

    @property
    def caller_id(self) -> str:
        return self._explicit_caller_id or _detect_caller_id()

    @property
    def agent_id(self) -> str:
        """The target agent/snapshot ID addressed by this view."""
        return self._canonical_agent_id or self._target_id or self.caller_id

    @property
    def base_url(self) -> str:
        url = self._explicit_url or os.environ.get("KV_API_URL", "")
        if not url:
            raise KVApiError(
                "KV_API_URL is not set in the kernel environment. "
                "Ensure KV programming is enabled for this rollout."
            )
        return url.rstrip("/")

    @property
    def token(self) -> str:
        tok = self._explicit_token or os.environ.get("KV_API_TOKEN", "")
        if not tok:
            raise KVApiError("KV_API_TOKEN is not set in the kernel environment.")
        return tok

    def _assert_local_owner(self, target: Any, *, op_name: str) -> None:
        if isinstance(target, Span) and target._client is self:
            return
        owners = _extract_span_agents(target)
        if not owners:
            return
        known_ids = {self.agent_id}
        if self._target_id is not None:
            known_ids.add(self._target_id)
        if self._canonical_agent_id is not None:
            known_ids.add(self._canonical_agent_id)
        # If targeting a child by sibling name before canonical ID is known, only reject caller's own spans
        if self._target_id is not None and self._canonical_agent_id is None:
            foreign = [o for o in owners if o == self.caller_id]
        else:
            foreign = [o for o in owners if o not in known_ids]
        if foreign:
            raise KVApiError(
                f"Span(s) from agent {foreign[0]!r} cannot be passed directly to "
                f"{op_name}() on {self.agent_id!r}. Use kv.import_span(span, ...) "
                f"for cross-agent KV transfer or kv.of(agent).{op_name}(span) to edit the child."
            )

    def _call(self, op: str, payload: dict[str, Any] | None = None) -> Any:
        url = f"{self.base_url}/{op}"
        body = dict(payload or {})
        body.setdefault("_caller_id", self.caller_id)
        if self._target_id is not None:
            body.setdefault("_target_id", self._target_id)
        raw = json.dumps(body).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=raw,
            method="POST",
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.token}",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="replace")
            try:
                err_msg = json.loads(err_body).get("error", err_body)
            except Exception:
                err_msg = err_body
            raise KVApiError(f"KV API '{op}' failed ({exc.code}): {err_msg}") from exc
        except urllib.error.URLError as exc:
            raise KVApiError(f"KV API '{op}' connection error: {exc.reason}") from exc

        if not data.get("ok", False):
            raise KVApiError(data.get("error", f"KV API '{op}' failed"))
        res = data.get("result")
        if isinstance(res, dict) and isinstance(res.get("agent_id"), str):
            self._canonical_agent_id = res["agent_id"]
        return res

    # ------------------------------------------------------------------
    # Inspection & Semantic Addressing
    # ------------------------------------------------------------------
    def info(self, *, verbose: bool = False) -> KVInfoResult:
        """Return live KV cache length, anatomy, free blocks, tags, pinned count, and staged count."""
        res = self._call("info", {"verbose": bool(verbose)})
        return KVInfoResult(res) if isinstance(res, dict) else res

    def turns(self) -> list[Span]:
        """Return all live turn-level Spans (`turn:i:input`, `turn:i:gen`)."""
        res = self._call("turns")
        spans = [
            Span.from_dict(d, client=self, agent_id=self.agent_id)
            for d in res.get("turns", [])
        ]
        if spans and spans[0].agent_id and self._canonical_agent_id is None:
            self._canonical_agent_id = spans[0].agent_id
        return spans

    def messages(self) -> list[Span]:
        """Return all live message-level Spans (`system`, `user`, `assistant`, `tool`)."""
        res = self._call("messages")
        spans = [
            Span.from_dict(d, client=self, agent_id=self.agent_id)
            for d in res.get("messages", [])
        ]
        if spans and spans[0].agent_id and self._canonical_agent_id is None:
            self._canonical_agent_id = spans[0].agent_id
        return spans

    def slice(self, start: int, end: int) -> Span:
        """Create a Span handle over live physical token indices `[start, end)`."""
        s, e = int(start), int(end)
        return Span(
            id=f"slice:{s}:{e}",
            start=s,
            end=e,
            length=max(0, e - s),
            contiguous=True,
            agent_id=self.agent_id,
            _client=self,
        )

    def span(self, positions: Iterable[int], *, id: str = "custom") -> Span:
        """Create a Span handle from an arbitrary iterable of live physical token indices."""
        return Span.from_positions(positions, client=self, id=id, agent_id=self.agent_id)

    def read_text(self, target: Any = None) -> str:
        """Decode the live tokens in `target` (Span, tag, slice, or positions) back to text."""
        self._assert_local_owner(target, op_name="read_text")
        res = self._call("read_text", {"target": _normalize_target(target)})
        return str(res.get("text", ""))

    def find(
        self,
        query: str,
        *,
        regex: bool = False,
        role: str | None = None,
        within: Any = None,
        max_matches: int = 32,
    ) -> list[Span]:
        """Find text/regex matches in the live KV cache (optionally scoped to `within` Span/tag/positions)."""
        if within is not None:
            self._assert_local_owner(within, op_name="find")
        payload: dict[str, Any] = {
            "query": query,
            "regex": bool(regex),
            "role": role,
            "max_matches": int(max_matches),
        }
        if within is not None:
            payload["within"] = _normalize_target(within)
        res = self._call("find", payload)
        spans = [
            Span.from_dict(d, client=self, agent_id=self.agent_id)
            for d in res.get("matches", [])
        ]
        if spans and spans[0].agent_id and self._canonical_agent_id is None:
            self._canonical_agent_id = spans[0].agent_id
        return spans

    def tag(self, name: str, target: Any) -> dict[str, Any]:
        """Assign a semantic tag name to a Span or position set (auto-remapped across compactions)."""
        self._assert_local_owner(target, op_name="tag")
        return self._call("tag", {"name": name, "target": _normalize_target(target)})

    def untag(self, name: str) -> dict[str, Any]:
        """Remove a semantic tag name."""
        return self._call("untag", {"name": name})

    def pin(self, target: Any) -> dict[str, Any]:
        """Pin positions/spans so they are protected from `evict` and `keep_only`."""
        self._assert_local_owner(target, op_name="pin")
        return self._call("pin", {"target": _normalize_target(target)})

    def unpin(self, target: Any) -> dict[str, Any]:
        """Unpin previously pinned positions/spans."""
        self._assert_local_owner(target, op_name="unpin")
        return self._call("unpin", {"target": _normalize_target(target)})

    # ------------------------------------------------------------------
    # GPU-Side Read-Only Probes (Zero MVCC Epoch Cost)
    # ------------------------------------------------------------------
    def stats(
        self,
        target: Any = None,
        *,
        scope: str = "all_attn",
        layers: Sequence[int] | None = None,
        passes: Sequence[int] | None = None,
        heads: Sequence[int] | None = None,
        reduce: str = "summary",
    ) -> KVProbeResult:
        """Compute GPU-side K/V L2 norms, means, and stds (`reduce`: `'summary'`, `'mean_heads'`, or `'none'`)."""
        self._assert_local_owner(target, op_name="stats")
        res = self._call(
            "stats",
            {
                "target": _normalize_target(target),
                "scope": scope,
                "layer_ids": _opt_int_list(layers),
                "passes": _opt_int_list(passes),
                "heads": _opt_int_list(heads),
                "reduce": reduce,
            },
        )
        return KVProbeResult(res, kind="stats")

    def probe_attention(
        self,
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
    ) -> KVProbeResult:
        """Compute GPU-side attention affinity from `query` positions to `keys` positions."""
        self._assert_local_owner(query, op_name="probe_attention")
        self._assert_local_owner(keys, op_name="probe_attention")
        res = self._call(
            "probe_attention",
            {
                "query_target": _normalize_target(query),
                "key_target": _normalize_target(keys),
                "scope": scope,
                "layer_ids": _opt_int_list(layers),
                "passes": _opt_int_list(passes),
                "heads": _opt_int_list(heads),
                "metric": metric,
                "temperature": float(temperature),
                "value_weighted": bool(value_weighted),
                "reduce": reduce,
            },
        )
        return KVProbeResult(res, kind="probe_attention")

    # ------------------------------------------------------------------
    # Differentiable Weight-Space Write Primitives (Staged Transactionally)
    # ------------------------------------------------------------------
    def evict(
        self,
        target: Any = None,
        *,
        spans: Any = None,
        force: bool = False,
        commit: bool = False,
    ) -> dict[str, Any]:
        """Stage eviction of `target` (or `spans=...`) positions (block-aligned runs lower to zero-copy block drops)."""
        if target is not None and spans is not None:
            raise TypeError("evict() received both 'target' and 'spans'; pass only one.")
        if target is None and spans is None:
            raise TypeError("evict() missing required argument: 'target' (or 'spans').")
        resolved = target if target is not None else spans
        self._assert_local_owner(resolved, op_name="evict")
        return self._call(
            "stage",
            {
                "kind": "evict",
                "target": _normalize_target(resolved),
                "force": bool(force),
                "commit": bool(commit),
            },
        )

    def keep_only(self, target: Any, *, force: bool = False, commit: bool = False) -> dict[str, Any]:
        """Stage eviction of everything EXCEPT `target` (and pinned tokens unless `force=True`)."""
        self._assert_local_owner(target, op_name="keep_only")
        return self._call(
            "stage",
            {
                "kind": "keep_only",
                "target": _normalize_target(target),
                "force": bool(force),
                "commit": bool(commit),
            },
        )

    def scale(
        self,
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
        """Stage multiplicative K/V scaling on `target` (fused algebraically on commit)."""
        self._assert_local_owner(target, op_name="scale")
        return self._call(
            "stage",
            {
                "kind": "scale",
                "target": _normalize_target(target),
                "k_scale": float(k),
                "v_scale": float(v),
                "scope": scope,
                "layer_ids": _opt_int_list(layers),
                "passes": _opt_int_list(passes),
                "heads": _opt_int_list(heads),
                "commit": bool(commit),
            },
        )

    def affine(
        self,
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
        self._assert_local_owner(target, op_name="affine")
        return self._call(
            "stage",
            {
                "kind": "affine",
                "target": _normalize_target(target),
                "k_scale": float(k_scale),
                "v_scale": float(v_scale),
                "k_bias": float(k_bias),
                "v_bias": float(v_bias),
                "scope": scope,
                "layer_ids": _opt_int_list(layers),
                "passes": _opt_int_list(passes),
                "heads": _opt_int_list(heads),
                "commit": bool(commit),
            },
        )

    def copy(
        self,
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
        self._assert_local_owner(src, op_name="copy")
        self._assert_local_owner(dst, op_name="copy")
        return self._call(
            "stage",
            {
                "kind": "copy",
                "src_target": _normalize_target(src),
                "target": _normalize_target(dst),
                "alpha": float(alpha),
                "scope": scope,
                "layer_ids": _opt_int_list(layers),
                "passes": _opt_int_list(passes),
                "heads": _opt_int_list(heads),
                "commit": bool(commit),
            },
        )

    def import_span(
        self,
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
        """Stage a cross-agent KV import from `src_span` (e.g. from `kv.of(worker).find(...)`)
        into this view's KV cache.

        - If `dst is None` (default): appends `len(src_span)` KV slots onto this cache!
        - If `dst` is provided: blends `dst <- (1 - alpha) * dst + alpha * src_span`.
        Returns a `Span` in this view's coordinates so you can immediately chain
        `kv.scale(imported, ...)` or `kv.tag("finding", imported)` before `kv.commit()`.
        """
        if not isinstance(src_span, Span):
            raise TypeError(
                "import_span() requires a Span obtained from another agent/snapshot "
                "(e.g. `kv.of(worker).find(...)` or `snap.messages()[...]`)."
            )
        src_agent = src_span.agent_id
        if not src_agent:
            raise KVApiError("src_span is missing `agent_id`; obtain it from `kv.of(agent)` or a snapshot.")
        if dst is not None:
            self._assert_local_owner(dst, op_name="import_span")
        res = self._call(
            "import_span",
            {
                "src_agent_id": src_agent,
                "src_target": src_span.to_target(),
                "dst_target": _normalize_target(dst) if dst is not None else None,
                "alpha": float(alpha),
                "scope": scope,
                "layer_ids": _opt_int_list(layers),
                "passes": _opt_int_list(passes),
                "heads": _opt_int_list(heads),
                "commit": bool(commit),
            },
        )
        if isinstance(res, dict) and isinstance(res.get("span"), dict):
            return Span.from_dict(res["span"], client=self, agent_id=self.agent_id)
        dst_start = int(res.get("dst_start", -1))
        dst_end = int(res.get("dst_end", -1))
        return Span(
            id=f"imported:{src_agent}:{dst_start}:{dst_end}",
            start=dst_start,
            end=dst_end,
            length=max(0, dst_end - dst_start),
            kind="imported",
            role=src_span.role,
            contiguous=True,
            preview=src_span.preview,
            agent_id=self.agent_id,
            _client=self,
        )

    def merge(
        self,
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
        """Stage weighted merge of `sources` into `dst`, optionally evicting local `sources`.

        Supports both same-agent spans and cross-agent spans (e.g. merging spans from
        multiple subagents directly into a single span in `self`; if `dst is None`,
        appends a new span and returns it).
        """
        src_list = list(sources)
        if not src_list:
            raise ValueError("merge() requires at least one source span.")

        has_foreign = any(
            isinstance(s, Span) and s.agent_id is not None and s.agent_id != self.agent_id
            for s in src_list
        )
        if not has_foreign:
            if dst is None:
                if len(src_list) < 2:
                    raise ValueError(
                        "Same-agent merge() with dst=None requires at least 2 source spans "
                        "(sources[0] is used as dst and sources[1:] are merged into it)."
                    )
                if weights is not None and len(weights) != len(src_list):
                    raise ValueError(
                        f"When dst=None, weights length ({len(weights)}) must equal "
                        f"len(sources)={len(src_list)}."
                    )
                dst = src_list[0]
                src_list = src_list[1:]
            self._assert_local_owner(dst, op_name="merge")
            return self._call(
                "stage",
                {
                    "kind": "merge",
                    "src_targets": [_normalize_target(s) for s in src_list],
                    "target": _normalize_target(dst),
                    "weights": [float(w) for w in weights] if weights is not None else None,
                    "evict_sources": bool(evict_sources),
                    "preserve_norm": bool(preserve_norm),
                    "force": bool(force),
                    "scope": scope,
                    "layer_ids": _opt_int_list(layers),
                    "passes": _opt_int_list(passes),
                    "heads": _opt_int_list(heads),
                    "commit": bool(commit),
                },
            )

        # Cross-agent merge: lower cleanly to staged import_span / copy / scale ops
        if dst is not None:
            self._assert_local_owner(dst, op_name="merge")
            n_terms = 1 + len(src_list)
            if weights is None:
                w = [1.0 / n_terms] * n_terms
            else:
                w = [float(x) for x in weights]
                if len(w) == len(src_list):
                    w = [0.0, *w]
                if len(w) != n_terms:
                    raise ValueError(
                        f"weights must have length {len(src_list)} or {n_terms}, got {len(w)}"
                    )
            total_w = sum(w)
            if total_w <= 0:
                raise ValueError("merge() weights must sum to > 0")
            w = [x / total_w for x in w]
            running_w = w[0]
            dst_span = dst
            for idx, src in enumerate(src_list):
                wi = w[idx + 1]
                running_w += wi
                alpha = wi / running_w if running_w > 0 else 0.0
                if isinstance(src, Span) and src.agent_id and src.agent_id != self.agent_id:
                    self.import_span(
                        src,
                        dst=dst_span,
                        alpha=alpha,
                        scope=scope,
                        layers=layers,
                        passes=passes,
                        heads=heads,
                        commit=False,
                    )
                else:
                    self.copy(
                        src,
                        dst_span,
                        alpha=alpha,
                        scope=scope,
                        layers=layers,
                        passes=passes,
                        heads=heads,
                        commit=False,
                    )
                    if evict_sources:
                        self.evict(src, force=force, commit=False)
            if commit:
                return self.commit()
            return {"staged_cross_agent_merge": True, "num_sources": len(src_list)}

        # dst is None: append first source as the target span, then blend remaining sources into it
        n_terms = len(src_list)
        if weights is None:
            w = [1.0 / n_terms] * n_terms
        else:
            w = [float(x) for x in weights]
            if len(w) != n_terms:
                raise ValueError(f"weights must have length {n_terms} when dst=None, got {len(w)}")
        total_w = sum(w)
        if total_w <= 0:
            raise ValueError("merge() weights must sum to > 0")
        w = [x / total_w for x in w]

        first = src_list[0]
        if not isinstance(first, Span) or not first.agent_id:
            raise ValueError("When dst=None, sources[0] must be a Span with agent_id.")
        dst_span = self.import_span(
            first,
            dst=None,
            alpha=1.0,
            scope=scope,
            layers=layers,
            passes=passes,
            heads=heads,
            commit=False,
        )
        running_w = w[0]
        for idx, src in enumerate(src_list[1:], start=1):
            wi = w[idx]
            running_w += wi
            alpha = wi / running_w if running_w > 0 else 0.0
            if isinstance(src, Span) and src.agent_id and src.agent_id != self.agent_id:
                self.import_span(
                    src,
                    dst=dst_span,
                    alpha=alpha,
                    scope=scope,
                    layers=layers,
                    passes=passes,
                    heads=heads,
                    commit=False,
                )
            else:
                self.copy(
                    src,
                    dst_span,
                    alpha=alpha,
                    scope=scope,
                    layers=layers,
                    passes=passes,
                    heads=heads,
                    commit=False,
                )
                if evict_sources:
                    self.evict(src, force=force, commit=False)
        if commit:
            self.commit()
        return dst_span

    def staged(self) -> list[dict[str, Any]]:
        """Inspect currently staged (uncommitted) KV mutations."""
        return list(self._call("staged").get("staged_ops", []))

    def reset_staged(self) -> dict[str, Any]:
        """Discard all currently staged (uncommitted) KV mutations."""
        return self._call("reset_staged")

    def commit(self) -> dict[str, Any]:
        """Coalesce, lower, and atomically execute all staged KV mutations on the live KV cache."""
        return self._call("commit")


class SnapshotHandle(KVView):
    """Editable zero-copy CoW KV snapshot returned by `kv.snapshot()`.

    Supports the full `KVView` API (`evict`, `keep_only`, `scale`, `affine`, `copy`,
    `merge`, `pin`, `tag`, `stats`, `probe_attention`, `find`, `commit`) on an isolated
    CoW branch without mutating the parent's live KV cache, before passing `kv_init=snap`
    into `await kv.spawn(...)`.
    """

    def __init__(
        self,
        snapshot_id: str,
        *,
        parent_agent_id: str,
        num_computed_tokens: int,
        base_url: str | None = None,
        token: str | None = None,
        timeout: float = 120.0,
        caller_id: str | None = None,
    ) -> None:
        super().__init__(
            base_url=base_url,
            token=token,
            timeout=timeout,
            caller_id=caller_id,
            target_id=snapshot_id,
        )
        self.snapshot_id = snapshot_id
        self.parent_agent_id = parent_agent_id
        self.num_computed_tokens = int(num_computed_tokens)
        self.released = False

    def release(self) -> dict[str, Any]:
        """Release GPU CoW block references held by this snapshot."""
        if self.released:
            return {"released": False, "snapshot_id": self.snapshot_id}
        res = self._call("release", {"target_id": self.snapshot_id})
        self.released = True
        return res

    def __enter__(self) -> "SnapshotHandle":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if not self.released:
            try:
                self.release()
            except Exception:
                pass

    def __repr__(self) -> str:
        status = "released" if self.released else f"len={self.num_computed_tokens}"
        return f"SnapshotHandle(id={self.snapshot_id!r}, parent={self.parent_agent_id!r}, {status})"


class ChildKVView(KVView):
    """Direct-child KV view returned by `kv.of(agent)`."""

    def release(self) -> dict[str, Any]:
        """Release the child's parked GPU KV session blocks (reclaiming VRAM)."""
        return self._call("release", {"target_id": self.agent_id})

    def __repr__(self) -> str:
        return f"ChildKVView(agent_id={self.agent_id!r}, caller={self.caller_id!r})"


class KVAgentHandle:
    """Handle returned by `await kv.spawn(...)`, wrapping `rlm.agent.AgentHandle` with KV control."""

    def __init__(
        self,
        *,
        id: str,
        name: str | None = None,
        rlm_handle: Any = None,
        client: "KVClient | None" = None,
    ) -> None:
        self.id = str(id)
        self.name = name
        self.rlm_handle = rlm_handle
        self._client = client

    @property
    def kv(self) -> ChildKVView:
        """Direct `ChildKVView` for inspecting or mutating this child's KV cache."""
        c = self._client or get_default_client()
        return c.of(self.id)

    def release(self) -> dict[str, Any]:
        """Free this child's parked vLLM KV session blocks."""
        c = self._client or get_default_client()
        return c.release(self.id)

    # Proxy stock nano-rlm AgentHandle async methods seamlessly
    def _require_rlm(self) -> Any:
        if self.rlm_handle is None:
            raise KVApiError(
                f"AgentHandle {self.id!r} was not created via nano-rlm `kv.spawn()`."
            )
        return self.rlm_handle

    async def result(self, *, yield_after: float = 300) -> Any:
        return await self._require_rlm().result(yield_after=yield_after)

    async def wait(self, timeout: float = 30) -> Any:
        return await self._require_rlm().wait(timeout=timeout)

    async def send(self, message: str) -> str:
        return await self._require_rlm().send(message)

    async def steer(self, message: str) -> str:
        return await self._require_rlm().steer(message)

    async def cancel(self) -> Any:
        return await self._require_rlm().cancel()

    async def info(self) -> Any:
        return await self._require_rlm().info()

    async def history(self) -> Any:
        return await self._require_rlm().history()

    def __repr__(self) -> str:
        return f"KVAgentHandle(id={self.id!r}, name={self.name!r})"


class KVClient(KVView):
    """Primary client talking to the rollout's authenticated `InterceptionServer` `/kv/{cap}` API."""

    def __init__(
        self,
        base_url: str | None = None,
        token: str | None = None,
        timeout: float = 120.0,
        *,
        caller_id: str | None = None,
    ) -> None:
        super().__init__(
            base_url=base_url,
            token=token,
            timeout=timeout,
            caller_id=caller_id,
            target_id=None,
        )

    # ------------------------------------------------------------------
    # Multi-Agent KV Primitives
    # ------------------------------------------------------------------
    def snapshot(self) -> SnapshotHandle:
        """Create an editable zero-copy CoW snapshot of this agent's current live KV cache.

        The returned `SnapshotHandle` is a full `KVView`: you can call `snap.evict(...)`,
        `snap.keep_only(...)`, `snap.scale(...)`, `snap.commit()`, etc. on it before
        passing `kv_init=snap` to `await kv.spawn(...)`.
        """
        res = self._call("snapshot", {})
        return SnapshotHandle(
            snapshot_id=str(res["snapshot_id"]),
            parent_agent_id=str(res.get("parent_agent_id") or self.caller_id),
            num_computed_tokens=int(res.get("num_computed_tokens", 0)),
            base_url=self._explicit_url,
            token=self._explicit_token,
            timeout=self.timeout,
            caller_id=self._explicit_caller_id,
        )

    async def spawn(
        self,
        task: str,
        *,
        name: str | None = None,
        kv_init: SnapshotHandle | str | None = None,
        keep_kv: bool = False,
        persistent: bool = False,
    ) -> KVAgentHandle:
        """Spawn a nano-rlm sub-agent, optionally booted from an editable CoW KV snapshot.

        Args:
            task: The task prompt given to the child agent.
            name: Optional sibling name for the child (also usable in `kv.of(name)`).
            kv_init: Optional `SnapshotHandle` (from `kv.snapshot()`) or snapshot ID string.
                If `kv_init` has uncommitted staged edits, they are committed automatically
                before the child starts.
            keep_kv: Keep the child's GPU KV cache parked after it finishes so the parent
                can probe or `kv.import_span(...)` from it (call `worker.release()` when done).
            persistent: Passed through to stock `rlm.agent.spawn(..., persistent=persistent)`.
        """
        snapshot_id: str | None = None
        if isinstance(kv_init, SnapshotHandle):
            if kv_init.released:
                raise KVApiError(f"Cannot spawn from released snapshot {kv_init.snapshot_id!r}.")
            # Auto-commit any staged edits on the editable snapshot before child boots
            if kv_init.staged():
                kv_init.commit()
            snapshot_id = kv_init.snapshot_id
        elif isinstance(kv_init, str):
            snapshot_id = kv_init
        elif kv_init is not None:
            raise TypeError(f"kv_init must be a SnapshotHandle, snapshot ID str, or None; got {type(kv_init).__name__}")

        reg = self._call(
            "register_spawn",
            {
                "snapshot_id": snapshot_id,
                "name": name,
                "keep_kv": bool(keep_kv),
            },
        )
        ticket = str(reg["ticket"])
        prefix = str(reg["prefix"])

        import rlm.agent  # stock nano-rlm runtime (zero fork!)

        rlm_handle = await rlm.agent.spawn(
            prefix + task,
            name=name,
            persistent=persistent,
        )
        # Belt-and-suspenders immediate bind (idempotent if Turn 0 already stripped ticket)
        try:
            self._call(
                "bind_agent",
                {
                    "ticket": ticket,
                    "agent_id": rlm_handle.id,
                    "name": name or getattr(rlm_handle, "name", None),
                },
            )
        except Exception:
            pass

        return KVAgentHandle(
            id=rlm_handle.id,
            name=getattr(rlm_handle, "name", None) or name,
            rlm_handle=rlm_handle,
            client=self,
        )

    def of(self, agent: Any) -> ChildKVView:
        """Return a `ChildKVView` for inspecting or mutating a direct child's KV cache."""
        if isinstance(agent, (KVAgentHandle,)):
            target_id = agent.id
        elif hasattr(agent, "id") and isinstance(getattr(agent, "id"), str):
            # Supports raw nano-rlm AgentHandle / AgentInfo directly!
            target_id = str(agent.id)
        elif isinstance(agent, str):
            target_id = agent
        else:
            raise TypeError(f"kv.of() expects an agent handle, ID, or name; got {type(agent).__name__}")
        return ChildKVView(
            base_url=self._explicit_url,
            token=self._explicit_token,
            timeout=self.timeout,
            caller_id=self._explicit_caller_id,
            target_id=target_id,
        )

    def children(self) -> list[dict[str, Any]]:
        """List direct child KV sessions (IDs, names, states, live lengths, fork info)."""
        res = self._call("children", {})
        return list(res.get("children", []))

    def release(self, target: Any) -> dict[str, Any]:
        """Release parked GPU KV blocks for a snapshot or direct child agent."""
        if isinstance(target, SnapshotHandle):
            return target.release()
        if isinstance(target, KVAgentHandle):
            target_id = target.id
        elif hasattr(target, "id") and isinstance(getattr(target, "id"), str):
            target_id = str(target.id)
        else:
            target_id = str(target)
        return self._call("release", {"target_id": target_id})


_default_client: KVClient | None = None


def get_default_client() -> KVClient:
    global _default_client
    if _default_client is None:
        _default_client = KVClient()
    return _default_client
