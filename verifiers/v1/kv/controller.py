"""Rollout-scoped & multi-agent DAG KV-cache control plane (`KVSessionController` + `KVRolloutRegistry`).

Sits in the `verifiers` v1 host process alongside `InterceptionServer` and maintains:
  - Semantic Span/Tag/Pin registry mapped onto live physical vLLM KV positions
    (automatically remapped across every eviction/compaction and appended imports).
  - Transactional staged mutation buffer compiled via `compile_staged_ops`.
  - Fast GPU-side probing (`kv_stats`, `probe_attention`) proxied to vLLM `/kv_lab_rpc`.
  - Multi-agent CoW snapshots (`kv.snapshot()`), race-free forked spawning (`kv.spawn()`),
    direct-child inspection/control (`kv.of(child)`), and cross-agent KV splicing
    (`kv.import_span()`), all gated by `KVSubagentConfig` safety invariants.
  - Authoritative single-agent or multi-agent DAG `MutationProgram` journal persisted onto
    `trace.info` for single-pass MVCC+R3 RL training.
  - Guaranteed cleanup of every parked session & CoW snapshot (`block_leak == 0`).
"""

from __future__ import annotations

import asyncio
import json
import re
import secrets
import time
from bisect import bisect_left, bisect_right
from collections.abc import AsyncIterator, Callable, Iterator, Mapping, Sequence
from contextlib import AsyncExitStack, asynccontextmanager, contextmanager
from itertools import accumulate, compress, islice
from typing import Any, Literal

import httpx
import numpy as np

from verifiers.v1.kv.optimizer import (
    CompileResult,
    MergeNormAnchor,
    compile_staged_ops,
    validate_merge_weights,
)
from verifiers.v1.kv.types import (
    KV_MUTATION_PROGRAM_INFO_KEY,
    KV_MUTATION_PROGRAMS_INFO_KEY,
    KV_UNIT_BLOCK_SIZE_INFO_KEY,
    AgentTraceProgram,
    ForkSpec,
    KVSubagentConfig,
    MutationOp,
    MutationProgram,
    SpanRecord,
    StagedOp,
    TurnSegment,
)
from verifiers.v1.trace import Trace
from verifiers.v1.utils.logging import get_logger

# Prime-RL provides msgspec. Standalone verifiers installations and older
# vLLM endpoints continue to use the JSON response with base64 routing.
try:
    import msgspec
except ImportError:
    msgspec = None

logger = get_logger(__name__)

_SPAWN_TICKET_RE = re.compile(r"__KV_SPAWN:([A-Za-z0-9_-]+)__\n?")

AgentKVState = Literal["IDLE_PARKED", "GENERATING", "CLOSED"]

_READ_ONLY_OPS = frozenset(
    {"info", "turns", "messages", "read_text", "find", "stats", "probe_attention", "staged"}
)
_WRITE_OPS = frozenset({"tag", "untag", "pin", "unpin", "stage", "reset_staged", "commit"})


def _merge_scales(
    anchor: MergeNormAnchor, pre: list[dict[str, Any]], post: list[dict[str, Any]],
) -> list[MutationOp]:
    """Damped restoration of reference norms per layer and pass, journaled as ordinary scales."""
    def key(row):
        return int(row["layer_id"]), int(row["pass_idx"]), str(row["kind"])

    def scale(old, new):
        p, q = float(old or 0.0), float(new or 0.0)
        return min(max((p / q) ** 0.8, 0.5), 4.0) if p > 1e-6 and q > 1e-6 else 1.0

    before = {key(row): row for row in pre}
    scales = []
    for row in post:
        lid, visit, kind = key(row)
        previous = before.get((lid, visit, kind))
        if previous is None:
            continue
        ks = scale(previous.get("k_norm_mean"), row.get("k_norm_mean"))
        vs = scale(previous.get("v_norm_mean"), row.get("v_norm_mean"))
        if abs(ks - 1.0) > 0.005 or abs(vs - 1.0) > 0.005:
            scales.append(MutationOp(
                op="scale_kv", scope=kind, positions=list(anchor.dst_positions),
                layer_ids=[lid], passes=[visit], heads=list(anchor.heads) if anchor.heads is not None else None,
                k_scale=round(ks, 6), v_scale=round(vs, 6),
            ))
    return scales


def _contiguous_runs(candidates: list[Sequence[int]]):
    """Never match across a gap in a tag, including within a role filter."""
    for pos in candidates:
        if not pos:
            continue
        if pos[-1] - pos[0] + 1 == len(pos):
            yield pos
            continue
        start = 0
        for i in range(1, len(pos)):
            if pos[i] != pos[i - 1] + 1:
                yield pos[start:i]
                start = i
        yield pos[start:]


def _kv_headers(headers: Mapping[str, str] | None, api_key: str | None) -> dict[str, str]:
    out = dict(headers or {})
    if api_key and api_key != "EMPTY":
        out.setdefault("Authorization", f"Bearer {api_key}")
    if msgspec is not None and not any(k.lower() == "accept" for k in out):
        out["Accept"] = "application/msgpack, application/json"
    return out


def _kv_result(response: httpx.Response) -> Any:
    content_type = response.headers.get("content-type", "").partition(";")[0]
    if msgspec is not None and content_type == "application/msgpack":
        return msgspec.msgpack.decode(response.content)["result"]
    return response.json().get("result")


def _vllm_root_url(base_url: str) -> str:
    """Normalize an OpenAI-style base_url (`http://host:port/v1`) to the vLLM server root."""
    url = base_url.rstrip("/")
    if url.endswith("/v1"):
        url = url[:-3].rstrip("/")
    return url


class _JournalEncoder:
    """Reuse compact JSON for unchanged turn snapshots in this rollout.

    Only the top-level program and agent records are composed here. All user
    strings, metadata, fork edges and segment contents go through the normal
    JSON encoder. Never key solely on turn number or list length: earlier
    edits can change when a branch rotates or an agent imports a span.
    """

    def __init__(self) -> None:
        self._turns: dict[int, tuple[dict, str]] = {}
        self._dump = json.JSONEncoder(separators=(",", ":")).encode

    def clear(self) -> None:
        self._turns.clear()

    def _turn(self, segment: TurnSegment, snapshot: dict) -> str:
        # to_dict() copies the flat payload arrays, including edit positions.
        # An id is just a lookup hint. Compare the whole snapshot on every hit.
        entry = self._turns.get(id(segment))
        if entry is None or entry[0] != snapshot:
            entry = (snapshot, self._dump(snapshot))
            self._turns[id(segment)] = entry
        return entry[1]

    def _record(self, program: MutationProgram | AgentTraceProgram, fields: dict) -> str:
        items = []
        for key, value in fields.items():
            if key == "segments":
                pairs = zip(program.segments, value, strict=True)
                encoded = "[" + ",".join(self._turn(seg, snapshot) for seg, snapshot in pairs) + "]"
            elif key == "agents" and isinstance(program, MutationProgram):
                agents = zip(program.agents, value, strict=True)
                encoded = "[" + ",".join(self._record(agent, data) for agent, data in agents) + "]"
            else:
                encoded = self._dump(value)
            items.append(self._dump(key) + ":" + encoded)
        return "{" + ",".join(items) + "}"

    def encode(self, program: MutationProgram) -> str:
        if not program.agents and len(program.segments) <= 1:
            return program.to_json()
        return self._record(program, program.to_dict())


class AgentBusyError(RuntimeError):
    """Raised when attempting to access a KV cache while its agent is actively generating."""


class KVBudgetError(RuntimeError):
    """Raised when a multi-agent KV session or co-packed token budget limit is exceeded."""


class KVSessionController:
    """Authoritative KV-cache controller for one agent session (or editable CoW snapshot)."""

    def __init__(
        self,
        *,
        trace: Trace,
        vllm_base_url: str,
        session_id: str | None = None,
        api_key: str | None = None,
        headers: Mapping[str, str] | None = None,
        unit_block_size: int = 64,
        auto_pin_system: bool = True,
        agent_id: str = "root",
        parent_agent_id: str | None = None,
        name: str | None = None,
        is_snapshot: bool = False,
        fork_from: ForkSpec | None = None,
        keep_kv: bool = False,
        persistent: bool = False,
        http_client: httpx.AsyncClient | None = None,
        on_sync: Callable[[], None] | None = None,
        on_unit_block_size: Callable[[int], None] | None = None,
        kv_live_limit_tokens: int | None = None,
        kv_warn_fraction: float = 0.75,
        kv_max_trajectory_tokens: int | None = None,
        strict_kv_only: bool = False,
        kv_max_tag_len: int = 24,
        kv_max_tags: int = 16,
        kv_fallback_compaction: bool = False,
    ) -> None:
        self.trace = trace
        self.vllm_root = _vllm_root_url(vllm_base_url)
        self.session_id = session_id or f"kv_{trace.id}"
        self.unit_block_size = int(unit_block_size)
        self._unit_block_size_discovered: bool = False
        self.auto_pin_system = bool(auto_pin_system)
        self.kv_live_limit_tokens: int | None = (
            int(kv_live_limit_tokens) if kv_live_limit_tokens is not None else None
        )
        self.kv_warn_fraction: float = float(kv_warn_fraction)
        self.kv_max_trajectory_tokens: int | None = (
            int(kv_max_trajectory_tokens) if kv_max_trajectory_tokens is not None else None
        )
        self.strict_kv_only: bool = bool(strict_kv_only)
        self.kv_max_tag_len: int = max(1, int(kv_max_tag_len))
        self.kv_max_tags: int = max(1, int(kv_max_tags))
        self.kv_fallback_compaction: bool = bool(kv_fallback_compaction)
        self.live_limit_exceeded: bool = False
        self.awaiting_emergency_compaction: bool = False

        self.agent_id = agent_id
        self.parent_agent_id = parent_agent_id
        self.name = name
        self.is_snapshot = bool(is_snapshot)
        self.fork_from = fork_from
        self.fork_edits: list[MutationOp] = []
        self.keep_kv = bool(keep_kv)
        self.persistent = bool(persistent)
        self.branch_index: int | None = None
        self.leaf_node_id: int | None = None
        self.init_snapshot_id: str | None = None
        self.state: AgentKVState = "IDLE_PARKED"
        self._journal = _JournalEncoder()
        self._on_sync = on_sync
        self._on_unit_block_size = on_unit_block_size

        if http_client is not None:
            self._http = http_client
            self._owns_http = False
        else:
            self._http = httpx.AsyncClient(
                base_url=self.vllm_root,
                headers=_kv_headers(headers, api_key),
                timeout=httpx.Timeout(120.0, connect=10.0),
                trust_env=False,
            )
            self._owns_http = True

        # Live engine metadata (lazily populated from vLLM /kv_lab_rpc anatomy)
        self._anatomy: dict[str, Any] | None = None
        self._sliding_window: int | None = None
        self._free_blocks: int | None = None
        self._total_blocks: int | None = None

        # Live physical KV timeline tracked in exact sync with vLLM
        self.live_tokens: list[int] = []
        self._pending_trailing_token: int | None = None
        self._prev_full_prompt_ids: list[int] | None = None
        self._prev_completion_ids: list[int] | None = None
        self._session_started: bool = bool(is_snapshot)
        self._closed: bool = False
        self._lock = asyncio.Lock()
        self._staged_sources: dict[KVSessionController, tuple] = {}
        self._init_source: tuple[KVSessionController, tuple] | None = None
        self._turn_users: set[asyncio.Future[None]] = set()
        self._turn_sent = False
        self._applied_batches = 0

        # Semantic addressing structures (all positions are live physical indices)
        self._spans: list[SpanRecord] = []
        self._spans_by_id: dict[str, SpanRecord] = {}
        self._tags: dict[str, list[int]] = {}
        self._pinned: set[int] = set()
        self._message_counter: int = 0
        self._import_counter: int = 0
        self._pending_append_count: int = 0

        # Tokenizer decode callback bound on Turn 0 from TrainClient's renderer
        self._decode_fn: Callable[[list[int]], str] | None = None

        # Staging buffer & authoritative MVCC replay journal
        self.staged_ops: list[StagedOp] = []
        self.committed_epochs: int = 0
        # The final sampled token is part of the training trace but the
        # engine has not computed its KV when the session is parked.
        self.program = MutationProgram(
            rollout_id=trace.id,
            metadata={"agent_id": agent_id, "parked_excludes_last_sample": True},
        )
        # Deferred turn-segment commit state (keeps `self.program` strictly atomic with `Trace`)
        self._pending_turn_seg: TurnSegment | None = None
        self._pending_prev_dropped: bool = False
        self._needs_rotation: bool = False

    def bind_decoder(self, decode_fn: Callable[[list[int]], str]) -> None:
        if self._decode_fn is None:
            self._decode_fn = decode_fn

    def _decode_tokens(self, token_ids: Sequence[int]) -> str:
        if not token_ids:
            return ""
        if self._decode_fn is not None:
            try:
                return self._decode_fn(list(token_ids))
            except Exception:
                pass
        return f"<{len(token_ids)} tokens>"

    async def _rpc(self, op: str, payload: dict[str, Any] | None = None) -> Any:
        resp = await self._http.post("/kv_lab_rpc", json={"op": op, "payload": payload or {}})
        resp.raise_for_status()
        return _kv_result(resp)

    async def ensure_anatomy(self) -> dict[str, Any]:
        if self._anatomy is None:
            try:
                self._anatomy = await self._rpc("anatomy", {})
                pool = self._anatomy
                if not isinstance(pool, dict) or "unit_block_size" not in pool:
                    pool = await self._rpc("pool_stats", {})
                if isinstance(pool, dict):
                    self._unit_block_size_from_pool(pool)
                    self._free_blocks = pool.get("free_blocks")
                    self._total_blocks = pool.get("num_blocks")
                self._extract_sliding_window(self._anatomy)
            except Exception as exc:
                logger.debug("Failed to fetch vLLM KV anatomy: %s", exc)
                # Do not cache a transient failure. Without a confirmed page
                # size the compiler will issue exact token drops instead.
                self._anatomy = None
        return self._anatomy or {}

    def _unit_block_size_from_pool(self, pool: dict[str, Any]) -> None:
        ubs = pool.get("unit_block_size")
        if type(ubs) is int and ubs > 0:
            self.unit_block_size = ubs
            self._unit_block_size_discovered = True
            if self._on_unit_block_size is not None:
                self._on_unit_block_size(ubs)

    def _extract_sliding_window(self, anatomy: dict[str, Any] | None) -> None:
        if not isinstance(anatomy, dict):
            return
        for grp in anatomy.get("groups") or []:
            sw = grp.get("sliding_window")
            if isinstance(sw, int) and sw > 0 and grp.get("kind") == "swa_attn":
                self._sliding_window = sw
                return

    def clone_local_state_into(self, dst: "KVSessionController") -> None:
        """Clone live physical tokens, spans, tags, pins, and anatomy into a snapshot or forked child."""
        dst.live_tokens = list(self.live_tokens)
        dst._spans = [
            SpanRecord(
                id=s.id,
                kind=s.kind,
                role=s.role,
                turn_idx=s.turn_idx,
                positions=list(s.positions),
                tags=set(s.tags),
            )
            for s in self._spans
        ]
        dst._spans_by_id = {s.id: s for s in dst._spans}
        dst._tags = {k: list(v) for k, v in self._tags.items()}
        dst._pinned = set(self._pinned)
        dst._message_counter = self._message_counter
        dst._import_counter = self._import_counter
        dst._decode_fn = self._decode_fn
        dst._anatomy = self._anatomy
        dst._sliding_window = self._sliding_window
        dst._free_blocks = self._free_blocks
        dst._total_blocks = self._total_blocks
        dst.unit_block_size = self.unit_block_size
        dst._unit_block_size_discovered = self._unit_block_size_discovered

    def current_checkpoint_coords(self) -> tuple[int, int]:
        """Return `(turn_idx, edit_count)` identifying this agent's exact current KV state."""
        if not self.program.segments:
            return (-1, 0)
        seg = self.program.segments[-1]
        return (int(seg.turn_idx), len(seg.edits_after_turn))

    def to_agent_trace_program(self) -> AgentTraceProgram:
        return AgentTraceProgram(
            agent_id=self.agent_id,
            branch_index=self.branch_index,
            fork_from=self.fork_from,
            segments=list(self.program.segments),
        )

    # ------------------------------------------------------------------
    # Turn Lifecycle Hooks (called by KVTrainClient)
    # ------------------------------------------------------------------
    @property
    def session_started(self) -> bool:
        return self._session_started

    @property
    def pending_trailing_token(self) -> int | None:
        return self._pending_trailing_token

    async def prepare_next_turn(self) -> dict[str, Any] | None:
        """Auto-commit any staged KV ops before vLLM starts the next turn."""
        if self.staged_ops and self._session_started:
            try:
                return await self.commit()
            except (ValueError, TypeError) as exc:
                if self._needs_rotation:
                    raise
                logger.warning(
                    "Discarding invalid un-committed staged KV ops before next turn for %s: %s",
                    self.agent_id,
                    exc,
                )
                self._clear_staged()
                return None
        return None

    def record_turn(
        self,
        *,
        turn_idx: int,
        vllm_input_token_ids: list[int],
        completion_ids: list[int],
        completion_logprobs: list[float],
        message_spans: list[tuple[str, int, int]] | None = None,
        free_blocks: int | None = None,
        defer_program_commit: bool = False,
    ) -> None:
        """Record a completed vLLM turn in the live timeline, Span registry, and MutationProgram.

        When `defer_program_commit=True` (used by `InterceptionServer`), the new `TurnSegment`
        and the previous segment's `dropped_trailing_token=True` flip are staged until
        `commit_pending_turn()` runs immediately after `turn.commit(call_response)`. This
        guarantees `MutationProgram` never gets ahead of `Trace` if `session.released`,
        `session.stopped`, or an exception aborts the turn before commit.
        """
        self._session_started = True
        self.init_snapshot_id = None  # consumed on Turn 0
        self._init_source = None
        if free_blocks is not None:
            self._free_blocks = int(free_blocks)

        had_prev_segment = bool(self.program.segments)
        if not defer_program_commit and had_prev_segment:
            self.program.segments[-1].dropped_trailing_token = True

        base_phys = len(self.live_tokens)
        in_len = len(vllm_input_token_ids)
        gen_computed = list(completion_ids[:-1]) if completion_ids else []
        self._pending_trailing_token = int(completion_ids[-1]) if completion_ids else None

        self.live_tokens.extend(int(t) for t in vllm_input_token_ids)
        self.live_tokens.extend(int(t) for t in gen_computed)

        if in_len > 0:
            p_span = SpanRecord(
                id=f"turn:{turn_idx}:input",
                kind="turn_prompt",
                role="prompt" if turn_idx == 0 else "delta",
                turn_idx=turn_idx,
                positions=list(range(base_phys, base_phys + in_len)),
            )
            self._register_span(p_span)

        if gen_computed:
            g_start = base_phys + in_len
            g_span = SpanRecord(
                id=f"turn:{turn_idx}:gen",
                kind="turn_gen",
                role="assistant",
                turn_idx=turn_idx,
                positions=list(range(g_start, g_start + len(gen_computed))),
            )
            self._register_span(g_span)

        if message_spans:
            if self.auto_pin_system and turn_idx == 0:
                first_rs = min(max(0, min(int(rs), in_len)) for _, rs, _ in message_spans)
                if first_rs > 0:
                    # Protect Turn-0 preamble tokens before msgs[0] (e.g. tool_declare schema + BOS/sinks)
                    self._pinned.update(range(base_phys, base_phys + first_rs))
            for role, rel_start, rel_end in message_spans:
                rs = max(0, min(int(rel_start), in_len))
                re_ = max(rs, min(int(rel_end), in_len))
                if re_ <= rs:
                    continue
                pos = list(range(base_phys + rs, base_phys + re_))
                msg_id = f"msg:{self._message_counter}"
                self._message_counter += 1
                m_span = SpanRecord(
                    id=msg_id,
                    kind="message",
                    role=str(role),
                    turn_idx=turn_idx,
                    positions=pos,
                )
                self._register_span(m_span)
                if self.auto_pin_system and role == "system":
                    self._pinned.update(pos)

        seg = TurnSegment(
            turn_idx=turn_idx,
            input_token_ids=[int(t) for t in vllm_input_token_ids],
            generated_token_ids=[int(t) for t in completion_ids],
            rollout_logprobs=[float(lp) for lp in completion_logprobs],
            dropped_trailing_token=False,
            edits_after_turn=[],
        )
        if defer_program_commit:
            self._pending_turn_seg = seg
            self._pending_prev_dropped = had_prev_segment
        else:
            self.program.segments.append(seg)
            self.sync_trace_info()

    def commit_pending_turn(self) -> None:
        """Atomically promote a deferred `TurnSegment` into `self.program` after `turn.commit()`."""
        seg = self._pending_turn_seg
        if seg is not None:
            if self._pending_prev_dropped and self.program.segments:
                self.program.segments[-1].dropped_trailing_token = True
            self.program.segments.append(seg)
            self._pending_turn_seg = None
            self._pending_prev_dropped = False
        if not self._closed:
            self.state = "IDLE_PARKED"

    def discard_pending_turn(self) -> None:
        """Discard a deferred `TurnSegment` whose `turn.commit()` never ran.

        Marks `_needs_rotation = True` so that if the rollout somehow continues and retries
        on this agent, `KVTrainClient` rotates onto a clean vLLM KV session instead of reusing
        GPU KV blocks that already advanced past the discarded turn.
        """
        if self._pending_turn_seg is not None:
            self._pending_turn_seg = None
            self._pending_prev_dropped = False
            self._needs_rotation = True
        if not self._closed:
            self.state = "IDLE_PARKED"

    def record_agent_leaf(self, agent_id: str | None, leaf_node_id: int) -> None:
        """Direct single-controller shim matching `KVRolloutRegistry.record_agent_leaf`."""
        self.commit_pending_turn()
        self.leaf_node_id = int(leaf_node_id)
        self.sync_trace_info()

    def discard_agent_turn(self, agent_id: str | None) -> None:
        """Direct single-controller shim matching `KVRolloutRegistry.discard_agent_turn`."""
        self.discard_pending_turn()

    def _register_span(self, span: SpanRecord) -> None:
        self._spans.append(span)
        self._spans_by_id[span.id] = span

    def sync_trace_info(self) -> None:
        """Persist the latest serialized MutationProgram onto `trace.info`."""
        if self._on_sync is not None:
            self._on_sync()
            return
        self.program.metadata["unit_block_size"] = self.unit_block_size
        self.program.metadata["committed_epochs"] = self.committed_epochs
        self.trace.info[KV_MUTATION_PROGRAM_INFO_KEY] = self._journal.encode(self.program)
        self.trace.info[KV_UNIT_BLOCK_SIZE_INFO_KEY] = self.unit_block_size

    # ------------------------------------------------------------------
    # Live Physical Position Remapping after Import / Eviction
    # ------------------------------------------------------------------
    def _apply_local_append(self, appended_tokens: list[int]) -> None:
        if not appended_tokens:
            return
        start = len(self.live_tokens)
        self.live_tokens.extend(int(t) for t in appended_tokens)
        end = len(self.live_tokens)
        imp_id = f"import:{self._import_counter}"
        self._import_counter += 1
        self._register_span(
            SpanRecord(
                id=imp_id,
                kind="imported",
                role="imported",
                turn_idx=len(self.program.segments) - 1,
                positions=list(range(start, end)),
            )
        )

    def _apply_local_eviction(self, dropped_positions: list[int]) -> None:
        if not dropped_positions:
            return
        old_len = len(self.live_tokens)
        drop = np.asarray(dropped_positions, dtype=np.int64)
        drop = drop[(drop >= 0) & (drop < old_len)]
        if not len(drop):
            return
        # A prefix count maps *boundaries*, even if a boundary token
        # itself is dropped. Contiguous spans therefore stay contiguous.
        keep = np.ones(old_len, dtype=np.uint8)
        keep[drop] = 0
        before = np.empty(old_len + 1, dtype=np.int64)
        before[0] = 0
        np.cumsum(keep, out=before[1:])
        first = int(drop.min())

        def remap(pos: list[int]) -> list[int]:
            # Both registered spans and resolved tags are sorted and unique.
            if not pos or pos[-1] < first:
                return pos
            if pos[-1] - pos[0] + 1 == len(pos):
                return list(range(int(before[pos[0]]), int(before[pos[-1] + 1])))
            idx = np.asarray(pos, dtype=np.int64)
            return before[idx[keep[idx] != 0]].tolist()

        self.live_tokens = list(compress(self.live_tokens, keep.tobytes()))
        pins = np.fromiter(self._pinned, dtype=np.int64)
        self._pinned = set(before[pins[keep[pins] != 0]].tolist())
        for span in self._spans:
            span.positions = remap(span.positions)
        self._tags = {k: mapped for k, pos in self._tags.items() if (mapped := remap(pos))}

    # ------------------------------------------------------------------
    # Target Resolution Helpers
    # ------------------------------------------------------------------
    def _effective_live_len(self) -> int:
        return len(self.live_tokens) + self._pending_append_count

    def resolve_positions(self, target: Any, *, allow_pending_appends: bool = False) -> list[int]:
        """Resolve a flexible target (span id, tag name, [start, end], list[int], dict) -> sorted live positions."""
        live_len = self._effective_live_len() if allow_pending_appends else len(self.live_tokens)
        if target is None:
            return list(range(live_len))
        if isinstance(target, str):
            if target in self._spans_by_id:
                return list(self._spans_by_id[target].positions)
            if target in self._tags:
                return list(self._tags[target])
            raise KeyError(f"Unknown span or tag: {target!r}")
        if isinstance(target, dict):
            if "positions" in target and target["positions"] is not None:
                return sorted(set(int(p) for p in target["positions"] if 0 <= int(p) < live_len))
            if "id" in target and target["id"] in self._spans_by_id:
                return list(self._spans_by_id[target["id"]].positions)
            if "start" in target and "end" in target:
                s = max(0, int(target["start"]))
                e = min(live_len, int(target["end"]))
                return list(range(s, max(s, e)))
            raise ValueError(f"Unsupported target dict: {target!r}")
        if isinstance(target, (list, tuple)):
            return sorted(set(int(p) for p in target if 0 <= int(p) < live_len))
        raise TypeError(f"Unsupported position target type: {type(target).__name__}")

    def _preview_for(self, positions: list[int], max_chars: int = 80) -> str:
        if not positions:
            return ""
        sample_toks = [self.live_tokens[p] for p in positions[:48] if 0 <= p < len(self.live_tokens)]
        text = self._decode_tokens(sample_toks).replace("\n", "\\n")
        if len(text) > max_chars:
            return text[: max_chars - 3] + "..."
        return text

    # ------------------------------------------------------------------
    # Public Agent API Operations
    # ------------------------------------------------------------------
    async def info(self, *, verbose: bool = False) -> dict[str, Any]:
        cached = self._anatomy is not None
        anatomy = await self.ensure_anatomy()
        if cached and self._session_started and not self._closed:
            try:
                pool = await self._rpc("pool_stats", {})
                if isinstance(pool, dict):
                    self._unit_block_size_from_pool(pool)
                    self._free_blocks = pool.get("free_blocks")
                    self._total_blocks = pool.get("num_blocks")
            except Exception:
                pass
        if anatomy and not verbose:
            anatomy_out: dict[str, Any] = {
                "layer_counts_by_kind": anatomy.get("layer_counts_by_kind", {}),
                "kv_heads": anatomy.get("sample_global_kv_heads"),
                "scheduler_block_size": anatomy.get("scheduler_block_size"),
                "tp_size": anatomy.get("tp_size", 1),
                "num_groups": len(anatomy.get("groups", [])),
            }
        else:
            anatomy_out = anatomy
        return {
            "session_id": self.session_id,
            "agent_id": self.agent_id,
            "name": self.name,
            "is_snapshot": self.is_snapshot,
            "state": self.state,
            "live_tokens": len(self.live_tokens),
            "cumulative_tokens": self.cumulative_tokens,
            "live_limit_tokens": self.kv_live_limit_tokens,
            "warn_at_tokens": self.warn_at_tokens,
            "trajectory_limit_tokens": self.kv_max_trajectory_tokens,
            "pressure_warning": self.pressure_warning(),
            "num_turns": len(self.program.segments),
            "unit_block_size": self.unit_block_size,
            "sliding_window": self._sliding_window,
            "free_blocks": self._free_blocks,
            "total_blocks": self._total_blocks,
            "pinned_tokens": len(self._pinned),
            "staged_ops": len(self.staged_ops),
            "committed_epochs": self.committed_epochs,
            "tags": {k: len(v) for k, v in self._tags.items()},
            "anatomy": anatomy_out,
        }

    @property
    def cumulative_tokens(self) -> int:
        """Total logical tokens ever appended/generated on this session (MVCC Q-axis length)."""
        return sum(
            len(seg.input_token_ids) + len(seg.generated_token_ids)
            - int(seg.dropped_trailing_token and len(seg.generated_token_ids) > 0)
            for seg in self.program.segments
        )

    @property
    def warn_at_tokens(self) -> int | None:
        if self.kv_live_limit_tokens is None or self.kv_warn_fraction <= 0:
            return None
        return max(1, int(self.kv_live_limit_tokens * self.kv_warn_fraction))

    def pressure_warning(self) -> str | None:
        """Return a concise 1-line warning when live KV or cumulative trajectory approaches its cap."""
        if self.kv_warn_fraction<=0: return None
        warnings: list[str] = []
        live = len(self.live_tokens)
        if self.kv_live_limit_tokens is not None and self.warn_at_tokens is not None:
            if live >= self.warn_at_tokens:
                pct = 100.0 * live / max(self.kv_live_limit_tokens, 1)
                left = max(0, self.kv_live_limit_tokens - live)
                warnings.append(
                    f"[KV WARNING] Live KV is {live:,} / {self.kv_live_limit_tokens:,} tokens "
                    f"({pct:.1f}%, {left:,} left). Manage your live KV cache via `kv` "
                    f"(prune, fold/merge, or steer) + kv.commit() before hitting the hard live KV limit."
                )
        if self.kv_max_trajectory_tokens is not None:
            cum = self.cumulative_tokens
            traj_warn = int(self.kv_max_trajectory_tokens * 0.85)
            if cum >= traj_warn:
                pct = 100.0 * cum / max(self.kv_max_trajectory_tokens, 1)
                left = max(0, self.kv_max_trajectory_tokens - cum)
                warnings.append(
                    f"[BUDGET WARNING] Total trajectory tokens {cum:,} / "
                    f"{self.kv_max_trajectory_tokens:,} ({pct:.1f}%, {left:,} left). "
                    f"Wrap up and emit your final answer soon."
                )
        return "\n".join(warnings) if warnings else None

    def list_turns(self) -> list[dict[str, Any]]:
        live_len = len(self.live_tokens)
        return [
            s.to_public_dict(
                live_len=live_len,
                sliding_window=self._sliding_window,
                unit_block_size=self.unit_block_size,
                pinned=self._pinned,
                preview=self._preview_for(s.positions),
                agent_id=self.agent_id,
            )
            for s in self._spans
            if s.kind in ("turn_prompt", "turn_gen") and s.alive
        ]

    def list_messages(self) -> list[dict[str, Any]]:
        live_len = len(self.live_tokens)
        return [
            s.to_public_dict(
                live_len=live_len,
                sliding_window=self._sliding_window,
                unit_block_size=self.unit_block_size,
                pinned=self._pinned,
                preview=self._preview_for(s.positions),
                agent_id=self.agent_id,
            )
            for s in self._spans
            if s.kind in ("message", "imported") and s.alive
        ]

    def read_text(self, target: Any) -> dict[str, Any]:
        pos = self.resolve_positions(target)
        toks = [self.live_tokens[p] for p in pos]
        return {
            "length": len(pos),
            "start": pos[0] if pos else -1,
            "end": (pos[-1] + 1) if pos else -1,
            "text": self._decode_tokens(toks),
        }

    def find_text(
        self,
        query: str,
        *,
        regex: bool = False,
        role: str | None = None,
        within: Any = None,
        max_matches: int = 32,
    ) -> list[dict[str, Any]]:
        """Find text matches in live KV tokens and map them back to exact live token spans."""
        if not query or not self.live_tokens or max_matches <= 0:
            return []

        live_len = len(self.live_tokens)
        within_pos = self.resolve_positions(within) if within is not None else None
        if within_pos == []:
            return []
        candidates: list[Sequence[int]]
        if role is None:
            candidates = [range(live_len) if within_pos is None else within_pos]
        else:
            allowed = set(within_pos) if within_pos is not None else None
            candidates = [
                span.positions if allowed is None else [p for p in span.positions if p in allowed]
                for span in self._spans
                if span.kind in ("message", "imported") and span.role == role and span.alive
            ]

        pattern = re.compile(query if regex else re.escape(query))
        matches_out: list[dict[str, Any]] = []
        decoded: dict[int, str] = {}

        for run in _contiguous_runs(candidates):
            ids = [self.live_tokens[p] for p in run]
            # Search the exact text returned by read_text. Decoding one
            # token at a time can split a UTF-8 character or lose spaces.
            full_text = self._decode_tokens(ids)
            hits = list(islice(pattern.finditer(full_text), max_matches - len(matches_out)))
            if not hits:
                continue
            pieces = []
            for token in ids:
                if token not in decoded:
                    decoded[token] = self._decode_tokens([token])
                pieces.append(decoded[token])
            if "".join(pieces) == full_text:
                # Common additive decoder. Avoid scanning all tokens again
                # for each match, even for a frequent regular expression.
                ends = list(accumulate(map(len, pieces)))
                spans = [(bisect_right(ends, m.start()), bisect_left(ends, m.end()) + 1) for m in hits]
            else:
                spans = self._contextual_match_spans(ids, full_text, hits)

            for m, (left, right) in zip(hits, spans, strict=True):
                hit_pos = list(run[left:right])
                if not hit_pos:
                    continue
                rec = SpanRecord(
                    id=f"match:{hit_pos[0]}:{hit_pos[-1] + 1}",
                    kind="tag",
                    role=role or "match",
                    turn_idx=-1,
                    positions=hit_pos,
                )
                matches_out.append(
                    rec.to_public_dict(
                        live_len=live_len,
                        sliding_window=self._sliding_window,
                        unit_block_size=self.unit_block_size,
                        pinned=self._pinned,
                        preview=m.group(0)[:80],
                        agent_id=self.agent_id,
                    )
                )
                if len(matches_out) >= max_matches:
                    return matches_out
        return matches_out

    def _contextual_match_spans(
        self, ids: list[int], text: str, hits: list[re.Match[str]]
    ) -> list[tuple[int, int]]:
        """Locate a match in a context-sensitive decoder, including split bytes."""
        # For a partially decoded UTF-8 codepoint, the first byte already
        # produces a replacement character, but only the last completes it.
        # Locate the two boundaries separately. Cache lengths, not long texts.
        lengths: dict[int, tuple[int, int]] = {0: (0, 0), len(ids): (len(text), len(text))}

        def boundary(n: int) -> tuple[int, int]:
            if n not in lengths:
                prefix = self._decode_tokens(ids[:n])
                stable = len(prefix)
                if prefix.endswith("\ufffd") and not text.startswith(prefix):
                    stable = len(prefix.rstrip("\ufffd"))
                lengths[n] = (len(prefix), stable)
            return lengths[n]

        boundaries = range(len(ids) + 1)
        return [
            (
                max(0, bisect_right(boundaries, m.start(), key=lambda n: boundary(n)[0]) - 1),
                bisect_left(boundaries, m.end(), key=lambda n: boundary(n)[1]),
            )
            for m in hits
        ]

    def tag(self, name: str, target: Any) -> dict[str, Any]:
        if self.strict_kv_only:
            if not isinstance(name, str) or len(name) > self.kv_max_tag_len or not re.fullmatch(r"[A-Za-z0-9_.:/-]+", name):
                raise ValueError(
                    f"Invalid tag name {name!r}: strict_kv_only requires 1..{self.kv_max_tag_len} chars matching [A-Za-z0-9_.:/-]+"
                )
            if name not in self._tags and len(self._tags) >= self.kv_max_tags:
                raise ValueError(
                    f"Tag limit reached ({self.kv_max_tags} tags max in strict_kv_only mode); call kv.untag(...) first"
                )
        pos = self.resolve_positions(target)
        self._tags[name] = pos
        return {
            "tag": name,
            "agent_id": self.agent_id,
            "length": len(pos),
            "start": pos[0] if pos else -1,
            "end": (pos[-1] + 1) if pos else -1,
        }

    def untag(self, name: str) -> dict[str, Any]:
        removed = self._tags.pop(name, None) is not None
        return {"tag": name, "removed": removed}

    def pin(self, target: Any) -> dict[str, Any]:
        pos = self.resolve_positions(target)
        self._pinned.update(pos)
        return {"pinned_added": len(pos), "total_pinned": len(self._pinned)}

    def unpin(self, target: Any) -> dict[str, Any]:
        pos = self.resolve_positions(target)
        before = len(self._pinned)
        self._pinned.difference_update(pos)
        return {"unpinned": before - len(self._pinned), "total_pinned": len(self._pinned)}

    async def kv_stats(
        self,
        target: Any = None,
        *,
        scope: str = "all_attn",
        layer_ids: list[int] | None = None,
        passes: list[int] | None = None,
        heads: list[int] | None = None,
        reduce: str = "summary",
    ) -> dict[str, Any]:
        pos = self.resolve_positions(target)
        if not self._session_started or not pos:
            return {
                "positions": pos,
                "reduce": reduce,
                "layers": [],
                "per_position_k_norm": [],
                "per_position_v_norm": [],
            }
        return await self._rpc(
            "kv_stats",
            {
                "req_id": self.session_id,
                "positions": pos,
                "scope": scope,
                "layer_ids": layer_ids,
                "passes": passes,
                "heads": heads,
                "reduce": reduce,
            },
        )

    async def probe_attention(
        self,
        query_target: Any,
        key_target: Any = None,
        *,
        scope: str = "full_attn",
        layer_ids: list[int] | None = None,
        passes: list[int] | None = None,
        heads: list[int] | None = None,
        metric: str = "softmax",
        temperature: float = 1.0,
        value_weighted: bool = False,
        reduce: str = "auto",
    ) -> dict[str, Any]:
        q_pos = self.resolve_positions(query_target)
        k_pos = self.resolve_positions(key_target)
        if not self._session_started or not q_pos or not k_pos:
            return {
                "query_positions": q_pos,
                "key_positions": k_pos,
                "metric": metric,
                "reduce": reduce,
                "layers": [],
                "mean_over_layers": [0.0] * len(k_pos),
            }
        return await self._rpc(
            "probe_attention",
            {
                "req_id": self.session_id,
                "query_positions": q_pos,
                "key_positions": k_pos,
                "scope": scope,
                "layer_ids": layer_ids,
                "passes": passes,
                "heads": heads,
                "metric": metric,
                "temperature": float(temperature),
                "value_weighted": bool(value_weighted),
                "reduce": reduce,
            },
        )

    @contextmanager
    def _turn_request(self) -> Iterator[None]:
        """Keep the first turn and its fork source alive through HTTP delivery.

        Several children may read the same snapshot concurrently. No writer
        may change it between validation and EngineCore hydrating the child.
        """
        source = None
        if self._init_source is not None:
            source, expected = self._init_source
            source._require_parked(reader=True)
            if source._checkpoint() != expected:
                raise ValueError("Fork snapshot changed before first turn")
        done = asyncio.get_running_loop().create_future()
        self._turn_users.add(done)
        if source is not None:
            source._turn_users.add(done)
        self._turn_sent = True
        try:
            yield
        finally:
            done.set_result(None)
            self._turn_users.remove(done)
            if source is not None:
                source._turn_users.remove(done)

    def _require_parked(self, *, unlocked: bool = True, reader: bool = False, rotating: bool = False) -> None:
        if self._closed or (self._needs_rotation and not rotating):
            raise RuntimeError("KV session closed or interrupted, cannot edit its cache")
        if self.state == "GENERATING" or (not reader and self._turn_users) or (unlocked and self._lock.locked()):
            raise AgentBusyError(f"KV session {self.agent_id!r} is busy")

    def _checkpoint(self) -> tuple:
        return (
            self.session_id, self.agent_id, self.current_checkpoint_coords(),
            self.committed_epochs, len(self.fork_edits), len(self.live_tokens),
        )

    @asynccontextmanager
    async def _commit_guard(self) -> AsyncIterator[None]:
        """Keep each imported source at its journaled checkpoint until the last RPC."""
        async with self._lock, AsyncExitStack() as sources:
            self._require_parked(unlocked=False)
            for source, expected in self._staged_sources.items():
                if source is not self:
                    # Avoid deadlocks between concurrent opposite-direction imports.
                    if source._lock.locked():
                        raise AgentBusyError(f"KV import source {source.agent_id!r} is busy")
                    await sources.enter_async_context(source._lock)
                if source._closed or source._needs_rotation or source._checkpoint() != expected:
                    self._clear_staged()
                    raise ValueError("KV import source changed after staging, select the source again")
                source._require_parked(unlocked=False)
            applied = self._applied_batches
            try:
                yield
            except BaseException:
                if applied != self._applied_batches:
                    self._needs_rotation = True
                raise

    def stage(self, op_dict: dict[str, Any]) -> dict[str, Any]:
        """Stage a high-level mutation op (resolved against current live + pending-append coordinates)."""
        self._require_parked()
        if self.init_snapshot_id is not None:
            raise AgentBusyError("Edit the snapshot or wait for the child's first turn")
        kind = op_dict["kind"]
        if kind == "import_span":
            raise ValueError("Use import_span with a resolved source controller")
        positions = (
            self.resolve_positions(
                op_dict.get("target", op_dict.get("positions")),
                allow_pending_appends=True,
            )
            if ("target" in op_dict or "positions" in op_dict)
            else []
        )
        src_positions = (
            self.resolve_positions(op_dict["src_target"], allow_pending_appends=True)
            if "src_target" in op_dict and op_dict["src_target"] is not None
            else (
                self.resolve_positions(op_dict["src_positions"], allow_pending_appends=True)
                if "src_positions" in op_dict and op_dict["src_positions"] is not None
                else None
            )
        )
        src_groups = None
        if "src_targets" in op_dict and op_dict["src_targets"] is not None:
            src_groups = [
                self.resolve_positions(t, allow_pending_appends=True)
                for t in op_dict["src_targets"]
            ]
        elif "src_groups" in op_dict and op_dict["src_groups"] is not None:
            src_groups = [
                self.resolve_positions(g, allow_pending_appends=True)
                for g in op_dict["src_groups"]
            ]

        raw_weights = op_dict.get("weights")
        if kind == "merge" and raw_weights is not None:
            raw_groups = src_groups if src_groups is not None else ([src_positions] if src_positions is not None else [])
            validate_merge_weights(raw_weights, len(raw_groups))

        staged = StagedOp(
            kind=kind,
            positions=positions,
            scope=str(op_dict.get("scope", "all_attn")),
            layer_ids=op_dict.get("layer_ids"),
            passes=op_dict.get("passes"),
            heads=op_dict.get("heads"),
            k_scale=float(op_dict.get("k_scale", 1.0)),
            v_scale=float(op_dict.get("v_scale", 1.0)),
            k_bias=float(op_dict.get("k_bias", 0.0)),
            v_bias=float(op_dict.get("v_bias", 0.0)),
            src_positions=src_positions,
            src_groups=src_groups,
            weights=raw_weights,
            alpha=float(op_dict.get("alpha", 1.0)),
            force=bool(op_dict.get("force", False)),
            evict_sources=bool(op_dict.get("evict_sources", True)),
            preserve_norm=bool(op_dict.get("preserve_norm", True)),
        )
        self.staged_ops.append(staged)
        return {"staged_count": len(self.staged_ops), "kind": kind, "affected_positions": len(positions)}

    def stage_import(
        self,
        *,
        src_ctrl: "KVSessionController",
        src_positions: list[int],
        dst_target: Any = None,
        alpha: float = 1.0,
        scope: str | None = None,
        layer_ids: list[int] | None = None,
        passes: list[int] | None = None,
        heads: list[int] | None = None,
    ) -> dict[str, Any]:
        """Stage a cross-agent/snapshot `import_span` (append if `dst_target is None`, else copy/blend)."""
        self._require_parked()
        if self.init_snapshot_id is not None:
            raise AgentBusyError("Wait for the child's first turn before importing")
        src_ctrl._require_parked()
        if not src_positions or any(type(p) is not int or not 0 <= p < len(src_ctrl.live_tokens) for p in src_positions):
            raise ValueError("import_span requires live source positions")
        is_append = dst_target is None
        eff_scope = scope if scope is not None else ("all" if is_append else "all_attn")
        dst_pos: list[int] = []
        if not is_append:
            dst_pos = self.resolve_positions(dst_target, allow_pending_appends=True)
            n = min(len(src_positions), len(dst_pos))
            if not n:
                raise ValueError("import_span resolved to zero destination positions")
            src_positions = src_positions[:n]
            dst_pos = dst_pos[:n]

        src_tokens = [int(src_ctrl.live_tokens[p]) for p in src_positions if 0 <= p < len(src_ctrl.live_tokens)]
        if src_ctrl.is_snapshot:
            if src_ctrl.fork_edits:
                raise ValueError(
                    "Cannot import_span directly from an edited snapshot before spawning; "
                    "import from a child agent or an unedited snapshot."
                )
            if src_ctrl.fork_from is None:
                raise ValueError("Cannot import_span from snapshot without parent fork coordinates.")
            src_agent_id = src_ctrl.fork_from.parent_agent_id
            src_tidx = int(src_ctrl.fork_from.parent_turn_idx)
            src_eidx = int(src_ctrl.fork_from.parent_edit_idx)
        else:
            src_agent_id = src_ctrl.agent_id
            src_tidx, src_eidx = src_ctrl.current_checkpoint_coords()
            if src_tidx < 0:
                raise ValueError(f"Cannot import_span from agent {src_agent_id!r} with no completed turns.")

        if is_append:
            prospective_start = self._effective_live_len()
            prospective_end = prospective_start + len(src_positions)
            span_positions = list(range(prospective_start, prospective_end))
        else:
            span_positions = list(dst_pos)

        staged = StagedOp(
            kind="import_span",
            positions=dst_pos,
            scope=str(eff_scope),
            layer_ids=layer_ids,
            passes=passes,
            heads=heads,
            src_positions=list(src_positions),
            alpha=float(alpha),
            src_agent_id=src_agent_id,
            src_turn_idx=src_tidx,
            src_edit_idx=src_eidx,
            src_snapshot_id=src_ctrl.session_id,
            src_session_id=src_ctrl.session_id,
            append=is_append,
            src_tokens=src_tokens,
        )
        self._staged_sources.setdefault(src_ctrl, src_ctrl._checkpoint())
        if is_append:
            self._pending_append_count += len(src_positions)
        self.staged_ops.append(staged)

        preview = src_ctrl._preview_for(src_positions)
        span_dict = {
            "id": f"staged_import:{len(self.staged_ops)}",
            "kind": "imported",
            "role": "imported",
            "agent_id": self.agent_id,
            "turn_idx": len(self.program.segments) - 1,
            "start": span_positions[0] if span_positions else -1,
            "end": (span_positions[-1] + 1) if span_positions else -1,
            "length": len(span_positions),
            "positions": None
            if (not span_positions or span_positions[-1] - span_positions[0] + 1 == len(span_positions))
            else span_positions,
            "contiguous": (not span_positions or span_positions[-1] - span_positions[0] + 1 == len(span_positions)),
            "pinned": False,
            "pinned_tokens": 0,
            "tags": [],
            "in_swa_window": True,
            "block_aligned": False,
            "preview": preview,
        }
        return {
            "staged_count": len(self.staged_ops),
            "kind": "import_span",
            "append": is_append,
            "affected_positions": len(span_positions),
            "span": span_dict,
        }

    def _clear_staged(self) -> None:
        self.staged_ops.clear()
        self._staged_sources.clear()
        self._pending_append_count = 0

    def reset_staged(self) -> dict[str, Any]:
        self._require_parked()
        dropped = len(self.staged_ops)
        self._clear_staged()
        return {"cleared": dropped}

    async def _apply_batch(
        self, ops: list[MutationOp], measure: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Record live cache residency with the exact ops handed to the trainer."""
        if self._needs_rotation:
            raise RuntimeError("Cannot edit a session whose last operation was interrupted")
        try:
            payload = {"req_id": self.session_id, "mutation_ops": [op.to_dict() for op in ops]}
            if measure is not None:
                payload["measure"] = measure
            result = await self._rpc("apply_measured_batch" if measure is not None else "apply_batch", payload)
            self._applied_batches += 1
            if not isinstance(result, dict):
                raise TypeError("Missing KV mutation response")
            if result.get("free_blocks") is not None:
                self._free_blocks = int(result["free_blocks"])
            records = result.get("records")
            if records is not None:
                for op, rec in zip(ops, records, strict=True):
                    if rec["op"].partition("(")[0] != op.op:
                        raise ValueError("Mismatched mutation record in KV batch")
                    details = rec.get("details") or {}
                    op.record_layout(details)
            if measure is not None and (records is None or "pre_norms" not in result or "post_norms" not in result):
                raise ValueError("Incomplete measured merge response")
            return result
        except BaseException:
            # A timeout or failed rank can leave only part of the program
            # applied. Do not continue a trace against an uncertain cache.
            self._needs_rotation = True
            raise

    async def _merge_norms(self, anchor: MergeNormAnchor, positions: list[int]) -> list[dict[str, Any]]:
        result = await self._rpc("kv_stats", {
            "req_id": self.session_id, "positions": positions, "scope": anchor.scope,
            "layer_ids": anchor.layer_ids, "passes": anchor.passes, "heads": anchor.heads,
            "reduce": "summary", "norms_only": True,
        })
        return result["layers"]

    async def _execute_compiled(self, compiled: CompileResult) -> list[MutationOp]:
        """Preserve the order of every edit, including scales derived from live norms."""
        measured = bool((self._anatomy or {}).get("measured_merges"))
        executed: list[MutationOp] = []
        pending: list[MutationOp] = []
        cursor = 0
        result = {}
        for anchor in compiled.merge_norm_anchors:
            pending.extend(compiled.ops[cursor : anchor.op_start])
            merge = compiled.ops[anchor.op_start : anchor.op_end]
            if measured:
                measure = {
                    "offset": len(pending),
                    "ref_positions": anchor.ref_positions,
                    "dst_positions": anchor.dst_positions,
                }
                pending.extend(merge)
                result = await self._apply_batch(pending, measure)
                pre, post = result["pre_norms"], result["post_norms"]
            else:
                # Engines predating measured batches still support ordered
                # probes. Do not retry a write if a response is ambiguous.
                if pending:
                    await self._apply_batch(pending)
                pre = await self._merge_norms(anchor, anchor.ref_positions)
                result = await self._apply_batch(merge)
                post = await self._merge_norms(anchor, anchor.dst_positions) if pre else []
                pending.extend(merge)
            executed.extend(pending)
            pending = _merge_scales(anchor, pre, post)
            cursor = anchor.op_end
        pending.extend(compiled.ops[cursor:])
        if pending:
            result = await self._apply_batch(pending)
            executed.extend(pending)

        expected = len(self.live_tokens) + len(compiled.appended_tokens) - len(compiled.evicted_positions)
        if result.get("new_num_computed_tokens", expected) != expected:
            raise ValueError("Engine and controller disagree on the committed KV length")
        return executed

    async def commit(self) -> dict[str, Any]:
        """Coalesce, lower, and atomically execute all staged KV ops on the live vLLM session/snapshot."""
        async with self._commit_guard():
            if not self.staged_ops:
                return {
                    "committed_ops": 0,
                    "tokens_before": len(self.live_tokens),
                    "tokens_after": len(self.live_tokens),
                    "tokens_evicted": 0,
                    "tokens_appended": 0,
                    "free_blocks": self._free_blocks,
                    "elapsed_ms": 0.0,
                }

            await self.ensure_anatomy()
            tokens_before = len(self.live_tokens)
            try:
                compiled = compile_staged_ops(
                    self.staged_ops,
                    live_len=tokens_before,
                    pinned_positions=self._pinned,
                    unit_block_size=self.unit_block_size if self._unit_block_size_discovered else 0,
                )
            finally:
                self._clear_staged()

            if not compiled.ops:
                return {
                    "committed_ops": 0,
                    "tokens_before": tokens_before,
                    "tokens_after": tokens_before,
                    "tokens_evicted": 0,
                    "tokens_appended": 0,
                    "protected_pinned_count": compiled.protected_pinned_count,
                    "fused_affine_ops": compiled.fused_affine_ops,
                    "warnings": compiled.warnings,
                    "free_blocks": self._free_blocks,
                    "elapsed_ms": 0.0,
                }

            t0 = time.perf_counter()
            executed_ops = await self._execute_compiled(compiled) if self._session_started else list(compiled.ops)

            # Update authoritative journal & live physical span map
            if self.is_snapshot:
                self.fork_edits.extend(executed_ops)
            elif self.program.segments:
                self.program.segments[-1].edits_after_turn.extend(executed_ops)

            if compiled.appended_tokens:
                self._apply_local_append(compiled.appended_tokens)
            self._apply_local_eviction(compiled.evicted_positions)
            self.committed_epochs += 1
            self.sync_trace_info()

            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            return {
                "committed_ops": len(executed_ops),
                "ops": [op.op for op in executed_ops],
                "tokens_before": tokens_before,
                "tokens_after": len(self.live_tokens),
                "tokens_appended": len(compiled.appended_tokens),
                "tokens_evicted": len(compiled.evicted_positions),
                "zero_copy_blocks_freed": compiled.zero_copy_blocks_freed,
                "compacted_tokens_evicted": compiled.compacted_tokens_evicted,
                "fused_affine_ops": compiled.fused_affine_ops,
                "protected_pinned_count": compiled.protected_pinned_count,
                "warnings": compiled.warnings,
                "free_blocks": self._free_blocks,
                "elapsed_ms": elapsed_ms,
            }

    async def handle_rpc(self, op: str, payload: dict[str, Any] | None = None) -> Any:
        """HTTP RPC entrypoint for a single controller (or delegated from `KVRolloutRegistry`)."""
        p = payload or {}
        if op == "info":
            return await self.info(verbose=bool(p.get("verbose", False)))
        if op == "turns":
            return {"turns": self.list_turns()}
        if op == "messages":
            return {"messages": self.list_messages()}
        if op == "read_text":
            return self.read_text(p.get("target", p.get("positions")))
        if op == "find":
            return {
                "matches": self.find_text(
                    str(p.get("query", "")),
                    regex=bool(p.get("regex", False)),
                    role=p.get("role"),
                    within=p.get("within"),
                    max_matches=int(p.get("max_matches", 32)),
                )
            }
        if op == "tag":
            return self.tag(str(p["name"]), p.get("target", p.get("positions")))
        if op == "untag":
            return self.untag(str(p["name"]))
        if op == "pin":
            return self.pin(p.get("target", p.get("positions")))
        if op == "unpin":
            return self.unpin(p.get("target", p.get("positions")))
        if op == "stats":
            return await self.kv_stats(
                p.get("target", p.get("positions")),
                scope=str(p.get("scope", "all_attn")),
                layer_ids=p.get("layer_ids"),
                passes=p.get("passes"),
                heads=p.get("heads"),
                reduce=str(p.get("reduce", "summary")),
            )
        if op == "probe_attention":
            return await self.probe_attention(
                p.get("query_target", p.get("query_positions")),
                p.get("key_target", p.get("key_positions")),
                scope=str(p.get("scope", "full_attn")),
                layer_ids=p.get("layer_ids"),
                passes=p.get("passes"),
                heads=p.get("heads"),
                metric=str(p.get("metric", "softmax")),
                temperature=float(p.get("temperature", 1.0)),
                value_weighted=bool(p.get("value_weighted", False)),
                reduce=str(p.get("reduce", "auto")),
            )
        if op == "stage":
            res = self.stage(p)
            if p.get("commit", False):
                res["commit_result"] = await self.commit()
            return res
        if op == "staged":
            return {"staged_ops": [s.to_dict() for s in self.staged_ops]}
        if op == "reset_staged":
            return self.reset_staged()
        if op == "commit":
            return await self.commit()
        raise ValueError(f"Unknown KV control-plane op: {op!r}")

    async def close(self, *, sync_trace: bool = True) -> None:
        """Guarantee vLLM session or snapshot cleanup so 0 KV blocks ever leak, even on cancellation."""
        if self._closed:
            return
        self._closed = True
        self.state = "CLOSED"

        async def _remote_cleanup() -> None:
            try:
                # An import may still be reading this session. Prevent new
                # leases immediately and wait to free its pages until it exits.
                if self._turn_users:
                    await asyncio.wait(self._turn_users)
                async with self._lock:
                    self._clear_staged()
                # The first reply can be lost after vLLM parked the session.
                if self._session_started or self._turn_sent:
                    async with asyncio.timeout(10.0):
                        if self.is_snapshot:
                            await self._rpc("release_snapshot", {"snapshot_id": self.session_id})
                        else:
                            await self._http.post(
                                "/kv_lab/session/close",
                                json={"session_id": self.session_id},
                            )
            except Exception as exc:
                logger.debug("KV cleanup failed for %s: %s", self.session_id, exc)
            finally:
                if self._owns_http:
                    try:
                        await self._http.aclose()
                    except Exception:
                        pass
                try:
                    if sync_trace:
                        self.sync_trace_info()
                finally:
                    self._journal.clear()

        cleanup_task = asyncio.create_task(_remote_cleanup())
        try:
            await asyncio.shield(cleanup_task)
        except asyncio.CancelledError:
            try:
                await cleanup_task
            except Exception:
                pass
            raise


class KVRolloutRegistry:
    """Rollout-scoped multi-agent KV-cache coordinator & safety guard.

    Manages the root agent, all subagents, editable CoW snapshots, direct-child
    authorization, concurrency state machine (`IDLE_PARKED` vs `GENERATING`),
    resource caps (`max_parked_kv_sessions`, `max_copacked_tokens`), and unified
    DAG `MutationProgram` serialization onto `trace.info`.
    """

    def __init__(
        self,
        *,
        trace: Trace,
        vllm_base_url: str,
        api_key: str | None = None,
        headers: Mapping[str, str] | None = None,
        unit_block_size: int = 64,
        auto_pin_system: bool = True,
        subagent_config: KVSubagentConfig | None = None,
        kv_live_limit_tokens: int | None = None,
        kv_warn_fraction: float = 0.75,
        kv_max_trajectory_tokens: int | None = None,
        strict_kv_only: bool = False,
        kv_max_tag_len: int = 24,
        kv_max_tags: int = 16,
        kv_fallback_compaction: bool = False,
    ) -> None:
        self.trace = trace
        self.vllm_root = _vllm_root_url(vllm_base_url)
        self.unit_block_size = int(unit_block_size)
        self.auto_pin_system = bool(auto_pin_system)
        self.subagent_config = subagent_config or KVSubagentConfig()
        self.kv_live_limit_tokens = (
            int(kv_live_limit_tokens) if kv_live_limit_tokens is not None else None
        )
        self.kv_warn_fraction = float(kv_warn_fraction)
        self.kv_max_trajectory_tokens = (
            int(kv_max_trajectory_tokens) if kv_max_trajectory_tokens is not None else None
        )
        self.strict_kv_only = bool(strict_kv_only)
        self.kv_max_tag_len = max(1, int(kv_max_tag_len))
        self.kv_max_tags = max(1, int(kv_max_tags))
        self.kv_fallback_compaction = bool(kv_fallback_compaction)
        self.emergency_compactions: int = 0

        self._http = httpx.AsyncClient(
            base_url=self.vllm_root,
            headers=_kv_headers(headers, api_key),
            timeout=httpx.Timeout(300.0, connect=30.0),
            limits=httpx.Limits(max_connections=32, max_keepalive_connections=8),
            trust_env=False,
        )

        self.root_agent_id: str | None = None
        self.agents: dict[str, KVSessionController] = {}
        self.agent_order: list[str] = []
        self._journal = _JournalEncoder()
        self._rotation_counts: dict[str, int] = {}
        self.snapshots: dict[str, KVSessionController] = {}
        self.snapshot_owners: dict[str, str] = {}
        self.children_by_parent: dict[str, list[str]] = {}
        self.child_by_name: dict[tuple[str, str], str] = {}
        self.pending_spawns: dict[str, dict[str, Any]] = {}
        self.bound_spawns: dict[str, dict[str, Any]] = {}
        self._pending_clones = 0
        self._closed: bool = False

    def _on_controller_unit_block_size(self, ubs: int) -> None:
        if type(ubs) is int and ubs > 0:
            self.unit_block_size = ubs
            for ctrl in (*self.agents.values(), *self.snapshots.values()):
                if not ctrl._unit_block_size_discovered:
                    ctrl.unit_block_size = ubs

    def _new_controller(
        self,
        *,
        agent_id: str,
        session_id: str,
        parent_agent_id: str | None = None,
        name: str | None = None,
        is_snapshot: bool = False,
        fork_from: ForkSpec | None = None,
        keep_kv: bool = False,
        persistent: bool = False,
    ) -> KVSessionController:
        return KVSessionController(
            trace=self.trace,
            vllm_base_url=self.vllm_root,
            session_id=session_id,
            unit_block_size=self.unit_block_size,
            auto_pin_system=self.auto_pin_system,
            agent_id=agent_id,
            parent_agent_id=parent_agent_id,
            name=name,
            is_snapshot=is_snapshot,
            fork_from=fork_from,
            keep_kv=keep_kv,
            persistent=persistent,
            http_client=self._http,
            on_sync=self.sync_trace_info,
            on_unit_block_size=self._on_controller_unit_block_size,
            kv_live_limit_tokens=self.kv_live_limit_tokens,
            kv_warn_fraction=self.kv_warn_fraction,
            kv_max_trajectory_tokens=self.kv_max_trajectory_tokens,
            strict_kv_only=self.strict_kv_only,
            kv_max_tag_len=self.kv_max_tag_len,
            kv_max_tags=self.kv_max_tags,
            kv_fallback_compaction=self.kv_fallback_compaction,
        )

    @property
    def live_limit_exceeded(self) -> bool:
        return any(c.live_limit_exceeded for c in self.agents.values())

    def _active_parked_count(self) -> int:
        active_agents = sum(
            1 for c in self.agents.values()
            if not c._closed and (c._session_started or c._turn_sent or c.init_snapshot_id is not None)
        )
        active_snaps = sum(1 for s in self.snapshots.values() if not s._closed)
        return active_agents + active_snaps + self._pending_clones

    def _total_copacked_tokens(self) -> int:
        return sum(c.cumulative_tokens for c in self.agents.values())

    # ------------------------------------------------------------------
    # InterceptionServer & KVTrainClient Integration Hooks
    # ------------------------------------------------------------------
    def strip_and_bind_spawn_ticket(self, agent_id: str | None, body: dict[str, Any]) -> str | None:
        """Detect & strip `__KV_SPAWN:<ticket>__` from Turn-0 messages before rendering/Trace."""
        messages = body.get("messages")
        if not isinstance(messages, list):
            return None
        found_ticket: str | None = None
        for msg in messages:
            if not isinstance(msg, dict):
                continue
            content = msg.get("content")
            if isinstance(content, str):
                m = _SPAWN_TICKET_RE.search(content)
                if m:
                    found_ticket = m.group(1)
                    msg["content"] = content[: m.start()] + content[m.end() :]
                    break
            elif isinstance(content, list):
                for part in content:
                    if isinstance(part, dict) and isinstance(part.get("text"), str):
                        m = _SPAWN_TICKET_RE.search(part["text"])
                        if m:
                            found_ticket = m.group(1)
                            part["text"] = part["text"][: m.start()] + part["text"][m.end() :]
                            break
                if found_ticket:
                    break

        if found_ticket is not None:
            spec = self.pending_spawns.pop(found_ticket, None)
            if spec is not None and agent_id:
                self.bound_spawns[agent_id] = spec
                parent_id = spec.get("parent_id")
                if parent_id:
                    self.children_by_parent.setdefault(parent_id, [])
                    if agent_id not in self.children_by_parent[parent_id]:
                        self.children_by_parent[parent_id].append(agent_id)
                    if spec.get("name"):
                        self.child_by_name[(parent_id, str(spec["name"]))] = agent_id
        return found_ticket

    async def get_or_create_agent(self, agent_id: str | None) -> KVSessionController:
        """Return (or create & fork-hydrate) the `KVSessionController` for `agent_id`."""
        if self._closed:
            raise RuntimeError("KV registry is closed")
        aid = agent_id or self.root_agent_id or "root"
        if self.root_agent_id is None:
            self.root_agent_id = aid
        elif aid == "root":
            aid = self.root_agent_id

        ctrl = self.agents.get(aid)
        if ctrl is not None:
            return ctrl

        spec = self.bound_spawns.get(aid) or {}
        parent_id = spec.get("parent_id")
        if parent_id is None and aid != self.root_agent_id:
            parent_id = self.root_agent_id

        snap_id = spec.get("snapshot_id")
        fork_spec: ForkSpec | None = None
        snap_ctrl: KVSessionController | None = None
        if snap_id is not None:
            snap_ctrl = self.snapshots.get(str(snap_id))
            if snap_ctrl is None or snap_ctrl._closed:
                raise RuntimeError(f"Fork snapshot {snap_id!r} not found or already released")
            # Auto-commit any staged edits on the editable snapshot before booting child!
            if snap_ctrl.staged_ops:
                await snap_ctrl.commit()
            async with snap_ctrl._lock:
                if aid in self.agents:
                    return self.agents[aid]
                snap_ctrl._require_parked(unlocked=False, reader=True)
                if self._closed:
                    raise RuntimeError("KV registry is closed")
                if self._active_parked_count() >= self.subagent_config.max_parked_kv_sessions:
                    raise KVBudgetError("No free KV session for the bound snapshot")
            assert snap_ctrl.fork_from is not None
            fork_spec = ForkSpec(
                parent_agent_id=snap_ctrl.fork_from.parent_agent_id,
                parent_turn_idx=snap_ctrl.fork_from.parent_turn_idx,
                parent_edit_idx=snap_ctrl.fork_from.parent_edit_idx,
                fork_edits=list(snap_ctrl.fork_edits),
                snapshot_id=str(snap_id),
            )

        # Agent IDs can share a long common prefix. The chronological
        # agent order only grows, including across controller rotations.
        sess_id = f"kv_{self.trace.id}" if aid == self.root_agent_id else f"kv_{self.trace.id}_a{len(self.agent_order)}"
        ctrl = self._new_controller(
            agent_id=aid,
            session_id=sess_id,
            parent_agent_id=parent_id,
            name=spec.get("name"),
            fork_from=fork_spec,
            keep_kv=bool(spec.get("keep_kv", False)),
            persistent=bool(spec.get("persistent", False)),
        )
        if snap_ctrl is not None:
            snap_ctrl.clone_local_state_into(ctrl)
            ctrl.init_snapshot_id = str(snap_id)
            ctrl._init_source = (snap_ctrl, snap_ctrl._checkpoint())

        self.bound_spawns.pop(aid, None)
        self.agents[aid] = ctrl
        self.agent_order.append(aid)
        if parent_id is not None:
            self.children_by_parent.setdefault(parent_id, [])
            if aid not in self.children_by_parent[parent_id]:
                self.children_by_parent[parent_id].append(aid)
            if ctrl.name:
                self.child_by_name[(parent_id, ctrl.name)] = aid
        return ctrl

    def record_agent_branch(self, agent_id: str | None, branch_index: int) -> None:
        aid = agent_id or self.root_agent_id or "root"
        if aid == "root" and self.root_agent_id:
            aid = self.root_agent_id
        ctrl = self.agents.get(aid)
        if ctrl is not None:
            ctrl.branch_index = int(branch_index)
            self.sync_trace_info()

    def record_agent_leaf(self, agent_id: str | None, leaf_node_id: int) -> None:
        """Promote any pending turn segment, stamp `leaf_node_id`, and sync `trace.info`.

        `trace.branches` re-indexes branches whenever any agent extends an earlier leaf, so
        storing `leaf_node_id` lets `sync_trace_info()` resolve exact current `branch_index`es!
        """
        aid = agent_id or self.root_agent_id or "root"
        if aid == "root" and self.root_agent_id:
            aid = self.root_agent_id
        ctrl = self.agents.get(aid)
        if ctrl is not None:
            ctrl.commit_pending_turn()
            ctrl.leaf_node_id = int(leaf_node_id)
            self.sync_trace_info()

    def discard_agent_turn(self, agent_id: str | None) -> None:
        """Discard any pending uncommitted turn segment if `turn.commit()` did not run."""
        aid = agent_id or self.root_agent_id or "root"
        if aid == "root" and self.root_agent_id:
            aid = self.root_agent_id
        ctrl = self.agents.get(aid)
        if ctrl is not None:
            ctrl.discard_pending_turn()

    async def rotate_agent_controller(self, agent_id: str) -> KVSessionController:
        """Rotate `agent_id` onto a fresh KV session after a history rewrite (e.g. text compaction).

        Archives the pre-compaction controller (with its `leaf_node_id` and `MutationProgram`
        segments) under a unique historical ID, rewrites any existing cross-agent DAG pointers
        targeting it, closes its parked vLLM session to reclaim GPU blocks immediately, and
        returns a clean controller bound to `agent_id` for the new post-compaction branch.
        """
        if self._closed:
            raise RuntimeError("KV registry is closed")
        old_ctrl = self.agents[agent_id]
        # Never archive an in-flight turn, mutation, snapshot or import source.
        # Interrupted sessions may rotate even though they cannot accept edits.
        old_ctrl._require_parked(rotating=True)
        rot_idx = self._rotation_counts.get(agent_id, 0) + 1
        self._rotation_counts[agent_id] = rot_idx
        archived_id = f"{agent_id}__seg{rot_idx - 1}"
        while archived_id in self.agents:
            rot_idx += 1
            self._rotation_counts[agent_id] = rot_idx
            archived_id = f"{agent_id}__seg{rot_idx - 1}"

        # Archive old controller in place in agent_order so chronological order is preserved
        old_ctrl.agent_id = archived_id
        self.agents[archived_id] = old_ctrl
        self.agent_order = [archived_id if x == agent_id else x for x in self.agent_order]

        # Rewrite any existing DAG pointers (forks / imports) referencing the pre-compaction segment
        for ctrl_obj in (*self.agents.values(), *self.snapshots.values()):
            if ctrl_obj.fork_from is not None and ctrl_obj.fork_from.parent_agent_id == agent_id:
                ctrl_obj.fork_from.parent_agent_id = archived_id
            for fop in ctrl_obj.fork_edits:
                if fop.src_agent_id == agent_id:
                    fop.src_agent_id = archived_id
            for seg in ctrl_obj.program.segments:
                for op in seg.edits_after_turn:
                    if op.src_agent_id == agent_id:
                        op.src_agent_id = archived_id

        base_sess = f"kv_{self.trace.id}" if agent_id == self.root_agent_id else f"kv_{self.trace.id}_a{len(self.agent_order)}"
        new_ctrl = self._new_controller(
            agent_id=agent_id,
            session_id=f"{base_sess}_c{rot_idx}",
            parent_agent_id=old_ctrl.parent_agent_id,
            name=old_ctrl.name,
            fork_from=None,
            keep_kv=old_ctrl.keep_kv,
            persistent=old_ctrl.persistent,
        )
        # Publish the entire rewrite before the first suspension. If remote
        # cleanup is cancelled the registry must still have a usable root.
        if self.kv_fallback_compaction and old_ctrl.awaiting_emergency_compaction:
            self.emergency_compactions += 1
            old_ctrl.awaiting_emergency_compaction = False
            prev_metric = round(
                float(self.trace.metrics.get("kv_emergency_compactions") or 0)
            )
            self.trace.record_metric(
                "kv_emergency_compactions",
                float(max(prev_metric, self.emergency_compactions)),
            )
        self.agents[agent_id] = new_ctrl
        self.agent_order.append(agent_id)
        async with new_ctrl._lock:
            await old_ctrl.close()
        if self._closed or new_ctrl._closed:
            raise RuntimeError("KV session closed during rotation")
        return new_ctrl

    # ------------------------------------------------------------------
    # Caller & Target Resolution + Safety Enforcement
    # ------------------------------------------------------------------
    def _resolve_caller(self, raw_caller_id: str | None) -> KVSessionController:
        if not raw_caller_id or raw_caller_id == "root":
            aid = self.root_agent_id or "root"
        else:
            aid = str(raw_caller_id)
        if aid not in self.agents:
            if self.root_agent_id and self.root_agent_id in self.agents and aid == "root":
                aid = self.root_agent_id
            else:
                raise KeyError(f"Unknown caller agent_id {aid!r}")
        return self.agents[aid]

    def _resolve_child(self, caller: KVSessionController, ref: str) -> KVSessionController:
        """Resolve a direct child of `caller` by child agent_id or sibling name."""
        direct_ids = self.children_by_parent.get(caller.agent_id, [])
        if ref in direct_ids and ref in self.agents:
            return self.agents[ref]
        mapped = self.child_by_name.get((caller.agent_id, ref))
        if mapped and mapped in self.agents:
            return self.agents[mapped]
        # Also allow matching by name across direct children
        for cid in direct_ids:
            c = self.agents.get(cid)
            if c is not None and c.name == ref:
                return c
        raise PermissionError(
            f"Agent {ref!r} is not a direct child of caller {caller.agent_id!r}"
        )

    def _resolve_target_for_op(
        self,
        caller: KVSessionController,
        target_ref: str | None,
        op: str,
    ) -> KVSessionController:
        """Resolve target controller (self, owned snapshot, or direct child) with strict policy checks."""
        if not target_ref or target_ref == caller.agent_id or target_ref == "self":
            if caller.state == "GENERATING":
                raise AgentBusyError(f"AgentBusyError: agent {caller.agent_id!r} is currently generating")
            return caller

        mode = self.subagent_config.mode

        # 1. Editable CoW snapshot owned by caller
        if target_ref in self.snapshots:
            if mode == "isolated":
                raise PermissionError(
                    "KV snapshots are disabled in subagent mode='isolated' (set mode='fork' or 'shared_dag')"
                )
            if self.snapshot_owners.get(target_ref) != caller.agent_id:
                raise PermissionError(f"Snapshot {target_ref!r} is not owned by caller {caller.agent_id!r}")
            snap = self.snapshots[target_ref]
            if snap._closed:
                raise RuntimeError(f"Snapshot {target_ref!r} has already been released")
            return snap

        # 2. Direct child agent
        child = self._resolve_child(caller, target_ref)
        if child._closed:
            raise RuntimeError(f"Agent {target_ref!r}'s KV cache has already been released/closed")
        if child.state == "GENERATING":
            raise AgentBusyError(
                f"AgentBusyError: child agent {child.name or child.agent_id!r} is currently generating; "
                "wait for it to finish or go idle before accessing its KV cache"
            )

        if op in _READ_ONLY_OPS:
            if mode == "isolated" and not self.subagent_config.allow_cross_agent_probe:
                raise PermissionError(
                    "Cross-agent KV inspection is disabled in mode='isolated' "
                    "(enable allow_cross_agent_probe=True or mode='fork'/'shared_dag')"
                )
            return child

        if op in _WRITE_OPS:
            if mode != "shared_dag":
                raise PermissionError(
                    f"Mutating another agent's KV requires mode='shared_dag' (current mode={mode!r})"
                )
            return child

        return child

    async def _clone_snapshot(self, source: KVSessionController, owner: str) -> dict[str, Any]:
        """The caller holds the source lock through the local and remote snapshot."""
        snap_id = f"snap_{secrets.token_hex(12)}"
        turn_idx, edit_idx = source.current_checkpoint_coords()
        snapshot = self._new_controller(
            agent_id=snap_id, session_id=snap_id, parent_agent_id=source.agent_id, name=snap_id,
            is_snapshot=True, fork_from=ForkSpec(source.agent_id, turn_idx, edit_idx, [], snap_id),
        )
        clone = asyncio.create_task(source._rpc(
            "clone_session", {"src_req_id": source.session_id, "snapshot_id": snap_id},
        ))
        try:
            result = await asyncio.shield(clone)
            if self._closed or source._closed:
                raise RuntimeError("KV session closed during snapshot creation")
            if result.get("snapshot_id", snap_id) != snap_id or (
                result.get("num_computed_tokens", len(source.live_tokens)) != len(source.live_tokens)
            ):
                raise ValueError("Engine returned an inconsistent snapshot")
            source.clone_local_state_into(snapshot)
        except BaseException:
            # A release must not race ahead of a cancelled in-flight clone.
            await asyncio.gather(clone, return_exceptions=True)
            await snapshot.close()
            raise
        self.snapshots[snap_id] = snapshot
        self.snapshot_owners[snap_id] = owner
        return {
            "snapshot_id": snap_id,
            "parent_agent_id": source.agent_id,
            "parent_turn_idx": turn_idx,
            "parent_edit_idx": edit_idx,
            "live_tokens": len(snapshot.live_tokens),
            "free_blocks": result.get("free_blocks"),
        }

    # ------------------------------------------------------------------
    # HTTP RPC Dispatch (called by InterceptionServer.handle_kv)
    # ------------------------------------------------------------------
    async def handle_rpc(self, op: str, payload: dict[str, Any] | None = None) -> Any:
        p = dict(payload or {})
        raw_caller = p.pop("_caller_id", None)
        target_ref = p.pop("_target_id", None)

        # Support single-agent unit tests calling handle_rpc before Turn 0
        if not self.agents and (not raw_caller or raw_caller == "root"):
            await self.get_or_create_agent("root")

        caller = self._resolve_caller(raw_caller)
        mode = self.subagent_config.mode

        if op == "snapshot":
            if mode == "isolated":
                raise PermissionError(
                    "kv.snapshot() requires subagent mode='fork' or 'shared_dag' (current mode='isolated')"
                )
            src_ctrl = self._resolve_target_for_op(caller, target_ref, "info")
            if src_ctrl.is_snapshot:
                raise ValueError("Cannot snapshot an existing snapshot; edit the snapshot directly")
            if not src_ctrl._session_started:
                raise RuntimeError("Cannot snapshot before Turn 0 has completed")
            if src_ctrl.staged_ops:
                await src_ctrl.commit()
            async with src_ctrl._lock:
                src_ctrl._require_parked(unlocked=False)
                if self._closed:
                    raise RuntimeError("KV registry is closed")
                if self._active_parked_count() >= self.subagent_config.max_parked_kv_sessions:
                    raise KVBudgetError("No free KV session for another snapshot")
                self._pending_clones += 1
                try:
                    return await self._clone_snapshot(src_ctrl, caller.agent_id)
                finally:
                    self._pending_clones -= 1

        if op == "register_spawn":
            snap_id = p.get("snapshot_id")
            keep_kv = bool(p.get("keep_kv", False))
            persistent = bool(p.get("persistent", False))
            name = p.get("name")
            if snap_id is not None:
                if mode == "isolated":
                    raise PermissionError(
                        "kv_init fork spawning requires subagent mode='fork' or 'shared_dag' (current mode='isolated')"
                    )
                if str(snap_id) not in self.snapshots or self.snapshots[str(snap_id)]._closed:
                    raise KeyError(f"Unknown or released snapshot_id: {snap_id!r}")
                if self.snapshot_owners.get(str(snap_id)) != caller.agent_id:
                    raise PermissionError(f"Snapshot {snap_id!r} is not owned by caller")
                # Enforce copacked token budget before forking
                projected = self._total_copacked_tokens() + len(self.snapshots[str(snap_id)].live_tokens)
                if projected > self.subagent_config.max_copacked_tokens:
                    raise KVBudgetError(
                        f"KVBudgetError: copacked KV budget ({self.subagent_config.max_copacked_tokens} tokens) "
                        "would be exceeded; use text handoff or evict before forking"
                    )
            if self._active_parked_count() >= self.subagent_config.max_parked_kv_sessions:
                raise KVBudgetError(
                    f"KVBudgetError: max_parked_kv_sessions={self.subagent_config.max_parked_kv_sessions} reached; "
                    "release finished child KVs or snapshots before spawning"
                )
            ticket = secrets.token_urlsafe(12)
            self.pending_spawns[ticket] = {
                "parent_id": caller.agent_id,
                "snapshot_id": str(snap_id) if snap_id is not None else None,
                "keep_kv": keep_kv,
                "persistent": persistent,
                "name": str(name) if name is not None else None,
            }
            return {"ticket": ticket, "prefix": f"__KV_SPAWN:{ticket}__\n"}

        if op == "bind_agent":
            child_id = str(p["child_id"])
            name = p.get("name")
            self.children_by_parent.setdefault(caller.agent_id, [])
            if child_id not in self.children_by_parent[caller.agent_id]:
                self.children_by_parent[caller.agent_id].append(child_id)
            if name:
                self.child_by_name[(caller.agent_id, str(name))] = child_id
            if child_id in self.agents and name and not self.agents[child_id].name:
                self.agents[child_id].name = str(name)
            return {"bound": True, "parent_id": caller.agent_id, "child_id": child_id, "name": name}

        if op == "children":
            out = []
            for cid in self.children_by_parent.get(caller.agent_id, []):
                c = self.agents.get(cid)
                if c is None:
                    continue
                out.append(
                    {
                        "agent_id": c.agent_id,
                        "name": c.name,
                        "state": c.state,
                        "live_tokens": len(c.live_tokens),
                        "num_turns": len(c.program.segments),
                        "keep_kv": c.keep_kv,
                        "persistent": c.persistent,
                    }
                )
            return {"children": out}

        if op == "release":
            ref = target_ref or p.get("target_id") or p.get("snapshot_id")
            if not ref:
                raise ValueError("release requires a snapshot_id or direct child agent handle")
            if ref in self.snapshots:
                if self.snapshot_owners.get(ref) != caller.agent_id:
                    raise PermissionError(f"Snapshot {ref!r} is not owned by caller")
                snap = self.snapshots[ref]
                await snap.close()
                return {"released": True, "kind": "snapshot", "id": ref}
            child = self._resolve_child(caller, str(ref))
            if child.state == "GENERATING":
                raise RuntimeError(
                    f"AgentBusyError: cannot release child {child.name or child.agent_id!r} while generating"
                )
            await child.close()
            return {"released": True, "kind": "agent", "id": child.agent_id}

        if op == "import_span":
            if mode != "shared_dag":
                raise PermissionError(
                    f"kv.import_span() requires subagent mode='shared_dag' (current mode={mode!r})"
                )
            dst_ctrl = self._resolve_target_for_op(caller, target_ref, "stage")
            src_agent_ref = p.get("src_agent_id")
            if not src_agent_ref or src_agent_ref == dst_ctrl.agent_id:
                src_ctrl = dst_ctrl
            elif src_agent_ref in self.snapshots:
                src_ctrl = self._resolve_target_for_op(caller, str(src_agent_ref), "info")
            else:
                src_ctrl = self._resolve_target_for_op(caller, str(src_agent_ref), "info")

            if src_ctrl.staged_ops:
                await src_ctrl.commit()

            src_positions = src_ctrl.resolve_positions(p.get("src_target", p.get("src_positions")))
            if not src_positions:
                raise ValueError("import_span resolved to 0 source positions")

            dst_target = p.get("dst_target", p.get("dst_positions"))
            if dst_target is None:
                projected = self._total_copacked_tokens() + len(src_positions)
                if projected > self.subagent_config.max_copacked_tokens:
                    raise RuntimeError(
                        f"KVBudgetError: copacked KV budget ({self.subagent_config.max_copacked_tokens} tokens) "
                        "would be exceeded by import_span append"
                    )

            res = dst_ctrl.stage_import(
                src_ctrl=src_ctrl,
                src_positions=src_positions,
                dst_target=dst_target,
                alpha=float(p.get("alpha", 1.0)),
                scope=p.get("scope"),
                layer_ids=p.get("layer_ids"),
                passes=p.get("passes"),
                heads=p.get("heads"),
            )
            if p.get("commit", False):
                res["commit_result"] = await dst_ctrl.commit()
            return res

        # Standard view op (dispatched to self, owned snapshot, or direct child)
        target_ctrl = self._resolve_target_for_op(caller, target_ref, op)
        return await target_ctrl.handle_rpc(op, p)

    # ------------------------------------------------------------------
    # Authoritative Single-Agent / Multi-Agent DAG Trace Persistence
    # ------------------------------------------------------------------
    def sync_trace_info(self) -> None:
        """Persist single-agent or multi-agent DAG `MutationProgram` onto `trace.info`."""
        active_agents = [self.agents[aid] for aid in self.agent_order if self.agents[aid].program.segments]
        if not active_agents:
            return

        # Re-resolve every agent's current Trace branch_index from its immutable leaf_node_id,
        # because `trace.branches` re-orders branches whenever an earlier leaf gets extended!
        # Pass 1 maps exact branch leaves (`br.nodes[-1]`). Pass 2 handles `turn.commit_prompt()`
        # on request-boundary stops (e.g. `max_total_tokens`/`max_turns`), which appends empty
        # non-sampled user/tool nodes after the branch's last `sampled=True` assistant leaf.
        if any(a.leaf_node_id is not None for a in active_agents):
            nodes = getattr(self.trace, "nodes", None) or []
            branches = getattr(self.trace, "branches", None) or []
            node_id_by_obj = {id(n): idx for idx, n in enumerate(nodes)}
            leaf_to_branch: dict[int, int] = {}
            for br in branches:
                if br.nodes:
                    lid = node_id_by_obj.get(id(br.nodes[-1]))
                    if lid is not None:
                        leaf_to_branch[lid] = int(br.index)
            for br in branches:
                if br.nodes and not getattr(br.nodes[-1], "sampled", False):
                    last_sampled = next(
                        (n for n in reversed(br.nodes) if getattr(n, "sampled", False)),
                        None,
                    )
                    if last_sampled is not None:
                        slid = node_id_by_obj.get(id(last_sampled))
                        if slid is not None and slid not in leaf_to_branch:
                            leaf_to_branch[slid] = int(br.index)
            for a in active_agents:
                if a.leaf_node_id is not None:
                    a.branch_index = leaf_to_branch.get(a.leaf_node_id)

        # Ensure registry unit_block_size reflects the live engine value discovered by any controller
        for ctrl in (*active_agents, *self.snapshots.values()):
            if ctrl._unit_block_size_discovered and ctrl.unit_block_size > 0:
                self.unit_block_size = ctrl.unit_block_size
                break

        has_multi = len(active_agents) > 1 or any(a.fork_from is not None for a in active_agents)
        if not has_multi:
            root = active_agents[0]
            eff_ubs = root.unit_block_size if root._unit_block_size_discovered else self.unit_block_size
            root.program.metadata["unit_block_size"] = eff_ubs
            root.program.metadata["committed_epochs"] = root.committed_epochs
            self.trace.info[KV_MUTATION_PROGRAM_INFO_KEY] = self._journal.encode(root.program)
            self.trace.info[KV_UNIT_BLOCK_SIZE_INFO_KEY] = eff_ubs
            return

        dag_prog = MutationProgram(
            rollout_id=self.trace.id,
            agents=[a.to_agent_trace_program() for a in active_agents],
            detach_cross_agent_kv=bool(self.subagent_config.detach_cross_agent_kv),
            metadata={
                "unit_block_size": self.unit_block_size,
                "subagent_mode": self.subagent_config.mode,
                "num_agents": len(active_agents),
                "parked_excludes_last_sample": True,
            },
        )
        self.trace.info[KV_MUTATION_PROGRAM_INFO_KEY] = self._journal.encode(dag_prog)
        self.trace.info[KV_UNIT_BLOCK_SIZE_INFO_KEY] = self.unit_block_size

        # Also emit per-branch single-agent programs for Level-1 isolated fallback
        by_branch: dict[str, str] = {}
        for a in active_agents:
            if a.branch_index is not None:
                p_single = MutationProgram(
                    rollout_id=self.trace.id,
                    segments=list(a.program.segments),
                    metadata={
                        "unit_block_size": self.unit_block_size,
                        "agent_id": a.agent_id,
                        "parked_excludes_last_sample": True,
                    },
                )
                by_branch[str(a.branch_index)] = self._journal.encode(p_single)
        if by_branch:
            self.trace.info[KV_MUTATION_PROGRAMS_INFO_KEY] = by_branch
        else:
            self.trace.info.pop(KV_MUTATION_PROGRAMS_INFO_KEY, None)

    async def close(self) -> None:
        """Close EVERY agent session and release EVERY CoW snapshot so 0 GPU KV blocks leak."""
        if self._closed:
            return
        self._closed = True

        async def _close_all() -> None:
            try:
                # Close agents first (children before root), then snapshots
                for aid in reversed(self.agent_order):
                    ctrl = self.agents.get(aid)
                    if ctrl is not None and not ctrl._closed:
                        await ctrl.close(sync_trace=False)
                for snap in list(self.snapshots.values()):
                    if not snap._closed:
                        await snap.close(sync_trace=False)
            finally:
                try:
                    await self._http.aclose()
                except Exception:
                    pass

            # Persist once after draining writers and releasing pages. An
            # invalid trace must never prevent cleanup of the remaining agents.
            try:
                self.sync_trace_info()
            finally:
                self._journal.clear()

        cleanup_task = asyncio.create_task(_close_all())
        try:
            await asyncio.shield(cleanup_task)
        except asyncio.CancelledError:
            try:
                await cleanup_task
            except Exception:
                pass
            raise
