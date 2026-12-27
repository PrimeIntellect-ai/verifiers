"""Typed wire & journal structures for verifiers v1 KV-cache weight-space programming.

The `MutationOp` / `ForkSpec` / `AgentTraceProgram` / `TurnSegment` / `MutationProgram`
wire schema matches `prime_rl.inference.vllm.kv_mutations.mutation_program` verbatim so
`trace.info` serializes directly into `prime-rl` single-pass MVCC training without any
cross-package import.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Any, Literal, get_args

MutationOpType = Literal[
    "scale_kv",
    "affine_kv",
    "copy_span_kv",
    "import_span_kv",
    "evict_blocks",
    "evict_and_compact_tokens",
]

KVScope = Literal["full_attn", "swa_attn", "all_attn", "sconv", "all"]
KVSubagentMode = Literal["isolated", "fork", "shared_dag"]

KV_MUTATION_PROGRAM_INFO_KEY = "kv_mutation_program"
KV_MUTATION_PROGRAMS_INFO_KEY = "kv_mutation_programs"
KV_UNIT_BLOCK_SIZE_INFO_KEY = "kv_unit_block_size"


@dataclass
class KVSubagentConfig:
    """Knobs controlling multi-agent KV sharing, CoW forking, splicing, and gradient flow."""

    mode: KVSubagentMode = "isolated"
    allow_cross_agent_probe: bool = False
    max_parked_kv_sessions: int = 4
    max_copacked_tokens: int = 32768
    detach_cross_agent_kv: bool = False


@dataclass
class MutationOp:
    """One deterministic, replayable KV-cache edit operation."""

    op: MutationOpType
    scope: str = "all_attn"
    positions: list[int] | None = None
    blocks: list[int] | None = None
    layer_ids: list[int] | None = None
    passes: list[int] | None = None
    heads: list[int] | None = None
    k_scale: float = 1.0
    v_scale: float = 1.0
    k_bias: float = 0.0
    v_bias: float = 0.0
    src_positions: list[int] | None = None
    alpha: float = 1.0
    # Cross-agent / snapshot provenance for `import_span_kv`
    src_agent_id: str | None = None
    src_turn_idx: int | None = None
    src_edit_idx: int | None = None
    src_snapshot_id: str | None = None
    append: bool = False

    # First physically resident slot for (source before, destination
    # before, destination after). Absent on pre-window-metadata journals.
    swa_starts: list[int] | None = None
    sconv_starts: list[int] | None = None
    # [K/V shards, hidden stream shards]. Only needed for rank-local
    # head selectors on Inkling's packed short-convolution cache.
    sconv_tp_layout: list[int] | None = None

    def record_layout(self, details: dict[str, Any]) -> None:
        """Snapshot the physical cache layout returned for this operation."""
        for name in ("swa_starts", "sconv_starts", "sconv_tp_layout"):
            setattr(self, name, list(details[name]) if name in details else None)
        self._validate_layout()

    def __post_init__(self) -> None:
        if self.op not in get_args(MutationOpType):
            raise ValueError(f"Unknown KV operation: {self.op!r}")
        if self.scope not in ("all_attn", "swa_attn", "full_attn", "sconv", "all"):
            raise ValueError(f"Unknown KV scope: {self.scope!r}")
        self._validate_layout()

    def _validate_layout(self) -> None:
        for starts in (self.swa_starts, self.sconv_starts):
            if starts is not None and (
                not isinstance(starts, list) or len(starts) != 3 or any(type(i) is not int or i < 0 for i in starts)
            ):
                raise ValueError("Cache residency must be three nonnegative token offsets")
        layout = self.sconv_tp_layout
        if layout is not None and (
            not isinstance(layout, list) or len(layout) != 2 or any(type(i) is not int or i < 1 for i in layout)
            or layout[1] not in (1, layout[0])
        ):
            raise ValueError("Invalid short-convolution tensor-parallel layout")

    def to_dict(self) -> dict[str, Any]:
        # All vector fields are flat lists of integers. Preserve snapshot
        # semantics without walking every position through dataclasses.asdict.
        result = {}
        for name in self.__dataclass_fields__:
            value = getattr(self, name)
            if value is None and name in ("swa_starts", "sconv_starts", "sconv_tp_layout"):
                continue
            result[name] = value.copy() if isinstance(value, list) else value
        return result

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "MutationOp":
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


@dataclass
class ForkSpec:
    """Describes a CoW fork edge from a parent agent's parked KV state (plus optional snapshot edits)."""

    parent_agent_id: str
    parent_turn_idx: int
    parent_edit_idx: int | None = None
    fork_edits: list[MutationOp] = field(default_factory=list)
    snapshot_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "parent_agent_id": self.parent_agent_id,
            "parent_turn_idx": int(self.parent_turn_idx),
            "parent_edit_idx": self.parent_edit_idx,
            "fork_edits": [e.to_dict() for e in self.fork_edits],
            "snapshot_id": self.snapshot_id,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "ForkSpec":
        return cls(
            parent_agent_id=str(d["parent_agent_id"]),
            parent_turn_idx=int(d["parent_turn_idx"]),
            parent_edit_idx=d.get("parent_edit_idx"),
            fork_edits=[MutationOp.from_dict(x) for x in d.get("fork_edits", [])],
            snapshot_id=d.get("snapshot_id"),
        )


@dataclass
class TurnSegment:
    """One turn in a multi-turn rollout, plus any KV edits applied immediately after it."""

    turn_idx: int
    input_token_ids: list[int]
    generated_token_ids: list[int]
    rollout_logprobs: list[float]
    dropped_trailing_token: bool = True
    edits_after_turn: list[MutationOp] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "turn_idx": self.turn_idx,
            "input_token_ids": list(self.input_token_ids),
            "generated_token_ids": list(self.generated_token_ids),
            "rollout_logprobs": list(self.rollout_logprobs),
            "dropped_trailing_token": self.dropped_trailing_token,
            "edits_after_turn": [e.to_dict() for e in self.edits_after_turn],
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "TurnSegment":
        d2 = dict(d)
        d2["edits_after_turn"] = [MutationOp.from_dict(x) for x in d.get("edits_after_turn", [])]
        return cls(**d2)


@dataclass
class AgentTraceProgram:
    """Per-agent KV timeline inside a multi-agent rollout DAG."""

    agent_id: str
    branch_index: int | None = None
    fork_from: ForkSpec | None = None
    segments: list[TurnSegment] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "agent_id": self.agent_id,
            "branch_index": self.branch_index,
            "fork_from": self.fork_from.to_dict() if self.fork_from is not None else None,
            "segments": [s.to_dict() for s in self.segments],
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "AgentTraceProgram":
        raw_fork = d.get("fork_from")
        return cls(
            agent_id=str(d["agent_id"]),
            branch_index=d.get("branch_index"),
            fork_from=ForkSpec.from_dict(raw_fork) if isinstance(raw_fork, dict) else None,
            segments=[TurnSegment.from_dict(s) for s in d.get("segments", [])],
        )


@dataclass
class MutationProgram:
    """Complete serialized rollout trajectory + deterministic KV-mutation program (chain or DAG)."""

    rollout_id: str
    segments: list[TurnSegment] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    agents: list[AgentTraceProgram] = field(default_factory=list)
    detach_cross_agent_kv: bool = False

    def is_multi_agent(self) -> bool:
        return bool(self.agents)

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "rollout_id": self.rollout_id,
            "segments": [s.to_dict() for s in self.segments],
            "metadata": self.metadata,
        }
        if self.agents:
            d["agents"] = [a.to_dict() for a in self.agents]
        if self.detach_cross_agent_kv:
            d["detach_cross_agent_kv"] = True
        return d

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), separators=(",", ":"))

    @classmethod
    def from_json(cls, payload: str) -> "MutationProgram":
        d = json.loads(payload)
        return cls(
            rollout_id=d["rollout_id"],
            segments=[TurnSegment.from_dict(s) for s in d.get("segments", [])],
            metadata=d.get("metadata", {}),
            agents=[AgentTraceProgram.from_dict(a) for a in d.get("agents", [])],
            detach_cross_agent_kv=bool(d.get("detach_cross_agent_kv", False)),
        )


@dataclass
class StagedOp:
    """High-level agent-authored KV mutation staged before coalescing & lowering."""

    kind: Literal["evict", "keep_only", "scale", "affine", "copy", "merge", "import_span"]
    positions: list[int] = field(default_factory=list)
    scope: str = "all_attn"
    layer_ids: list[int] | None = None
    passes: list[int] | None = None
    heads: list[int] | None = None
    k_scale: float = 1.0
    v_scale: float = 1.0
    k_bias: float = 0.0
    v_bias: float = 0.0
    src_positions: list[int] | None = None
    src_groups: list[list[int]] | None = None
    weights: list[float] | None = None
    alpha: float = 1.0
    force: bool = False
    evict_sources: bool = True
    preserve_norm: bool = True
    # Fields for cross-agent `import_span`
    src_agent_id: str | None = None
    src_turn_idx: int | None = None
    src_edit_idx: int | None = None
    src_snapshot_id: str | None = None
    src_session_id: str | None = None
    append: bool = False
    src_tokens: list[int] | None = None

    def __post_init__(self) -> None:
        if self.kind not in ("evict", "keep_only", "scale", "affine", "copy", "merge", "import_span"):
            raise ValueError(f"Unknown staged KV operation: {self.kind!r}")
        if self.scope not in get_args(KVScope):
            raise ValueError(f"Unknown KV scope: {self.scope!r}")
        # Do not let mutable aliases change a staged selector before commit.
        for key in ("layer_ids", "passes", "heads"):
            ids = getattr(self, key)
            if ids is not None:
                if not isinstance(ids, (list, tuple)) or any(type(i) is not int or i < 0 for i in ids):
                    raise ValueError(f"Invalid {key}, expected a sequence of nonnegative integers")
                setattr(self, key, list(ids))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "StagedOp":
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


@dataclass
class SpanRecord:
    """Semantic span tracked over live physical KV positions (auto-remapped across compactions)."""

    id: str
    kind: Literal["turn_prompt", "turn_gen", "message", "tag", "imported"]
    role: str
    turn_idx: int
    positions: list[int]
    tags: set[str] = field(default_factory=set)

    @property
    def alive(self) -> bool:
        return len(self.positions) > 0

    @property
    def contiguous(self) -> bool:
        if len(self.positions) <= 1:
            return True
        return self.positions[-1] - self.positions[0] + 1 == len(self.positions)

    def to_public_dict(
        self,
        *,
        live_len: int,
        sliding_window: int | None,
        unit_block_size: int,
        pinned: set[int],
        preview: str = "",
        agent_id: str | None = None,
    ) -> dict[str, Any]:
        pos = self.positions
        start = pos[0] if pos else -1
        end = (pos[-1] + 1) if pos else -1
        swa_cutoff = max(0, live_len - int(sliding_window)) if sliding_window else 0
        in_swa = bool(pos) and (sliding_window is None or pos[-1] >= swa_cutoff)
        block_aligned = (
            bool(pos)
            and self.contiguous
            and unit_block_size > 0
            and (start % unit_block_size == 0)
            and (len(pos) % unit_block_size == 0)
        )
        pin_count = sum(1 for p in pos if p in pinned)
        out: dict[str, Any] = {
            "id": self.id,
            "kind": self.kind,
            "role": self.role,
            "turn_idx": self.turn_idx,
            "start": start,
            "end": end,
            "length": len(pos),
            "positions": pos if not self.contiguous else None,
            "contiguous": self.contiguous,
            "pinned": bool(pos) and pin_count == len(pos),
            "pinned_tokens": pin_count,
            "tags": sorted(self.tags),
            "in_swa_window": in_swa,
            "block_aligned": block_aligned,
            "preview": preview,
        }
        if agent_id is not None:
            out["agent_id"] = agent_id
        return out
