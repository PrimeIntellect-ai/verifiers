"""`kv-beyond` verifiers v1 Taskset: single-agent `evict_only`-hard KV prototypes."""

from __future__ import annotations

from typing import Any, Literal

import verifiers.v1 as vf
from pydantic import Field, PositiveInt

from verifiers.v1.kv.metrics import efficiency_credit, extract_kv_telemetry
from verifiers.v1.tasksets.kv_beyond.generator import (
    ALL_ARCHETYPES,
    ArchetypeName,
    generate_beyond_episode,
    parse_json_answer,
    score_dict_answer,
)
from verifiers.v1.tasksets.kv_beyond.toolset import (
    BeyondState,
    BeyondToolset,
    BeyondToolsetConfig,
)


class KVBeyondTaskData(vf.TaskData):
    archetype: str = "scale_steering_multiturn"
    split: str = "eval"
    items: list[dict[str, Any]] = Field(default_factory=list)
    query_turns: list[dict[str, Any]] = Field(default_factory=list)
    final_payload: str | None = None
    expected: dict[str, Any] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)
    approx_total_tokens: int = 0


class KVBeyondTaskConfig(vf.TaskConfig):
    tools: BeyondToolsetConfig = BeyondToolsetConfig()
    partial_credit_weight: float = Field(default=0.0, ge=0.0, le=1.0)
    """0.0 = strict exact match; >0 blends graded field_accuracy."""
    kv_efficiency_bonus_weight: float = Field(default=0.0, ge=0.0, le=0.5)
    """Strictly correctness-gated bonus (fixed-reference absolute cost credit) added ONLY when exact_match == 1.0."""


class KVBeyondTask(vf.Task[KVBeyondTaskData, BeyondState, KVBeyondTaskConfig]):
    @classmethod
    def toolsets(cls, config: KVBeyondTaskConfig) -> list[vf.Toolset]:
        return [BeyondToolset(config.tools)]

    def _collect_predictions(self, trace: vf.Trace) -> dict[str, Any]:
        if trace.state is None or not trace.state.query_served: return {}
        if self.data.archetype=='demand01':
            from .feed import parse
            if trace.state.cursor!=len(self.data.items) or trace.state.turns_submitted:return {}
            return parse(str(trace.last_reply or ""),self.data.expected)
        return parse_json_answer(str(trace.last_reply or ""))

    @vf.reward(weight=1.0)
    async def accuracy(self, trace: vf.Trace) -> float:
        preds = self._collect_predictions(trace)
        if self.data.archetype=='demand01':return float(preds==self.data.expected and len(preds)==4)
        exact, frac, _hits = score_dict_answer(preds, self.data.expected)
        w = float(self.config.partial_credit_weight)
        base = (1.0 - w) * exact + w * frac
        eff_w = float(self.config.kv_efficiency_bonus_weight)
        if eff_w > 0.0 and exact >= 1.0 and trace.stop_condition == "agent_completed" and not trace.is_truncated:
            tel = extract_kv_telemetry(trace)
            return base + eff_w * efficiency_credit(trace, tel)
        return base

    @vf.metric
    async def exact_match(self, trace: vf.Trace) -> float:
        preds = self._collect_predictions(trace)
        exact, _frac, _hits = score_dict_answer(preds, self.data.expected)
        return exact

    @vf.metric
    async def field_accuracy(self, trace: vf.Trace) -> float:
        preds = self._collect_predictions(trace)
        _exact, frac, _hits = score_dict_answer(preds, self.data.expected)
        return frac

    @vf.metric
    async def items_read_fraction(self, trace: vf.Trace) -> float:
        total = max(1, len(self.data.items))
        cur = int(trace.state.cursor) if trace.state is not None else 0
        return float(cur) / float(total)

    @vf.metric
    async def kv_real_c_kv(self, trace: vf.Trace) -> float:
        return extract_kv_telemetry(trace)["kv_real_c_kv"]

    @vf.metric
    async def kv_c_kv_savings(self, trace: vf.Trace) -> float:
        return extract_kv_telemetry(trace)["kv_c_kv_savings"]

    @vf.metric
    async def kv_peak_live_tokens(self, trace: vf.Trace) -> float:
        return extract_kv_telemetry(trace)["kv_peak_live_tokens"]

    @vf.metric
    async def kv_evict_ops(self, trace: vf.Trace) -> float:
        return extract_kv_telemetry(trace)["kv_evict_ops"]

    @vf.metric
    async def kv_copy_span_ops(self, trace: vf.Trace) -> float:
        return extract_kv_telemetry(trace)["kv_copy_span_ops"]

    @vf.metric
    async def kv_scale_ops(self, trace: vf.Trace) -> float:
        return extract_kv_telemetry(trace)["kv_scale_ops"]

    @vf.metric
    async def kv_probe_calls(self, trace: vf.Trace) -> float:
        return extract_kv_telemetry(trace)["kv_probe_calls"]


class KVBeyondTasksetConfig(vf.TasksetConfig):
    split: Literal["train", "eval"] = "eval"
    archetype: ArchetypeName | None = None
    """Filter to a single archetype; None interleaves all 3 archetypes evenly."""
    num_tasks: PositiveInt = 12
    start_idx: int = 0
    archetype_kwargs: dict[str, Any] = Field(default_factory=dict)
    task: KVBeyondTaskConfig = KVBeyondTaskConfig()


class KVBeyondTaskset(vf.Taskset[KVBeyondTask, KVBeyondTasksetConfig]):
    def load(self) -> list[KVBeyondTask]:
        tasks: list[KVBeyondTask] = []
        for offset in range(int(self.config.num_tasks)):
            idx = int(self.config.start_idx) + offset
            arch: ArchetypeName = (
                self.config.archetype
                if self.config.archetype is not None
                else ALL_ARCHETYPES[idx % len(ALL_ARCHETYPES)]
            )
            if self.config.archetype_kwargs.get("feed")=="demand01":
                from .feed import episode
                d=episode(idx,self.config.split)
                data=KVBeyondTaskData(idx=offset,name=d["id"],split=self.config.split,**d)
                tasks.append(KVBeyondTask(data,self.config.task))
                continue
            spec = generate_beyond_episode(
                archetype=arch,
                split=self.config.split,
                idx=idx,
                **dict(self.config.archetype_kwargs or {}),
            )
            data = KVBeyondTaskData(
                idx=offset,
                id=spec.task_id,
                name=spec.task_id,
                description=f"{spec.archetype} ({spec.split}, ~{spec.approx_total_tokens} tok)",
                prompt=spec.prompt,
                archetype=spec.archetype,
                split=spec.split,
                items=spec.items,
                query_turns=spec.query_turns,
                final_payload=spec.final_payload,
                expected=spec.expected,
                metadata=spec.metadata,
                approx_total_tokens=spec.approx_total_tokens,
            )
            tasks.append(KVBeyondTask(data, self.config.task))
        return tasks


__all__ = [
    "KVBeyondTask",
    "KVBeyondTaskConfig",
    "KVBeyondTaskData",
    "KVBeyondTaskset",
    "KVBeyondTasksetConfig",
]
