"""`kv-stream` verifiers v1 Taskset: Mode 1 KV-mandatory streaming tasks."""

from __future__ import annotations

from typing import Any, Literal

import verifiers.v1 as vf
from pydantic import Field, PositiveInt

from verifiers.v1.kv.metrics import extract_kv_telemetry
from verifiers.v1.tasksets.kv_stream.generator import (
    FamilyName,
    generate_stream_episode,
    score_answer,
)
from verifiers.v1.tasksets.kv_stream.toolset import (
    StreamState,
    StreamToolset,
    StreamToolsetConfig,
)


class KVStreamTaskData(vf.TaskData):
    family: str = "incident_warroom"
    archetype: str = "retention"
    split: str = "train"
    chunks: list[dict[str, Any]] = Field(default_factory=list)
    expected: dict[str, Any] = Field(default_factory=dict)
    approx_total_tokens: int = 0


class KVStreamTaskConfig(vf.TaskConfig):
    tools: StreamToolsetConfig = StreamToolsetConfig()
    partial_credit_weight: float = Field(default=0.0, ge=0.0, le=1.0)
    """Optional blend of field-fraction partial credit (default 0.0 = strict exact match)."""
    kv_efficiency_bonus_weight: float = Field(default=0.0, ge=0.0, le=0.5)
    """Strictly correctness-gated bonus (+w * kv_c_kv_savings) added ONLY when exact_match == 1.0."""


class KVStreamTask(vf.Task[KVStreamTaskData, StreamState, KVStreamTaskConfig]):
    @classmethod
    def toolsets(cls, config: KVStreamTaskConfig) -> list[vf.Toolset]:
        return [StreamToolset(config.tools)]

    @vf.reward(weight=1.0)
    async def accuracy(self, trace: vf.Trace) -> float:
        reply = str(trace.last_reply or "")
        exact, frac, _hits = score_answer(reply, self.data.expected)
        w = float(self.config.partial_credit_weight)
        base = (1.0 - w) * exact + w * frac
        eff_w = float(self.config.kv_efficiency_bonus_weight)
        if eff_w > 0.0 and exact >= 1.0:
            tel = extract_kv_telemetry(trace)
            return base + eff_w * tel["kv_c_kv_savings"]
        return base

    @vf.metric
    async def exact_match(self, trace: vf.Trace) -> float:
        exact, _frac, _hits = score_answer(str(trace.last_reply or ""), self.data.expected)
        return exact

    @vf.metric
    async def field_accuracy(self, trace: vf.Trace) -> float:
        _exact, frac, _hits = score_answer(str(trace.last_reply or ""), self.data.expected)
        return frac

    @vf.metric
    async def chunks_read_fraction(self, trace: vf.Trace) -> float:
        total = max(1, len(self.data.chunks))
        return float(trace.state.cursor) / float(total)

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
    async def kv_probe_calls(self, trace: vf.Trace) -> float:
        return extract_kv_telemetry(trace)["kv_probe_calls"]


class KVStreamTasksetConfig(vf.TasksetConfig):
    split: Literal["train", "eval"] = "train"
    num_tasks: PositiveInt = 60
    start_idx: int = 0
    family: FamilyName | None = None
    """Optional filter to a single family; None interleaves all 8 families evenly."""
    num_chunks: PositiveInt = 16
    target_chunk_chars: PositiveInt = 13500
    """Approx characters per chunk (~36k-40k tokens across 16 chunks)."""
    task: KVStreamTaskConfig = KVStreamTaskConfig()


class KVStreamTaskset(vf.Taskset[KVStreamTask, KVStreamTasksetConfig]):
    def load(self) -> list[KVStreamTask]:
        tasks: list[KVStreamTask] = []
        for offset in range(int(self.config.num_tasks)):
            idx = int(self.config.start_idx) + offset
            spec = generate_stream_episode(
                split=self.config.split,
                idx=idx,
                family=self.config.family,
                num_chunks=int(self.config.num_chunks),
                target_chunk_chars=int(self.config.target_chunk_chars),
            )
            data = KVStreamTaskData(
                idx=offset,
                id=spec.task_id,
                name=spec.task_id,
                description=f"{spec.archetype}/{spec.family} ({spec.split}, {len(spec.chunks)} chunks, ~{spec.approx_total_tokens} tok)",
                prompt=spec.prompt,
                family=spec.family,
                archetype=spec.archetype,
                split=spec.split,
                chunks=spec.chunks,
                expected=spec.expected,
                approx_total_tokens=spec.approx_total_tokens,
            )
            tasks.append(KVStreamTask(data, self.config.task))
        return tasks


__all__ = [
    "KVStreamTask",
    "KVStreamTaskConfig",
    "KVStreamTaskData",
    "KVStreamTaskset",
    "KVStreamTasksetConfig",
]
