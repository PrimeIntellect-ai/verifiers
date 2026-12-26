"""`kv-stream` verifiers v1 Taskset: Mode 1 KV-mandatory streaming tasks."""

from __future__ import annotations

from typing import Any, Literal

import verifiers.v1 as vf
from pydantic import Field, PositiveInt

from verifiers.v1.kv.metrics import efficiency_credit, extract_kv_telemetry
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
    """Strictly correctness-gated bonus (fixed-reference absolute cost credit) added ONLY when exact_match == 1.0."""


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
        if eff_w > 0.0 and exact >= 1.0 and trace.stop_condition == "agent_completed" and not trace.is_truncated:
            tel = extract_kv_telemetry(trace)
            return base + eff_w * efficiency_credit(trace, tel)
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
            import random
            rng=random.Random(f'v9-stream-{idx}')
            spec = generate_stream_episode(
                split=self.config.split,
                idx=idx,
                family=self.config.family,
                num_chunks=16 if idx%32<24 else rng.choice([16,17,18]),
                target_chunk_chars=rng.choice([7000,9000,11500,13500]),
            )
            pages=[]
            for ch in spec.chunks:
                body=ch["body"]
                pieces=[body]
                if idx%32>=24 and rng.random()<.4 and len(body)>4000:
                    cut=body.find("\n",rng.randint(len(body)//4,len(body)*2//3))
                    if 0<cut<len(body)-500: pieces=[body[:cut+1],body[cut+1:]]
                assert "".join(pieces)==body
                pages.extend({**ch,"body":piece} for piece in pieces)
            data = KVStreamTaskData(
                idx=offset,
                id=spec.task_id,
                name=spec.task_id,
                description=f"{spec.archetype}/{spec.family} ({spec.split}, {len(spec.chunks)} chunks, ~{spec.approx_total_tokens} tok)",
                prompt=spec.prompt+("\nA logical chunk can span multiple variable-size pages. Each stream_next_chunk call returns one page. Read through the final page before answering. Use stream_status to check remaining pages." if len(pages)>len(spec.chunks) else ""),
                family=spec.family,
                archetype=spec.archetype,
                split=spec.split,
                chunks=pages,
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
