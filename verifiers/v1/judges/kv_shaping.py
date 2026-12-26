"""Final correctness-gated absolute KV cost bonus and compaction penalty."""

from __future__ import annotations

from pydantic import Field

from verifiers.v1.configs.harness import ID
from verifiers.v1.configs.judge import JudgeConfig
from verifiers.v1.judge import Judge
from verifiers.v1.kv.metrics import efficiency_credit, extract_kv_telemetry
from verifiers.v1.task import TaskData
from verifiers.v1.trace import Trace


class KVShapingJudgeConfig(JudgeConfig):
    id: ID = "kv-shaping"
    name: str = "kv_shaping"
    weight: float = 1.0
    model: str = "deterministic/kv-shaping"

    c_kv_bonus_weight: float = Field(default=0.28, ge=0.0, le=1.0)
    """Correctness-gated reward bonus multiplier on `kv_c_kv_savings` (0 compactions only)."""
    compaction_penalty: float = Field(default=0.20, ge=0.0, le=0.5)
    """Penalty per emergency compaction event on solved trajectories."""
    max_compaction_penalty: float = Field(default=0.35, ge=0.0, le=0.5)
    """Cap on total compaction penalty so solved+compacted strictly beats unsolved."""
    min_correct_reward: float = Field(default=0.5, ge=0.0, le=1.0)
    """Minimum primary task reward required before any KV bonus/penalty applies."""
    min_evicted_tokens: int = Field(default=512, ge=0)
    """Legacy config field. Absolute cost credit has no eviction threshold."""
    scale_by_base_reward: bool = True
    """Multiply shaping delta by `min(1.0, base_reward)` for continuous scorers (e.g. Oolong)."""
    record_telemetry_metrics: bool = True
    """Record exact DAG-aware KV telemetry keys onto `trace.metrics` for W&B logging."""


class KVShapingJudge(Judge[float, KVShapingJudgeConfig]):
    async def score(self, task: TaskData, trace: Trace) -> float:
        telemetry = extract_kv_telemetry(trace)
        if self.config.record_telemetry_metrics:
            trace.record_metrics(telemetry)

        # `trace.reward` already sums the task's `@vf.reward`s (Task.score runs judges after rewards).
        # Exclude our own reward key if pre-seeded/re-scored.
        base_reward = sum(
            r.value
            for k, r in trace.rewards.items()
            if r is not None and k != self.reward_name
        )
        if base_reward < self.config.min_correct_reward:
            return 0.0

        scale = min(1.0, max(0.0, base_reward)) if self.config.scale_by_base_reward else 1.0
        compactions = int(round(telemetry.get("kv_compactions", 0.0)))
        if compactions > 0:
            pen = min(
                self.config.max_compaction_penalty,
                self.config.compaction_penalty * float(compactions),
            )
            return -scale * pen

        if base_reward < 1.0 or "num_compactions" not in trace.metrics:
            return 0.0
        return self.config.c_kv_bonus_weight * efficiency_credit(trace, telemetry)


__all__ = ["KVShapingJudge", "KVShapingJudgeConfig"]
