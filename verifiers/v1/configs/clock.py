"""Modeled virtual-clock configuration for deterministic RL and eval timing.

Aligns with `prime-rl`'s modeled latency pricing schema (`ModelPricingConfig` /
`ToolPricingConfig`), separating model throughput latency (overhead + uncached
input + cached input + output tokens/sec) from tool execution latency (hybrid
modeled latency per tool kind vs. checkpoint-freeze-adjusted wall-clock gap).
"""

from datetime import UTC, datetime

from pydantic import Field, PositiveFloat, field_validator
from pydantic_config import BaseConfig


class ModelClockConfig(BaseConfig):
    """Throughput and fixed-overhead parameters for modeling LLM turn latency.

    All rates are tokens per second; leaving a rate unset (`None`) contributes
    zero seconds for that component.
    """

    overhead_seconds: float = Field(default=0.0, ge=0.0)
    """Fixed per-request latency (TTFT / network / scheduling floor) in seconds."""
    input_tokens_per_second: float | None = Field(default=None, gt=0.0)
    """Prefill throughput for uncached prompt tokens (tokens / second)."""
    cached_input_tokens_per_second: float | None = Field(default=None, gt=0.0)
    """Prefill throughput for cached prompt tokens (falls back to `input_tokens_per_second`)."""
    output_tokens_per_second: float | None = Field(default=None, gt=0.0)
    """Decode throughput for completion tokens (tokens / second)."""

    def latency(
        self,
        *,
        uncached_input_tokens: int,
        cached_input_tokens: int = 0,
        output_tokens: int = 0,
    ) -> float:
        """Compute modeled turn latency in seconds for one model call."""
        total = self.overhead_seconds
        if self.input_tokens_per_second is not None and uncached_input_tokens > 0:
            total += uncached_input_tokens / self.input_tokens_per_second
        if cached_input_tokens > 0:
            cached_rate = (
                self.cached_input_tokens_per_second
                if self.cached_input_tokens_per_second is not None
                else self.input_tokens_per_second
            )
            if cached_rate is not None:
                total += cached_input_tokens / cached_rate
        if self.output_tokens_per_second is not None and output_tokens > 0:
            total += output_tokens / self.output_tokens_per_second
        return total


class ToolClockConfig(BaseConfig):
    """Hybrid tool-execution latency configuration.

    When every blocking tool in a turn resolves to a modeled latency (from a
    `ToolEvent.latency_s`, `latencies[kind]`, or `default_latency_seconds`), the
    turn's tool gap is `max(resolved_latencies)`. Otherwise, the clock falls back
    to the checkpoint-freeze-adjusted actual wall gap between consecutive calls,
    capped at `max_actual_gap_seconds` when set.
    """

    default_latency_seconds: float | None = Field(default=None, ge=0.0)
    """Fallback modeled latency for any tool kind not listed in `latencies`."""
    max_actual_gap_seconds: float | None = Field(default=None, ge=0.0)
    """Upper bound on actual wall-clock gaps when falling back to measured time."""
    latencies: dict[str, float] = Field(default_factory=dict)
    """Per-tool-name (or `ToolEvent.kind`) modeled latency in seconds."""

    @field_validator("latencies")
    @classmethod
    def _validate_non_negative_latencies(
        cls, value: dict[str, float]
    ) -> dict[str, float]:
        for name, seconds in value.items():
            if seconds < 0:
                raise ValueError(
                    f"tool latency for {name!r} must be >= 0, got {seconds}"
                )
        return value


class ModeledClockConfig(BaseConfig):
    """Rollout virtual-clock configuration (deterministic modeled time).

    When configured on `AgentConfig.clock`, every rollout maintains an online
    critical-path `VirtualClock` over the trace DAG, exposes it via `GET /clock`
    on the interception server, records its snapshot under
    `trace.info["modeled_time"]`, and optionally caps rollouts via `max_seconds`
    (`stop_condition="max_modeled_time"`).
    """

    model: ModelClockConfig = Field(default_factory=ModelClockConfig)
    """Default model latency parameters."""
    model_overrides: dict[str, ModelClockConfig] = Field(default_factory=dict)
    """Per-model latency overrides (exact, case-insensitive, or longest-prefix match)."""
    tools: ToolClockConfig = Field(default_factory=ToolClockConfig)
    """Tool execution latency parameters."""
    start_at: datetime | float | None = None
    """Virtual epoch start (`datetime` or Unix epoch seconds). Defaults to rollout start."""
    max_seconds: PositiveFloat | None = None
    """Hard modeled-time budget in seconds (`RolloutLimits.max_modeled_time`)."""
    sync_runtime_clock: bool = False
    """If True, call `Runtime.sync_clock(epoch_seconds)` whenever virtual time advances."""
    max_clock_skew_seconds: float | None = Field(default=None, ge=0.0)
    """Optional safety bound (seconds from real UTC) applied when syncing the guest OS clock.

    Useful when sandbox code talks to clock-skew-sensitive external services (TLS,
    AWS SigV4, OAuth/JWTs). Leaves `VirtualClock` itself unclamped and exact.
    """
    freeze_background_jobs: bool = False
    """If True, freeze sandbox execution while an LLM request exceeds its modeled
    latency budget, and resume on completion. On Prime microVMs, prefers hypervisor
    VM `hold()`/`release()` (stopping processes and guest clocks cleanly) and falls
    back to in-guest cgroup v2 / SIGSTOP freezing when hold is unavailable (404/409)."""
    catch_up_background_jobs: bool = True
    """When `freeze_background_jobs=True` and background jobs are running, let them
    run up to the turn's exact modeled latency `T_mod` before returning the LLM reply
    (exiting early if all background jobs finish)."""

    def clamp_sync_epoch(self, epoch_seconds: float, *, real_now: float) -> float:
        """Clamp `epoch_seconds` within `±max_clock_skew_seconds` of `real_now` when set."""
        if self.max_clock_skew_seconds is None:
            return epoch_seconds
        lo = real_now - self.max_clock_skew_seconds
        hi = real_now + self.max_clock_skew_seconds
        return min(max(epoch_seconds, lo), hi)

    def resolve_model(self, model_name: str | None) -> ModelClockConfig:
        """Resolve latency parameters for `model_name` using overrides when present."""
        if not model_name or not self.model_overrides:
            return self.model
        if model_name in self.model_overrides:
            return self.model_overrides[model_name]
        lowered = model_name.lower()
        for key, cfg in self.model_overrides.items():
            if key.lower() == lowered:
                return cfg
        best_cfg: ModelClockConfig | None = None
        best_len = -1
        for key, cfg in self.model_overrides.items():
            key_lower = key.lower()
            if lowered.startswith(key_lower) and len(key_lower) > best_len:
                best_cfg = cfg
                best_len = len(key_lower)
        return best_cfg if best_cfg is not None else self.model

    def start_epoch(self, fallback: float) -> float:
        """Return the virtual clock's starting Unix epoch timestamp in seconds."""
        if self.start_at is None:
            return fallback
        if isinstance(self.start_at, datetime):
            dt = self.start_at
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=UTC)
            return dt.timestamp()
        return float(self.start_at)
