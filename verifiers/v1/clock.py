"""Online critical-path virtual clock over a rollout's causal trace DAG.

Computes deterministic modeled elapsed time from token counts, prefix-tree
caching, hybrid tool latencies, and checkpoint freeze spans — matching
`prime-rl`'s offline modeled-latency scorer so training, evaluation, and
in-rollout time budgets observe the exact same clock.
"""

from __future__ import annotations

import asyncio
import inspect
import time
from collections.abc import Awaitable, Callable, Iterable, Mapping
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

from verifiers.v1.configs.clock import ModeledClockConfig
from verifiers.v1.types import AssistantMessage, ToolMessage
from verifiers.v1.utils.logging import get_logger

if TYPE_CHECKING:
    from verifiers.v1.trace import Checkpoint, ModelCall, Trace

logger = get_logger(__name__)

MODELED_TIME_INFO_KEY = "modeled_time"
TOOL_EVENTS_INFO_KEY = "tool_events"

ClockListener = Callable[[float, dict[str, Any]], Awaitable[Any] | Any]


def _merge_intervals(
    intervals: Iterable[tuple[float, float]],
) -> list[tuple[float, float]]:
    """Merge overlapping `[start, end]` intervals so freeze spans are never double-counted."""
    cleaned = sorted((s, e) for s, e in intervals if e > s)
    if not cleaned:
        return []
    merged = [cleaned[0]]
    for start, end in cleaned[1:]:
        prev_start, prev_end = merged[-1]
        if start <= prev_end:
            merged[-1] = (prev_start, max(prev_end, end))
        else:
            merged.append((start, end))
    return merged


def _checkpoint_freeze_overlap(
    start: float, end: float, checkpoints: Iterable[Checkpoint]
) -> float:
    """Total seconds inside `[start, end]` spent frozen during memory checkpoints."""
    if end <= start:
        return 0.0
    spans = [
        (cp.time.start, cp.time.end)
        for cp in checkpoints
        if cp.time is not None
        and cp.time.start is not None
        and cp.time.end is not None
        and cp.time.end > start
        and cp.time.start < end
    ]
    if not spans:
        return 0.0
    overlap = 0.0
    for s, e in _merge_intervals(spans):
        lo = max(start, s)
        hi = min(end, e)
        if hi > lo:
            overlap += hi - lo
    return overlap


def _tool_events_by_call_id(trace: Trace) -> dict[str, Mapping[str, Any]]:
    """Index harness-emitted `trace.info["tool_events"]` entries by `tool_call_id`."""
    raw = trace.info.get(TOOL_EVENTS_INFO_KEY)
    if not isinstance(raw, list):
        return {}
    indexed: dict[str, Mapping[str, Any]] = {}
    for entry in raw:
        if isinstance(entry, Mapping):
            call_id = entry.get("tool_call_id")
            if isinstance(call_id, str) and call_id:
                indexed[call_id] = entry
    return indexed


def _segment_tool_messages(
    trace: Trace, parent_node: int | None, child_node: int
) -> list[ToolMessage]:
    """Collect `ToolMessage`s along the prompt path `(parent_node, child_node)`."""
    nodes = trace.nodes
    if child_node < 0 or child_node >= len(nodes):
        return []
    messages: list[ToolMessage] = []
    cur = nodes[child_node].parent
    while cur is not None and cur != parent_node:
        if cur < 0 or cur >= len(nodes):
            break
        msg = nodes[cur].message
        if isinstance(msg, ToolMessage):
            messages.append(msg)
        cur = nodes[cur].parent
    messages.reverse()
    return messages


def _parent_tool_names(trace: Trace, parent_node: int | None) -> dict[str, str]:
    """Map `tool_call.id -> tool_call.name` from the structural parent's assistant message."""
    if parent_node is None or parent_node < 0 or parent_node >= len(trace.nodes):
        return {}
    msg = trace.nodes[parent_node].message
    if not isinstance(msg, AssistantMessage) or not msg.tool_calls:
        return {}
    return {tc.id: tc.name for tc in msg.tool_calls if tc.id and tc.name}


class VirtualClock:
    """Deterministic modeled virtual clock over a rollout's causal trace DAG.

    Maintains per-node modeled end times and prefix token counts as calls commit
    in `InterceptionServer.record_call`, and supports exact full replay via
    `replay(trace)` (used on checkpoint restore or offline scoring).
    """

    def __init__(
        self,
        config: ModeledClockConfig,
        *,
        start_epoch: float | None = None,
    ) -> None:
        self.config = config
        self.start_epoch = config.start_epoch(
            time.time() if start_epoch is None else start_epoch
        )
        self._listeners: list[ClockListener] = []
        self._reset_state()

    def _reset_state(self) -> None:
        self.elapsed_seconds: float = 0.0
        self.model_seconds: float = 0.0
        self.tool_seconds: float = 0.0
        self.observed_calls: int = 0
        self.last_model_latency: float = 0.0
        # Map trace node index -> (modeled_end_s, prefix_total_tokens, wall_end_s)
        self._node_state: dict[int, tuple[float, int, float | None]] = {}
        # Map background job_id -> modeled ready time (seconds since rollout start)
        self._job_ready_at: dict[str, float] = {}
        # Track last prefix tokens for direct `record_model_turn` usage
        self._direct_prev_total_tokens: int = 0

    @property
    def max_seconds(self) -> float | None:
        return self.config.max_seconds

    @property
    def remaining_seconds(self) -> float | None:
        if self.config.max_seconds is None:
            return None
        return max(0.0, self.config.max_seconds - self.elapsed_seconds)

    @property
    def exceeded(self) -> bool:
        return (
            self.config.max_seconds is not None
            and self.elapsed_seconds >= self.config.max_seconds
        )

    def now_epoch(self) -> float:
        """Current virtual Unix epoch timestamp in seconds."""
        return self.start_epoch + self.elapsed_seconds

    def now(self) -> datetime:
        """Current virtual UTC datetime."""
        return datetime.fromtimestamp(self.now_epoch(), tz=UTC)

    def register_listener(self, listener: ClockListener) -> None:
        """Register a sync or async callback invoked as `listener(now_epoch, snapshot)`."""
        self._listeners.append(listener)

    def snapshot(self) -> dict[str, Any]:
        """Serializable clock snapshot stored under `trace.info["modeled_time"]`
        and returned by `GET /clock`."""
        remaining = self.remaining_seconds
        return {
            "elapsed_seconds": round(self.elapsed_seconds, 6),
            "remaining_seconds": round(remaining, 6) if remaining is not None else None,
            "max_seconds": self.config.max_seconds,
            "start_epoch": self.start_epoch,
            "now_epoch": self.now_epoch(),
            "now_iso": self.now().isoformat(),
            "model_seconds": round(self.model_seconds, 6),
            "tool_seconds": round(self.tool_seconds, 6),
            "calls": self.observed_calls,
            "exceeded": self.exceeded,
        }

    def advance(self, seconds: float, *, kind: str = "tool") -> float:
        """Directly advance virtual time by `seconds` (non-negative)."""
        delta = max(0.0, float(seconds))
        self.elapsed_seconds += delta
        if kind == "model":
            self.model_seconds += delta
        else:
            self.tool_seconds += delta
        return self.elapsed_seconds

    def record_model_turn(
        self,
        *,
        prompt_tokens: int,
        completion_tokens: int,
        model: str | None = None,
        cached_tokens: int | None = None,
    ) -> float:
        """Directly advance virtual time for one sequential model call (harness helper)."""
        if cached_tokens is None:
            cached = min(max(0, prompt_tokens), self._direct_prev_total_tokens)
        else:
            cached = max(0, min(prompt_tokens, cached_tokens))
        uncached = max(0, prompt_tokens - cached)
        model_cfg = self.config.resolve_model(model)
        latency = model_cfg.latency(
            uncached_input_tokens=uncached,
            cached_input_tokens=cached,
            output_tokens=max(0, completion_tokens),
        )
        self._direct_prev_total_tokens = max(0, prompt_tokens) + max(
            0, completion_tokens
        )
        self.observed_calls += 1
        self.elapsed_seconds += latency
        self.model_seconds += latency
        return latency

    def _resolve_tool_latency(
        self,
        kind: str | None,
        event: Mapping[str, Any] | None,
    ) -> float | None:
        if event is not None:
            explicit = event.get("latency_s")
            if isinstance(explicit, (int, float)) and explicit >= 0:
                return float(explicit)
            ev_kind = event.get("kind")
            if isinstance(ev_kind, str) and ev_kind:
                kind = ev_kind
        if kind and kind in self.config.tools.latencies:
            return self.config.tools.latencies[kind]
        if self.config.tools.default_latency_seconds is not None:
            return self.config.tools.default_latency_seconds
        return None

    def _structural_parent(self, trace: Trace, node_idx: int) -> int | None:
        """Nearest ancestor of `node_idx` that has an observed model call."""
        nodes = trace.nodes
        if node_idx < 0 or node_idx >= len(nodes):
            return None
        cur = nodes[node_idx].parent
        while cur is not None:
            if cur in self._node_state:
                return cur
            if cur < 0 or cur >= len(nodes):
                break
            cur = nodes[cur].parent
        return None

    def _semantic_ready_time(
        self, trace: Trace, parent_node: int | None, child_node: int
    ) -> float:
        """Latest modeled end time across `semantic_parents` on `child_node` and its segment.

        Handles ACP compaction (fresh physical root linked to pre-compaction turn),
        `subagent_spawn` (subagent starting after spawner turn), and `subagent_return`
        (parent turn joining after subagent completion).
        """
        nodes = trace.nodes
        if child_node < 0 or child_node >= len(nodes):
            return 0.0
        ready = 0.0
        cur: int | None = child_node
        while cur is not None and cur != parent_node:
            if cur < 0 or cur >= len(nodes):
                break
            for link in nodes[cur].semantic_parents:
                target = link.node
                call_node = (
                    target
                    if target in self._node_state
                    else self._structural_parent(trace, target)
                )
                if call_node is not None and call_node in self._node_state:
                    ready = max(ready, self._node_state[call_node][0])
            cur = nodes[cur].parent
        return ready

    def observe_call(self, trace: Trace, call: ModelCall) -> dict[str, Any]:
        """Incorporate one `ModelCall` into the critical-path clock and stamp `trace.info`.

        Safe to call on every `InterceptionServer.record_call` commit. Returns
        the updated clock snapshot.
        """
        prompt_tokens = call.usage.prompt_tokens if call.usage is not None else 0
        completion_tokens = (
            call.usage.completion_tokens if call.usage is not None else 0
        )
        model_cfg = self.config.resolve_model(call.model)
        events_by_id = _tool_events_by_call_id(trace)

        parent_node = (
            self._structural_parent(trace, call.node) if call.node is not None else None
        )

        if parent_node is not None:
            parent_end, prev_total_tokens, parent_wall_end = self._node_state[
                parent_node
            ]
        else:
            parent_end = 0.0
            prev_total_tokens = 0
            parent_wall_end = None

        # Deterministic prefix-tree caching (immune to cluster KV-cache eviction noise).
        cached_tokens = min(max(0, prompt_tokens), prev_total_tokens)
        uncached_tokens = max(0, prompt_tokens - cached_tokens)
        model_latency = model_cfg.latency(
            uncached_input_tokens=uncached_tokens,
            cached_input_tokens=cached_tokens,
            output_tokens=max(0, completion_tokens),
        )

        tool_gap = 0.0
        awaited_ready = 0.0
        if call.node is not None and parent_node is not None:
            tool_msgs = _segment_tool_messages(trace, parent_node, call.node)
            parent_names = _parent_tool_names(trace, parent_node)

            resolved: list[float] = []
            all_modeled = len(tool_msgs) > 0
            for tm in tool_msgs:
                ev = events_by_id.get(tm.tool_call_id)
                kind = tm.name or parent_names.get(tm.tool_call_id)
                if ev is not None:
                    job_id = ev.get("job_id")
                    job_dur = ev.get("job_duration_s")
                    if (
                        isinstance(job_id, str)
                        and job_id
                        and isinstance(job_dur, (int, float))
                        and job_dur >= 0
                    ):
                        self._job_ready_at[job_id] = max(
                            self._job_ready_at.get(job_id, 0.0),
                            parent_end + float(job_dur),
                        )
                    awaits_id = ev.get("awaits_job_id")
                    if isinstance(awaits_id, str) and awaits_id in self._job_ready_at:
                        awaited_ready = max(
                            awaited_ready, self._job_ready_at[awaits_id]
                        )

                lat = self._resolve_tool_latency(kind, ev)
                if lat is None:
                    all_modeled = False
                else:
                    resolved.append(lat)

            if all_modeled and resolved:
                tool_gap = max(resolved)
            elif (
                parent_wall_end is not None
                and call.time is not None
                and call.time.start is not None
            ):
                raw_gap = max(0.0, call.time.start - parent_wall_end)
                freeze = _checkpoint_freeze_overlap(
                    parent_wall_end, call.time.start, trace.checkpoints
                )
                adjusted = max(0.0, raw_gap - freeze)
                cap = self.config.tools.max_actual_gap_seconds
                tool_gap = min(adjusted, cap) if cap is not None else adjusted

        if call.node is not None:
            semantic_ready = self._semantic_ready_time(trace, parent_node, call.node)
            turn_start = max(parent_end + tool_gap, awaited_ready, semantic_ready)
            turn_end = turn_start + model_latency
            wall_end = call.time.end if call.time is not None else None
            self._node_state[call.node] = (
                turn_end,
                max(0, prompt_tokens) + max(0, completion_tokens),
                wall_end,
            )
            effective_tool_delta = max(
                0.0, turn_start - max(parent_end, semantic_ready)
            )
        else:
            # Node-less call (e.g. provider error before committing a turn): advance
            # monotonically from the current critical-path frontier.
            turn_start = self.elapsed_seconds
            turn_end = turn_start + model_latency
            effective_tool_delta = 0.0

        self.observed_calls += 1
        self.last_model_latency = model_latency
        self.model_seconds += model_latency
        self.tool_seconds += effective_tool_delta
        self.elapsed_seconds = max(self.elapsed_seconds, turn_end)

        snap = self.snapshot()
        trace.info[MODELED_TIME_INFO_KEY] = snap
        return snap

    def replay(self, trace: Trace) -> dict[str, Any]:
        """Recompute the virtual clock deterministically from `trace.calls`."""
        self._reset_state()
        for call in trace.calls:
            self.observe_call(trace, call)
        snap = self.snapshot()
        trace.info[MODELED_TIME_INFO_KEY] = snap
        return snap

    async def notify_listeners(self) -> None:
        """Invoke all registered listeners with `(now_epoch, snapshot)`."""
        if not self._listeners:
            return
        epoch = self.now_epoch()
        snap = self.snapshot()
        for listener in list(self._listeners):
            try:
                result = listener(epoch, snap)
                if inspect.isawaitable(result):
                    await result
            except Exception:
                logger.warning("VirtualClock listener failed", exc_info=True)

    def schedule_listeners(self) -> None:
        """Fire listeners from synchronous contexts (e.g. `record_call`)."""
        if not self._listeners:
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            epoch = self.now_epoch()
            snap = self.snapshot()
            for listener in list(self._listeners):
                try:
                    result = listener(epoch, snap)
                    if inspect.isawaitable(result) and inspect.iscoroutine(result):
                        result.close()
                except Exception:
                    logger.warning("VirtualClock listener failed", exc_info=True)
            return
        loop.create_task(self.notify_listeners())
