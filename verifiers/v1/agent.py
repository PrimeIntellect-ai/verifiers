"""The Agent: a reusable (harness x model x runtime) value with one executable
arrow — `agent.run(task) -> Trace`; `runtime=` borrows a live box,
`provision(task)` hands you one. `agent.interaction(task)` holds the rollout open
turn-by-turn, with the caller as the run's user — one `turn()` per harness segment;
who computes the turns is control flow, not a framework concept.
Inject a live `Interception` to share servers across agents (a pool belongs to
what spans agents, never to one agent); an entered agent (`async with`) owns one
server; un-entered, each run brings its own."""

import asyncio
import hashlib
import json
import logging
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable, Coroutine, Mapping
from contextlib import asynccontextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass, field
from functools import partial
from typing import Any, Generic, Literal, Self, cast
from weakref import WeakValueDictionary

from typing_extensions import TypeVar

from verifiers.v1.clients import (
    EvalClientConfig,
    ModelContext,
    ModelRoute,
)
from verifiers.v1.configs.agent import (
    AgentConfig,
    RolloutCheckpointConfig,
    TimeoutConfig,
    agent_config_fields,
    resolve_agent,
)
from verifiers.v1.configs.runtime import NetworkPolicyConfig
from verifiers.v1.dialects import parse_message
from verifiers.v1.errors import RolloutError, TaskError, boundary
from verifiers.v1.harness import Harness
from verifiers.v1.interception import Interception, InterceptionServer
from verifiers.v1.mcp import SharedToolServer
from verifiers.v1.restore import (
    CallKey,
    EpisodeCalls,
    ReplayDiverged,
    open_restore,
    unsaveable,
)
from verifiers.v1.rollout import Rollout, RolloutTimeouts
from verifiers.v1.runtimes import (
    Runtime,
    RuntimeConfig,
    Snapshot,
    backend_cls,
    provision_backend,
    runtime_is_local,
)
from verifiers.v1.session import RolloutLimits
from verifiers.v1.task import Task
from verifiers.v1.trace import Checkpoint, Error, Trace
from verifiers.v1.types import (
    AssistantMessage,
    Messages,
    ToolMessage,
    UserMessage,
)
from verifiers.v1.utils.aio import run_shielded
from verifiers.v1.utils.artifacts import validate_artifact_mounts
from verifiers.v1.utils.compile import (
    resolve_runtime_config,
    validate_pairing,
)
from verifiers.v1.utils.decorators import invoke
from verifiers.v1.utils.format import format_time
from verifiers.v1.utils.logging import (
    clip,
    get_logger,
    scope,
    short_id,
)
from verifiers.v1.utils.retries import RetryState, backoff

__all__ = ["Agent", "AgentConfig", "Agents", "TimeoutConfig", "make_agent"]

logger = get_logger(__name__)

# (harness id, runtime type) pairs already warned that they take no checkpoints.
_checkpointing_warned: set[tuple[str, str]] = set()

# Only nested runs in this scoring attempt participate in its rollback.
_scoring_runs: ContextVar[list[tuple["_EpisodeAgent", Trace]] | None] = ContextVar(
    "scoring_runs", default=None
)
# The episode call whose scoring runs now, for the calls it makes.
_scoring_call: ContextVar[CallKey | None] = ContextVar("scoring_call", default=None)


def resolve_rollout_timeouts(timeout: TimeoutConfig, task: Task) -> RolloutTimeouts:
    """Apply an agent's stage-timeout precedence to one task."""
    return RolloutTimeouts(
        setup=timeout.setup if timeout.setup is not None else task.data.timeout.setup,
        agent=(
            timeout.rollout if timeout.rollout is not None else task.data.timeout.agent
        ),
        finalize=(
            timeout.finalize
            if timeout.finalize is not None
            else task.data.timeout.finalize
        ),
        scoring=(
            timeout.scoring
            if timeout.scoring is not None
            else task.data.timeout.scoring
        ),
    )


def _check_artifact_runtime(runtime_config: RuntimeConfig) -> None:
    """Artifact collection reads the task's paths out of the box, so the box needs a
    filesystem of its own."""
    if not backend_cls(runtime_config).SUPPORTS_TASK_IMAGES:
        raise TypeError(
            "artifact collection requires a runtime with its own filesystem; the "
            f"{runtime_config.type} runtime cannot run images"
        )


def _check_borrowed_placement(
    task: Task, runtime: Runtime, base_config: RuntimeConfig
) -> None:
    """A borrowed box is never re-provisioned, so a task's placement fields can't
    be honored. Reject requirements that cannot be applied to the running box; an
    image mismatch on a container only warns, since sharing its world is the point."""
    validate_artifact_mounts(runtime.config, (a.source for a in task.data.artifacts))
    task_policy = task.data.network.network_restricted
    base_policy = base_config if isinstance(base_config, NetworkPolicyConfig) else None
    if task_policy or (base_policy is not None and base_policy.network_restricted):
        config = runtime.config
        if not isinstance(config, NetworkPolicyConfig):
            raise ValueError(
                f"task {task.data.idx!r} requires a framework-aware network policy, "
                f"but borrowed runtime {runtime.name!r} does not support one; use "
                "agent.provision(task)"
            )
        if base_policy is not None and type(config) is not type(base_policy):
            raise ValueError(
                f"the configured {base_policy.type} network policy cannot be applied "
                f"to borrowed {config.type} runtime {runtime.name!r}; use "
                "agent.provision(task)"
            )
        policy_base = base_policy or config.model_copy(
            update={"allow": ["*"], "block": []}
        )
        expected = resolve_runtime_config(policy_base, task)
        assert isinstance(expected, NetworkPolicyConfig)
        # Do not inherit extra destinations from a box provisioned for another task.
        if set(config.allow) != set(expected.allow) or set(config.block) != set(
            expected.block
        ):
            raise ValueError(
                f"task {task.data.idx!r} requires allow={expected.allow!r} and "
                f"block={expected.block!r}, but borrowed runtime {runtime.name!r} "
                f"has allow={config.allow!r} and block={config.block!r}; use "
                "agent.provision(task)"
            )
    if task.data.image is None:
        return
    if not runtime.backend.SUPPORTS_TASK_IMAGES:
        raise TypeError(
            f"task {task.data.idx!r} requires image {task.data.image!r}, but the "
            f"borrowed {runtime.type} runtime cannot run images; borrow a container "
            "box (e.g. agent.provision(task)) or drop the task's image"
        )
    box_image = getattr(runtime.config, "image", None)
    if box_image != task.data.image:
        logger.warning(
            "Running task %s in borrowed box %s on its image - the task requires %s "
            "but the box runs %s, and a borrowed box is never re-provisioned",
            task.data.idx,
            runtime.name,
            task.data.image,
            box_image,
        )


@dataclass(frozen=True)
class Segment:
    """One harness segment's agent/tool output, as `Interaction.turn` returns it.

    `messages` carries every model-sampled assistant message and intervening tool
    result produced by the segment, in order. `root_reply` identifies the root
    agent's response when the trace also contains descendant branches.
    `terminated` marks the exchange over — the run ended (a
    limit, a `@stop`, or the harness finishing) instead of producing another
    segment; a terminated `Segment` carries no messages (the last real segment was
    already delivered), and the interaction's `trace` holds the full exchange.
    """

    messages: Messages
    root_reply: str | None = None
    terminated: bool = False

    @property
    def last_reply(self) -> str:
        """The root agent's response, falling back to the final assistant message."""
        if self.root_reply is not None:
            return self.root_reply.strip()
        for message in reversed(self.messages):
            if isinstance(message, AssistantMessage):
                return (message.content or "").strip()
        return ""


def _as_messages(message: str | Messages) -> Messages:
    if isinstance(message, str):
        return [UserMessage(content=message)]
    # A turn's messages may arrive typed or as wire dicts (env code naturally
    # writes `{"role": "user", ...}`); the trace speaks typed, so normalize.
    return [parse_message(m) if isinstance(m, dict) else m for m in message]


@dataclass
class _PendingMessage:
    text: str
    message_id: str | None
    receipt: dict | None = None
    error: BaseException | None = None
    done: asyncio.Event = field(default_factory=asyncio.Event)


class AgentRun:
    """One execution scheduled by Agent.start(), including its retry attempts."""

    def __init__(self, execute: Callable[[Self], Coroutine[Any, Any, Trace]]) -> None:
        self._active: Rollout | None = None
        self._taken: dict[str, tuple[str, dict]] = {}
        self._lock = asyncio.Lock()
        self._deliveries: set[asyncio.Task[dict]] = set()
        self._task = asyncio.create_task(execute(self))

    async def wait(self) -> Trace:
        """Wait for the final trace. Cancelling this wait also cancels the run."""
        return await self._task

    async def steer(self, message: str, *, message_id: str | None = None) -> dict:
        """Send input to the current attempt. Accepted receipts identify the attempt."""
        if not isinstance(message, str) or not message.strip():
            raise ValueError("delivery requires a nonempty user message")
        # Capture the attempt before waiting for other deliveries.
        delivery = asyncio.create_task(self._deliver(self._active, message, message_id))
        self._deliveries.add(delivery)
        delivery.add_done_callback(self._delivery_done)
        return dict(await asyncio.shield(delivery))

    def _delivery_done(self, delivery: asyncio.Task[dict]) -> None:
        self._deliveries.discard(delivery)
        if not delivery.cancelled():
            delivery.exception()  # The caller may have cancelled its wait for this receipt.

    async def _deliver(
        self, run: Rollout | None, message: str, message_id: str | None
    ) -> dict:
        async with self._lock:
            if message_id is not None and message_id in self._taken:
                previous, receipt = self._taken[message_id]
                if previous != message:
                    raise ValueError(
                        "steering message ID reused with different content"
                    )
                return receipt
            if run is None or run is not self._active:
                return {"outcome": "promptRequired", "reason": "noRunningTurn"}
            try:
                receipt = await run.steer(message, message_id=message_id)
            except NotImplementedError:
                raise
            except RuntimeError:
                if run.closed or not run.ok:
                    return {"outcome": "promptRequired", "reason": "noRunningTurn"}
                raise
            if receipt.get("outcome") == "injected":
                receipt = {**receipt, "attempt": run.trace.attempt}
                if message_id is not None:
                    self._taken[message_id] = (message, receipt)
            return receipt


def _messages_digest(messages: Messages | None) -> str | None:
    if messages is None:
        return None
    payload = json.dumps(
        [m.model_dump(mode="json") for m in messages],
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode()).hexdigest()


def _segment_from_nodes(
    trace: Trace,
    nodes_before: int,
    nodes_after: int | None,
    root_reply: str | None,
) -> Segment:
    segment_messages: Messages = []
    saw_assistant = False
    for node in trace.nodes[nodes_before:nodes_after]:
        if node.sampled:
            segment_messages.append(node.message)
            saw_assistant = True
        elif saw_assistant and isinstance(node.message, ToolMessage):
            segment_messages.append(node.message)
    return Segment(messages=segment_messages, root_reply=root_reply)


def _record_snapshots(
    run: "Rollout", snapshots: dict[str, Snapshot], deleted: set[str]
) -> None:
    """Add the snapshots `run` took that its agent deletes to `snapshots`, and the ones
    already deleted to `deleted`. An owner's snapshots (`save_all`) are the owner's to
    delete."""
    checkpoints = run.trace.checkpoints
    snapshots.update((s.id, s) for s in run.rewound_snapshots)
    snapshots.update(
        (s.id, s) for c in checkpoints if not c.pinned for s in c.snapshots.values()
    )
    for c in checkpoints:
        if c.pinned:
            for s in c.snapshots.values():
                snapshots.pop(s.id, None)
    deleted.update(run.deleted_snapshots)


class Interaction:
    """An agent's rollout, held open turn-by-turn: the caller IS the run's user.

    `agent.interaction(task)` opens the rollout; `await interaction.turn("...")`
    sends one user turn and runs ONE harness segment — the
    program, resumed onto the conversation, until it yields — returning the
    resulting `Segment`. A prompt-less (or masked) task is opened by the first
    `turn(message)`; a prompted task speaks first — a bare `turn()` takes its
    opening reply. Turns are serialized; `steer(..., wake=True)` can run a
    background turn when idle. `interaction.trace` is live from
    the moment the interaction exists: watch tokens and turns mid-exchange, read
    rewards after close. Leaving the `interaction()` context closes the exchange
    as `user_closed` and finishes the rollout — hooks and scoring included."""

    def __init__(
        self,
        run: "Rollout",
        gate: asyncio.Semaphore | None = None,
        *,
        replay: dict[str, Any] | None = None,
        on_diverged: Callable[[str], None] | None = None,
    ) -> None:
        self._run = run
        self._gate = gate
        self._on_diverged = on_diverged
        self._diverged = False
        self._over = False  # a terminated segment was already delivered
        self._started = False  # a segment has run (the exchange is under way)
        self._replay_segments: list[dict[str, Any]] = (
            list(replay.get("segments", [])) if replay else []
        )
        self._replay_active: dict[str, Any] | None = (
            dict(replay["active"])
            if replay and replay.get("active") is not None
            else None
        )
        self._replay_index = 0
        if (
            replay is not None
            and not self._replay_segments
            and self._replay_active is None
        ):
            self._run.finish_replay()
        self._lock = asyncio.Lock()
        self._steering_locks: WeakValueDictionary[str, asyncio.Lock] = (
            WeakValueDictionary()
        )
        self._steering_receipts: dict[str, tuple[str, dict]] = {}
        self._steering_tasks: dict[object, tuple[str, asyncio.Task[dict]]] = {}
        self._pending_messages: list[_PendingMessage] = []
        self._pending_by_id: dict[str, _PendingMessage] = {}
        self._message_drain: asyncio.Task[None] | None = None
        self._closing = False

    @property
    def trace(self) -> Trace:
        return self._run.trace

    async def send(
        self,
        message: str,
        *,
        mode: Literal["steer", "queue"] = "steer",
        message_id: str | None = None,
    ) -> dict:
        """Deliver a user message to this open interaction.

        ``steer`` delivers at the harness's next safe point during active work.
        ``queue`` waits for the current turn to yield, then delivers all pending
        messages together in arrival order in one new turn. It does not wake a
        wait tool inside the active turn. Messages arriving after the batch is
        drained wait for the following turn.
        Both resume an idle session. Queue mode also works without ACP steering.
        Unsupported steering raises; it never silently changes to queue mode.
        Sends return on acceptance, not turn completion. For queued sends and
        idle wake-ups, the first model request acknowledges the resumed input.
        Cancellation withdraws a queued message that has not started. After a batch starts, cancelling
        a sender does not cancel the shared turn. Callers must await or schedule
        this coroutine to submit input; closing the interaction cancels any
        outstanding delivery tasks.
        The receipt confirms delivery, not that the interaction is finished;
        keep its context open
        while more messages may arrive. A prompted task must start its opening
        turn first. Stable IDs deduplicate successful deliveries.
        """
        if mode not in ("steer", "queue"):
            raise ValueError("message mode must be 'steer' or 'queue'")
        return await self._send(message, message_id=message_id, mode=mode, wake=True)

    async def steer(
        self, message: str, *, message_id: str | None = None, wake: bool = False
    ) -> dict:
        """Inject a user message, optionally resuming an idle interaction.

        With ``wake=True``, an idle session runs another turn on this message.
        The interaction must remain open, and a prompted task must have started
        its opening turn. Wake-up uses the normal turn budget and lifecycle.
        Successful deliveries with a stable ID are deduplicated in this interaction.
        """
        return await self._send(message, message_id=message_id, mode="steer", wake=wake)

    async def _send(
        self,
        message: str,
        *,
        message_id: str | None,
        mode: Literal["steer", "queue"],
        wake: bool,
    ) -> dict:
        if not isinstance(message, str) or not message.strip():
            raise ValueError("delivery requires a nonempty user message")
        # Only retries of the same message share a lock. A wake-up can run a
        # full turn; unrelated messages must still reach that turn through ACP.
        lock = (
            self._steering_locks.setdefault(message_id, asyncio.Lock())
            if message_id is not None
            else nullcontext()
        )
        async with lock:
            if self._closing or self._run.closed:
                raise RuntimeError("this interaction is closed")
            if message_id is not None and message_id in self._steering_receipts:
                previous, receipt = self._steering_receipts[message_id]
                if previous != message:
                    raise ValueError(
                        "steering message ID reused with different content"
                    )
                return dict(receipt)
            if message_id is not None and message_id in self._pending_by_id:
                pending = self._pending_by_id[message_id]
                if pending.text != message:
                    raise ValueError(
                        "steering message ID reused with different content"
                    )
                await pending.done.wait()
                if pending.error is not None:
                    raise pending.error
                assert pending.receipt is not None
                return dict(pending.receipt)
            if message_id in self._steering_tasks:
                receipt = await self._deliver_steer(message, message_id)
            elif self._over or not self._run.ok:
                return {"outcome": "promptRequired", "reason": "interactionStopped"}
            elif mode == "steer":
                receipt = await self._deliver_steer(message, message_id)
            else:
                receipt = {"outcome": "promptRequired", "reason": "noRunningTurn"}
            if wake and receipt.get("outcome") == "promptRequired":
                receipt = await self._resume_messages(message, message_id)
            if receipt.get("outcome") == "injected" and message_id is not None:
                self._steering_receipts[message_id] = (message, dict(receipt))
            return receipt

    async def _deliver_steer(self, message: str, message_id: str | None) -> dict:
        key = message_id if message_id is not None else object()
        if key in self._steering_tasks:
            previous, task = self._steering_tasks[key]
            if previous != message:
                raise ValueError("steering message ID reused with different content")
        else:

            async def deliver() -> dict:
                try:
                    receipt = await self._run.steer(message, message_id=message_id)
                    if receipt.get("outcome") == "injected" and message_id is not None:
                        self._steering_receipts[message_id] = (message, dict(receipt))
                    return receipt
                finally:
                    self._steering_tasks.pop(key, None)

            # The harness may already have accepted input when the caller is
            # cancelled. Finish and cache that delivery before allowing retries.
            task = asyncio.create_task(deliver())
            self._steering_tasks[key] = (message, task)
            task.add_done_callback(
                lambda done: None if done.cancelled() else done.exception()
            )
        return await asyncio.shield(task)

    async def _cancel_deliveries(self) -> None:
        self._closing = True
        tasks = [task for _, task in self._steering_tasks.values()]
        if self._message_drain is not None:
            tasks.append(self._message_drain)
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        self._steering_tasks.clear()
        # A task cancelled before it starts never enters its finally block.
        self._finish_pending(asyncio.CancelledError())

    def _finish_pending(self, error: BaseException) -> None:
        for item in self._pending_messages:
            item.error = error
            item.done.set()
            if item.message_id is not None:
                self._pending_by_id.pop(item.message_id, None)
        self._pending_messages.clear()

    async def _resume_messages(self, message: str, message_id: str | None) -> dict:
        if self._closing:
            raise RuntimeError("this interaction is closed")
        pending = _PendingMessage(message, message_id)
        self._pending_messages.append(pending)
        if message_id is not None:
            self._pending_by_id[message_id] = pending
        if self._message_drain is None or self._message_drain.done():
            self._message_drain = asyncio.create_task(self._drain_messages())
            self._message_drain.add_done_callback(
                lambda done: None if done.cancelled() else done.exception()
            )
        try:
            await pending.done.wait()
            if pending.error is not None:
                raise pending.error
            assert pending.receipt is not None
            return dict(pending.receipt)
        finally:
            # Cancellation withdraws only input the worker has not drained.
            if message_id is not None and any(
                item is pending for item in self._pending_messages
            ):
                self._pending_by_id.pop(message_id, None)
            self._pending_messages = [
                item for item in self._pending_messages if item is not pending
            ]

    async def _drain_messages(self) -> None:
        try:
            while self._pending_messages:
                async with self._lock, self._gate or nullcontext():
                    batch, self._pending_messages = self._pending_messages, []
                    if not batch:
                        continue
                    try:
                        if self._closing or self._run.closed:
                            raise RuntimeError("this interaction is closed")
                        if self._over or not self._run.ok:
                            receipt = {
                                "outcome": "promptRequired",
                                "reason": "interactionStopped",
                            }
                        elif (
                            not self._started
                            and self.trace.task.data.prompt is not None
                        ):
                            receipt = {
                                "outcome": "promptRequired",
                                "reason": "noRunningTurn",
                            }
                        else:

                            def accepted(batch: list[_PendingMessage] = batch) -> None:
                                for item in batch:
                                    item.receipt = {"outcome": "injected"}
                                    if item.message_id is not None:
                                        self._steering_receipts[item.message_id] = (
                                            item.text,
                                            dict(item.receipt),
                                        )
                                        self._pending_by_id.pop(item.message_id, None)
                                    item.done.set()

                            segment = await self._turn(
                                [UserMessage(content=item.text) for item in batch],
                                on_input=accepted,
                            )
                            receipt = (
                                {
                                    "outcome": "promptRequired",
                                    "reason": "interactionStopped",
                                }
                                if segment.terminated
                                else {"outcome": "injected"}
                            )
                        for item in batch:
                            if item.done.is_set():
                                continue
                            item.receipt = receipt
                            if (
                                receipt.get("outcome") == "injected"
                                and item.message_id is not None
                            ):
                                self._steering_receipts[item.message_id] = (
                                    item.text,
                                    dict(receipt),
                                )
                    except BaseException as error:
                        for item in batch:
                            if not item.done.is_set():
                                item.error = error
                        raise
                    finally:
                        for item in batch:
                            if item.message_id is not None:
                                self._pending_by_id.pop(item.message_id, None)
                            item.done.set()
        except BaseException as error:
            self._finish_pending(error)
            raise

    async def turn(self, message: str | Messages | None = None) -> Segment:
        """Send one user turn (a string, or full `Messages` for multimodal /
        multi-message turns); run one segment; return its `Segment`. A
        prompted task speaks FIRST: take its opening reply with a bare `turn()`
        before answering. A `terminated` segment means the run ended instead of
        answering (the message went unconsumed)."""
        async with self._lock, self._gate or nullcontext():
            return await self._turn(message)

    async def _turn(
        self,
        message: str | Messages | None,
        *,
        on_input: Callable[[], None] | None = None,
    ) -> Segment:
        if self._closing or self._run.closed:
            raise RuntimeError("this interaction is closed")
        if self._over:
            raise RuntimeError(
                "the exchange is over (the run ended); read interaction.trace"
            )
        prompted = not self._started and self.trace.task.data.prompt is not None
        if message is None and not prompted:
            raise ValueError(
                "nothing to run a turn on: a bare turn() takes a prompted task's "
                "opening reply; this exchange takes its next user message"
            )
        if message is not None and prompted:
            raise ValueError(
                "the task's prompt opens this exchange: take its first reply with "
                "a bare turn() before answering (or hand the interaction a task "
                "with `prompt=None` to open the conversation yourself)"
            )
        messages: Messages | None = (
            _as_messages(message) if message is not None else None
        )
        digest = _messages_digest(messages)
        if self._replay_segments:
            saved = self._replay_segments.pop(0)
            self._check_replayed(digest, saved)
            self._started = True
            self._replay_index += 1
            self._run.apply_segment_deltas(saved)
            self._run.record_replayed_segment(saved)
            if not self._replay_segments and self._replay_active is None:
                self._run.finish_replay()
            if on_input is not None:
                on_input()
            return _segment_from_nodes(
                self.trace,
                saved["nodes_before"],
                saved["nodes_after"],
                saved["root_reply"],
            )
        if self._replay_active is not None:
            active, self._replay_active = self._replay_active, None
            self._check_replayed(digest, active)
            self._started = True
            self._replay_index += 1
            turns_before = active["turns_before"]
            nodes_before = active["nodes_before"]
            await self._run.restore(on_input=on_input, segment=active)
            if self.trace.num_turns > turns_before:
                return _segment_from_nodes(
                    self.trace, nodes_before, None, self.trace.root_reply
                )
            self._over = True
            return Segment(messages=[], terminated=True)
        self._started = True
        turns_before = self.trace.num_turns
        nodes_before = len(self.trace.nodes)
        await self._run.step(
            messages,
            on_input=on_input,
            segment={
                "nodes_before": nodes_before,
                "turns_before": turns_before,
                "input": digest,
            },
        )
        if self.trace.num_turns > turns_before:
            # The segment answered — even if a limit or @stop then ended the
            # exchange, that surfaces as the NEXT turn's terminated segment.
            return _segment_from_nodes(
                self.trace, nodes_before, None, self.trace.root_reply
            )
        self._over = True
        return Segment(messages=[], terminated=True)

    def _check_replayed(self, digest: str | None, saved: dict[str, Any]) -> None:
        """Raise `ReplayDiverged` unless the caller sent the saved segment's input."""
        if digest == saved["input"]:
            return
        reason = (
            f"interaction segment {self._replay_index} got another user message than "
            "at the save"
        )
        self._diverged = True
        if self._on_diverged is not None:
            self._on_diverged(reason)
        raise ReplayDiverged(reason)

    async def close(self) -> Trace:
        """End the exchange and finish the rollout (idempotent): scoring and hooks
        run, then the finished trace returns (also on `interaction.trace`)."""
        await self._cancel_deliveries()
        async with self._lock:
            if not self._run.closed and self._run.ok:
                await self._run.wait_released()
            async with self._gate or nullcontext():
                if not self._run.closed and self._run.ok:
                    self.trace.stop("user_closed")
                return await self._run.close()


class Agent:
    """A configured harness + model + runtime policy, runnable on any task.

    Built from an `AgentConfig` alone; `interception=` injects a live resource to
    borrow — its owner keeps the lifecycle. The endpoint stays config: the interception
    server owns the `Client`, so an agent holds no transport. The config's
    `runtime` is a *policy*: each `run` provisions a fresh box from it, resolved
    per task; `run(runtime=...)` places the run into an existing box instead
    (borrowed boxes are never started or torn down by the run)."""

    def __init__(
        self,
        config: AgentConfig,
        *,
        interception: Interception | None = None,
    ) -> None:
        from verifiers.v1.utils.loaders import harness_config_type, load_harness

        if config.model is None:
            raise ValueError(
                "AgentConfig.model is unset; an Agent needs a pinned model "
                "(inside an env the run's own model fills it in)"
            )
        # Resolve the unpinned identity fields into the config: it is the agent's
        # full identity — what stamps onto every trace (`AgentInfo.config`).
        if config.harness is None:
            config = config.model_copy(
                update={"harness": harness_config_type("bash")(id="bash")}
            )
        config = resolve_agent(config)
        self.config = config
        self.harness = load_harness(config.harness)
        self.ctx = ModelContext(
            model=config.model,
            client=config.client or EvalClientConfig(),
            sampling=config.sampling,
        )
        self._closed = False
        # The name in this agent's log prefix; an episode names it after its role.
        self._log_name: str | None = None
        self.runtime_config: RuntimeConfig = config.runtime
        self.interception = interception
        self.limits = RolloutLimits(
            max_turns=config.max_turns,
            max_input_tokens=config.max_input_tokens,
            max_output_tokens=config.max_output_tokens,
            max_total_tokens=config.max_total_tokens,
            max_turn_tokens=config.max_turn_tokens,
        )
        self.timeout = config.timeout
        # Env episode agents replace this with the episode's agent semaphore
        # (`--env.max-concurrent-agents`). Interactions acquire it only around active
        # lifecycle work, never while awaiting the caller between segments.
        self._gate: asyncio.Semaphore | None = None
        # Env-owned standing, not config: `Env.setup` marks fixed agents
        # untrainable and traces are stamped from here; inert outside an env.
        self.trainable: bool = True
        self._entered = False
        self._server: InterceptionServer | None = None
        self._warned_resources: set[tuple[str, str]] = set()

    async def __aenter__(self) -> Self:
        if self._entered:
            raise RuntimeError("Agent is already entered; enter it once and share it")
        if self._closed:
            raise RuntimeError("Agent is closed; create a new agent")
        self._entered = True
        if self.interception is None:
            # Sized to the runtime policy (remote needs the tunnel); runs the
            # server can't serve fall back per run.
            self._server = InterceptionServer(
                requires_tunnel=not runtime_is_local(self.runtime_config)
            )
            try:
                await self._server.__aenter__()
            except BaseException:
                # A failed __aenter__ gets no __aexit__ from `async with`: unwind
                # here, or the agent stays "already entered" forever.
                self._entered, self._server = False, None
                raise
        return self

    async def __aexit__(self, *exc) -> None:
        self._entered = False
        server, self._server = self._server, None
        if server is not None:
            await server.__aexit__(*exc)

    def _interception_for(
        self, run_is_local: bool, task: Task, shared_tools: Mapping
    ) -> Interception | None:
        """Which interception this run rides: an injected one always (its owner
        sized its reach); the owned server only when provably reachable from all
        the run's consumers — when it tunnels, else for a local run with no tool
        servers in play (such servers may sit in a remote runtime and must reach
        `/state`). Otherwise `None`: a per-run server sized to the task."""
        if self.interception is not None:
            return self.interception
        if self._server is None:
            return None
        if any(tool.state_secret for tool in shared_tools.values()):
            # Shared state credentials are attached per run, after this owned
            # server was created; let the rollout size a scoped server instead.
            return None
        if self._server.tunnel is not None or (
            run_is_local and not shared_tools and not task.toolsets(task.config)
        ):
            return self._server
        return None

    def _checkpointing(self) -> RolloutCheckpointConfig | None:
        """The checkpoint config when this harness on this runtime can take and restore
        checkpoints; otherwise None, with a warning once per harness and runtime."""
        config = self.config.checkpoint
        if config is None:
            return None
        reason = unsaveable(self.config, self.harness)
        if reason is None:
            return config
        key = (self.harness.config.id, self.config.runtime.type)
        if key not in _checkpointing_warned:
            _checkpointing_warned.add(key)
            logger.warning(
                "rollout checkpointing is off: %s; a failed rollout retries from the "
                "start",
                reason,
            )
        return None

    def _check_resume_support(self) -> None:
        # Multi-turn capability is derived: a harness needs transcript replay, a
        # native resume implementation, or a rollout-scoped session implementation.
        harness = self.harness
        if (
            type(harness).session is Harness.session
            and type(harness).resume is Harness.resume
            and not harness.SUPPORTS_RESUME
        ):
            raise ValueError(
                f"Harness {harness.config.id!r} cannot host a user: resuming an "
                "exchange takes transcript-backed resume (SUPPORTS_RESUME) for the "
                "default relaunch-on-the-conversation, a native resume() override, "
                "or a rollout-scoped session() override. Use a harness that has "
                "one (e.g. bash or null)."
            )

    async def run(
        self,
        task: Task,
        *,
        runtime: Runtime | None = None,
        tools: Mapping[str, SharedToolServer] | None = None,
        on_trace: Callable[[Trace], None] | None = None,
        collect_artifacts: bool = False,
        on_score: Callable[[Trace, Runtime], Awaitable[None]] | None = None,
        route: ModelRoute | None = None,
        restore: dict[str, Any] | None = None,
    ) -> Trace:
        """Run this agent on `task` once and return the trace: one segment — the
        program runs on the task's prompt until it exits (a multi-turn exchange
        is `interaction()`). `runtime` places it into a live borrowed box instead of
        provisioning one; `tools` are live servers borrowed from their
        owner, counted in the pairing check; `on_trace` observes the trace the
        moment it's minted, before any I/O. `collect_artifacts` captures the task's
        declared artifacts after its finalizer while its container runtime is still
        alive. Retries while the trace ends with a retryable error (`config.retries`)
        — never into a borrowed box. A retry restores the failed attempt's newest
        restorable checkpoint when it has one (`config.checkpoint`, on a runtime and a
        harness that support it), keeping that trace and its turns up to there; a
        checkpoint whose restore failed is skipped, and without one the retry starts
        over. Every attempt's trace keeps the run's id with its own `attempt`, and the
        final trace keeps every attempt's errors. `on_score(trace, runtime)` runs after
        task scoring in the selected verifier workspace, inside its timeout and retry
        boundary. `route` is where its model turns go, from the agent's model, client
        and sampling unless given; the caller may change it while the rollout runs
        (`ModelRoute.update`), and a retry takes it as it is then. `restore` continues
        a rollout another process saved (`save_all`) instead of starting one: its
        trace, in a new box from its memory checkpoint; the episode's saved trace
        (`RunSlot.restore`) is taken the same way."""
        return await self._run(
            None,
            task,
            runtime=runtime,
            tools=tools,
            on_trace=on_trace,
            collect_artifacts=collect_artifacts,
            on_score=on_score,
            route=route,
            restore=restore,
        )

    def start(
        self,
        task: Task,
        *,
        runtime: Runtime | None = None,
        tools: Mapping[str, SharedToolServer] | None = None,
        on_trace: Callable[[Trace], None] | None = None,
        collect_artifacts: bool = False,
        on_score: Callable[[Trace, Runtime], Awaitable[None]] | None = None,
        route: ModelRoute | None = None,
        restore: dict[str, Any] | None = None,
    ) -> AgentRun:
        """Schedule a rollout and return the object used to steer it and await its trace."""
        return AgentRun(
            partial(
                self._run,
                task=task,
                runtime=runtime,
                tools=tools,
                on_trace=on_trace,
                collect_artifacts=collect_artifacts,
                on_score=on_score,
                route=route,
                restore=restore,
            )
        )

    async def _run(
        self,
        handle: AgentRun | None,
        task: Task,
        *,
        runtime: Runtime | None = None,
        tools: Mapping[str, SharedToolServer] | None = None,
        on_trace: Callable[[Trace], None] | None = None,
        collect_artifacts: bool = False,
        on_score: Callable[[Trace, Runtime], Awaitable[None]] | None = None,
        route: ModelRoute | None = None,
        restore: dict[str, Any] | None = None,
        on_retry: Callable[[bool], None] | None = None,
        on_lost: Callable[[], None] | None = None,
    ) -> Trace:
        if self._closed:
            raise RuntimeError("Agent is closed; create a new agent")
        route = route or ModelRoute(self.ctx)
        retry = self.config.retries
        retry_state = RetryState(retry)
        checkpointing = self._checkpointing()
        trace_id = uuid.uuid4().hex  # one id for the run across its attempts
        history: list[Error] = []  # errors of the attempts started over from
        trace: Trace | None = None
        target: Checkpoint | None = None  # the checkpoint the next attempt restores
        first_attempt = 0  # the attempts the trace made before this run
        offered: str | None = None  # the checkpoint of the owner's saved trace
        if restore is not None:
            if checkpointing is None:
                logger.warning(
                    "Starting rollout %s over: this agent takes no checkpoints, so it "
                    "cannot continue from its saved trace",
                    restore.get("id"),
                )
                if on_retry is not None:
                    on_retry(False)
            else:
                opened_trace, opened_target = open_restore(restore, task)
                live = (opened_target.session or {}).get("live") or {}
                if live.get("interaction") is not None:
                    logger.warning(
                        "Starting rollout %s over: saved trace %s is an interaction "
                        "checkpoint and cannot continue in Agent.run",
                        opened_trace.id,
                        opened_target.id,
                    )
                    if on_retry is not None:
                        on_retry(False)
                else:
                    trace, target = opened_trace, opened_target
                    offered = target.id
                    trace_id = trace.id
                    first_attempt = trace.attempt
                    if on_trace is not None:
                        on_trace(trace)
        snapshots: dict[str, Snapshot] = {}  # every box snapshot any attempt took
        deleted: set[str] = set()
        failed_restores: set[str] = set()
        run: Rollout | None = None
        # The `finally` also covers a cancellation between attempts, when no rollout is
        # open to delete them on abort.
        budget = retry_state.max_retries
        # Built once: every attempt runs the same harness instance, so per-run harness
        # state (RLM's skill home) is the one a restored box holds.
        params = self._rollout_params(task, runtime, dict(tools or {}), route)
        attempt = 0
        with scope(trace=short_id(trace_id), agent=self._log_name):
            try:
                while True:
                    restoring_from = (
                        (trace, target)
                        if trace is not None and target is not None
                        else None
                    )
                    # This attempt's own errors decide — a restored trace still carries
                    # the earlier attempts'.
                    seen = (
                        len(restoring_from[0].errors)
                        if restoring_from is not None
                        else 0
                    )
                    run = await self._run_once(
                        task,
                        runtime,
                        params,
                        on_trace,
                        collect_artifacts,
                        on_score,
                        handle,
                        trace_id=trace_id,
                        attempt=first_attempt + attempt + 1,
                        restore=restoring_from,
                        checkpoint=checkpointing,
                    )
                    trace = run.trace
                    _record_snapshots(run, snapshots, deleted)
                    # A run that continues its scoring makes no turns: only a box that
                    # never came back means its restore led nowhere.
                    if target is not None and (
                        any(error.stage == "setup" for error in trace.errors[seen:])
                        or (
                            not trace.ok
                            and not run.resumes_scoring
                            and run.restored_turns is not None
                            and trace.num_turns <= run.restored_turns
                        )
                    ):
                        # The restore led nowhere: the box never ran from it, or the
                        # attempt failed before its first new turn. The next retry
                        # steps back to an older snapshot, or starts over.
                        failed_restores.add(target.id)
                    if trace.ok:
                        break
                    if (
                        target is not None
                        and target.id == offered
                        and target.id in failed_restores
                    ):
                        if runtime is not None:
                            # A borrowed box holds what the lost attempt did: a run
                            # that starts over there would build on it. The owner
                            # starts over instead (`on_lost`).
                            logger.warning(
                                "Not starting rollout over on a borrowed box: saved "
                                "trace %s led nowhere",
                                target.id,
                            )
                            if on_lost is not None:
                                on_lost()
                            break
                        # The owner's saved trace is an offer, not an attempt of
                        # this run: without it the rollout would have started over,
                        # so it does that now and keeps its retries.
                        logger.warning(
                            "Starting rollout over: saved trace %s led nowhere - %s",
                            target.id,
                            clip(trace.errors[-1].message) if trace.errors else "",
                        )
                        history.extend(trace.errors)
                        target = None
                        attempt += 1
                        budget += 1
                        if on_retry is not None:
                            on_retry(False)
                        continue
                    if attempt >= budget:
                        break
                    if runtime is not None:
                        logger.warning(
                            "Not retrying rollout on a borrowed box - its state is no "
                            "longer the task's start state"
                        )
                        break
                    cause = retry_state.next_error(trace.errors[seen:])
                    if cause is None:
                        break
                    target = next(
                        (
                            c
                            for c in reversed(trace.checkpoints)
                            if c.time.end
                            and not c.deleted
                            # An owner's snapshot is the owner's to delete at any
                            # time, except the one it offered this run.
                            and (not c.pinned or c.id == offered)
                            and c.id not in failed_restores
                        ),
                        None,
                    )
                    if target is None:
                        history.extend(trace.errors)
                    if on_retry is not None:
                        on_retry(target is not None and target.id == offered)
                    delay = backoff(attempt)
                    logger.warning(
                        "Retrying rollout in %s (attempt %d/%d) from %s - %s: %s",
                        format_time(delay),
                        attempt + 2,
                        budget + 1,
                        f"checkpoint {target.id}"
                        if target is not None
                        else "the start",
                        cause.type,
                        clip(cause.message),
                    )
                    await asyncio.sleep(delay)
                    attempt += 1
            finally:
                # The run is final (or cancelled): delete every snapshot left. Every box
                # is gone by now, so the platform refuses none of them.
                drop = [
                    snapshot
                    for snapshot_id, snapshot in sorted(snapshots.items())
                    if snapshot_id not in deleted
                ]
                if drop and run is not None and run.runtime is not None:
                    try:
                        run.record_deleted(
                            await run_shielded(
                                run.runtime.backend.discard_snapshots(drop)
                            )
                        )
                    except Exception as e:
                        logger.warning(
                            "Failed to discard snapshots - %s: %s",
                            type(e).__name__,
                            e,
                            exc_info=logger.isEnabledFor(logging.DEBUG),
                        )
        assert trace is not None and run is not None
        for node in trace.nodes:
            node.renderer_token_ids = None
        if history:
            # The full history rides the final trace either way; success is the
            # `ok` stamp, never errors-emptiness.
            trace.errors = history + trace.errors
        return trace

    async def _run_once(
        self,
        task: Task,
        runtime: Runtime | None,
        params: dict[str, Any],
        on_trace: Callable[[Trace], None] | None,
        collect_artifacts: bool,
        on_score: Callable[[Trace, Runtime], Awaitable[None]] | None,
        handle: AgentRun | None,
        *,
        trace_id: str,
        attempt: int,
        restore: tuple[Trace, Checkpoint] | None = None,
        checkpoint: RolloutCheckpointConfig | None = None,
    ) -> Rollout:
        if collect_artifacts:
            _check_artifact_runtime(params["runtime_config"])
        run = Rollout(
            task=task,
            on_trace=on_trace,
            collect_artifacts=collect_artifacts,
            on_score=on_score,
            trace_id=trace_id,
            restore=restore,
            checkpoint=checkpoint,
            attempt=attempt,
            **params,
        )
        try:
            # A run that continues its scoring goes straight to it.
            if await run.open() and not run.resumes_scoring:
                if handle is not None:
                    handle._active = run
                try:
                    continuable = (
                        await run.restore() if restore is not None else await run.step()
                    )
                    while continuable and run.runtime is not None:
                        loop = asyncio.get_running_loop()
                        budget = run._agent_time_remaining
                        started = loop.time()
                        deadline = asyncio.timeout(
                            max(0.0, budget) if budget is not None else None
                        )
                        try:
                            async with (
                                deadline,
                                boundary(TaskError, "task nudge"),
                            ):
                                nudge = await invoke(
                                    task.nudge,
                                    {
                                        "trace": run.trace,
                                        "runtime": run.runtime,
                                        "deployment": run.deployment,
                                    },
                                )
                                messages = (
                                    _as_messages(nudge) if nudge is not None else None
                                )
                        except TimeoutError as exc:
                            if deadline.expired():
                                run.timeout("agent")
                            else:
                                run.fail(exc, stage="agent")
                            break
                        except RolloutError as exc:
                            run.fail(exc, stage="agent")
                            break
                        finally:
                            elapsed = max(0.0, loop.time() - started)
                            run._agent_time_spent += elapsed
                            if budget is not None:
                                run._agent_time_remaining = max(0.0, budget - elapsed)
                        if messages is None:
                            break
                        continuable = await run.step(messages)
                finally:
                    if handle is not None:
                        handle._active = None
                if run.ok:
                    run.trace.stop("agent_completed")
            trace = await run.close()
        except BaseException:
            # Finish cleanup even if another cancellation arrives during abort().
            await run_shielded(run.abort())
            raise
        if trace.agent.runtime is not None:
            trace.agent.runtime.borrowed = runtime is not None
        return run

    @asynccontextmanager
    async def interaction(
        self,
        task: Task,
        *,
        runtime: Runtime | None = None,
        tools: Mapping[str, SharedToolServer] | None = None,
        on_trace: Callable[[Trace], None] | None = None,
        collect_artifacts: bool = False,
        route: ModelRoute | None = None,
        restore: dict[str, Any] | None = None,
    ) -> AsyncIterator[Interaction]:
        """Interact with this agent turn-by-turn: a full rollout of `task` where
        the CALLER is the run's user — the one exchange surface. Yields an
        `Interaction`; `await interaction.turn("...")` sends one user turn and
        runs one harness segment, returning its `Segment`. Who computes
        the turns is control flow, not framework machinery: an env's rollout loop,
        another agent's interaction, a game engine, a scripted closure, a human.

        The task's shape says who speaks first: a prompt-less task is opened by
        the first `turn(message)`; a prompted task speaks first — take its opening
        reply with a bare `turn()` before answering. A prompt that belongs to the
        USER side (a scenario the caller pursues, not the assistant's seed) is the
        caller's to hide: hand the interaction a task whose `data.prompt` is None
        and keep the scenario on a scoring-side field (the user-sim env's contract).

        `runtime` and `tools` borrow live resources from their owners, and
        `collect_artifacts` captures the task's declared artifacts at close, just as
        they do for `run()`; an env supplies its taskset's shared tools
        automatically for tasks loaded from that taskset.

        Everything is a real rollout — the trace (live on `interaction.trace`),
        limits, `@stop`s, and scoring all apply; leaving the context ends the
        exchange (`user_closed`) and finishes the rollout, hooks and scoring
        included. A failure while opening the rollout raises before the context
        is entered (the failed trace is still completed and reported through
        `on_trace`). An exchange is caller-driven, so `config.retries` does not
        apply here. `route` is where its model turns go, as for `run()`. `restore`
        continues an interaction another process saved (`save_all`): completed
        segments replay from the saved trace, and the checkpointed segment (or the
        next segment if saved between segments) continues in a new box from its
        memory snapshot."""
        async with self._interaction(
            task,
            runtime=runtime,
            tools=tools,
            on_trace=on_trace,
            collect_artifacts=collect_artifacts,
            route=route,
            restore=restore,
        ) as interaction:
            yield interaction

    @asynccontextmanager
    async def _interaction(
        self,
        task: Task,
        *,
        runtime: Runtime | None = None,
        tools: Mapping[str, SharedToolServer] | None = None,
        on_trace: Callable[[Trace], None] | None = None,
        collect_artifacts: bool = False,
        route: ModelRoute | None = None,
        restore: dict[str, Any] | None = None,
        on_retry: Callable[[bool], None] | None = None,
        on_lost: Callable[[], None] | None = None,
        on_diverged: Callable[[str], None] | None = None,
    ) -> AsyncIterator[Interaction]:
        if self._closed:
            raise RuntimeError("Agent is closed; create a new agent")
        self._check_resume_support()
        checkpointing = self._checkpointing() if runtime is None else None
        trace_id = uuid.uuid4().hex
        history: list[Error] = []
        restored_trace: Trace | None = None
        target: Checkpoint | None = None
        replay: dict[str, Any] | None = None
        first_attempt = 0
        offered: str | None = None
        if restore is not None:
            if checkpointing is None:
                logger.warning(
                    "Starting rollout %s over: this agent takes no checkpoints, so it "
                    "cannot continue from its saved trace",
                    restore.get("id"),
                )
                if on_retry is not None:
                    on_retry(False)
            else:
                opened_trace, opened_target = open_restore(restore, task)
                live = (opened_target.session or {}).get("live") or {}
                interaction_live = live.get("interaction")
                if not isinstance(interaction_live, dict):
                    logger.warning(
                        "Starting rollout %s over: saved trace %s is not an "
                        "interaction checkpoint",
                        opened_trace.id,
                        opened_target.id,
                    )
                    if on_retry is not None:
                        on_retry(False)
                else:
                    restored_trace, target = opened_trace, opened_target
                    replay = interaction_live
                    offered = target.id
                    trace_id = restored_trace.id
                    first_attempt = restored_trace.attempt
                    if on_trace is not None:
                        on_trace(restored_trace)
        snapshots: dict[str, Snapshot] = {}
        deleted: set[str] = set()
        run: Rollout | None = None

        with scope(trace=short_id(trace_id), agent=self._log_name):
            params = self._rollout_params(
                task, runtime, dict(tools or {}), route or ModelRoute(self.ctx)
            )
            if collect_artifacts:
                _check_artifact_runtime(params["runtime_config"])
            restoring_from = (
                (restored_trace, target)
                if restored_trace is not None and target is not None
                else None
            )
            run = Rollout(
                task=task,
                has_user=True,
                on_trace=on_trace,
                collect_artifacts=collect_artifacts,
                trace_id=trace_id,
                attempt=first_attempt + 1,
                restore=restoring_from,
                checkpoint=checkpointing,
                **params,
            )
            try:
                async with self._gate or nullcontext():
                    opened = await run.open()
                    # A restored exchange may have stopped already (`run.ok` is False
                    # without a failure): only a failed open led nowhere.
                    if not opened and offered is not None and run.failure is not None:
                        failed_trace = await run.close()
                        _record_snapshots(run, snapshots, deleted)
                        logger.warning(
                            "Starting rollout over: saved trace %s led nowhere - %s",
                            offered,
                            clip(failed_trace.errors[-1].message)
                            if failed_trace.errors
                            else "",
                        )
                        history.extend(failed_trace.errors)
                        offered = None
                        replay = None
                        if on_retry is not None:
                            on_retry(False)
                        run = Rollout(
                            task=task,
                            has_user=True,
                            on_trace=on_trace,
                            collect_artifacts=collect_artifacts,
                            trace_id=trace_id,
                            attempt=first_attempt + 2,
                            checkpoint=checkpointing,
                            **params,
                        )
                        opened = await run.open()
                    if not opened and (failure := run.failure) is not None:
                        trace = await run.close()
                        if history:
                            trace.errors = history + trace.errors
                        if trace.agent.runtime is not None:
                            trace.agent.runtime.borrowed = runtime is not None
                        raise failure
                interaction = Interaction(
                    run, gate=self._gate, replay=replay, on_diverged=on_diverged
                )
                try:
                    yield interaction
                except Exception as e:
                    run.fail(e)
                    raise
                except BaseException:
                    await interaction._cancel_deliveries()
                    await run.abort()
                    raise
                finally:
                    trace = run.trace if run.closed else await interaction.close()
                    if history:
                        trace.errors = history + trace.errors
                    if (
                        on_lost is not None
                        and not interaction._diverged
                        and offered is not None
                        and not trace.ok
                        and run.restored_turns is not None
                        and trace.num_turns <= run.restored_turns
                    ):
                        # The caller's turns replayed onto this trace: a fresh rollout
                        # cannot take them back.
                        on_lost()
                    if trace.agent.runtime is not None:
                        trace.agent.runtime.borrowed = runtime is not None
            finally:
                if run is not None:
                    _record_snapshots(run, snapshots, deleted)
                    drop = [
                        snapshot
                        for snapshot_id, snapshot in sorted(snapshots.items())
                        if snapshot_id not in deleted
                    ]
                    if drop and run.runtime is not None:
                        try:
                            run.record_deleted(
                                await run_shielded(
                                    run.runtime.backend.discard_snapshots(drop)
                                )
                            )
                        except Exception as e:
                            logger.warning(
                                "Failed to discard snapshots - %s: %s",
                                type(e).__name__,
                                e,
                                exc_info=logger.isEnabledFor(logging.DEBUG),
                            )

    def _rollout_params(
        self,
        task: Task,
        runtime: Runtime | None,
        shared_tools: dict,
        route: ModelRoute,
    ) -> dict:
        """Resolve one run's runtime config, pairing checks, timeouts,
        interception — shared by `run` and `interaction`."""
        harness = self.harness
        skills = [*task.data.skills, *harness.config.skills]
        if skills:
            # Skill installations can hold run-specific state, such as RLM's package environment.
            harness = type(harness)(
                harness.config.model_copy(update={"skills": skills})
            )
        if runtime is not None:
            _check_borrowed_placement(task, runtime, self.runtime_config)
            runtime_config = runtime.config
            run_is_local = runtime.is_local
        else:
            runtime_config = resolve_runtime_config(
                self.runtime_config, task, self._warned_resources
            )
            run_is_local = runtime_is_local(runtime_config)
        validate_pairing(
            harness,
            type(task),
            runtime_config,
            tools=[*task.toolsets(task.config), *shared_tools.values()],
        )
        timeouts = resolve_rollout_timeouts(self.timeout, task)
        return {
            "agent_config": self.config,
            "harness": harness,
            "route": route,
            "runtime_config": runtime_config,
            "timeouts": timeouts,
            "limits": self.limits,
            "shared_tools": shared_tools,
            "interception": self._interception_for(run_is_local, task, shared_tools),
            "runtime": runtime,
        }

    @asynccontextmanager
    async def provision(self, task: Task | None = None) -> AsyncIterator[Runtime]:
        """Provision (and on exit tear down) a box from this agent's runtime
        policy, resolved for `task` when given; share it via `run(..., runtime=runtime)`."""
        config = (
            resolve_runtime_config(self.runtime_config, task, self._warned_resources)
            if task is not None
            else self.runtime_config
        )
        async with provision_backend(config) as backend:
            # Keep sandbox startup task-neutral: this box may later host another task.
            backend.env = dict(task.runtime_env()) if task is not None else {}
            yield backend.bind()


class _EpisodeAgent(Agent):
    """One role's `Agent` for one episode, built fresh each time (a cheap
    bundle of references — expensive resources are env-owned and borrowed, so no
    state spans concurrent episodes): traces get their agent standing the moment
    they're created, finished ones land in `completed` (the episode's traces),
    each run takes one of the episode's agent permits. The taskset's shared tool
    servers ride only its own tasks — on an env-minted task they'd wrongly put MCP
    in play (`tools=` overrides)."""

    def __init__(
        self,
        config: AgentConfig,
        *,
        interception: Interception | None,
        name: str,
        shared_tools: Mapping[str, SharedToolServer],
        task_cls: type[Task],
        gate: asyncio.Semaphore | None,
        completed: list[Trace],
        on_trace: Callable[[Trace], None] | None,
        on_discard: Callable[[Trace], None] | None,
        warned_resources: set,
        calls: EpisodeCalls | None = None,
    ) -> None:
        super().__init__(config, interception=interception)
        # Resource warnings dedupe env-wide, not per episode.
        self._warned_resources = warned_resources
        self._name = name
        self._shared_tools = shared_tools
        self._task_cls = task_cls
        self._gate = gate
        self._completed = completed
        self._on_trace = on_trace
        self._on_discard = on_discard
        self._log_name = name
        # Shared by every copy of this agent, as an env's per-call view of a seat.
        self._calls = calls

    def _shared_for(self, task: Task) -> Mapping[str, SharedToolServer]:
        return self._shared_tools if isinstance(task, self._task_cls) else {}

    def _watch(
        self, on_trace: Callable[[Trace], None] | None
    ) -> Callable[[Trace], None]:
        last: Trace | None = None

        def watch(trace: Trace) -> None:
            nonlocal last
            if trace.agent is not None:
                trace.agent.name = self._name
                trace.agent.trainable = self.trainable
            # A per-agent retry replaces the trace under the same id: the abandoned
            # attempt must leave live views (only the final one joins the episode).
            if last is not None and self._on_discard is not None:
                self._on_discard(last)
            last = trace
            if (runs := _scoring_runs.get()) is not None:
                runs.append((self, trace))
            if self._on_trace is not None:
                self._on_trace(trace)
            if on_trace is not None:
                on_trace(trace)

        return watch

    def _scoring_callback(self, callback, key: CallKey | None = None):
        if callback is None:
            return None

        async def score(trace, runtime):
            parent_runs = _scoring_runs.get()
            runs = []
            token = _scoring_runs.set(runs)
            call_token = _scoring_call.set(key)
            # The solver is idle while an Env runs a judge. Release its permit
            # so a one-agent episode can enter the nested judge rollout.
            if self._gate is not None:
                self._gate.release()
            try:
                try:
                    await callback(trace, runtime)
                finally:
                    _scoring_call.reset(call_token)
                    _scoring_runs.reset(token)
                    if self._gate is not None:
                        await run_shielded(self._gate.acquire())
            except BaseException:
                for agent, child in runs:
                    agent._completed[:] = [
                        t for t in agent._completed if t is not child
                    ]
                    if agent._on_discard is not None:
                        agent._on_discard(child)
                    if child.usage is not None:
                        trace.extra_usage.append(child.usage)
                    trace.extra_usage.extend(child.extra_usage)
                raise
            else:
                if parent_runs is not None:
                    parent_runs.extend(runs)

        if self._calls is not None and key is not None:
            calls = self._calls
            score.retry_saved = lambda: calls.retry_nested(key, from_saved=True)
        return score

    async def _run(
        self,
        handle: AgentRun | None,
        task: Task,
        *,
        runtime: Runtime | None = None,
        tools: Mapping[str, SharedToolServer] | None = None,
        on_trace: Callable[[Trace], None] | None = None,
        collect_artifacts: bool = False,
        on_score: Callable[[Trace, Runtime], Awaitable[None]] | None = None,
        route: ModelRoute | None = None,
        restore: dict[str, Any] | None = None,
    ) -> Trace:
        # Keyed before the first await: calls started together keep their order.
        # A trace the caller hands over is continued as given, not replayed.
        key, saved = (
            self._calls.start(
                self._name,
                task,
                _scoring_call.get(),
                borrowed=runtime is not None,
                replay=restore is None,
            )
            if self._calls is not None
            else (None, None)
        )
        watch = self._watch(on_trace)
        if saved is not None and saved["state"] == "finished":
            assert self._calls is not None and key is not None
            trace, nested = self._calls.replay(key, saved, task)
            # The calls its scoring made join the episode before it, as they did.
            for child in nested:
                # A scoring that runs this call rolls its calls back if it fails.
                if (runs := _scoring_runs.get()) is not None:
                    runs.append((self, child))
                self._completed.append(child)
                if self._on_trace is not None:
                    self._on_trace(child)
            watch(trace)
            self._completed.append(trace)
            return trace

        def record(trace: Trace) -> None:
            if key is not None:
                assert self._calls is not None
                self._calls.minted(key, trace)
            watch(trace)

        async with self._gate or nullcontext():
            trace = await super()._run(
                handle,
                task,
                runtime=runtime,
                tools=tools if tools is not None else self._shared_for(task),
                on_trace=record,
                collect_artifacts=collect_artifacts,
                on_score=self._scoring_callback(on_score, key),
                route=route,
                restore=saved["trace"] if saved is not None else restore,
                # The calls of its scoring continue with its saved snapshot, or
                # run fresh when it starts over.
                on_retry=(
                    (lambda from_saved: self._calls.retry_nested(key, from_saved))
                    if self._calls is not None and key is not None
                    else None
                ),
                on_lost=(
                    (lambda: self._calls.lost(key))
                    if self._calls is not None and key is not None
                    else None
                ),
            )
        if key is not None:
            assert self._calls is not None
            self._calls.finished(key, trace)
        self._completed.append(trace)
        return trace

    @asynccontextmanager
    async def interaction(
        self,
        task: Task,
        *,
        runtime: Runtime | None = None,
        tools: Mapping[str, SharedToolServer] | None = None,
        on_trace: Callable[[Trace], None] | None = None,
        collect_artifacts: bool = False,
        route: ModelRoute | None = None,
        restore: dict[str, Any] | None = None,
    ) -> AsyncIterator[Interaction]:
        """The agent's `interaction`, with every trace stamped with its standing
        at mint and captured in `completed` at close — an interaction driven from
        `Env.run` stays crash-safe. Setup, each active segment, and close acquire
        an agent permit independently; the interaction holds no permit while awaiting
        its caller, so peer interactions still interleave where an episode plays one
        agent at a time."""
        trace: Trace | None = None
        calls = self._calls
        # Keyed before the first await, as `_run` is. A trace the caller hands over is
        # continued as given, not replayed.
        key, saved = (
            calls.start(
                self._name,
                task,
                _scoring_call.get(),
                interaction=True,
                borrowed=runtime is not None,
                replay=restore is None,
            )
            if calls is not None
            else (None, None)
        )

        def remember(current: Trace) -> None:
            nonlocal trace
            trace = current
            if key is not None:
                assert self._calls is not None
                self._calls.minted(key, current)
            if on_trace is not None:
                on_trace(current)

        try:
            async with super()._interaction(
                task,
                runtime=runtime,
                tools=tools if tools is not None else self._shared_for(task),
                on_trace=self._watch(remember),
                collect_artifacts=collect_artifacts,
                route=route,
                restore=saved["trace"] if saved is not None else restore,
                on_retry=(
                    (lambda from_saved: calls.retry_nested(key, from_saved))
                    if calls is not None and key is not None
                    else None
                ),
                on_lost=(
                    (lambda: calls.lost(key, "after its turns replayed"))
                    if calls is not None and key is not None
                    else None
                ),
                on_diverged=(
                    (lambda reason: calls.diverge(f"{key[0]} call {key[1]}: {reason}"))
                    if calls is not None and key is not None
                    else None
                ),
            ) as interaction:
                yield interaction
        finally:
            # `Agent.interaction()` may fail before yielding (e.g. task/harness setup).
            # Its trace is minted first, so retain that failed rollout in the episode.
            if trace is not None and trace.is_completed:
                if calls is not None and key is not None:
                    calls.finished(key, trace)
                self._completed.append(trace)


def make_agent(
    config: AgentConfig,
    *,
    interception: Interception | None = None,
) -> Agent:
    """The agent for a config; `interception` injects a live resource to borrow,
    everything else comes from the config."""
    return Agent(config, interception=interception)


AgentT = TypeVar("AgentT", bound=Agent, default=Agent)
MakeAgent = Callable[[str, AgentConfig], AgentT]
"""An agent factory keyed by name — what `Agents` calls per scraped config field."""


class Agents(Generic[AgentT]):
    """A config's agents, addressed by attribute: every top-level `AgentConfig`
    field becomes an `Agent` under the field's name (`agents.solver`)."""

    def __init__(self, config, make: MakeAgent[AgentT] | None = None) -> None:
        self._agents: dict[str, AgentT] = {
            name: cast(AgentT, make_agent(value)) if make is None else make(name, value)
            for name, value in agent_config_fields(config).items()
        }

    def __getattr__(self, name: str) -> AgentT:
        # self.__dict__ directly: attribute lookup re-entering __getattr__ before
        # __init__ ran (copy/unpickle) must raise, not recurse.
        agents = self.__dict__.get("_agents")
        if agents is None or name not in agents:
            raise AttributeError(
                f"no agent {name!r}; this config declares "
                f"{sorted(agents) if agents else []}"
            )
        return agents[name]
