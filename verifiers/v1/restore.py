"""Saving running rollouts, so another process can continue them.

A retry restores a checkpoint in the process that took it, from the live `Checkpoint`.
An owner that outlives its process (a training run that stops and resumes) saves every
running rollout instead (`save_all`): each one supplies a memory checkpoint and
returns its trace as plain data (`restorable`), which holds everything a restore
needs. A later process hands that trace back (`RunSlot.restore`, `Agent.run(restore=)`),
and the rollout continues in a new box from the checkpoint: its trace up to there, and
the harness program the box still runs.

An episode of several agent runs continues the same way (`episode_restore_point`). The
env's program runs again from the start, and each agent call, keyed by its seat and its
number within the episode, replays: a call that had finished returns its saved trace, a
call that was running continues from its checkpoint, and a call that had not started
runs fresh (`EpisodeCalls`).

The owner holds the snapshot of a saved rollout (`Checkpoint.pinned`): no rollout
deletes it, and the owner deletes it once nothing will restore it
(`RuntimeBackend.discard`).
"""

from __future__ import annotations

import asyncio
import copy
import functools
import hashlib
import importlib
import time
import weakref
from collections import Counter, defaultdict
from collections.abc import Collection
from dataclasses import dataclass, field
from itertools import chain
from typing import TYPE_CHECKING, Any

from pydantic import TypeAdapter

from verifiers.v1.state import state_cls
from verifiers.v1.trace import WORKSPACE, Checkpoint, Trace
from verifiers.v1.utils.logging import get_logger

if TYPE_CHECKING:
    from verifiers.v1.configs.agent import AgentConfig
    from verifiers.v1.env import RunSlot
    from verifiers.v1.harness import Harness
    from verifiers.v1.rollout import Rollout
    from verifiers.v1.task import Task

logger = get_logger(__name__)

LIVE: weakref.WeakSet[Rollout] = weakref.WeakSet()
"""The rollouts of this process that run a box (between `open` and `close`)."""

EPISODE_POINT_VERSION = 1

CallKey = tuple[str, int]
"""An agent call within an episode: its seat, and how many calls that seat made before."""


class ReplayDiverged(Exception):
    """A continued episode asked for a call the restore point does not hold: the env's
    program took another path than in the saved episode."""


def fingerprint(task: Task) -> str:
    """What an agent call was asked to do, to tell that a replayed call is the saved one."""
    data = task.data.model_dump_json(exclude_none=True)
    return hashlib.sha256(f"{type(task).__qualname__}:{data}".encode()).hexdigest()


@dataclass
class _Call:
    seat: str
    n: int
    fingerprint: str
    parent: CallKey | None
    """The call whose scoring made this one (an agentic judge's), if any."""
    trace: Trace | None = None
    finished: bool = False
    interaction: bool = False
    borrowed: bool = False
    """Whether it runs in a box it borrowed (a scoring workspace), not one of its own."""
    state_class: str = ""
    """Its task's `State` class, which a replay rebuilds its trace's state with."""
    finish_order: int | None = None
    pending: dict[str, Any] | None = None
    """What the restore point held for it, until it finishes or starts over: a save
    that takes no newer point of it keeps this one."""


class _ReplayIndex:
    """Index saved keys by parent and seat until the next retry."""

    def __init__(self, memo: dict[CallKey, dict[str, Any]]):
        self.children: dict[CallKey, list[CallKey]] = defaultdict(list)
        self.offers: dict[tuple[str, CallKey | None], list[CallKey]] = defaultdict(list)
        self.seats: dict[str, list[CallKey]] = defaultdict(list)
        for key, record in memo.items():
            self.seats[key[0]].append(key)
            parent = record["parent"]
            if parent is not None:
                # The replay format matches a two-element JSON list only.
                if not isinstance(parent, list) or len(parent) != 2:
                    continue
                parent = (parent[0], parent[1])
                try:
                    self.children[parent].append(key)
                except TypeError:
                    # An unhashable value cannot match a call key.
                    continue
            self.offers[key[0], parent].append(key)
        for group in chain(self.offers.values(), self.seats.values()):
            group.sort(reverse=True)


def _descendants(
    key: CallKey,
    children: dict[CallKey, list[CallKey]],
    remaining: Collection[CallKey] | None = None,
) -> list[CallKey]:
    found: list[CallKey] = []
    frontier = [key]
    while frontier:
        # Each child has one parent. Popping the list also bounds cycles.
        for child in children.pop(frontier.pop(), ()):
            if remaining is None or child in remaining:
                found.append(child)
                frontier.append(child)
    return found


@dataclass
class EpisodeCalls:
    """The agent calls of one episode attempt, in the order they started, and the saved
    calls a continued episode replays (`memo`, from `episode_restore_point`)."""

    memo: dict[CallKey, dict[str, Any]] = field(default_factory=dict)
    calls: dict[CallKey, _Call] = field(default_factory=dict)
    counts: Counter[str] = field(default_factory=Counter)
    diverged: str | None = None
    """Why the replay stopped: a call did not match the saved one, or a saved point led
    nowhere in a borrowed box (`lost`)."""
    finishes: int = 0
    consumed: dict[CallKey, dict[str, Any]] = field(default_factory=dict)
    """The saved calls this attempt took out of `memo`, to offer again to a call whose
    run retries from its saved snapshot (`retry_nested`)."""
    tasks: weakref.WeakSet[asyncio.Task] = field(default_factory=weakref.WeakSet)
    """The tasks the attempt's calls run in, to stop the attempt's calls that still run
    (`cancel_running`)."""

    _index: _ReplayIndex | None = field(
        default=None, init=False, repr=False, compare=False
    )

    @classmethod
    def continuing(cls, point: dict[str, Any] | None) -> EpisodeCalls:
        """The calls of an attempt that continues `point`: an episode restore point, or
        the saved trace of a single rollout (`restorable`), which continues the first
        call of its seat."""
        if point is None:
            return cls()
        if "episode_point" not in point:
            seat = (point.get("agent") or {}).get("name") or "agent"
            point = {
                "calls": [
                    {
                        "seat": seat,
                        "n": 0,
                        "fingerprint": None,
                        "parent": None,
                        "state": "running",
                        "trace": point,
                    }
                ]
            }
        return cls(memo={(c["seat"], c["n"]): c for c in point["calls"]})

    def start(
        self,
        seat: str,
        task: Task,
        parent: CallKey | None,
        *,
        interaction: bool = False,
        borrowed: bool = False,
        replay: bool = True,
    ) -> tuple[CallKey, dict[str, Any] | None]:
        """Key a new call of `seat` and return what the restore point holds for it.
        Raises `ReplayDiverged` when the saved call was asked to do something else. An
        `interaction` is keyed and recorded, but never saved, so it replays nothing;
        nor does a call that continues a trace its caller gave it (`replay=False`)."""
        if self.diverged is not None:
            raise ReplayDiverged(self.diverged)
        key = self._next_key(seat, parent, replay=not interaction)
        state = state_cls(type(task))
        call = _Call(
            seat,
            key[1],
            fingerprint(task),
            parent,
            interaction=interaction,
            borrowed=borrowed,
            state_class=f"{state.__module__}:{state.__qualname__}",
        )
        self.calls[key] = call
        try:
            current = asyncio.current_task()
        except RuntimeError:  # no running loop: nothing to stop later
            current = None
        if current is not None:
            self.tasks.add(current)
        saved = self._take(key) if not interaction and key in self.memo else None
        if not replay:
            # The caller continues this call from a trace of its own.
            saved = None
        if saved is None:
            return key, None
        if (
            saved["fingerprint"] is not None
            and saved["fingerprint"] != call.fingerprint
        ):
            self.diverged = (
                f"{seat} call {key[1]} was asked for another task than at the save"
            )
            raise ReplayDiverged(self.diverged)
        self.consumed[key] = saved
        if saved["state"] == "fresh":
            return key, None
        call.pending = saved
        return key, saved

    def lost(self, key: CallKey) -> None:
        """`key`'s saved point led nowhere in a box it borrowed, which it cannot start
        over in. The replay stops, and the episode starts over."""
        seat, n = key
        self.diverged = (
            f"{seat} call {n}: its saved point led nowhere in a borrowed box"
        )

    def retry_nested(self, key: CallKey, from_saved: bool) -> None:
        """`key`'s run starts another attempt. From its saved snapshot (`from_saved`),
        the calls of its scoring run again from theirs: what they took out of `memo`
        goes back, under the same keys. Otherwise the run starts over in a new box, and
        they run fresh."""
        if not from_saved and (own := self.calls.get(key)) is not None:
            own.pending = None
        nested = self._nested(key)
        # A retry can offer previously consumed keys again.
        self._index = None
        for child in nested:
            # A saved call no attempt reached yet is still in `memo`.
            saved = self.consumed.pop(child, None) or self.memo.get(child)
            self.memo.pop(child, None)
            self.calls.pop(child, None)
            if from_saved and saved is not None:
                self.memo[child] = saved
        if from_saved:
            # Number the seats' calls again from the first offered one; `start` skips
            # the keys other calls hold.
            for seat, n in nested:
                self.counts[seat] = min(self.counts[seat], n)

    def _nested(self, key: CallKey) -> list[CallKey]:
        """The calls made inside `key`'s scoring, at any depth, saved or started."""
        parents = {
            k: tuple(c["parent"]) if c["parent"] else None
            for k, c in (self.memo | self.consumed).items()
        }
        parents.update((k, c.parent) for k, c in self.calls.items())
        children: dict[CallKey, list[CallKey]] = defaultdict(list)
        for child, parent in parents.items():
            if parent is not None:
                children[parent].append(child)
        return _descendants(key, children)

    @property
    def _saved(self) -> _ReplayIndex:
        if self._index is None:
            self._index = _ReplayIndex(self.memo)
        return self._index

    def _take(self, key: CallKey) -> dict[str, Any]:
        record = self.memo.pop(key)
        if not self.memo:
            self._index = None
        return record

    def _next_key(self, seat: str, parent: CallKey | None, *, replay: bool) -> CallKey:
        """The key of a new call of `seat` made inside `parent`'s scoring (or at the top
        level). It takes the first saved key of that scoring that no call holds, so the
        saved calls of a scoring go to the calls made there, whatever ran in between.
        Otherwise the next key that no call holds and no other scoring's saved call
        needs."""
        offers = (
            self._saved.offers.get((seat, parent)) if replay and self.memo else None
        )
        while offers and (offers[-1] not in self.memo or offers[-1] in self.calls):
            offers.pop()
        if offers:
            n = offers[-1][1]
        else:
            n = self.counts[seat]
            while (seat, n) in self.calls or (seat, n) in self.memo:
                n += 1
        self.counts[seat] = max(self.counts[seat], n + 1)
        return seat, n

    def minted(self, key: CallKey, trace: Trace) -> None:
        # A continued call keeps its saved point (`pending`) until it finishes or starts
        # over: its box restores after the trace is minted, and a save meanwhile skips it.
        self.calls[key].trace = trace

    def finished(self, key: CallKey, trace: Trace) -> None:
        call = self.calls[key]
        call.trace, call.finished, call.pending = trace, True, None
        call.finish_order, self.finishes = self.finishes, self.finishes + 1

    async def cancel_running(self) -> None:
        """Stop the calls of this attempt that still run, besides the caller's own."""
        current = asyncio.current_task()
        running = [t for t in self.tasks if t is not current and not t.done()]
        for task in running:
            task.cancel()
        await asyncio.gather(*running, return_exceptions=True)

    def replay(
        self, key: CallKey, saved: dict[str, Any], task: Task
    ) -> tuple[Trace, list[Trace]]:
        """The finished call `saved`, and the calls its scoring made, at any depth, in
        the order they finished, as traces for the episode. They keep their keys, so a
        later save of this episode holds them again."""
        nested = self._replay_children(key) if self.memo else []
        trace = _finished_trace(saved, state_cls(type(task)))
        self.finished(key, trace)
        return trace, nested

    def _replay_children(self, key: CallKey) -> list[Trace]:
        index = self._saved
        subtree = _descendants(key, index.children, self.memo)
        for child_key in subtree:
            self.consumed[child_key] = self._take(child_key)
        subtree.sort(key=lambda k: self.consumed[k]["order"])
        nested: list[Trace] = []
        for child_key in subtree:
            child = self.consumed[child_key]
            seat, n = child_key
            # A saved call of this seat which has not started keeps its key.
            earlier = index.seats[seat]
            while earlier and earlier[-1] not in self.memo:
                earlier.pop()
            if not earlier or earlier[-1][1] > n:
                self.counts[seat] = max(self.counts[seat], n + 1)
            trace = _finished_trace(child, _state_class(child))
            self.calls[child_key] = _Call(
                seat,
                n,
                child["fingerprint"],
                tuple(child["parent"]),
                trace,
                state_class=child.get("state_class", ""),
            )
            self.finished(child_key, trace)
            nested.append(trace)
        return nested


def _state_class(saved: dict[str, Any]) -> type:
    from verifiers.v1.state import State

    module, _, name = (saved.get("state_class") or "").partition(":")
    try:
        found = importlib.import_module(module)
        for part in name.split("."):
            found = getattr(found, part)
        return found
    except (ImportError, AttributeError, ValueError):
        return State


def _finished_trace(saved: dict[str, Any], state: type) -> Trace:
    trace = Trace.model_validate(saved["trace"])
    if saved.get("task_state") is not None:
        trace.state = state.model_validate(saved["task_state"])
    return trace


def scoring_point(
    trace: Trace, snapshot: dict[str, Any], *, own_box: bool
) -> dict[str, Any]:
    """`trace`, of a rollout whose agent is done and which is in scoring, as a saved
    trace (`restorable`) that continues its scoring from `snapshot`: the box a run of
    its scoring took while it ran there. That box is the rollout's own (`own_box`,
    shared scoring) or the box its grading made (isolated scoring). The restored
    rollout scores again, without running its agent (`Rollout.resumes_scoring`)."""
    data = trace.model_dump(context={"token_arrays": True})
    session = {
        "stage": "scoring",
        "box": "own" if own_box else "grading",
        "metrics": dict(trace.metrics),
        "timeout": trace.is_timeout,
        "root_reply": trace.root_reply,
        "grading_state": None,
        "grading_task": {},
        "finalized": bool(trace.timing.finalize.end),
        "stop": [trace.stop_condition, trace.stop_info],
        "state": TypeAdapter(type(trace.state)).dump_python(trace.state, mode="json"),
        "info": copy.deepcopy(trace.info),
        "rewrites": (len(trace.request_rewrites), len(trace.response_rewrites)),
        "pins": [],
        "decisions": [],
        "gated": [],
        "prepared": {},
        "replays": {},
    }
    from verifiers.v1.grading import grading_copy, staged_task_state

    if not own_box and (copy_ := grading_copy(trace)) is not None:
        session["grading_state"] = TypeAdapter(type(copy_.state)).dump_python(
            copy_.state, mode="json"
        )
        session["grading_task"] = staged_task_state(trace)
    data["checkpoints"] = [
        {
            "id": snapshot["id"],
            "snapshots": {WORKSPACE: snapshot},
            "node": len(trace.nodes) - 1 if trace.nodes else None,
            "session": session,
            "captured": time.time(),
            "pinned": True,
        }
    ]
    return data


def _skip_reason(trace_id: str) -> str:
    for rollout in list(LIVE):
        if rollout.trace.id == trace_id and rollout.save_skipped:
            return rollout.save_skipped
    return "it took no memory snapshot"


def episode_restore_point(
    slot: RunSlot, saved: list[dict[str, Any]]
) -> tuple[dict[str, Any] | None, str | None]:
    """The restore point of `slot`'s running episode, built from the rollouts `save_all`
    just saved, or None and why the episode has none. The point holds every call that
    finished with its trace, and every running call with its saved trace; a call that
    made no turn yet runs fresh on replay. It is all or nothing: a running call that
    made turns but has no saved trace leaves the episode without a restore point.
    `point["snapshots"]` are the snapshots it continues from, which the caller owns;
    the caller also owns every saved rollout the point does not use."""
    calls = slot.calls
    if calls is None:
        return None, "it has not started"
    by_trace = {trace["id"]: trace for trace in saved}
    children: dict[CallKey, list[CallKey]] = {}
    for k, child in calls.calls.items():
        if child.parent is not None:
            children.setdefault(child.parent, []).append(k)

    def scoring_box(key: CallKey, trace: Trace) -> tuple[dict[str, Any], bool] | None:
        """The snapshot of the box that a running call of `key`'s scoring took there,
        and whether that box is `key`'s own: it holds the call and what `key`'s scoring
        works on."""
        box = trace.agent.runtime.id if trace.agent.runtime is not None else None
        for child_key in children.get(key, ()):
            child = calls.calls[child_key]
            saved_child = by_trace.get(child.trace.id) if child.trace else None
            runtime = child.trace.agent.runtime if child.trace else None
            # Only a call that runs in a box it borrowed holds what `key`'s scoring
            # works on; one in a box of its own does not.
            if child.borrowed and saved_child is not None and runtime is not None:
                workspace = _snapshots(restore_entry(saved_child))[WORKSPACE]
                return workspace, runtime.id == box
        return None

    # Calls that run in one box at once each snapshot it at their own moment: no
    # restore continues all of them from one box.
    boxes: dict[str, list[_Call]] = {}
    for call in calls.calls.values():
        if call.finished or call.trace is None or call.trace.id not in by_trace:
            continue
        if (runtime := call.trace.agent.runtime) is not None:
            boxes.setdefault(runtime.id, []).append(call)
    for shared in boxes.values():
        if len(shared) > 1:
            names = ", ".join(f"{c.seat} call {c.n}" for c in shared)
            return None, f"{names}: they run in one box"
    # A box the env lends a call (`agent.provision()`) holds what its calls did, and a
    # continued episode gets a new, empty one.
    for call in calls.calls.values():
        if call.parent is None and call.borrowed:
            return None, f"{call.seat} call {call.n}: it runs in a box the env lent it"

    reusable: set[CallKey] = set()

    def unchanged(key: CallKey) -> bool:
        """A pending point can be reused only if no call below it made progress."""
        if key in reusable:
            return True
        visited: set[CallKey] = set()
        pending = [key]
        while pending:
            current = pending.pop()
            if current in reusable:
                continue
            call = calls.calls[current]
            if current in visited or call.pending is None or call.finished:
                return False
            visited.add(current)
            saved = sum(
                node.get("sampled", False) for node in call.pending["trace"]["nodes"]
            )
            if call.trace is not None and call.trace.num_turns > saved:
                return False
            for child in children.get(current, ()):
                # A call already finished at the save only replayed.
                if (
                    calls.calls[child].finished
                    and calls.consumed.get(child, {}).get("state") == "finished"
                ):
                    continue
                pending.append(child)
        reusable.update(visited)
        return True

    entries: list[dict[str, Any]] = []
    snapshots: list[dict[str, Any]] = []

    seen_snapshots: set[str] = set()

    def keep(point: dict[str, Any]) -> None:
        for snapshot in _snapshots(restore_entry(point)).values():
            if snapshot["id"] not in seen_snapshots:
                seen_snapshots.add(snapshot["id"])
                snapshots.append(snapshot)

    for order, (key, call) in enumerate(calls.calls.items()):
        trace = call.trace
        if call.interaction:
            reason = "it is an interaction, which no checkpoint can continue"
            return None, f"{call.seat} call {call.n}: {reason}"
        entry: dict[str, Any] = {
            "seat": call.seat,
            "n": call.n,
            "fingerprint": call.fingerprint,
            "parent": None if call.parent is None else [*call.parent],
            "order": order if call.finish_order is None else call.finish_order,
            "state_class": call.state_class,
        }
        if trace is None:
            if call.pending is not None:
                # A continued call that waits for its turn still continues its saved trace.
                entries.append(call.pending)
                keep(call.pending["trace"])
            else:
                # Its key stays taken, so later calls of its seat keep theirs.
                entries.append({**entry, "state": "fresh"})
            continue
        if call.finished:
            try:
                state = TypeAdapter(type(trace.state)).dump_python(
                    trace.state, mode="json"
                )
            except Exception:  # noqa: BLE001 - the state's values decide it
                return (
                    None,
                    f"{call.seat} call {call.n}: its task state cannot be serialized",
                )
            entries.append(
                {
                    **entry,
                    "state": "finished",
                    "trace": trace.model_dump(context={"token_arrays": True}),
                    "task_state": state,
                }
            )
            continue
        point = by_trace.get(trace.id)
        if (
            point is None
            and key in children
            and any(c.tool_snapshots() for c in trace.checkpoints)
        ):
            # A run of its scoring snapshots only the box, not its tool server VMs.
            reason = "it is in scoring, and its tool server VMs have no snapshot there"
            return None, f"{call.seat} call {call.n}: {reason}"
        if point is None and key in children and (box := scoring_box(key, trace)):
            try:
                point = scoring_point(trace, box[0], own_box=box[1])
            except Exception:  # noqa: BLE001 - the state's values decide it
                reason = "its task state cannot be serialized"
                return None, f"{call.seat} call {call.n}: {reason}"
        if point is None and call.pending is not None and unchanged(key):
            # Its box still restores, or the calls of its scoring wait: the point it
            # continues from still holds.
            point = call.pending["trace"]
        if point is None:
            if call.parent is not None or key in children:
                return (
                    None,
                    f"{call.seat} call {call.n}: it runs inside another run's scoring",
                )
            if trace.num_turns == 0:
                entries.append({**entry, "state": "fresh"})
                continue
            return None, f"{call.seat} call {call.n}: {_skip_reason(trace.id)}"
        entries.append({**entry, "state": "running", "trace": point})
        # A call in scoring continues from the snapshot its scoring's call took.
        keep(point)
    # Saved calls the replay has not reached yet still continue later.
    for unreached in calls.memo.values():
        entries.append(unreached)
        if unreached["state"] == "running":
            keep(unreached["trace"])
    point = {
        "episode_point": EPISODE_POINT_VERSION,
        "episode_id": slot.id,
        "calls": entries,
        "snapshots": snapshots,
    }
    return point, None


def restorable(trace: Trace, checkpoint: Checkpoint) -> dict[str, Any]:
    """`trace` as plain data that any process can continue from `checkpoint`: its dump
    with token arrays, and on the checkpoint's entry what the host held beside the trace
    (`Checkpoint.session`). Every value survives a pickle or a msgpack round trip with
    raw bytes and numpy arrays."""
    data = trace.model_dump(context={"token_arrays": True})
    # Only this snapshot is transferred. A fork must never retry from, or
    # garbage-collect, another live rollout's private snapshots.
    entry = next(c for c in data["checkpoints"] if c["id"] == checkpoint.id)
    data["checkpoints"] = [entry]
    entry["session"] = checkpoint.session
    return data


def _snapshots(entry: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """A checkpoint entry's snapshots by role (`Checkpoint.snapshots`)."""
    if "snapshots" in entry:
        return entry["snapshots"]
    return {WORKSPACE: entry["snapshot"]}


def restore_entry(trace: dict[str, Any]) -> dict[str, Any]:
    """The checkpoint entry a saved trace continues from: the newest one that holds
    what a restore needs."""
    for entry in reversed(trace.get("checkpoints") or []):
        if entry.get("session") is not None:
            return entry
    raise ValueError(f"trace {trace.get('id')} holds no checkpoint to continue from")


def open_restore(data: dict[str, Any], task: Task) -> tuple[Trace, Checkpoint]:
    """The trace and its checkpoint, for `task`'s rollout to restore."""
    saved = restore_entry(data)
    trace = Trace.model_validate(data)
    checkpoint = next(c for c in trace.checkpoints if c.id == saved["id"])
    assert checkpoint.session is not None
    trace.state = state_cls(type(task)).model_validate(checkpoint.session["state"])
    # The owner saved it and offers it: it is restorable, also for a later retry.
    checkpoint.time.end = checkpoint.time.end or checkpoint.captured
    return trace, checkpoint


def unsaveable(config: AgentConfig, harness: Harness | None = None) -> str | None:
    """Why the rollouts of an agent with `config` take no memory snapshots, so `save_all`
    returns nothing for them; None when they take them. A task with services, shared
    tools or tool servers off Prime VMs of their own rules its rollout out as well,
    which only the rollout knows."""
    from verifiers.v1.runtimes import backend_cls
    from verifiers.v1.utils.loaders import harness_class

    if config.checkpoint is None:
        return "rollout checkpointing is off (agent.checkpoint)"
    if not backend_cls(config.runtime).SUPPORTS_MEMORY_SNAPSHOTS:
        return f"the {config.runtime.type!r} runtime takes no memory snapshots"
    if harness is not None:
        supported, name = harness.SUPPORTS_MEMORY_RESTORE, harness.config.id
    elif config.harness is not None:
        supported = harness_class(config.harness.id).SUPPORTS_MEMORY_RESTORE
        name = config.harness.id
    else:
        return None
    if not supported:
        return f"harness {name!r} cannot continue from a memory snapshot"
    return None


def _live(trace_ids: Collection[str] | None = None) -> list[Rollout]:
    if trace_ids is None:
        return list(LIVE)
    wanted = set(trace_ids)
    return [rollout for rollout in list(LIVE) if rollout.trace.id in wanted]


def release_all(trace_ids: Collection[str] | None = None) -> None:
    """Let every rollout (or only those in `trace_ids`) that `save_all(hold=True)` holds go on."""
    for rollout in _live(trace_ids):
        rollout.release()


async def save_all(
    skipped: dict[str, int] | None = None,
    *,
    hold: bool = False,
    watchdog: bool = True,
    timeout: float | None = None,
    trace_ids: Collection[str] | None = None,
) -> list[dict[str, Any]]:
    """Take a memory checkpoint of every running rollout of this process (or only those
    in `trace_ids`) and return
    their traces as saved (`restorable`). A rollout that takes no memory snapshots,
    runs no harness segment right now, or whose snapshot fails has none: it starts
    over when its owner runs it again. `skipped` collects why, as a count per reason.
    The snapshots are pinned: the caller owns them. With `hold`, each saved rollout
    waits for `release_all` and may export a recent periodic checkpoint, so the caller can record which
    rollouts are still running without one of them finishing meanwhile. Each hold
    ends by itself `HOLD_SECONDS` after the save returns, unless `watchdog` is False:
    the caller then arms the watchdogs (`arm_hold_watchdogs`) once it handed the saves
    over. A save of many rollouts can take minutes, so a watchdog armed at each
    rollout's own save would let the first ones go on before the caller has them.
    A rollout whose save takes longer than `timeout` seconds has no restore point:
    its save goes on, and gives its snapshot and hold back to the rollout when it
    ends."""

    async def save(rollout: Rollout) -> dict[str, Any] | None:
        try:
            point = await rollout.save(hold=hold, watchdog=False)
            reason = rollout.save_skipped
        except Exception:
            logger.warning("saving rollout %s failed", rollout.trace.id, exc_info=True)
            point, reason = None, "its save raised an error"
        if point is None and skipped is not None:
            reason = reason or "unknown"
            skipped[reason] = skipped.get(reason, 0) + 1
        return point

    rollouts = _live(trace_ids)
    started = time.monotonic()
    saves = [asyncio.ensure_future(save(rollout)) for rollout in rollouts]
    try:
        late = (await asyncio.wait(saves, timeout=timeout))[1] if saves else set()
    except BaseException:
        # The caller never gets the saves done so far: nobody would release their
        # rollouts or delete their snapshots, so both go back to the rollouts.
        for rollout, task in zip(rollouts, saves):
            if not task.done():
                task.cancel()
            elif (
                not task.cancelled()
                and task.exception() is None
                and (point := task.result()) is not None
            ):
                rollout.disown(point)
        raise
    points = []
    for rollout, task in zip(rollouts, saves):
        if task in late:
            task.add_done_callback(functools.partial(_disown_late, rollout))
            if skipped is not None:
                reason = f"its save took longer than {timeout:g}s"
                skipped[reason] = skipped.get(reason, 0) + 1
        elif (point := task.result()) is not None:
            points.append(point)
    logger.info(
        "Saved %d of %d running rollouts in %.1fs",
        len(points),
        len(rollouts),
        time.monotonic() - started,
    )
    if hold and watchdog:
        arm_hold_watchdogs(trace_ids)
    return points


def _disown_late(rollout: Rollout, task: asyncio.Future) -> None:
    if not task.cancelled() and (point := task.result()) is not None:
        rollout.disown(point)


def arm_hold_watchdogs(trace_ids: Collection[str] | None = None) -> None:
    """Start the self-release of every rollout (or only those in `trace_ids`) a
    `save_all(hold=True)` holds, for an owner that does more work before it can
    `release_all`."""
    for rollout in _live(trace_ids):
        rollout.arm_hold_watchdog()
