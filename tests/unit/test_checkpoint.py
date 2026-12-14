"""Rollout checkpointing: when a rollout takes checkpoints, what `rewind` restores, and
what a restored attempt must not redo."""

import asyncio
import contextlib
import pickle
import time
from types import SimpleNamespace
from typing import Literal
from unittest.mock import AsyncMock

import pytest

import verifiers.v1 as vf
import verifiers.v1.agent as agent_module
from verifiers.v1.clients import ModelContext, ModelRoute
from verifiers.v1.configs.agent import RolloutCheckpointConfig
from verifiers.v1.configs.client import EvalClientConfig
from verifiers.v1.graph import MessageNode
from verifiers.v1.restore import open_restore, restorable, restore_entry, unsaveable
from verifiers.v1.rollout import Rollout, kept
from verifiers.v1.runtimes.backends.prime import PrimeBackend
from verifiers.v1.runtimes.base import Program
from verifiers.v1.runtimes.deployment import Deployment
from verifiers.v1.session import IdempotentRequest, ReplayResponse, RolloutSession
from verifiers.v1.trace import (
    Checkpoint,
    InterceptRecord,
    ModelCall,
    TimeSpan,
    TraceTask,
)
from verifiers.v1.types import (
    AssistantMessage,
    ToolCall,
    ToolMessage,
    UserMessage,
)


def make_trace() -> vf.Trace:
    trace = vf.Trace(
        agent=vf.AgentInfo(config=vf.AgentConfig()),
        task=TraceTask(type="TaskData", data=vf.TaskData(idx=0, prompt="q")),
    )
    trace.nodes.append(MessageNode(parent=None, message=UserMessage(content="q")))
    trace.nodes.append(
        MessageNode(
            parent=0,
            message=AssistantMessage(
                content="",
                tool_calls=[ToolCall(id="c1", name="bash", arguments="{}")],
            ),
            sampled=True,
        )
    )
    trace.calls.append(ModelCall(node=1, time=TimeSpan(start=10.0, end=40.0)))
    return trace


def held(trace: vf.Trace, **fields) -> dict:
    """A checkpoint's session data (`RolloutSession.checkpoint`) for `trace` as is."""
    return {
        "state": trace.state.model_dump(mode="json"),
        "info": dict(trace.info),
        "rewrites": (len(trace.request_rewrites), len(trace.response_rewrites)),
        **fields,
    }


def test_rewind_restores_info_with_state():
    trace = make_trace()
    checkpoint = Checkpoint(
        id="ck",
        snapshots={"workspace": vf.Snapshot(id="ck")},
        node=1,
        session=held(trace, info={"setup": "nonce"}),
    )
    trace.checkpoints.append(checkpoint)
    trace.info = {"setup": "nonce", "scoring_skipped": "stale"}
    trace.rewind(checkpoint)
    assert trace.info == {"setup": "nonce"}


def test_rewind_keeps_the_dropped_turns_calls():
    trace = make_trace()
    checkpoint = Checkpoint(
        id="ck", snapshots={"workspace": vf.Snapshot(id="ck")}, node=0
    )
    trace.checkpoints.append(checkpoint)
    trace.rewind(checkpoint)
    assert len(trace.nodes) == 1
    assert [call.node for call in trace.calls] == [None]


def test_rewind_drops_the_rewrite_records_of_the_turns_it_cuts():
    trace = make_trace()
    trace.request_rewrites.append(InterceptRecord(handler="before"))
    checkpoint = Checkpoint(
        id="ck1",
        snapshots={"workspace": vf.Snapshot(id="ck1")},
        node=1,
        session=held(trace),
    )
    trace.checkpoints.append(checkpoint)
    trace.request_rewrites.append(InterceptRecord(handler="after"))
    trace.response_rewrites.append(InterceptRecord(handler="after"))
    trace.rewind(checkpoint)
    assert [r.handler for r in trace.request_rewrites] == ["before"]
    assert trace.response_rewrites == []


def test_rewind_drops_the_later_checkpoints_at_the_same_node():
    trace = make_trace()
    older = Checkpoint(
        id="older", node=1, snapshots={"workspace": vf.Snapshot(id="older")}
    )
    target = Checkpoint(
        id="target", node=1, snapshots={"workspace": vf.Snapshot(id="target")}
    )
    later = Checkpoint(
        id="later", node=1, snapshots={"workspace": vf.Snapshot(id="later")}
    )
    trace.checkpoints.extend([older, target, later])
    assert trace.rewind(target) == [vf.Snapshot(id="later")]
    assert [c.id for c in trace.checkpoints] == ["older", "target"]


def test_restored_span_counts_only_its_own_calls():
    trace = make_trace()
    trace.timing.agent.start, trace.timing.agent.end = 100.0, 120.0
    trace.calls.append(ModelCall(time=TimeSpan(start=105.0, end=110.0)))
    trace.split_agent_time()
    assert trace.timing.agent.model.duration == 5.0
    assert trace.timing.agent.harness.duration == 15.0


def test_agent_time_splits_off_the_checkpoint_hold():
    trace = make_trace()
    trace.timing.agent.start, trace.timing.agent.end = 100.0, 120.0
    trace.calls.append(ModelCall(time=TimeSpan(start=105.0, end=110.0)))
    trace.checkpoints += [
        Checkpoint(
            id="old",
            snapshots={"workspace": vf.Snapshot(id="old")},
            time=TimeSpan(start=87.0),
            captured=88.0,
            held=3.0,
        ),
        # Named at 105.8, while the box was held from 105.5 until it ran again at 107.
        Checkpoint(
            id="new",
            snapshots={"workspace": vf.Snapshot(id="new")},
            time=TimeSpan(start=105.5),
            captured=105.8,
            held=1.5,
        ),
    ]
    trace.split_agent_time()
    assert trace.timing.agent.checkpoint.duration == 1.5
    assert trace.timing.agent.model.duration == 3.5
    assert trace.timing.agent.harness.duration == 15.0


class SlowBackend:
    """Stops the box for a snapshot until the test lets it run again; the snapshot
    becomes durable when the test says so."""

    def __init__(self) -> None:
        self.durable = asyncio.Event()
        self.stopped = asyncio.Event()
        """Set once a snapshot has stopped the box."""
        self.running = asyncio.Event()
        """A snapshot returns when this is set: the box runs again."""
        self.fail = False
        self.stop_fails = False
        """The box never stops: the snapshot fails after it was named."""
        self.taken = 0
        self.deleted: list[str] = []
        self.stray_snapshots: list[vf.Snapshot] = []

    def snapshot_pace(self, vms=1):
        return contextlib.nullcontext()

    async def snapshot_network(self, peers, taken=None) -> list[vf.Snapshot]:
        assert len(peers) == 1
        self.taken += 1
        parts = [vf.Snapshot(id=f"ck{self.taken}{suffix}") for suffix in ("", "-h")]
        # Like a Prime box: the snapshot is named before the box stops, and teardown
        # frees it until it is durable.
        self.stray_snapshots.extend(parts)
        if taken is not None:
            taken(parts)
        self.stopped.set()
        await self.running.wait()
        if self.stop_fails:
            raise RuntimeError("pause failed")
        return parts

    async def wait_snapshot(self, snapshot: vf.Snapshot) -> int | None:
        await self.durable.wait()
        if self.fail:
            raise RuntimeError("upload failed")
        self.stray_snapshots.remove(snapshot)
        return 1024

    async def discard_snapshots(self, snapshots: list[vf.Snapshot]) -> list[str]:
        ids = [snapshot.id for snapshot in snapshots]
        self.deleted += ids
        return ids


class FakeSessionHandle:
    upstream = "https://tunnel.example"

    def __init__(self) -> None:
        self.state = {
            "dir": "/tmp/vf-session/t",
            "url": "http://127.0.0.1:4000",
            "control_socket": "/tmp/vf-session/t/control.sock",
        }
        self.rerouted: list[str] = []

    async def quiesce(self) -> dict:
        return {"settled": True, "state_dirty": False, "pending_outcomes": []}

    async def resume(self) -> None:
        return None

    async def configure(
        self,
        *,
        gateway_url: str | None = None,
        gateway_token: str | None = None,
        workspace_auth: dict | None = None,
        abort_inflight: bool = False,
    ) -> None:
        del gateway_token, workspace_auth, abort_inflight
        self.rerouted.append(gateway_url or self.upstream)

    async def hold_tools(self, timeout: float) -> bool:
        del timeout
        return True

    async def release_tools(self, *, attempts: int = 5) -> None:
        del attempts

    async def failure(self):
        return None


def make_rollout(
    interval: float = 60,
    keep: Literal["last"] | int = "last",
    *,
    running: bool = True,
    stops: bool = False,
) -> tuple[Rollout, SlowBackend, RolloutSession]:
    """A rollout that takes snapshots, with or without a harness segment that runs.
    With `stops`, a snapshot keeps the box stopped until the test sets
    `backend.running`."""
    backend = SlowBackend()
    if not stops:
        backend.running.set()
    job = {"job_id": "j1"} if running else None
    run = Rollout.__new__(Rollout)
    run.trace = make_trace()  # one turn so far
    run.runtime = SimpleNamespace(backend=backend)  # type: ignore[assignment]
    session = RolloutSession(
        route=ModelRoute(ModelContext(model="m", client=EvalClientConfig())),
        trace=run.trace,
    )
    run._session = session
    run._harness_session = SimpleNamespace(  # type: ignore[assignment]
        memory_state=lambda: None if job is None else {"job": job}
    )
    run._remote_session = FakeSessionHandle()  # type: ignore[assignment]
    run._secret = "box-secret"
    run._checkpointing = RolloutCheckpointConfig(interval=interval, keep=keep)
    run._inherited_checkpoints = 0
    run._durable = {}
    run._captures = set()
    run._closed = False
    run._closing = asyncio.Event()
    run._opened = True
    run._memory = True
    run.unsaveable = None
    run.save_skipped = None
    run._hold_id = None
    run._release_timer = None
    run._unheld = asyncio.Event()
    run._unheld.set()
    run._last_capture = -float("inf")
    run._snapshot_request = asyncio.Lock()
    run._snapshot_timer = None
    run._agent_time_spent = 0.0
    run._segment_start = None
    run._deadline = None
    run._hold_started = None
    run._hold_deadline = None
    run._held_time = 0.0
    run._capturing = asyncio.Lock()
    run._state_unsaved = None
    run._tools_busy = False
    deployment = Deployment.__new__(Deployment)
    deployment.execution_backend = backend  # type: ignore[assignment]
    deployment.harness_backend = SlowBackend()  # type: ignore[assignment]
    deployment.borrowed_runtime = None
    deployment.tool_vms = {}
    deployment.target_backends = {"main": backend}  # type: ignore[assignment]
    run.deployment = deployment
    run._components = []
    run._urls = {}
    run._tool_endpoints = {}
    run._remote_session_finalized = False
    run._harness_runtime = None
    run._pruning = asyncio.Lock()
    run.deleted_snapshots = set()
    run.rewound_snapshots = []
    run.restored_turns = None
    return run, backend, session


async def test_harness_metrics_never_run_in_the_workspace():
    run, _, _ = make_rollout()
    run.harness = AsyncMock()
    await run._score_harness()
    run.harness.score.assert_not_awaited()
    run._harness_runtime = object()
    run._timeouts = SimpleNamespace(scoring=None)
    await run._score_harness()
    run.harness.score.assert_awaited_once_with(run.trace, run._harness_runtime)


def test_replayed_hook_updates_are_atomic_and_applied_once():
    run, _, _ = make_rollout()
    outcome = {
        "node": 1,
        "outcome_id": "id",
        "response_rewrites": [{"handler": "trim"}],
    }
    state = {"pending_outcomes": [outcome]}
    outcome["metrics"] = {"score": "bad"}
    with pytest.raises(ValueError):
        run._apply_remote_state(state)
    assert not run.trace.response_rewrites
    outcome["metrics"] = {"score": 1}
    run._apply_remote_state(state)
    # A gateway request in flight during the pause can report this outcome again.
    saved = run._session.checkpoint()
    run._session.applied_outcome_ids.clear()
    run._session.restore(saved)
    run._apply_remote_state(state)
    assert run.trace.metrics["score"] == 1
    assert [r.handler for r in run.trace.response_rewrites] == ["trim"]


async def test_timer_captures_without_a_model_call_and_owner_reuses_it():
    run, backend, session = make_rollout()
    backend.durable.set()
    run._segment_start = asyncio.get_running_loop().time()
    run._schedule_snapshot()
    await asyncio.wait_for(backend.stopped.wait(), 1)
    await run._settle_checkpoints(wait=True)
    run._snapshot_timer.cancel()
    before = run._last_capture
    saved = await run.save(hold=True)
    assert saved is not None and restore_entry(saved)["id"] == "ck1"
    assert backend.taken == 1 and run._last_capture == before
    assert not session.flowing.is_set()
    run.release()
    assert session.flowing.is_set()


async def test_held_save_exports_a_fresh_snapshot_before_it_is_durable():
    """A held save returns once the box runs again, not once its snapshot is uploaded:
    a save of thousands of boxes would otherwise wait for every upload. It exports a
    snapshot of this attempt, not one an earlier attempt restored from."""
    run, backend, _ = make_rollout()
    inherited = await run._checkpoint()
    assert inherited is not None
    backend.durable.set()
    await run._settle_checkpoints(wait=True)
    inherited.restored = True
    run._inherited_checkpoints = len(run.trace.checkpoints)

    backend.durable.clear()
    saved = await asyncio.wait_for(run.save(hold=True), 1)
    assert saved is not None and not inherited.pinned
    entry = restore_entry(saved)
    assert entry["id"] != inherited.id and entry["pinned"] and not entry["time"]["end"]
    run.release()
    backend.durable.set()
    await run._settle_checkpoints(wait=False)


async def test_a_failed_upload_leaves_the_owners_snapshot_to_the_owner():
    """A snapshot the owner holds is the owner's to delete, also when its upload
    fails after the save returned: the box's teardown does not free it, and the
    owner's restore finds it is not durable and starts the rollout over."""
    run, backend, session = make_rollout()
    backend.fail = True
    saved = await run.save(hold=True)
    assert saved is not None
    snapshot = restore_entry(saved)["snapshots"]["workspace"]
    run.release()
    backend.durable.set()
    await run._settle_checkpoints(wait=False)
    assert not run.trace.checkpoints and session.flowing.is_set()
    assert all(stray.id != snapshot["id"] for stray in backend.stray_snapshots)


async def test_released_save_does_not_reapply_its_hold():
    """A release can arrive while the save still waits to take its snapshot. The
    release ends the hold, and the save does not hold the box again later."""
    run, _, session = make_rollout()
    with session.committing():
        saving = asyncio.create_task(run.save(hold=True))
        await asyncio.sleep(0.01)
        assert not saving.done() and not run._unheld.is_set()
        run.release()
    saved = await saving
    assert saved is not None
    await asyncio.gather(*run._captures)
    assert session.flowing.is_set()
    assert run._release_timer is None


async def test_a_save_returns_before_the_box_stops():
    """The owner gets the restore point once the snapshot is named. The box keeps
    its hold until it runs again, also past the owner's release. Only then does the
    wait for the snapshot's upload start."""
    run, backend, session = make_rollout(stops=True)
    backend.durable.set()
    saved = await asyncio.wait_for(run.save(hold=True), 1)
    assert saved is not None and backend.stopped.is_set()
    (checkpoint,) = run.trace.checkpoints
    assert checkpoint.pinned and run._durable == {}
    run.release()
    assert not session.flowing.is_set()
    backend.running.set()
    await run._settle_checkpoints(wait=True)
    assert session.flowing.is_set() and checkpoint.time.end
    assert run._remote_session.rerouted == [FakeSessionHandle.upstream]


async def test_a_snapshot_that_fails_after_it_was_named_is_freed_with_the_box():
    """A box that never stops leaves the owner a restore point nothing continues.
    The rollout drops it and the box's teardown frees it. The owner's restore from
    it then starts over."""
    run, backend, session = make_rollout(stops=True)
    backend.stop_fails = True
    saved = await asyncio.wait_for(run.save(hold=True), 1)
    assert saved is not None
    backend.running.set()
    await asyncio.gather(*run._captures)
    assert not run.trace.checkpoints and run._durable == {}
    assert backend.stray_snapshots == [vf.Snapshot(id="ck1"), vf.Snapshot(id="ck1-h")]
    assert not session.flowing.is_set()
    run.release()
    assert session.flowing.is_set()


async def test_disowning_a_late_save_preserves_the_next_owners_hold():
    run, backend, session = make_rollout()
    await run._checkpoint()
    first = asyncio.create_task(run.save(hold=True))
    await asyncio.sleep(0)
    run.release()
    second = asyncio.create_task(run.save(hold=True))
    await asyncio.sleep(0)
    backend.durable.set()
    old, current = await asyncio.gather(first, second)
    assert old is not None and current is not None
    assert restore_entry(old)["id"] != restore_entry(current)["id"]
    run.disown(old)
    assert not session.flowing.is_set() and not run._unheld.is_set()
    run.release()
    assert session.flowing.is_set()


async def test_save_takes_a_fresh_snapshot_when_the_timed_one_expired(monkeypatch):
    """A held save adopts a timed snapshot only while it is younger than the interval;
    an older one would make a resume repeat more than an interval of work."""
    run, backend, _ = make_rollout(interval=60)
    point = await run._checkpoint()
    assert point is not None
    monkeypatch.setattr("verifiers.v1.rollout.time.time", lambda: point.captured + 61)
    saved = await run.save(hold=True)
    assert saved is not None and restore_entry(saved)["id"] == "ck2"
    assert not point.pinned and backend.taken == 2
    run.release()
    backend.durable.set()
    await run._settle_checkpoints(wait=True)


async def test_checkpoint_becomes_durable_in_the_background():
    run, backend, _ = make_rollout(interval=60)
    checkpoint = await run._checkpoint()
    assert checkpoint is not None and checkpoint.captured
    assert checkpoint.time.end == 0 and checkpoint.bytes is None
    backend.durable.set()
    await run._settle_checkpoints(wait=True)
    assert checkpoint.time.end and checkpoint.bytes == 2048
    assert run.trace.checkpoints == [checkpoint]


async def test_a_checkpoint_that_never_becomes_durable_is_dropped():
    run, backend, _ = make_rollout(interval=60)
    await run._checkpoint()
    backend.fail = True
    backend.durable.set()
    await run._settle_checkpoints(wait=True)
    assert run.trace.checkpoints == []


async def test_settling_without_a_retry_stops_waiting():
    run, _, _ = make_rollout(interval=60)
    checkpoint = await run._checkpoint()
    await asyncio.wait_for(run._settle_checkpoints(wait=False), timeout=1)
    assert run._durable == {}
    assert run.trace.checkpoints == [checkpoint] and checkpoint.time.end == 0


async def test_a_closing_run_takes_no_checkpoint():
    run, backend, _ = make_rollout(interval=60)
    capture = asyncio.create_task(run._checkpoint())
    run._closed = True
    await run._settle_checkpoints(wait=True)
    assert await capture is None
    assert backend.taken == 0 and run.trace.checkpoints == []


def durable(*ids: str, deleted: tuple[str, ...] = ()) -> list[Checkpoint]:
    return [
        Checkpoint(
            id=i,
            snapshots={"workspace": vf.Snapshot(id=i)},
            time=TimeSpan(start=1.0, end=2.0),
            deleted=i in deleted,
        )
        for i in ids
    ]


def test_keep_policies():
    checkpoints = durable("a", "b", "c", "d", "e")
    assert kept(checkpoints, "last") == {"e"}
    assert kept(checkpoints, 1) == {"a", "b", "c", "d", "e"}
    assert kept(checkpoints, 2) == {"a", "c", "e"}
    assert kept(checkpoints, 3) == {"a", "d", "e"}
    # Deleted and not yet durable snapshots are never kept.
    pending = [
        *durable("a", "b", deleted=("a",)),
        Checkpoint(id="c", snapshots={"workspace": vf.Snapshot(id="c")}),
    ]
    assert kept(pending, 1) == {"b"}


def test_an_owners_snapshots_do_not_shift_the_keep_policy():
    checkpoints = durable("a", "o1", "b", "o2", "c", "d", "e")
    for checkpoint in checkpoints:
        checkpoint.pinned = checkpoint.id.startswith("o")
    assert kept(checkpoints, 2) == {"a", "c", "e"}


async def test_a_durable_snapshot_prunes_the_older_ones():
    run, backend, _ = make_rollout(keep="last")
    run.trace.checkpoints = durable("old1", "old2")
    run.rewound_snapshots = [vf.Snapshot(id="rewound")]
    backend.durable.set()
    newest = await run._checkpoint()
    await run._settle_checkpoints(wait=True)
    assert sorted(backend.deleted) == ["old1", "old2", "rewound"]
    assert [c.id for c in run.trace.checkpoints if not c.deleted] == [newest.id]
    assert run.deleted_snapshots == {"old1", "old2", "rewound"}


def gated(harness: str, runtime: vf.RuntimeConfig, **checkpoint) -> vf.Agent:
    return vf.Agent(
        vf.AgentConfig(
            model="test-model",
            harness={"id": harness},
            runtime=runtime,
            checkpoint=RolloutCheckpointConfig(**checkpoint),
        )
    )


async def test_no_snapshot_at_turns_by_default():
    run, backend, _ = make_rollout()
    run._checkpointing = RolloutCheckpointConfig()
    assert await run._checkpoint() is None
    assert backend.taken == 0


async def test_a_call_asked_again_takes_no_second_snapshot():
    run, backend, _ = make_rollout(interval=60)
    first = await run._checkpoint()
    assert first is not None and backend.taken == 1
    # The same call comes again (the snapshot reset the box's connections).
    assert await run._checkpoint() is None
    assert backend.taken == 1


def test_checkpointing_is_on_by_default():
    assert vf.AgentConfig().checkpoint == RolloutCheckpointConfig()
    assert RolloutCheckpointConfig().interval is None
    assert gated("bash", vf.PrimeConfig())._checkpointing() is not None


def test_unsupported_checkpointing_warns_once(caplog, monkeypatch):
    monkeypatch.setattr(agent_module, "_checkpointing_warned", set())
    for _ in range(2):
        assert gated("bash", vf.SubprocessConfig())._checkpointing() is None
        assert gated("browser-use", vf.PrimeConfig())._checkpointing() is None
    warnings = [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]
    assert warnings == [
        (
            "rollout checkpointing is off: the 'subprocess' runtime takes no memory "
            "snapshots; a failed rollout retries from the start"
        ),
        (
            "rollout checkpointing is off: harness 'browser-use' cannot continue from "
            "a memory snapshot; a failed rollout retries from the start"
        ),
    ]


async def test_a_snapshot_holds_every_reply_until_the_box_runs_again():
    run, backend, session = make_rollout(stops=True)
    session.idempotent_requests = {
        "retry:/v1/chat/completions:aa": IdempotentRequest(
            binding=("/v1/chat/completions", b"aa"),
            response=ReplayResponse(200, b"{}", "application/json"),
            completed_at=time.monotonic(),
        ),
        "old": IdempotentRequest(
            binding=("/v1/chat/completions", b"bb"),
            response=ReplayResponse(200, b"{}", "application/json"),
            completed_at=time.monotonic() - 3600,
            sent=True,
        ),
        "open": IdempotentRequest(binding=("/v1/chat/completions", b"cc")),
    }
    capture = asyncio.create_task(run._checkpoint())
    await backend.stopped.wait()
    # The box is stopped: nothing it asked for may be answered.
    assert not session.flowing.is_set()
    assert run._remote_session.rerouted == []
    backend.running.set()
    checkpoint = await capture
    await asyncio.gather(*run._captures)
    assert session.flowing.is_set()
    # The stop killed the box's connections: its session daemon opens new ones.
    assert run._remote_session.rerouted == ["https://tunnel.example"]
    assert checkpoint.workspace == vf.Snapshot(id="ck1")
    assert checkpoint.node == len(run.trace.nodes) - 1
    assert checkpoint.session is not None
    assert checkpoint.session["live"] == {
        "program": {"job": {"job_id": "j1"}},
        "harness_session": run._remote_session.state,
        "secret": "box-secret",
    }
    # Only a reply the box may not have received yet is kept for its restore.
    assert list(checkpoint.session["replays"]) == ["retry:/v1/chat/completions:aa"]
    assert not checkpoint.pinned


async def test_no_memory_snapshot_without_a_running_segment():
    run, backend, session = make_rollout(running=False)
    assert await run._checkpoint() is None
    assert backend.taken == 0 and session.flowing.is_set()


async def test_a_failed_memory_snapshot_lets_replies_flow_again():
    run, backend, session = make_rollout()

    async def failing(peers, taken=None):
        raise vf.SandboxError("pause refused")

    backend.snapshot_network = failing  # type: ignore[method-assign]
    assert await run._checkpoint() is None
    assert session.flowing.is_set() and run.trace.checkpoints == []


async def test_save_returns_a_trace_another_process_can_continue():
    run, backend, session = make_rollout()
    session.pinned_tool_results = {
        ("prefix", "c1"): ToolMessage(tool_call_id="c1", content="pinned")
    }
    run.trace.info = {"nonce": "n"}
    denied = ToolMessage(tool_call_id="c2", content="denied")
    session.tool_decisions = {("prefix", "c1"): None, ("prefix", "c2"): denied}
    session.gated_tools = {("prefix", "c1")}
    session.tool_issuers[("prefix", "c1")] = {0}
    session.tool_dialects[0] = "chat_completions"
    session.prepared_users["user-key"] += 1
    backend.running.set()
    backend.durable.set()
    saved = await run.save()
    assert saved is not None
    (checkpoint,) = run.trace.checkpoints
    assert checkpoint.pinned
    # The running rollout's own trace does not carry the session data.
    assert "session" not in run.trace.model_dump()["checkpoints"][0]

    run.trace.request_rewrites.append(InterceptRecord(handler="after"))
    saved = pickle.loads(pickle.dumps(restorable(run.trace, checkpoint)))
    assert saved["id"] == run.trace.id
    assert restore_entry(saved)["snapshots"] == {
        "workspace": {"id": "ck1"},
        "harness": {"id": "ck1-h"},
    }
    task = vf.Task(vf.TaskData(idx=0, prompt="q"))
    trace, restored = open_restore(saved, task)
    assert trace.id == run.trace.id and trace.num_turns == run.trace.num_turns
    assert restored is trace.checkpoints[0] and restored.pinned
    assert restored.agent_time == checkpoint.agent_time
    # The owner offers it, so a later retry of the restored run can pick it again.
    assert restored.time.end
    assert restored.session is not None and checkpoint.session is not None
    assert restored.session["live"] == checkpoint.session["live"]
    fresh = RolloutSession(
        route=ModelRoute(ModelContext(model="m", client=EvalClientConfig())),
        trace=trace,
    )
    fresh.restore(restored.session)
    assert fresh.pinned_tool_results == session.pinned_tool_results
    assert fresh.tool_decisions == {("prefix", "c1"): None, ("prefix", "c2"): denied}
    assert fresh.gated_tools == {("prefix", "c1")}
    # A request that names no path reaches the pin's node through its issuer.
    assert fresh.tool_issuers == {("prefix", "c1"): {0}}
    assert fresh.tool_dialects == {0: "chat_completions"}
    assert fresh.prepared_users == {"user-key": 1}
    # The restored trace rewinds to the point like a retry's: the rewrite record
    # made after the save goes, the info comes back.
    trace.info = {}
    assert trace.rewind(restored) == []
    assert trace.info == {"nonce": "n"}
    assert trace.request_rewrites == []


async def test_save_returns_before_the_snapshot_is_durable():
    """The owner gets the restore point once the box runs again; the snapshot becomes
    durable in the background, and the rollout's teardown waits for it."""
    run, backend, _ = make_rollout()
    backend.running.set()
    point = await run.save()
    (checkpoint,) = run.trace.checkpoints
    assert point is not None and not checkpoint.time.end
    backend.durable.set()
    await run._settle_checkpoints(wait=False)
    assert checkpoint.time.end


async def test_a_state_that_does_not_serialize_names_the_skip():
    """The task state lives on the host and a restore needs it: a state that does not
    serialize rules the snapshot out, before the box is paused, and says so."""
    run, backend, session = make_rollout()
    backend.running.set()
    run.trace.state.artifacts = {"blob": b"\xff\xfe"}  # not UTF-8, so not JSON
    assert await run.save(hold=True) is None
    assert run.save_skipped == "its task state cannot be serialized"
    assert backend.taken == 0 and not run.trace.checkpoints
    assert session.flowing.is_set() and run._unheld.is_set() and run._hold_id is None
    run.trace.state.artifacts = {}
    assert await run.save() is not None and run._state_unsaved is None


async def test_a_held_save_answers_the_box_only_after_release():
    run, backend, session = make_rollout()
    backend.running.set()
    backend.durable.set()
    assert await run.save(hold=True) is not None
    assert not session.flowing.is_set()
    # A checkpoint of the run's own under the hold does not end it.
    await run._checkpoint()
    await asyncio.gather(*run._captures)
    assert not session.flowing.is_set()
    run.release()
    assert session.flowing.is_set() and run._release_timer is None


async def test_a_held_save_all_arms_the_watchdog_once_every_save_is_in(monkeypatch):
    """A save of many rollouts takes minutes: a watchdog armed at each rollout's own
    save would let the first ones go on before the owner has them all. `save_all`
    arms the watchdogs when it returns, or leaves them to the owner."""
    from verifiers.v1 import restore

    first, first_backend, first_session = make_rollout()
    second, second_backend, _ = make_rollout()
    for backend in (first_backend, second_backend):
        backend.running.set()
        backend.durable.set()
    monkeypatch.setattr(restore, "LIVE", {first, second})
    armed = []
    for run in (first, second):
        monkeypatch.setattr(run, "arm_hold_watchdog", lambda run=run: armed.append(run))

    saves = await restore.save_all(hold=True, watchdog=False)
    assert len(saves) == 2 and armed == []
    assert first._release_timer is None and not first_session.flowing.is_set()
    restore.arm_hold_watchdogs()
    assert set(armed) == {first, second}

    armed.clear()
    for run in (first, second):
        run.release()
    assert len(await restore.save_all(hold=True)) == 2
    assert set(armed) == {first, second}


async def test_a_save_past_the_timeout_goes_back_to_its_rollout(monkeypatch):
    """`save_all` returns at its timeout without the late saves. Each late save
    gives its snapshot and hold back to its rollout when it ends."""
    from verifiers.v1 import restore

    fast, fast_backend, _ = make_rollout()
    slow, slow_backend, slow_session = make_rollout()
    for backend in (fast_backend, slow_backend):
        backend.running.set()
        backend.durable.set()
    monkeypatch.setattr(restore, "LIVE", {fast, slow})
    skipped: dict[str, int] = {}
    with slow_session.committing():
        saves = await restore.save_all(skipped, hold=True, watchdog=False, timeout=0.05)
    assert len(saves) == 1 and saves[0]["id"] == fast.trace.id
    assert skipped == {"its save took longer than 0.05s": 1}
    await asyncio.sleep(0.05)
    (checkpoint,) = slow.trace.checkpoints
    assert not checkpoint.pinned
    assert slow_session.flowing.is_set() and slow._hold_id is None


async def test_a_release_does_not_answer_a_box_that_another_snapshot_stops():
    run, backend, session = make_rollout()
    backend.running.set()
    backend.durable.set()
    assert await run.save(hold=True) is not None
    # A turn later the rollout takes a snapshot of its own, and the owner releases
    # while the box is stopped for it.
    run.trace.nodes.append(MessageNode(parent=1, message=UserMessage(content="go")))
    run._last_capture = -float("inf")
    backend.running.clear()
    backend.stopped.clear()
    capture = asyncio.create_task(run._checkpoint())
    await backend.stopped.wait()
    run.release()
    assert not session.flowing.is_set()
    backend.running.set()
    assert await capture is not None
    await asyncio.gather(*run._captures)
    assert session.flowing.is_set()


async def test_a_cancelled_held_save_does_not_hold_the_box():
    """A save cancelled before its snapshot is named leaves the snapshot to the
    rollout. The snapshot is unpinned, and the box gets replies once it runs."""
    run, backend, session = make_rollout(stops=True)
    with session.committing():
        saving = asyncio.create_task(run.save(hold=True))
        await asyncio.sleep(0.01)
        saving.cancel()
        assert (await asyncio.gather(saving, return_exceptions=True))[0] is not None
    assert saving.cancelled()
    await asyncio.wait_for(backend.stopped.wait(), 1)
    backend.running.set()
    await asyncio.gather(*run._captures)
    (checkpoint,) = run.trace.checkpoints
    assert not checkpoint.pinned
    assert session.flowing.is_set()
    assert run._hold_id is None and run._release_timer is None


async def test_a_snapshot_waits_for_each_turn_that_is_committing():
    """A reply that is on the trace can always be sent again: the snapshot records
    the trace only once the turn has stored its reply for replay."""
    run, backend, session = make_rollout()
    binding = ("/v1/chat/completions", b"digest")
    with session.committing():
        capture = asyncio.create_task(run._checkpoint())
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        assert backend.taken == 0 and not session.flowing.is_set()
    # Another commit starts after the first wakes the snapshot and before it resumes.
    with session.committing():
        run.trace.nodes.append(MessageNode(parent=1, message=UserMessage(content="go")))
        await asyncio.sleep(0)
        assert not backend.stopped.is_set()
        session.idempotent_requests["k"] = IdempotentRequest(
            binding=binding,
            response=ReplayResponse(200, b"{}", "application/json"),
            completed_at=0.0,
        )
    checkpoint = await capture
    assert checkpoint is not None and checkpoint.node == 2
    # The reply was committed long ago by the clock and never sent: it is kept.
    assert checkpoint.session is not None
    assert checkpoint.session["replays"] == {
        "k": (*binding, 200, b"{}", "application/json")
    }


async def test_elapsed_interval_captures_again_on_the_same_node():
    run, backend, _ = make_rollout(interval=120)
    first = await run._checkpoint()
    assert first is not None
    run._last_capture -= 121
    second = await run._checkpoint()
    assert second is not None and first.node == second.node
    assert backend.taken == 2


async def test_a_finished_segment_waits_for_the_owners_release():
    """An owner records a saved rollout as running, so the rollout does not finish
    while the owner still holds it."""
    run, backend, _ = make_rollout()
    backend.durable.set()
    assert await run.save(hold=True) is not None

    async def turn(messages):
        return None

    run._harness_session = SimpleNamespace(turn=turn)  # type: ignore[assignment]
    segment = asyncio.create_task(run._turn(None))
    await asyncio.sleep(0.01)
    assert not segment.done()
    run.release()
    assert await segment is False


async def test_a_save_whose_program_ended_is_skipped():
    run, backend, session = make_rollout()
    backend.durable.set()
    states = iter(
        [
            {"job": {"job_id": "j1"}},
            {"job": {"job_id": "j1"}},
            None,
            {"job": {"job_id": "j1"}},
        ]
    )
    run._harness_session = SimpleNamespace(memory_state=lambda: next(states, None))  # type: ignore[assignment]
    assert await run.save(hold=True) is None
    assert run.save_skipped == "its harness program ended during the save"
    await asyncio.gather(*run._captures)
    (checkpoint,) = run.trace.checkpoints
    assert not checkpoint.pinned
    assert session.flowing.is_set() and run._hold_id is None


async def test_a_snapshot_dropped_before_the_save_resumes_is_no_restore_point():
    """A backend can name a snapshot and fail before the save runs again. The save
    then returns no restore point, and the box's teardown frees the snapshot."""
    run, backend, session = make_rollout()

    async def named_then_failed(peers, taken=None):
        parts = [vf.Snapshot(id="ck1"), vf.Snapshot(id="ck1-h")]
        backend.stray_snapshots.extend(parts)
        taken(parts)
        raise vf.SandboxError("pause failed")

    backend.snapshot_network = named_then_failed  # type: ignore[method-assign]
    assert await run.save(hold=True) is None
    await asyncio.gather(*run._captures)
    assert run.save_skipped == "its memory snapshot failed"
    assert not run.trace.checkpoints and backend.stray_snapshots == [
        vf.Snapshot(id="ck1"),
        vf.Snapshot(id="ck1-h"),
    ]
    assert session.flowing.is_set() and run._hold_id is None


async def test_a_timed_snapshot_whose_program_ends_while_the_box_stops_is_dropped():
    """No owner holds the snapshot, and no program is left to continue. The rollout
    drops the snapshot, and its box's teardown frees it."""
    run, backend, session = make_rollout(stops=True)
    assert await run._checkpoint() is not None
    run._harness_session = SimpleNamespace(memory_state=lambda: None)  # type: ignore[assignment]
    backend.running.set()
    await asyncio.gather(*run._captures)
    assert not run.trace.checkpoints and run._durable == {}
    assert backend.stray_snapshots == [vf.Snapshot(id="ck1"), vf.Snapshot(id="ck1-h")]
    assert session.flowing.is_set()


async def test_an_owners_snapshot_outlives_the_end_of_its_program():
    """The owner already has the restore point and may have ended the rollout
    itself. The snapshot stays the owner's and becomes durable."""
    run, backend, session = make_rollout(stops=True)
    backend.durable.set()
    saved = await run.save(hold=True)
    assert saved is not None
    run._harness_session = SimpleNamespace(memory_state=lambda: None)  # type: ignore[assignment]
    backend.running.set()
    await run._settle_checkpoints(wait=False)
    (checkpoint,) = run.trace.checkpoints
    assert checkpoint.pinned and checkpoint.time.end
    assert backend.stray_snapshots == []
    run.release()
    assert session.flowing.is_set()


@pytest.mark.parametrize("remote", [True, False])
async def test_busy_save_skips_snapshot_and_releases_hold(remote, monkeypatch):
    run, backend, session = make_rollout()
    monkeypatch.setattr("verifiers.v1.session._SETTLE_SECONDS", 0.05)
    if remote:

        async def busy():
            return {"settled": False}

        monkeypatch.setattr(run._remote_session, "quiesce", busy)
        assert await run.save(hold=True) is None
    else:
        with session.committing():
            assert await run.save(hold=True) is None
    assert session.flowing.is_set()
    assert backend.taken == 0
    assert run.save_skipped == "a tool call was under way throughout the save"


async def test_a_failed_held_save_does_not_hold_the_box():
    run, backend, session = make_rollout()

    async def failing(peers, taken=None):
        raise vf.SandboxError("pause refused")

    backend.snapshot_network = failing  # type: ignore[method-assign]
    assert await run.save(hold=True) is None
    assert session.flowing.is_set()
    assert run.save_skipped == "its memory snapshot failed"


async def test_a_rollout_without_memory_snapshots_saves_nothing():
    run, backend, _ = make_rollout()
    run._memory, run.unsaveable = False, "the 'fake' runtime takes no memory snapshots"
    assert await run.save() is None
    assert backend.taken == 0
    assert run.save_skipped == "the 'fake' runtime takes no memory snapshots"


async def test_a_save_between_segments_names_its_reason():
    run, _, _ = make_rollout(running=False)
    assert await run.save() is None
    assert run.save_skipped == "its harness program is not running (setup or scoring)"


def test_unsaveable_names_what_rules_memory_snapshots_out():
    def reason(harness: str, runtime: vf.RuntimeConfig, **config) -> str | None:
        return unsaveable(
            vf.AgentConfig(harness={"id": harness}, runtime=runtime, **config)
        )

    assert reason("bash", vf.PrimeConfig()) is None
    assert reason("rlm", vf.PrimeConfig()) is None
    assert reason("bash", vf.SubprocessConfig()) == (
        "the 'subprocess' runtime takes no memory snapshots"
    )
    assert reason("browser-use", vf.PrimeConfig()) == (
        "harness 'browser-use' cannot continue from a memory snapshot"
    )
    assert reason("bash", vf.PrimeConfig(), checkpoint=None) == (
        "rollout checkpointing is off (agent.checkpoint)"
    )


async def test_an_owners_snapshot_outlives_the_rollout():
    """A pinned snapshot is not under the keep policy, is not deleted with the run's
    own, and becomes durable even when the run settles without a retry to wait for."""
    run, backend, _ = make_rollout()
    backend.running.set()
    saving = asyncio.create_task(run.save())
    await asyncio.sleep(0)
    while not run.trace.checkpoints:
        await asyncio.sleep(0)
    settling = asyncio.create_task(run._settle_checkpoints(wait=False))
    await asyncio.sleep(0)
    assert not settling.done()
    backend.durable.set()
    await settling
    assert await saving is not None
    (pinned,) = run.trace.checkpoints
    # A newer snapshot of the run's own, a turn later, does not prune the owner's.
    run.trace.nodes.append(MessageNode(parent=1, message=UserMessage(content="go")))
    run._last_capture = -float("inf")
    newest = await run._checkpoint()
    await run._settle_checkpoints(wait=True)
    assert backend.deleted == []
    assert kept(run.trace.checkpoints, "last") == {newest.id}
    assert not pinned.deleted


async def test_a_snapshot_records_the_agent_time_spent():
    run, _, _ = make_rollout()
    run._agent_time_spent = 30.0
    run._segment_start = asyncio.get_running_loop().time() - 5.0
    checkpoint = await run._checkpoint()
    assert checkpoint is not None
    # The finished segments and the running one up to the snapshot.
    assert 35.0 <= checkpoint.agent_time < 40.0


async def test_an_attached_program_can_be_snapshotted_again():
    """A box restored from a snapshot runs the program the host attaches to: it is the
    segment's program, so the restored rollout can be saved again."""
    backend = PrimeBackend.__new__(PrimeBackend)
    backend.info = SimpleNamespace(id="sb")  # type: ignore[assignment]
    backend._awake = asyncio.Event()
    backend._awake.set()
    backend._snapshots = 0

    async def attach_process(sandbox_id: str, session: str) -> str:
        return session

    backend._client = SimpleNamespace(attach_process=attach_process)  # type: ignore[assignment]
    program = Program()
    seen = []

    async def collect(process: str) -> None:
        seen.append(program.job)

    backend._collect = collect  # type: ignore[method-assign]
    await backend.attach(None, {"session": "s1"}, program=program)  # type: ignore[arg-type]
    assert seen == [{"session": "s1"}]
    assert program.job is None


async def test_restore_applies_egress_before_reconnecting_harness_session(monkeypatch):
    """On restore, prepare_execution must allow the new tunnel host before
    HarnessSessionHandle.configure reconnects the already-running session server."""
    import verifiers.v1.rollout as rollout_module
    from verifiers.v1.runtimes.backends import scoped_prime as scoped_prime_module
    from verifiers.v1.runtimes.backends.prime import PrimeRuntimeInfo
    from verifiers.v1.runtimes.base import RuntimeBackend

    events: list[str] = []

    class FakeBackend(RuntimeBackend):
        SUPPORTS_MEMORY_SNAPSHOTS = True
        network_restricted = True

        def __init__(self):
            super().__init__()
            self.config = vf.PrimeConfig()
            self.info = PrimeRuntimeInfo(id=f"sb-restored-{self.name}")

        @property
        def is_local(self) -> bool:
            return False

        async def start(self):
            return None

        async def stop(self):
            self.stopped = True

        async def discard_snapshots(self, snapshots):
            return []

        async def prepare_execution(self, routes, network=None):
            events.append(f"prepare_execution:{routes}")

        async def run(self, runtime, argv, env):
            raise AssertionError("unexpected run")

        async def exec(self, runtime, argv, env):
            raise AssertionError("unexpected exec")

        async def run_background(self, runtime, argv, env, log):
            raise AssertionError("unexpected run_background")

        async def read(self, runtime, path, max_bytes=None):
            raise AssertionError("unexpected read")

        async def write(self, runtime, path, data):
            raise AssertionError("unexpected write")

        @classmethod
        def restore_config(cls, config, snapshot):
            return config

    class FakeSessionClient:
        def __init__(self, runtime, name, *, running=None):
            self.url = running["url"]

        async def configure(self, *, gateway_url=None, **kwargs):
            events.append(f"session.configure:{gateway_url}")

        async def resume(self):
            events.append("session.resume")

        async def wait_connected(self):
            return None

        async def finalize(self):
            return {"state_dirty": False}

        async def stop(self, *, abandon: bool = False):
            pass

    async def fake_mint_workspace_auth(backend):
        del backend
        return {"gateway_url": "https://ws-gw.example", "token": "ws-tok"}

    @contextlib.asynccontextmanager
    async def fake_serve_interception(*args, **kwargs):
        yield ("https://new-tunnel.example", "new-secret", "state-secret")

    @contextlib.asynccontextmanager
    async def fake_serve_tools(*args, **kwargs):
        from verifiers.v1.mcp import MCPEndpoint

        yield {"external": MCPEndpoint("https://tools.example/mcp")}

    async def fake_resolve_agent_runtime(runtime, *args):
        return runtime

    import verifiers.v1.runtimes as runtimes_module
    import verifiers.v1.runtimes.strategies as strategies_module
    from verifiers.v1.harnesses import BashHarness, BashHarnessConfig

    monkeypatch.setattr(runtimes_module, "PrimeBackend", FakeBackend)
    monkeypatch.setattr(
        scoped_prime_module, "mint_workspace_auth", fake_mint_workspace_auth
    )
    monkeypatch.setattr(rollout_module, "backend_cls", lambda cfg: FakeBackend)
    monkeypatch.setattr(rollout_module, "make_backend", lambda cfg, name: FakeBackend())
    monkeypatch.setattr(
        strategies_module, "make_backend", lambda cfg, name: FakeBackend()
    )
    monkeypatch.setattr(rollout_module, "HarnessSessionHandle", FakeSessionClient)
    monkeypatch.setattr(rollout_module, "serve_interception", fake_serve_interception)
    monkeypatch.setattr(rollout_module, "serve_tools", fake_serve_tools)
    monkeypatch.setattr(
        rollout_module, "resolve_agent_runtime", fake_resolve_agent_runtime
    )

    trace = make_trace()
    ckpt = Checkpoint(
        id="ck1",
        snapshots={
            "workspace": vf.Snapshot(id="ck1"),
            "harness": vf.Snapshot(id="ck1-h"),
        },
        node=1,
        time=TimeSpan(start=1.0, end=2.0),
        session={
            **held(trace),
            "pins": [],
            "decisions": [],
            "gated": [],
            "prepared": {},
            "replays": {},
            "live": {
                "program": {"job": {"session": "s1"}},
                "harness_session": {
                    "dir": "/tmp/vf-session/t",
                    "url": "http://127.0.0.1:4000",
                    "control_socket": "/tmp/vf-session/t/control.sock",
                },
                "secret": "old-secret",
            },
        },
    )
    trace.checkpoints.append(ckpt)

    from verifiers.v1.rollout import RolloutTimeouts
    from verifiers.v1.session import RolloutLimits

    run = Rollout(
        task=vf.Task(vf.TaskData(idx=0, prompt="q")),
        harness=BashHarness(BashHarnessConfig()),
        runtime_config=vf.PrimeConfig(),
        agent_config=vf.AgentConfig(runtime=vf.PrimeConfig()),
        route=ModelRoute(ModelContext(model="m", client=EvalClientConfig())),
        timeouts=RolloutTimeouts(),
        limits=RolloutLimits(),
        restore=(trace, ckpt),
        checkpoint=RolloutCheckpointConfig(),
    )
    try:
        opened = await run.open()
        assert opened, (run.failure, run.trace.errors)
        assert run._session.reroute is not None
        await run._session.reroute("https://replacement.example/")
    finally:
        await run.abort()

    fixed = [
        "http://127.0.0.1:4000/v1",
        "https://tools.example/mcp",
        "https://ws-gw.example",
    ]
    assert events == [
        f"prepare_execution:{[*fixed, 'https://new-tunnel.example']}",
        "prepare_execution:[]",
        "session.configure:https://new-tunnel.example",
        "session.resume",
        f"prepare_execution:{[*fixed, 'https://replacement.example']}",
        "session.configure:https://replacement.example",
    ]


async def test_a_hold_stops_the_agent_deadline():
    """The time an owner holds the rollout is the owner's: the agent deadline stops
    from the save until the release, and the hold is not agent time."""
    run, backend, _ = make_rollout()
    backend.durable.set()
    loop = asyncio.get_running_loop()
    async with asyncio.timeout(0.05) as deadline:
        run._segment_start, run._deadline = loop.time(), deadline
        run.deadline_at = budget_end = deadline.when()
        assert await run.save(hold=True) is not None
        assert deadline.when() is None
        await asyncio.sleep(0.15)
        run.release()
        assert deadline.when() > budget_end + 0.1
        assert run.deadline_at == deadline.when()
        assert run._segment_agent_time() < 0.05


async def test_the_agent_deadline_stays_stopped_until_the_box_runs_again():
    """An owner can release a save before its box has stopped and run again. The
    agent deadline goes on only once the box gets its replies again."""
    run, backend, _ = make_rollout(stops=True)
    backend.durable.set()
    loop = asyncio.get_running_loop()
    async with asyncio.timeout(0.05) as deadline:
        run._segment_start, run._deadline = loop.time(), deadline
        run.deadline_at = budget_end = deadline.when()
        assert await run.save(hold=True) is not None
        run.release()
        assert deadline.when() is None
        await asyncio.sleep(0.15)
        backend.running.set()
        await asyncio.gather(*run._captures)
        assert deadline.when() > budget_end + 0.1
        assert run._segment_agent_time() < 0.05


async def test_an_owner_does_not_pin_a_snapshot_dropped_while_it_waited():
    """A timed snapshot can fail after the owner picked it. It is then not the
    owner's restore point, and the save takes a snapshot of its own."""
    run, backend, _ = make_rollout()
    backend.durable.set()
    timed = await run._checkpoint()
    assert timed is not None
    async with run._pruning:
        saving = asyncio.create_task(run.save(hold=True))
        await asyncio.sleep(0.01)
        run._drop_capture(timed)
    saved = await saving
    assert saved is not None and saved["checkpoints"][-1]["id"] != timed.id
    assert not timed.pinned


async def test_save_all_and_release_all_filter_by_trace_ids(monkeypatch):
    """`save_all` and `release_all` act only on the named traces when `trace_ids` is given."""
    from verifiers.v1 import restore

    first, first_backend, first_session = make_rollout()
    second, second_backend, second_session = make_rollout()
    for backend in (first_backend, second_backend):
        backend.running.set()
        backend.durable.set()
    monkeypatch.setattr(restore, "LIVE", {first, second})

    saves = await restore.save_all(hold=True, trace_ids={first.trace.id})
    assert [s["id"] for s in saves] == [first.trace.id]
    assert not first_session.flowing.is_set()
    assert second_session.flowing.is_set() and second.trace.checkpoints == []

    restore.release_all(trace_ids={second.trace.id})
    assert not first_session.flowing.is_set()
    restore.release_all(trace_ids={first.trace.id})
    assert first_session.flowing.is_set()
