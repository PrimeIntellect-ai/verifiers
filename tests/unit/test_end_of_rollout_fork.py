"""End-of-rollout fork points and idle between-segment restore with `resume_messages`."""

from __future__ import annotations

import asyncio
import contextlib
from types import SimpleNamespace
from typing import Any, ClassVar

import numpy as np

import verifiers.v1 as vf
from verifiers.v1.acp import ACPConfig, ACPHarness, ACPHarnessSession
from verifiers.v1.clients import ModelContext, ModelRoute
from verifiers.v1.configs.agent import RolloutCheckpointConfig
from verifiers.v1.configs.client import EvalClientConfig
from verifiers.v1.configs.harness import HarnessConfig
from verifiers.v1.graph import MessageNode
from verifiers.v1.harness import Harness, HarnessSession
from verifiers.v1.restore import open_restore, restorable
from verifiers.v1.rollout import Rollout, RolloutTimeouts
from verifiers.v1.runtimes.base import ProgramResult
from verifiers.v1.session import RolloutLimits, RolloutSession
from verifiers.v1.trace import Checkpoint, ModelCall, TimeSpan, TraceTask
from verifiers.v1.types import AssistantMessage, UserMessage


def _make_trace(prompt: str = "solve 2+2", reply: str = "4") -> vf.Trace:
    trace = vf.Trace(
        agent=vf.AgentInfo(config=vf.AgentConfig()),
        task=TraceTask(type="TaskData", data=vf.TaskData(idx=0, prompt=prompt)),
    )
    trace.nodes.append(MessageNode(parent=None, message=UserMessage(content=prompt)))
    trace.nodes.append(
        MessageNode(parent=0, message=AssistantMessage(content=reply), sampled=True)
    )
    trace.calls.append(ModelCall(node=1, time=TimeSpan(start=1.0, end=2.0)))
    return trace


class _FakeRelay:
    state: ClassVar[dict[str, str]] = {
        "dir": "/tmp/vf-relay/t",
        "url": "http://127.0.0.1:4000",
    }

    async def reroute(self) -> None:
        return None


class _FakeBackend:
    SUPPORTS_MEMORY_SNAPSHOTS = True

    def __init__(self) -> None:
        self.snapshots_taken = 0
        self.stray_snapshots: list[vf.Snapshot] = []

    @contextlib.asynccontextmanager
    async def snapshot_pace(self, n: int):
        yield

    async def snapshot(self, on_taken):
        self.snapshots_taken += 1
        snap = vf.Snapshot(id=f"snap-{self.snapshots_taken}")
        on_taken(snap)
        return snap

    async def wait_snapshot(self, snapshot: vf.Snapshot) -> int:
        return 1024


class _RecordingHarnessSession(HarnessSession):
    def __init__(self, *, idle: dict[str, Any] | None = None) -> None:
        self._idle_payload = idle
        self.reattached_idle: list[dict[str, Any]] = []
        self.reattached_program: list[dict[str, Any]] = []
        self.turn_messages: list[Any] = []

    def memory_state(self) -> dict[str, Any] | None:
        return None

    def idle_state(self) -> dict[str, Any] | None:
        return self._idle_payload

    def reattach(self, state: dict[str, Any]) -> None:
        self.reattached_program.append(state)

    def reattach_idle(self, state: dict[str, Any]) -> None:
        self.reattached_idle.append(state)


class _StatelessHarnessConfig(HarnessConfig):
    id: str = "test_stateless"


class _StatelessHarness(Harness[_StatelessHarnessConfig]):
    SUPPORTS_RESUME = True
    SUPPORTS_MEMORY_RESTORE = False
    EXECUTES_CODE = False
    NEEDS_CONTAINER = False

    async def setup(self, runtime) -> None:
        self.setup_calls = getattr(self, "setup_calls", 0) + 1

    async def launch(self, ctx, trace, runtime, endpoint, secret, mcp_urls, data):
        msgs = data.prompt
        assert isinstance(msgs, list)
        self.resumed_conversations = getattr(self, "resumed_conversations", [])
        self.resumed_conversations.append([(m.role, m.content) for m in msgs])
        parent = len(trace.nodes) - 1 if trace.nodes else None
        for m in msgs[len(trace.nodes) :]:
            trace.nodes.append(MessageNode(parent=parent, message=m))
            parent = len(trace.nodes) - 1
        trace.nodes.append(
            MessageNode(
                parent=parent,
                message=AssistantMessage(content="Verified: 4"),
                sampled=True,
            )
        )
        trace.calls.append(
            ModelCall(node=len(trace.nodes) - 1, time=TimeSpan(start=3.0, end=4.0))
        )
        return ProgramResult(exit_code=0, stdout="Verified: 4", stderr="")


def _make_idle_memory_rollout(
    *,
    memory: bool = True,
    executes_code: bool = True,
    needs_container: bool = True,
    supports_resume: bool = True,
    idle: dict[str, Any] | None = None,
) -> tuple[Rollout, _FakeBackend, _RecordingHarnessSession]:
    backend = _FakeBackend()
    run = Rollout.__new__(Rollout)
    run.trace = _make_trace()
    run.runtime = SimpleNamespace(backend=backend)  # type: ignore[assignment]
    run.harness = SimpleNamespace(  # type: ignore[assignment]
        SUPPORTS_RESUME=supports_resume,
        EXECUTES_CODE=executes_code,
        NEEDS_CONTAINER=needs_container,
    )
    run._session = RolloutSession(
        route=ModelRoute(ModelContext(model="m", client=EvalClientConfig())),
        trace=run.trace,
    )
    hs = _RecordingHarnessSession(idle=idle)
    run._harness_session = hs
    run._relay = _FakeRelay() if memory else None  # type: ignore[assignment]
    run._secret = "box-secret"
    run._checkpointing = RolloutCheckpointConfig(end_of_rollout=True)
    run._inherited_checkpoints = 0
    run._durable = {}
    run._captures = set()
    run._closed = False
    run._opened = True
    run._failed = False
    run._failure = None
    run._memory = memory
    run.unsaveable = None if memory else "no memory snapshots"
    run.save_skipped = None
    run._hold_id = None
    run._release_timer = None
    run._unheld = asyncio.Event()
    run._unheld.set()
    run._last_capture = -float("inf")
    run._snapshot_request = asyncio.Lock()
    run._snapshot_timer = None
    run._agent_time_spent = 1.5
    run._segment_start = None
    run._deadline = None
    run._hold_started = None
    run._hold_deadline = None
    run._held_time = 0.0
    run._capturing = asyncio.Lock()
    run._state_unsaved = None
    run._tools_busy = False
    run.end_of_rollout_checkpoint = None
    run.deployment = SimpleNamespace(tool_vms={}, spec=None)  # type: ignore[assignment]
    run._shared_tools = {}
    run._urls = {}
    run._tool_relays = {}
    run._pruning = asyncio.Lock()
    run.deleted_snapshots = set()
    run.rewound_snapshots = []
    run.restored_turns = None
    run._restore = None
    run._borrowed_runtime = None
    run._attempt = 1
    return run, backend, hs


async def test_save_end_of_rollout_memory_snapshot_and_idle_restore():
    idle_payload = {"runner": ["uv", "run", "acp"], "dir": "/tmp/verifiers-acp/parent"}
    run, backend, _ = _make_idle_memory_rollout(memory=True, idle=idle_payload)

    ckpt = await run.save_end_of_rollout()
    assert ckpt is not None
    assert run.end_of_rollout_checkpoint is ckpt
    assert backend.snapshots_taken == 1
    assert ckpt.pinned is True
    assert ckpt.session is not None
    assert ckpt.session["fork_tag"] == "end_of_rollout"
    assert ckpt.session["live"]["program"] is None
    assert ckpt.session["live"]["idle"] == idle_payload
    assert "workspace" in ckpt.snapshots
    # Trace stays JSON-serializable and does not duplicate nodes into trace.info
    # (even when nodes carry binary token arrays).
    run.trace.nodes[-1].token_ids = np.array([1, 2, 3], dtype=np.int32)
    assert "prime_rl.fork_points" not in run.trace.info
    assert run.trace.to_json()

    saved = restorable(run.trace, ckpt)
    assert len(saved["checkpoints"]) == 1
    ckpt_entry = saved["checkpoints"][0]
    assert ckpt_entry["pinned"] is True
    assert ckpt_entry["session"]["live"]["program"] is None
    assert ckpt_entry["session"]["live"]["idle"] == idle_payload
    assert "workspace" in ckpt_entry["snapshots"]

    # Inject a user message just like prime-rl does on dispatch and verify restore()
    # reattaches the idle session and calls step([UserMessage(...)]).
    ckpt_entry["session"]["resume_messages"] = [
        {"role": "user", "content": "Check your work again to make sure."}
    ]
    task = vf.Task(vf.TaskData(idx=0, prompt="solve 2+2"))
    restored_trace, restored_ckpt = open_restore(saved, task)

    child, _, child_hs = _make_idle_memory_rollout(memory=True)
    child.trace = restored_trace
    child._restore = restored_ckpt
    stepped: list[Any] = []

    async def fake_step(messages=None, *, on_input=None):
        stepped.append(messages)
        return True

    child.step = fake_step  # type: ignore[method-assign]
    assert await child.restore() is True
    assert child_hs.reattached_program == []
    assert child_hs.reattached_idle == [idle_payload]
    assert len(stepped) == 1
    assert stepped[0] == [UserMessage(content="Check your work again to make sure.")]


async def test_idle_restore_without_resume_messages_fails_cleanly():
    run, _, _ = _make_idle_memory_rollout(memory=True)
    ckpt = await run.save_end_of_rollout()
    assert ckpt is not None
    saved = restorable(run.trace, ckpt)
    task = vf.Task(vf.TaskData(idx=0, prompt="solve 2+2"))
    restored_trace, restored_ckpt = open_restore(saved, task)

    child, _, _ = _make_idle_memory_rollout(memory=True)
    child.trace = restored_trace
    child._restore = restored_ckpt
    assert await child.restore() is False
    assert not child.ok
    assert any("resume_messages" in e.message for e in child.trace.errors)


async def test_save_end_of_rollout_skips_stateful_without_memory_snapshots():
    run, _, _ = _make_idle_memory_rollout(
        memory=False, executes_code=True, needs_container=True
    )
    assert await run.save_end_of_rollout() is None


async def test_save_end_of_rollout_skips_stateless_with_services_or_tools():
    for attr, value in (
        ("_shared_tools", {"svc": object()}),
        ("_urls", {"mcp": "http://127.0.0.1:8000"}),
    ):
        run, _, _ = _make_idle_memory_rollout(
            memory=False, executes_code=False, needs_container=False
        )
        setattr(run, attr, value)
        assert await run.save_end_of_rollout() is None

    run_compose, _, _ = _make_idle_memory_rollout(
        memory=False, executes_code=False, needs_container=False
    )
    run_compose.deployment = SimpleNamespace(tool_vms={}, spec=object())  # type: ignore[assignment]
    assert await run_compose.save_end_of_rollout() is None


async def test_save_end_of_rollout_skips_non_resumable_harness():
    run, _, _ = _make_idle_memory_rollout(memory=True, supports_resume=False)
    assert await run.save_end_of_rollout() is None


async def test_stateless_trace_only_end_of_rollout_open_and_restore(monkeypatch):
    """A stateless harness (no container / no code execution) emits a trace-only
    checkpoint with no VM snapshots and restores cleanly via `Harness.resume`."""
    import verifiers.v1.rollout as rollout_module

    run, _, _ = _make_idle_memory_rollout(
        memory=False, executes_code=False, needs_container=False
    )
    ckpt = await run.save_end_of_rollout()
    assert ckpt is not None
    assert ckpt.snapshots == {}
    assert ckpt.pinned is True
    assert ckpt.session is not None and ckpt.session["fork_tag"] == "end_of_rollout"
    saved = restorable(run.trace, ckpt)
    ckpt_entry = saved["checkpoints"][0]
    assert ckpt_entry["snapshots"] == {}
    assert ckpt_entry["pinned"] is True
    ckpt_entry["session"]["resume_messages"] = [
        {"role": "user", "content": "Double-check your arithmetic."}
    ]

    task_setup_calls = 0

    class _Task(vf.Task):
        async def setup(self, trace, runtime, deployment):
            nonlocal task_setup_calls
            task_setup_calls += 1

    task = _Task(vf.TaskData(idx=0, prompt="solve 2+2"))
    restored_trace, restored_ckpt = open_restore(saved, task)
    # Give sibling fork a fresh trace id, matching prime-rl EnvWorker.
    restored_trace.id = "forked-sibling-1"

    class _FakeSubprocessDeployment:
        def __init__(self, workspace) -> None:
            self.workspace = workspace
            self.spec = None
            self.tool_vms: dict[str, Any] = {}
            self.hosts: dict[str, str] = {}
            self.target_backends: dict[str, Any] = {}

        async def start(self) -> None:
            return None

        async def prepare_execution(self, *args, **kwargs) -> None:
            return None

        async def stop(self) -> None:
            return None

    from verifiers.v1.runtimes.backends.subprocess import SubprocessRuntimeInfo

    class _FakeSubprocessBackend:
        SUPPORTS_MEMORY_SNAPSHOTS = False

        def __init__(self, config) -> None:
            self.config = config
            self.env: dict[str, str] = {}
            self.stopped = False
            self.stray_snapshots: list[vf.Snapshot] = []

        def bind(self):
            return SimpleNamespace(
                backend=self,
                config=self.config,
                name="local",
                is_local=True,
                env=self.env,
                info=SubprocessRuntimeInfo(),
                with_env=lambda env: SimpleNamespace(
                    backend=self,
                    config=self.config,
                    name="local",
                    is_local=True,
                    env=env,
                    info=SubprocessRuntimeInfo(),
                    host_url=lambda u: u,
                ),
                host_url=lambda u: u,
            )

        def deploy(self, **kwargs):
            return _FakeSubprocessDeployment(self.bind())

        async def prepare_setup(self) -> None:
            return None

    @contextlib.asynccontextmanager
    async def fake_serve_interception(*args, **kwargs):
        yield "http://127.0.0.1:9999", "model-secret", "state-secret"

    @contextlib.asynccontextmanager
    async def fake_serve_tools(*args, **kwargs):
        yield {}

    async def fake_resolve_agent_runtime(runtime, user, home):
        return runtime

    monkeypatch.setattr(
        rollout_module, "make_backend", lambda cfg, name: _FakeSubprocessBackend(cfg)
    )
    monkeypatch.setattr(rollout_module, "serve_interception", fake_serve_interception)
    monkeypatch.setattr(rollout_module, "serve_tools", fake_serve_tools)
    monkeypatch.setattr(
        rollout_module, "resolve_agent_runtime", fake_resolve_agent_runtime
    )

    harness = _StatelessHarness(_StatelessHarnessConfig())
    harness.setup_calls = 0
    harness.resumed_conversations = []
    child = Rollout(
        task=task,
        harness=harness,
        runtime_config=vf.SubprocessConfig(),
        agent_config=vf.AgentConfig(runtime=vf.SubprocessConfig()),
        route=ModelRoute(ModelContext(model="m", client=EvalClientConfig())),
        timeouts=RolloutTimeouts(),
        limits=RolloutLimits(),
        restore=(restored_trace, restored_ckpt),
        checkpoint=RolloutCheckpointConfig(end_of_rollout=True),
    )
    try:
        assert await child.open(), (child.failure, child.trace.errors)
        assert task_setup_calls == 1
        assert harness.setup_calls == 1
        continuable = await child.restore()
        assert continuable is True
        assert harness.resumed_conversations == [
            [
                ("user", "solve 2+2"),
                ("assistant", "4"),
                ("user", "Double-check your arithmetic."),
            ]
        ]
        # Deep fork: the resumed rollout can emit its own end_of_rollout checkpoint!
        depth2 = await child.save_end_of_rollout()
        assert depth2 is not None
        assert len(child.trace.nodes) == 4
        assert depth2.node == 3
        assert depth2.session is not None
        assert depth2.session["fork_tag"] == "end_of_rollout"
    finally:
        await child.abort()


def test_acp_session_preserves_runner_dir_across_forked_trace_id():
    class _DummyACPHarness(ACPHarness):
        async def prepare_acp(self, *args, **kwargs):
            raise NotImplementedError

    trace = _make_trace()
    trace.id = "parent-trace-id"
    session = ACPHarnessSession(
        harness=_DummyACPHarness.__new__(_DummyACPHarness),
        ctx=ModelContext(model="m", client=EvalClientConfig()),
        trace=trace,
        runtime=SimpleNamespace(),  # type: ignore[arg-type]
        endpoint="http://127.0.0.1:4000/v1",
        secret="sec",
        mcp_urls={},
        data=vf.TaskData(idx=0, prompt="hi"),
        config=ACPConfig(command=["acp-agent"], env={}, prompt="hi"),
    )
    session._detached = ["uv", "run", "runner.py"]
    idle = session.idle_state()
    assert idle == {
        "runner": ["uv", "run", "runner.py"],
        "dir": "/tmp/vf-acp/parent-trace-id",
    }

    child_trace = _make_trace()
    child_trace.id = "child-sibling-trace-id"
    child = ACPHarnessSession(
        harness=_DummyACPHarness.__new__(_DummyACPHarness),
        ctx=ModelContext(model="m", client=EvalClientConfig()),
        trace=child_trace,
        runtime=SimpleNamespace(),  # type: ignore[arg-type]
        endpoint="http://127.0.0.1:4000/v1",
        secret="sec",
        mcp_urls={},
        data=vf.TaskData(idx=0, prompt="hi"),
        config=ACPConfig(command=["acp-agent"], env={}, prompt="hi"),
    )
    child.reattach_idle(idle)
    assert child._detached == ["uv", "run", "runner.py"]
    assert child._dir == "/tmp/vf-acp/parent-trace-id"


async def test_agent_run_stateless_capture_restore_and_snapshot_cleanup(monkeypatch):
    """Covers:
    1. `Agent._run` captures and restores trace-only `end_of_rollout` checkpoints even
       when `_checkpointing()` is `None` (e.g. `SubprocessConfig` + stateless harness).
    2. Failed scoring, retried attempts, and failed durability uploads unpin and discard
       their `end_of_rollout` memory snapshots cleanly in `Agent._run`'s `finally`.
    """
    import verifiers.v1.agent as agent_module
    from verifiers.v1.configs.agent import RetryConfig
    from verifiers.v1.trace import Error

    discarded: list[str] = []

    class _CleanupBackend:
        async def discard_snapshots(self, snaps):
            ids = [s.id for s in snaps]
            discarded.extend(ids)
            return ids

    class _FakeRollout:
        def __init__(
            self,
            *,
            trace_id,
            attempt,
            restore=None,
            checkpoint=None,
            mode="ok_stateless",
            **kwargs,
        ):
            self.trace = restore[0] if restore is not None else _make_trace()
            self.trace.id = trace_id
            self.trace.attempt = attempt
            self.runtime = SimpleNamespace(backend=_CleanupBackend())
            self.deployment = SimpleNamespace()
            self.harness = SimpleNamespace(SUPPORTS_RESUME=True)
            self.resumes_scoring = False
            self._agent_time_remaining = None
            self._agent_time_spent = 0.0
            self.ok = True
            self.rewound_snapshots = []
            self.deleted_snapshots: set[str] = set()
            self.restored_turns = 1 if restore is not None else None
            self.end_of_rollout_checkpoint: Checkpoint | None = None
            self._restore = restore
            self._mode = mode

        def record_deleted(self, ids):
            self.deleted_snapshots.update(ids)

        async def open(self) -> bool:
            return True

        async def step(self, messages=None) -> bool:
            return True

        async def restore(self) -> bool:
            assert self._restore is not None
            self.trace.info["restored_from"] = self._restore[1].id
            return True

        async def save_end_of_rollout(self):
            now = 10.0
            snaps = (
                {}
                if self._mode == "ok_stateless"
                else {"workspace": vf.Snapshot(id=f"snap-{self.trace.attempt}")}
            )
            ckpt = Checkpoint(
                id=f"ck-eor-{self.trace.attempt}",
                node=len(self.trace.nodes) - 1,
                session={"fork_tag": "end_of_rollout", "state": {}, "info": {}},
                snapshots=snaps,
                time=TimeSpan(start=now, end=now),
                captured=now,
                pinned=True,
            )
            self.trace.checkpoints.append(ckpt)
            self.end_of_rollout_checkpoint = ckpt
            return ckpt

        async def close(self) -> vf.Trace:
            if self._mode == "scoring_fail":
                self.trace.errors.append(
                    Error(stage="scoring", type="Boom", message="boom")
                )
            elif self._mode == "partial_upload_drop":
                self.trace.checkpoints.clear()
            elif self._mode == "retry_then_ok" and self.trace.attempt == 1:
                self.trace.errors.append(
                    Error(stage="scoring", type="ScoringError", message="transient")
                )
            self.trace.ok = not self.trace.errors
            return self.trace

        async def abort(self) -> None:
            return None

    def _make_agent(retries: int = 0) -> vf.Agent:
        agent = vf.Agent.__new__(vf.Agent)
        agent._closed = False
        agent._log_name = "test-agent"
        agent.config = vf.AgentConfig(
            runtime=vf.SubprocessConfig(),
            checkpoint=RolloutCheckpointConfig(end_of_rollout=True),
            retries=RetryConfig(max_retries=retries, rules=[]),
        )
        agent.ctx = ModelContext(model="m", client=EvalClientConfig())
        agent.harness = _StatelessHarness(_StatelessHarnessConfig())
        agent._rollout_params = lambda *args, **kwargs: {
            "runtime_config": vf.SubprocessConfig()
        }
        return agent

    task = vf.Task(vf.TaskData(idx=0, prompt="hi"))

    # 1. Stateless capture + restore works even when _checkpointing() returns None.
    agent = _make_agent()
    assert agent._checkpointing() is None
    monkeypatch.setattr(
        agent_module,
        "Rollout",
        lambda **kwargs: _FakeRollout(mode="ok_stateless", **kwargs),
    )
    trace = await agent.run(task)
    assert trace.ok
    assert "prime_rl.fork_points" not in trace.info
    assert len(trace.checkpoints) == 1
    assert trace.checkpoints[0].pinned is True
    assert trace.checkpoints[0].session["fork_tag"] == "end_of_rollout"

    saved = restorable(trace, trace.checkpoints[0])
    child_trace = await agent.run(task, restore=saved)
    assert child_trace.ok
    assert child_trace.info["restored_from"] == trace.checkpoints[0].id

    # 2. Failed scoring unpins and discards the end-of-rollout memory snapshot.
    discarded.clear()
    monkeypatch.setattr(
        agent_module,
        "Rollout",
        lambda **kwargs: _FakeRollout(mode="scoring_fail", **kwargs),
    )
    failed = await agent.run(task)
    assert not failed.ok
    assert discarded == ["snap-1"]
    assert failed.checkpoints[0].pinned is False

    # 3. Partial durability failure (checkpoint dropped from trace.checkpoints) discards snapshot.
    discarded.clear()
    monkeypatch.setattr(
        agent_module,
        "Rollout",
        lambda **kwargs: _FakeRollout(mode="partial_upload_drop", **kwargs),
    )
    dropped = await agent.run(task)
    assert dropped.ok
    assert discarded == ["snap-1"]

    # 4. Retry discards attempt 1's end-of-rollout snapshot and keeps attempt 2's pinned.
    discarded.clear()
    retry_agent = _make_agent(retries=1)
    monkeypatch.setattr(
        agent_module,
        "Rollout",
        lambda **kwargs: _FakeRollout(mode="retry_then_ok", **kwargs),
    )
    monkeypatch.setattr(agent_module, "backoff", lambda _: 0.0)
    retried = await retry_agent.run(task)
    assert retried.ok
    assert discarded == ["snap-1"]
    assert [c.id for c in retried.checkpoints if c.pinned] == ["ck-eor-2"]
