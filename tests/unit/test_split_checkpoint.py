"""Unit tests for daemon-free split checkpointing (`ExecutionConnection` + `Snapshot.peers`)."""

from __future__ import annotations

import asyncio
import base64
from typing import Any

from verifiers.v1.runtimes.base import RuntimeProcess, Snapshot
from verifiers.v1.runtimes.deployment import ExecutionConnection


class _StubProcess(RuntimeProcess):
    def __init__(
        self,
        session_uuid: str,
        *,
        out: list[bytes] = (),
        err: list[bytes] = (),
        seen_inputs: set[str] | None = None,
    ) -> None:
        self.session_uuid = session_uuid
        self._seen = seen_inputs if seen_inputs is not None else set()
        self.writes: list[bytes] = []
        self._out: asyncio.Queue[bytes | None] = asyncio.Queue()
        self._err: asyncio.Queue[bytes | None] = asyncio.Queue()
        for chunk in out:
            self._out.put_nowait(chunk)
        for chunk in err:
            self._err.put_nowait(chunk)
        self._exit: asyncio.Future[int] = asyncio.get_running_loop().create_future()
        self.stdout = self._iter(self._out)
        self.stderr = self._iter(self._err)

    @staticmethod
    async def _iter(queue: asyncio.Queue[bytes | None]):
        while (item := await queue.get()) is not None:
            yield item

    def push(self, stream: str, chunk: bytes | None) -> None:
        (self._out if stream == "stdout" else self._err).put_nowait(chunk)

    @staticmethod
    def _drain(queue: asyncio.Queue[bytes | None]) -> list[bytes]:
        items: list[bytes] = []
        while not queue.empty():
            item = queue.get_nowait()
            if item is not None:
                items.append(item)
        return items

    async def write(self, data: bytes, *, input_uuid: str | None = None) -> None:
        if input_uuid is not None:
            if input_uuid in self._seen:
                return
            self._seen.add(input_uuid)
        self.writes.append(data)

    async def wait(self) -> int:
        return await asyncio.shield(self._exit)

    async def poll(self) -> int | None:
        return self._exit.result() if self._exit.done() else None

    async def terminate(self) -> None:
        await self.kill()

    async def kill(self) -> None:
        if not self._exit.done():
            self._exit.set_result(0)

    async def detach(self) -> dict[str, Any]:
        return {
            "session_uuid": self.session_uuid,
            "after_sequence": 3,
            "pending_stdout": self._drain(self._out),
            "pending_stderr": self._drain(self._err),
            "exit_code": None,
        }

    async def reattach(self) -> None:
        self.stdout = self._iter(self._out)
        self.stderr = self._iter(self._err)


async def test_execution_connection_checkpoint_restore_and_dedup():
    seen_inputs: set[str] = set()
    procs: list[_StubProcess] = []

    class FakeRuntime:
        async def exec(self, argv, env):
            proc = _StubProcess(
                "sess-1",
                out=[b"line1\n"],
                err=[b"err1\n"],
                seen_inputs=seen_inputs,
            )
            procs.append(proc)
            return proc

        async def attach_exec(self, state):
            proc = _StubProcess(
                state["session_uuid"],
                out=[*state["pending_stdout"], b"line2\n", b"line3\n"],
                err=list(state["pending_stderr"]),
                seen_inputs=seen_inputs,
            )
            proc.push("stdout", None)
            proc.push("stderr", None)
            procs.append(proc)
            return proc

    rt = FakeRuntime()
    conn1 = ExecutionConnection(rt)  # type: ignore[arg-type]
    conn1.register("codex", ["codex", "exec-server"], {"FOO": "1"})

    await conn1.handle(
        {"operation": "open", "worker": "codex", "process_id": "p1", "request_id": "o1"}
    )
    await conn1.handle(
        {
            "operation": "write",
            "process_id": "p1",
            "request_id": "w1",
            "data": base64.b64encode(b"hello\n").decode(),
        }
    )
    assert procs[0].writes == [b"hello\n"]

    stream = conn1.iter_stream("p1", "stdout", after_seq=0)
    seq1, chunk1 = await anext(stream)
    assert (seq1, chunk1) == (1, b"line1\n")
    await stream.aclose()

    saved = await conn1.checkpoint()
    assert saved["workers"]["p1"]["process"]["after_sequence"] == 3

    conn2 = ExecutionConnection(rt)  # type: ignore[arg-type]
    await conn2.restore(saved)

    # Retried write with same request_id hits receipt cache & dedup — never duplicated.
    await conn2.handle(
        {
            "operation": "write",
            "process_id": "p1",
            "request_id": "w1",
            "data": base64.b64encode(b"hello\n").decode(),
        }
    )
    assert procs[-1].writes == []

    # Cursor-resumable iter_stream picks up cleanly after seq1 and replays stderr from 0.
    rest_out = [
        chunk async for _, chunk in conn2.iter_stream("p1", "stdout", after_seq=seq1)
    ]
    rest_err = [
        chunk async for _, chunk in conn2.iter_stream("p1", "stderr", after_seq=0)
    ]
    assert rest_out == [b"line2\n", b"line3\n"]
    assert rest_err == [b"err1\n"]
    await conn1.abandon()
    await conn2.abandon()


async def test_execution_connection_reattach_resumes_waiting_stream():
    """A stream that had emitted 0 bytes before checkpoint() still resumes on reattach()."""
    proc = _StubProcess("sess-2")

    class FakeRuntime:
        async def exec(self, argv, env):
            return proc

    conn = ExecutionConnection(FakeRuntime())  # type: ignore[arg-type]
    conn.register("codex", ["codex", "exec-server"], {})
    await conn.handle(
        {"operation": "open", "worker": "codex", "process_id": "p1", "request_id": "o1"}
    )

    received: list[tuple[int, bytes]] = []

    async def reader() -> None:
        async for item in conn.iter_stream("p1", "stdout", after_seq=0):
            received.append(item)

    task = asyncio.create_task(reader())
    await asyncio.sleep(0)

    await conn.checkpoint()
    await conn.reattach()
    proc.push("stdout", b"after-resume\n")
    proc.push("stdout", None)
    await asyncio.wait_for(task, timeout=2.0)
    assert received == [(1, b"after-resume\n")]
    await conn.abandon()


async def test_execution_connection_backpressure_does_not_drop_unread_bytes(
    monkeypatch,
):
    """A lagging consumer near the buffer cap pauses the pump instead of losing bytes."""
    import verifiers.v1.runtimes.execution as exec_mod

    monkeypatch.setattr(exec_mod, "_MAX_STREAM_BUF_BYTES", 10)
    proc = _StubProcess("sess-bp")

    class FakeRuntime:
        async def exec(self, argv, env):
            return proc

    conn = ExecutionConnection(FakeRuntime())  # type: ignore[arg-type]
    conn.register("codex", ["codex", "exec-server"], {})
    await conn.handle(
        {"operation": "open", "worker": "codex", "process_id": "p1", "request_id": "o1"}
    )

    # First two chunks fit under cap (8 < 10); third chunk (6 bytes) would exceed cap
    # and must block in the pump until the consumer reads and trims, rather than
    # evicting unread chunk 1. Fourth chunk (12 bytes > cap) also must deliver intact.
    proc.push("stdout", b"aaaa")
    proc.push("stdout", b"bbbb")
    proc.push("stdout", b"cccccc")
    proc.push("stdout", b"d" * 12)
    proc.push("stdout", None)

    stream = conn.iter_stream("p1", "stdout", after_seq=0)
    first = await asyncio.wait_for(anext(stream), timeout=2.0)
    # Give pump a chance to ingest subsequent chunks while consumer lags behind.
    await asyncio.sleep(0.02)
    rest = [item async for item in stream]
    await asyncio.wait_for(asyncio.sleep(0), timeout=1.0)

    assert [first, *rest] == [
        (1, b"aaaa"),
        (2, b"bbbb"),
        (3, b"cccccc"),
        (4, b"d" * 12),
    ]
    await conn.abandon()


def test_snapshot_peers_serializes_cleanly():
    plain = Snapshot(id="ck-main")
    assert plain.model_dump() == {"id": "ck-main"}
    paired = Snapshot(id="ck-ws", peers={"harness": Snapshot(id="ck-h")})
    assert Snapshot.model_validate(paired.model_dump()) == paired


async def test_deployment_snapshot_pairs_workspace_and_harness_and_syncs_strays():
    from verifiers.v1.runtimes.deployment import Deployment

    class _FakeSnapBackend:
        def __init__(self, snap_id: str) -> None:
            self.snap_id = snap_id
            self.stray_snapshots: list[Snapshot] = []

        async def snapshot(self, on_taken=None) -> Snapshot:
            snap = Snapshot(id=self.snap_id)
            self.stray_snapshots.append(snap)
            if on_taken is not None:
                on_taken(snap)
            return snap

    ws = _FakeSnapBackend("ck-ws")
    harness = _FakeSnapBackend("ck-h")
    deployment = Deployment.__new__(Deployment)
    deployment.execution_backend = ws  # type: ignore[assignment]
    deployment.harness_backend = harness  # type: ignore[assignment]
    deployment.tool_vms = {}
    deployment.target_backends = {"main": ws}  # type: ignore[assignment]

    notified: list[dict[str, Snapshot]] = []
    snaps = await deployment.snapshot(notified.append)

    expected = {"workspace": Snapshot(id="ck-ws"), "harness": Snapshot(id="ck-h")}
    assert snaps == expected
    assert notified == [expected]
    # Harness stray is moved onto workspace strays; stray_snapshots() deduplicates.
    assert harness.stray_snapshots == []
    assert [s.id for s in ws.stray_snapshots] == ["ck-ws", "ck-h"]
    assert [s.id for s in deployment.stray_snapshots()] == ["ck-ws", "ck-h"]

    # Stray snapshots on tool VMs and harness backends are collected without duplicates.
    extra = Snapshot(id="ck-tool-stray")
    tool_backend = _FakeSnapBackend("ck-t")
    tool_backend.stray_snapshots.append(extra)
    harness.stray_snapshots.append(Snapshot(id="ck-h-orphan"))
    deployment.tool_vms = {"tool": None}  # type: ignore[dict-item]
    deployment.target_backends = {"main": ws, "tool": tool_backend}  # type: ignore[dict-item]
    assert [s.id for s in deployment.stray_snapshots()] == [
        "ck-ws",
        "ck-h",
        "ck-h-orphan",
        "ck-tool-stray",
    ]


async def test_deployment_snapshot_uses_snapshot_network_for_prime_lan_without_tool_vms():
    """2-VM Prime split rollouts on a private LAN snapshot via `snapshot_network`
    even when `tool_vms` is empty so pause/resume preserves LAN routes."""
    from verifiers.v1.runtimes import PrimeBackend, PrimeConfig
    from verifiers.v1.runtimes.deployment import Deployment

    ws = PrimeBackend(PrimeConfig(), name="ws")
    harness = PrimeBackend(PrimeConfig(), name="ws-harness")
    ws.lan = ("net-1", ["vf-workspace"])
    harness.lan = ("net-1", ["vf-harness"])

    seen: list[list[PrimeBackend]] = []

    async def fake_snapshot_network(peers, taken=None):
        seen.append(list(peers))
        snaps = [Snapshot(id="ck-ws"), Snapshot(id="ck-h")]
        if taken is not None:
            taken(snaps)
        return snaps

    ws.snapshot_network = fake_snapshot_network  # type: ignore[method-assign]
    deployment = Deployment.__new__(Deployment)
    deployment.execution_backend = ws
    deployment.harness_backend = harness
    deployment.tool_vms = {}
    deployment.target_backends = {"main": ws}

    notified: list[dict[str, Snapshot]] = []
    snaps = await deployment.snapshot(notified.append)

    expected = {"workspace": Snapshot(id="ck-ws"), "harness": Snapshot(id="ck-h")}
    assert snaps == expected
    assert notified == [expected]
    assert seen == [[harness]]


def test_harness_runtime_config_and_harness_spec_derivation():
    from verifiers.v1.configs.deployment import (
        DEFAULT_HARNESS_CPU,
        DEFAULT_HARNESS_MEMORY,
        DeploymentConfig,
        HarnessRuntimeConfig,
    )
    from verifiers.v1.configs.runtime import (
        DockerConfig,
        NetworkPolicyConfig,
        PrimeConfig,
        SubprocessConfig,
    )
    from verifiers.v1.runtimes.deployment import HarnessSpec

    # Default DeploymentConfig uses HarnessRuntimeConfig with unset optional overrides.
    dc = DeploymentConfig()
    assert isinstance(dc.harness, HarnessRuntimeConfig)
    assert dc.harness.image is None and dc.harness.cpu is None

    # Dict and PrimeConfig coercion both stay ergonomic.
    dc_dict = DeploymentConfig(harness={"image": "custom:1", "cpu": 4.0})
    assert dc_dict.harness.image == "custom:1" and dc_dict.harness.cpu == 4.0
    dc_prime = DeploymentConfig(
        harness=PrimeConfig(image="custom:2", memory=8.0, region="us-east")
    )
    assert dc_prime.harness.image == "custom:2"
    assert dc_prime.harness.memory == 8.0
    assert dc_prime.harness.region == "us-east"
    assert dc_prime.harness.cpu is None  # unset on PrimeConfig, so still defaults

    # PrimeConfig.harness_runtime_config inherits workspace placement and task network.
    ws_prime = PrimeConfig(
        image="task:1",
        workdir="/work",
        region="eu-west",
        labels=["team:eval"],
        idle_timeout=1800,
        creates_per_min=30,
    )
    derived_prime = ws_prime.harness_runtime_config(
        dc.harness,
        network=NetworkPolicyConfig(allow=[]),
        default_image=lambda rt: f"prepared/{rt}:v1",
    )
    assert isinstance(derived_prime, PrimeConfig)
    assert derived_prime.image == "prepared/prime:v1"
    assert derived_prime.cpu == DEFAULT_HARNESS_CPU
    assert derived_prime.memory == DEFAULT_HARNESS_MEMORY
    assert derived_prime.workdir == "/work"
    assert derived_prime.region == "eu-west"
    assert derived_prime.labels == ["team:eval"]
    assert derived_prime.idle_timeout == 1800
    assert derived_prime.creates_per_min == 30
    assert derived_prime.allow == []

    # DockerConfig.harness_runtime_config applies defaults and explicit overrides.
    ws_docker = DockerConfig(image="task:1", workdir="/app")
    derived_docker = ws_docker.harness_runtime_config(
        HarnessRuntimeConfig(cpu=3.0),
        default_image=lambda rt: f"prepared/{rt}:v1",
    )
    assert isinstance(derived_docker, DockerConfig)
    assert derived_docker.image == "prepared/docker:v1"
    assert derived_docker.cpu == 3.0
    assert derived_docker.memory == DEFAULT_HARNESS_MEMORY
    assert derived_docker.workdir == "/app"

    # SubprocessConfig inherits the base default implementation.
    ws_sub = SubprocessConfig()
    assert ws_sub.harness_runtime_config(dc.harness) == ws_sub

    # HarnessSpec is frozen and defaults to optional fields.
    spec = HarnessSpec(image=lambda rt: f"img/{rt}", restore=Snapshot(id="ck-h"))
    assert spec.image is not None and spec.image("prime") == "img/prime"
    assert spec.restore == Snapshot(id="ck-h")
    assert spec.network is None


def test_live_state_round_trip():
    from verifiers.v1.rollout import EndpointState, LiveState

    state = LiveState(
        program={"job": {"session": "s1"}},
        relay={"dir": "/tmp/vf-relay/r1", "url": "http://127.0.0.1:4000"},
        secret="sec-1",
        components={
            "execution": {"commands": {}, "workers": {}},
            "remote_tools": {"cwd": "/app"},
        },
        workspace_tools={
            "local_mcp": EndpointState(url="http://127.0.0.1:9001", secret="ws-sec")
        },
        tools={
            "tool_vm": EndpointState(
                url="http://10.0.0.2:8000/mcp",
                secret="t-sec",
                relay={"dir": "/tmp/vf-relay/t1", "url": "http://127.0.0.1:4001"},
            )
        },
    )
    dumped = state.model_dump(exclude_defaults=True)
    restored = LiveState.model_validate(dumped)
    assert restored == state
    assert restored.workspace_tools["local_mcp"].relay is None
    assert restored.tools["tool_vm"].relay == {
        "dir": "/tmp/vf-relay/t1",
        "url": "http://127.0.0.1:4001",
    }

    minimal = LiveState(
        program={"job": {"id": "j1"}},
        relay={"dir": "/r", "url": "http://127.0.0.1:4000"},
        secret="s",
    )
    assert minimal.model_dump(exclude_defaults=True) == {
        "program": {"job": {"id": "j1"}},
        "relay": {"dir": "/r", "url": "http://127.0.0.1:4000"},
        "secret": "s",
    }


async def test_checkpointable_components_protocol_and_rollout_iteration():
    from verifiers.v1.harnesses.browser_use.harness import _BrowserRemoteTools
    from verifiers.v1.harnesses.openclaw.remote import OpenClawRemoteTools
    from verifiers.v1.harnesses.utils.remote_runtime import _RemoteShellTools
    from verifiers.v1.harnesses.utils.remote_shell import WorkspaceShellTools
    from verifiers.v1.runtimes.lifecycle import Checkpointable

    class _DummyRuntime:
        pass

    rt: Any = _DummyRuntime()
    for obj in (
        ExecutionConnection(rt),
        WorkspaceShellTools(rt, "claude_code"),
        OpenClawRemoteTools(rt),
        _RemoteShellTools(rt),
        _BrowserRemoteTools(rt, ["python"], {}),
    ):
        assert isinstance(obj, Checkpointable)

    events: list[str] = []

    class _RecordingComponent:
        def __init__(self, name: str, payload: dict[str, Any] | None) -> None:
            self.name = name
            self.payload = payload

        async def checkpoint(self) -> dict[str, Any] | None:
            events.append(f"checkpoint:{self.name}")
            return self.payload

        async def reattach(self) -> None:
            events.append(f"reattach:{self.name}")

        async def restore(self, state: dict[str, Any]) -> None:
            events.append(f"restore:{self.name}:{state['v']}")

        async def aclose(self, *, abandon: bool = False) -> None:
            events.append(f"aclose:{self.name}:abandon={abandon}")

    from verifiers.v1.rollout import Rollout

    c1 = _RecordingComponent("c1", {"v": 1})
    c2 = _RecordingComponent("c2", None)
    assert isinstance(c1, Checkpointable) and isinstance(c2, Checkpointable)

    run = Rollout.__new__(Rollout)
    run._harness_session = None
    run._stack = type("_S", (), {"aclose": staticmethod(lambda: asyncio.sleep(0))})()  # type: ignore[assignment]
    run._components = [("c1", c1), ("c2", c2)]
    await run._close_harness(abandon=True)
    # Closed in reverse registration order with abandon propagated.
    assert events == ["aclose:c2:abandon=True", "aclose:c1:abandon=True"]
    assert run._components == []


async def test_rollout_capture_reattach_retries_and_skips_succeeded(monkeypatch):
    """Transient component reattach failure is retried without re-running healthy ones."""
    import verifiers.v1.rollout as rollout_mod
    from tests.unit.test_checkpoint import make_rollout

    monkeypatch.setattr(rollout_mod, "REATTACH_BACKOFFS", (0.0, 0.0))

    class _FlakyComponent:
        def __init__(self, fail_times: int) -> None:
            self.fail_times = fail_times
            self.reattach_calls = 0

        async def checkpoint(self) -> dict[str, Any]:
            return {"ok": True}

        async def reattach(self) -> None:
            self.reattach_calls += 1
            if self.reattach_calls <= self.fail_times:
                raise RuntimeError(f"transient-{self.reattach_calls}")

        async def restore(self, state: dict[str, Any]) -> None:
            pass

        async def aclose(self, *, abandon: bool = False) -> None:
            pass

    run, backend, session = make_rollout()
    backend.durable.set()
    healthy = _FlakyComponent(fail_times=0)
    flaky = _FlakyComponent(fail_times=2)
    run._components = [("healthy", healthy), ("flaky", flaky)]

    ck = await run._checkpoint()
    assert ck is not None
    await run._settle_checkpoints(wait=True)

    assert healthy.reattach_calls == 1
    assert flaky.reattach_calls == 3
    assert session.aborted is None
    assert not session.abort_event.is_set()


async def test_rollout_capture_persistent_reattach_failure_aborts_with_sandbox_error(
    monkeypatch,
):
    """A component that still fails to reattach after retries aborts the running turn."""
    import verifiers.v1.rollout as rollout_mod
    from tests.unit.test_checkpoint import make_rollout
    from verifiers.v1.errors import SandboxError

    monkeypatch.setattr(rollout_mod, "REATTACH_BACKOFFS", (0.0, 0.0))

    class _BrokenComponent:
        def __init__(self) -> None:
            self.reattach_calls = 0

        async def checkpoint(self) -> dict[str, Any]:
            return {"ok": True}

        async def reattach(self) -> None:
            self.reattach_calls += 1
            raise RuntimeError("socket gone")

        async def restore(self, state: dict[str, Any]) -> None:
            pass

        async def aclose(self, *, abandon: bool = False) -> None:
            pass

    run, backend, session = make_rollout()
    backend.durable.set()
    broken = _BrokenComponent()
    run._components = [("execution", broken)]

    # Simulate an active harness turn that would otherwise hang until agent timeout.
    turn_started = asyncio.Event()

    async def hanging_turn(_messages):
        turn_started.set()
        await asyncio.Future()

    run._harness_session.turn = hanging_turn  # type: ignore[attr-defined]
    run._borrowed_runtime = None
    run._failed = False
    run._failure = None
    run._attempt = 0
    run._agent_time_remaining = None
    run._last_capture = asyncio.get_running_loop().time()

    step_task = asyncio.create_task(run.step())
    await asyncio.wait_for(turn_started.wait(), timeout=2.0)

    run._last_capture = -float("inf")
    await run._checkpoint()
    await run._settle_checkpoints(wait=True)

    continued = await asyncio.wait_for(step_task, timeout=2.0)
    assert continued is False
    assert broken.reattach_calls == 3
    assert isinstance(session.aborted, SandboxError)
    assert "execution" in str(session.aborted)
    assert isinstance(run.failure, SandboxError)


async def test_workspace_shell_tools_reattach_runs_all_targets_and_raises_first():
    """`WorkspaceShellTools.reattach()` reattaches every process even when one fails."""
    from verifiers.v1.harnesses.utils.remote_shell import WorkspaceShellTools, _Job

    class _TrackedProcess(_StubProcess):
        def __init__(self, name: str, *, fail: bool = False) -> None:
            super().__init__(name)
            self.fail = fail
            self.reattached = False

        async def reattach(self) -> None:
            self.reattached = True
            if self.fail:
                raise RuntimeError(f"{self.session_uuid} failed")
            await super().reattach()

    tools = WorkspaceShellTools(object(), "claude_code")  # type: ignore[arg-type]
    shell_proc = _TrackedProcess("shell", fail=True)
    job1_proc = _TrackedProcess("job1", fail=False)
    job2_proc = _TrackedProcess("job2", fail=True)
    job3_proc = _TrackedProcess("job3", fail=False)
    tools._shell = shell_proc
    tools._jobs["j1"] = _Job(job1_proc, log="")
    tools._jobs["j2"] = _Job(job2_proc, log="")
    tools._jobs["j3"] = _Job(job3_proc, log="")

    try:
        await tools.reattach()
    except RuntimeError as exc:
        assert str(exc) == "shell failed"
    else:
        raise AssertionError("expected RuntimeError from failed reattach")

    assert shell_proc.reattached
    assert job1_proc.reattached
    assert job2_proc.reattached
    assert job3_proc.reattached


async def test_execution_connection_checkpoint_preserves_backpressured_pump_chunk(
    monkeypatch,
):
    """Cancelling a backpressured pump during `checkpoint()` must not drop its chunk."""
    import verifiers.v1.runtimes.execution as exec_mod

    monkeypatch.setattr(exec_mod, "_MAX_STREAM_BUF_BYTES", 8)
    proc = _StubProcess("sess-cancel")

    class FakeRuntime:
        async def exec(self, argv, env):
            return proc

        async def attach_exec(self, state):
            p = _StubProcess(
                state["session_uuid"],
                out=list(state["pending_stdout"]),
                err=list(state["pending_stderr"]),
            )
            p.push("stdout", None)
            p.push("stderr", None)
            return p

    rt = FakeRuntime()
    conn1 = ExecutionConnection(rt)  # type: ignore[arg-type]
    conn1.register("codex", ["codex", "exec-server"], {})
    await conn1.handle(
        {"operation": "open", "worker": "codex", "process_id": "p1", "request_id": "o1"}
    )

    # Fill the buffer to the cap (8 bytes) so the next chunk blocks in `wait_for(...)`.
    proc.push("stdout", b"12345678")
    proc.push("stdout", b"in-flight")
    proc.push("stdout", b"queued-next")

    worker = conn1.workers["p1"]
    buf = worker.streams["stdout"]
    conn1._ensure_stream_pump(worker, "stdout")

    # Wait until the pump has popped `b"in-flight"` and is blocked on backpressure.
    for _ in range(50):
        if buf.waiting_bytes == len(b"in-flight"):
            break
        await asyncio.sleep(0.005)
    assert buf.waiting_bytes == len(b"in-flight")

    saved = await conn1.checkpoint()
    conn2 = ExecutionConnection(rt)  # type: ignore[arg-type]
    await conn2.restore(saved)

    chunks = [
        chunk async for _, chunk in conn2.iter_stream("p1", "stdout", after_seq=0)
    ]
    assert b"".join(chunks) == b"12345678in-flightqueued-next"
    await conn1.abandon()
    await conn2.abandon()


async def test_execution_connection_iter_stream_retains_recent_chunks_under_half_pressure(
    monkeypatch,
):
    """Under half-buffer pressure, unacked trailing chunks survive a mid-flight reconnect."""
    import verifiers.v1.runtimes.execution as exec_mod

    monkeypatch.setattr(exec_mod, "_MAX_STREAM_BUF_BYTES", 16)
    monkeypatch.setattr(exec_mod, "_RETAIN_UNACKED_BYTES", 8)
    proc = _StubProcess("sess-retain")

    class FakeRuntime:
        async def exec(self, argv, env):
            return proc

    conn = ExecutionConnection(FakeRuntime())  # type: ignore[arg-type]
    conn.register("codex", ["codex", "exec-server"], {})
    await conn.handle(
        {"operation": "open", "worker": "codex", "process_id": "p1", "request_id": "o1"}
    )

    # 3 chunks * 4 bytes = 12 bytes >= half cap (8 bytes), triggering half-buffer trim.
    # Retain window is min(8, 16 // 4) = 4 bytes, so at least seq=3 remains available
    # for a consumer that disconnected right after receiving seq=2.
    proc.push("stdout", b"aaaa")
    proc.push("stdout", b"bbbb")
    proc.push("stdout", b"cccc")

    stream1 = conn.iter_stream("p1", "stdout", after_seq=0)
    first_batch = [await anext(stream1), await anext(stream1), await anext(stream1)]
    assert first_batch == [(1, b"aaaa"), (2, b"bbbb"), (3, b"cccc")]
    # Trigger the post-batch trim loop iteration, then simulate a disconnect before the
    # client durably received seq=3 (so it reconnects with after_seq=2).
    proc.push("stdout", b"dddd")
    got4 = await anext(stream1)
    assert got4 == (4, b"dddd")
    await stream1.aclose()

    proc.push("stdout", None)
    # Reconnect at after_seq=2: seq=3 was retained in the unacked tail (no overflow!).
    replayed = [item async for item in conn.iter_stream("p1", "stdout", after_seq=2)]
    assert replayed == [(3, b"cccc"), (4, b"dddd")]
    await conn.abandon()


async def test_workspace_shell_tools_checkpoint_preserves_in_flight_job_chunks():
    """`WorkspaceShellTools.checkpoint()` loses zero chunks between `collect()` and `detach()`."""
    from verifiers.v1.harnesses.utils.remote_shell import WorkspaceShellTools

    class _FakeRuntime:
        async def write(self, path: str, content: bytes) -> None:
            # Yield while holding job.lock during log flush to simulate slow I/O.
            await asyncio.sleep(0.05)

        async def attach_exec(self, state):
            p = _StubProcess(
                state["session_uuid"],
                out=list(state["pending_stdout"]),
                err=list(state["pending_stderr"]),
            )
            p.push("stdout", None)
            p.push("stderr", None)
            p._exit.set_result(0)
            return p

    rt = _FakeRuntime()
    tools = WorkspaceShellTools(rt, "claude_code")  # type: ignore[arg-type]
    proc = _StubProcess("job-sess")
    task_id, _ = tools.start_job(proc, command="echo hi", log="/tmp/test.log")

    proc.push("stdout", b"chunk1-")
    await asyncio.sleep(0)
    # Even while a log flush holds `job.lock`, a subsequent chunk popped by `collect()`
    # lands synchronously in `job.output` before `checkpoint()` snapshots it.
    proc.push("stdout", b"chunk2-")
    proc.push("stdout", b"chunk3")
    await asyncio.sleep(0)

    state = await tools.checkpoint()
    restored = WorkspaceShellTools(rt, "claude_code")  # type: ignore[arg-type]
    await restored.restore(state)
    restored_job = restored._jobs[task_id]
    assert restored_job.done is not None
    await asyncio.wait_for(restored_job.done, timeout=2.0)

    assert bytes(restored_job.output) == b"chunk1-chunk2-chunk3"
    await tools.aclose(abandon=True)
    await restored.aclose(abandon=True)
