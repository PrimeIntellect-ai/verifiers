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
    from verifiers.v1.harnesses.utils.remote import NativeRemoteTools
    from verifiers.v1.harnesses.utils.remote_runtime import _RemoteShellTools
    from verifiers.v1.runtimes.lifecycle import Checkpointable

    class _DummyRuntime:
        pass

    rt: Any = _DummyRuntime()
    for obj in (
        ExecutionConnection(rt),
        NativeRemoteTools(rt, "claude_code"),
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
