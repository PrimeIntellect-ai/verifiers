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
