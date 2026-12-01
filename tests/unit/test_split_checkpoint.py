"""Unit tests for Design 1 daemon-free split checkpointing (command_session reattach)."""

from __future__ import annotations

import asyncio
import base64
from typing import Any

from verifiers.v1.acp import _ACPRunnerRPC
from verifiers.v1.runtimes.base import RuntimeProcess, Snapshot
from verifiers.v1.runtimes.deployment import ExecutionConnection


class FakeReattachProcess(RuntimeProcess):
    """In-memory mock of a sandboxd command_session process supporting detach/attach."""

    def __init__(
        self,
        session_uuid: str,
        *,
        after_sequence: int = 0,
        pending_stdout: list[bytes] = (),
        pending_stderr: list[bytes] = (),
        shared_log: list[tuple[int, str, bytes]] | None = None,
        seen_inputs: set[str] | None = None,
    ) -> None:
        self.session_uuid = session_uuid
        self._shared_log = shared_log if shared_log is not None else []
        self._seen_inputs = seen_inputs if seen_inputs is not None else set()
        self.received_writes: list[bytes] = []
        self._after_sequence = after_sequence
        self._stdout_q: asyncio.Queue[bytes | None] = asyncio.Queue()
        self._stderr_q: asyncio.Queue[bytes | None] = asyncio.Queue()
        for c in pending_stdout:
            self._stdout_q.put_nowait(c)
        for c in pending_stderr:
            self._stderr_q.put_nowait(c)
        self._exit_future: asyncio.Future[int] = (
            asyncio.get_running_loop().create_future()
        )
        self._detached = False
        self.stdout = self._iter(self._stdout_q)
        self.stderr = self._iter(self._stderr_q)
        # Replay strictly entries with sequence > after_sequence
        for seq, stream, chunk in self._shared_log:
            if seq > self._after_sequence:
                self._after_sequence = seq
                (self._stdout_q if stream == "stdout" else self._stderr_q).put_nowait(
                    chunk
                )

    def emit(self, stream: str, chunk: bytes) -> int:
        seq = (self._shared_log[-1][0] if self._shared_log else 0) + 1
        self._shared_log.append((seq, stream, chunk))
        if not self._detached:
            self._after_sequence = seq
            (self._stdout_q if stream == "stdout" else self._stderr_q).put_nowait(chunk)
        return seq

    @staticmethod
    async def _iter(q: asyncio.Queue[bytes | None]):
        while True:
            item = await q.get()
            if item is None:
                return
            yield item

    async def write(self, data: bytes, *, input_uuid: str | None = None) -> None:
        if input_uuid is not None:
            if input_uuid in self._seen_inputs:
                return
            self._seen_inputs.add(input_uuid)
        self.received_writes.append(data)

    async def wait(self) -> int:
        return await asyncio.shield(self._exit_future)

    async def poll(self) -> int | None:
        return self._exit_future.result() if self._exit_future.done() else None

    async def terminate(self) -> None:
        await self.kill()

    async def kill(self) -> None:
        if not self._exit_future.done():
            self._exit_future.set_result(0)
        self._stdout_q.put_nowait(None)
        self._stderr_q.put_nowait(None)

    async def detach(self) -> dict[str, Any]:
        self._detached = True
        p_out: list[bytes] = []
        while not self._stdout_q.empty():
            item = self._stdout_q.get_nowait()
            if item is not None:
                p_out.append(item)
        p_err: list[bytes] = []
        while not self._stderr_q.empty():
            item = self._stderr_q.get_nowait()
            if item is not None:
                p_err.append(item)
        for c in p_out:
            self._stdout_q.put_nowait(c)
        for c in p_err:
            self._stderr_q.put_nowait(c)
        return {
            "session_uuid": self.session_uuid,
            "after_sequence": self._after_sequence,
            "pending_stdout": p_out,
            "pending_stderr": p_err,
            "exit_code": None,
        }

    async def reattach(self) -> None:
        self._detached = False
        for seq, stream, chunk in self._shared_log:
            if seq > self._after_sequence:
                self._after_sequence = seq
                (self._stdout_q if stream == "stdout" else self._stderr_q).put_nowait(
                    chunk
                )


async def test_execution_connection_checkpoint_and_restore_preserves_cursor_and_dedup():
    shared_log: list[tuple[int, str, bytes]] = []
    seen_inputs: set[str] = set()
    procs: list[FakeReattachProcess] = []

    class FakeRuntime:
        async def exec(self, argv, env):
            proc = FakeReattachProcess(
                "sess-1", shared_log=shared_log, seen_inputs=seen_inputs
            )
            procs.append(proc)
            return proc

        async def attach_exec(self, state):
            proc = FakeReattachProcess(
                state["session_uuid"],
                after_sequence=state["after_sequence"],
                pending_stdout=state["pending_stdout"],
                pending_stderr=state["pending_stderr"],
                shared_log=shared_log,
                seen_inputs=seen_inputs,
            )
            procs.append(proc)
            return proc

    rt = FakeRuntime()
    conn1 = ExecutionConnection(rt)  # type: ignore[arg-type]
    conn1.register("codex", ["codex", "exec-server"], {"FOO": "1"})

    # Open worker and write with request_id "w1"
    await conn1.handle(
        {
            "operation": "open",
            "worker": "codex",
            "process_id": "p1",
            "request_id": "open-1",
        }
    )
    await conn1.handle(
        {
            "operation": "write",
            "process_id": "p1",
            "request_id": "w1",
            "data": base64.b64encode(b"hello\n").decode(),
        }
    )
    assert procs[0].received_writes == [b"hello\n"]

    # Emit 3 interleaved chunks: seq=1 stdout, seq=2 stderr, seq=3 stdout.
    # Only read seq=1 before checkpointing; seq=2 (stderr) and seq=3 (stdout) remain unread!
    procs[0].emit("stdout", b"line1\n")
    procs[0].emit("stderr", b"err1\n")
    procs[0].emit("stdout", b"line2\n")

    r1 = await conn1.handle(
        {
            "operation": "read",
            "process_id": "p1",
            "stream": "stdout",
            "request_id": "r-out-1",
        }
    )
    assert base64.b64decode(r1["data"]) == b"line1\n"
    conn1.mark_sent("r-out-1")

    # Checkpoint detaches the stream and captures pending_stdout=[b"line2\n"], pending_stderr=[b"err1\n"], after_sequence=3.
    saved = await conn1.checkpoint()
    assert saved["workers"]["p1"]["process"]["after_sequence"] == 3
    assert saved["workers"]["p1"]["process"]["pending_stdout"] == [b"line2\n"]
    assert saved["workers"]["p1"]["process"]["pending_stderr"] == [b"err1\n"]

    # Output emitted AFTER detach (before freeze or after restore) gets seq=4
    procs[0].emit("stdout", b"line3\n")

    # Restore in a brand-new host ExecutionConnection!
    conn2 = ExecutionConnection(rt)  # type: ignore[arg-type]
    await conn2.restore(saved)

    # Retried write with same request_id "w1" hits receipt cache & sandboxd dedup — never duplicated!
    await conn2.handle(
        {
            "operation": "write",
            "process_id": "p1",
            "request_id": "w1",
            "data": base64.b64encode(b"hello\n").decode(),
        }
    )
    assert procs[-1].received_writes == []

    # Reading stdout yields queued "line2\n" followed by post-detach "line3\n" (zero loss, zero dup)
    r2 = await conn2.handle(
        {
            "operation": "read",
            "process_id": "p1",
            "stream": "stdout",
            "request_id": "r-out-2",
        }
    )
    assert base64.b64decode(r2["data"]) == b"line2\n"

    r3 = await conn2.handle(
        {
            "operation": "read",
            "process_id": "p1",
            "stream": "stdout",
            "request_id": "r-out-3",
        }
    )
    assert base64.b64decode(r3["data"]) == b"line3\n"

    # Reading stderr yields queued "err1\n"
    re1 = await conn2.handle(
        {
            "operation": "read",
            "process_id": "p1",
            "stream": "stderr",
            "request_id": "r-err-1",
        }
    )
    assert base64.b64decode(re1["data"]) == b"err1\n"

    await conn1.abandon()
    await conn2.abandon()


async def test_acp_runner_rpc_survives_detach_and_restore():
    import json

    shared_log: list[tuple[int, str, bytes]] = []
    p1 = FakeReattachProcess("acp-sess-1", shared_log=shared_log)
    rpc1 = _ACPRunnerRPC(p1)

    req_task = asyncio.create_task(
        rpc1.call_with_id("req-42", "acp_prompt", config={"prompt": "hi"})
    )
    await asyncio.sleep(0)
    assert len(p1.received_writes) == 1

    # Detach while acp_prompt is still in flight!
    state = await rpc1.detach()
    assert state is not None
    assert not req_task.done()

    # Runner emits reply while detached (e.g. right after restore)
    reply_bytes = json.dumps(
        {"id": "req-42", "result": {"ok": True, "result": {"reply": "done"}}}
    ).encode()
    p1.emit("stdout", len(reply_bytes).to_bytes(4, "big") + reply_bytes)

    # Restore in a new _ACPRunnerRPC attached at saved cursor
    p2 = FakeReattachProcess(
        state["process"]["session_uuid"],
        after_sequence=state["process"]["after_sequence"],
        pending_stdout=state["process"]["pending_stdout"],
        pending_stderr=state["process"]["pending_stderr"],
        shared_log=shared_log,
    )
    rpc2 = _ACPRunnerRPC(p2, buffer=state["buffer"])
    res = await rpc2.await_reply("req-42")
    assert res == {"ok": True, "result": {"reply": "done"}}

    req_task.cancel()
    await asyncio.gather(req_task, return_exceptions=True)
    await rpc2.close(abandon=True)


def test_snapshot_peers_serializes_cleanly():
    plain = Snapshot(id="ck-main")
    assert plain.model_dump() == {"id": "ck-main"}

    paired = Snapshot(id="ck-ws", peers={"harness": Snapshot(id="ck-h")})
    dumped = paired.model_dump()
    assert dumped == {"id": "ck-ws", "peers": {"harness": {"id": "ck-h"}}}
    assert Snapshot.model_validate(dumped) == paired
