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
        self._out = list(out)
        self._err = list(err)
        self._exit: asyncio.Future[int] = asyncio.get_running_loop().create_future()
        self.stdout = self._iter(self._out)
        self.stderr = self._iter(self._err)

    @staticmethod
    async def _iter(buf: list[bytes]):
        while buf:
            yield buf.pop(0)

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
            "pending_stdout": list(self._out),
            "pending_stderr": list(self._err),
            "exit_code": None,
        }


async def test_execution_connection_checkpoint_restore_and_dedup():
    seen_inputs: set[str] = set()
    procs: list[_StubProcess] = []

    class FakeRuntime:
        async def exec(self, argv, env):
            proc = _StubProcess(
                "sess-1",
                out=[b"line1\n", b"line2\n"],
                err=[b"err1\n"],
                seen_inputs=seen_inputs,
            )
            procs.append(proc)
            return proc

        async def attach_exec(self, state):
            proc = _StubProcess(
                state["session_uuid"],
                out=[*state["pending_stdout"], b"line3\n"],
                err=list(state["pending_stderr"]),
                seen_inputs=seen_inputs,
            )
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

    r1 = await conn1.handle(
        {
            "operation": "read",
            "process_id": "p1",
            "stream": "stdout",
            "request_id": "r1",
        }
    )
    assert base64.b64decode(r1["data"]) == b"line1\n"
    conn1.mark_sent("r1")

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

    # Unread stdout/stderr and post-detach output stream cleanly in order.
    r2 = await conn2.handle(
        {
            "operation": "read",
            "process_id": "p1",
            "stream": "stdout",
            "request_id": "r2",
        }
    )
    r3 = await conn2.handle(
        {
            "operation": "read",
            "process_id": "p1",
            "stream": "stdout",
            "request_id": "r3",
        }
    )
    re1 = await conn2.handle(
        {
            "operation": "read",
            "process_id": "p1",
            "stream": "stderr",
            "request_id": "e1",
        }
    )
    assert [base64.b64decode(r["data"]) for r in (r2, r3, re1)] == [
        b"line2\n",
        b"line3\n",
        b"err1\n",
    ]
    await conn1.abandon()
    await conn2.abandon()


def test_snapshot_peers_serializes_cleanly():
    plain = Snapshot(id="ck-main")
    assert plain.model_dump() == {"id": "ck-main"}
    paired = Snapshot(id="ck-ws", peers={"harness": Snapshot(id="ck-h")})
    assert Snapshot.model_validate(paired.model_dump()) == paired
