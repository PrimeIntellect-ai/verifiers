import asyncio
import time
from types import SimpleNamespace as NS

import pytest

from verifiers.v1 import acp
from verifiers.v1.acp import ACPHarnessSession


class _Proc:
    def __init__(self):
        self.terminated = False
        self.killed = False

    async def write(self, _data):
        pass

    async def wait(self):
        return 0

    async def terminate(self):
        self.terminated = True

    async def kill(self):
        self.killed = True


class _Harness:
    def __init__(self):
        self.config = NS(id="h", resolve_mcp_headers=lambda _urls: {})
        self.close_metadata = []

    def _consume_protocol_metadata(self, trace, response_metadata):
        trace.edges.append(response_metadata)

    def acp_close_result(self, trace, response_metadata):
        self.close_metadata.append(response_metadata)


def _make_session(ops, shutdown=None):
    proc = _Proc()
    session = object.__new__(ACPHarnessSession)
    session.config = NS(
        prompt="hi",
        command="x",
        system_prompt="",
        session_meta={},
        client_capabilities={},
        session_title=None,
    )
    session.harness = _Harness()
    session.mcp_urls = {}
    session.tool_interception_url = None
    session.secret = "s"
    session._closed = False
    session._lock = asyncio.Lock()
    session._process = proc
    session._reader = object()
    session._stderr_task = None
    session._detached = None
    session._stderr_tail = bytearray()
    session._responses = {}
    session._write_lock = asyncio.Lock()
    session._request_id = 0
    session.trace = NS(calls=[], edges=[])
    session._response_task = asyncio.ensure_future(asyncio.sleep(3600))

    async def _request(op, **_kwargs):
        ops.append(op)
        if op == "prompt":
            await asyncio.sleep(3600)
        if op == "shutdown" and shutdown is not None:
            await shutdown()
        return {"ok": True, "result": {"response_metadata": {"edges": "would-be"}}}

    session._request = _request
    return session, proc


@pytest.mark.asyncio
async def test_acp_cancel_sends_shutdown():
    ops = []
    session, _proc = _make_session(ops)
    response_task = session._response_task
    try:
        with pytest.raises((TimeoutError, asyncio.TimeoutError)):
            await asyncio.wait_for(session._run(None), 0.2)
    finally:
        response_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await response_task

    assert ops.count("shutdown") == 1, (
        f"shutdown requests observed={ops} (expected prompt, shutdown)"
    )
    assert session.harness.close_metadata == [{"edges": "would-be"}]
    assert session.trace.edges == [{"edges": "would-be"}]
    assert session._process is None


@pytest.mark.asyncio
async def test_acp_cancel_wait_for_shutdown_is_bounded(monkeypatch):
    monkeypatch.setattr(acp, "CANCEL_STOP_SECONDS", 0.2)
    ops = []

    async def _wedged_shutdown():
        await asyncio.sleep(3600)

    session, proc = _make_session(ops, shutdown=_wedged_shutdown)
    response_task = session._response_task
    started = time.monotonic()
    try:
        with pytest.raises((TimeoutError, asyncio.TimeoutError)):
            await asyncio.wait_for(session._run(None), 0.2)
    finally:
        response_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await response_task
    elapsed = time.monotonic() - started

    assert ops.count("shutdown") == 1
    assert elapsed < 1.5, f"cancel path blocked {elapsed:.2f}s on a wedged shutdown"
    assert proc.terminated and proc.killed
    assert session.harness.close_metadata == []
    assert session._process is None


@pytest.mark.asyncio
async def test_acp_close_sends_shutdown_once_and_consumes_metadata():
    ops = []
    session, _proc = _make_session(ops)
    response_task = session._response_task
    await session.close()

    assert ops == ["shutdown"]
    assert session.harness.close_metadata == [{"edges": "would-be"}]
    assert session.trace.edges == [{"edges": "would-be"}]
    assert session._process is None
    assert response_task.cancelled()
