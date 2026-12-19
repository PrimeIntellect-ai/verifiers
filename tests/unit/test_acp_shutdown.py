"""Regression tests for ACP shutdown and semantic-edge flushing on prompt timeout."""

from __future__ import annotations

import asyncio
import importlib.util
import json
import sys
import types
from contextlib import asynccontextmanager, suppress
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

import verifiers.v1 as vf
from verifiers.v1.acp import ACPConfig, ACPHarnessSession, _packet
from verifiers.v1.clients import EvalClientConfig, ModelContext
from verifiers.v1.graph import MessageNode
from verifiers.v1.harnesses.rlm.harness import (
    RLM_SESSION_METADATA_KEY,
    RLMHarness,
    RLMHarnessConfig,
)
from verifiers.v1.runtimes import ProgramResult
from verifiers.v1.semantic import ACP_SEMANTIC_EDGES_METADATA_KEY
from verifiers.v1.types import AssistantMessage, UserMessage

RUNNER_PATH = (
    Path(__file__).resolve().parents[2] / "verifiers" / "v1" / "acp" / "runner.py"
)


def _load_runner_module(spawn_agent_process: Any) -> types.ModuleType:
    """Load `verifiers/v1/acp/runner.py` with a minimal in-memory `acp` stub."""

    class _Client:
        pass

    class _RequestError(Exception):
        def __init__(self, message: str, data: dict[str, Any] | None = None) -> None:
            super().__init__(message)
            self.data = data

    class _ModelStub:
        def __init__(self, **kwargs: Any) -> None:
            for key, value in kwargs.items():
                setattr(self, key, value)

        @classmethod
        def model_validate(cls, value: Any) -> Any:
            return value

    acp_mod = types.ModuleType("acp")
    acp_mod.PROTOCOL_VERSION = 1  # type: ignore[attr-defined]
    acp_mod.Client = _Client  # type: ignore[attr-defined]
    acp_mod.RequestError = _RequestError  # type: ignore[attr-defined]
    acp_mod.image_block = lambda data, media_type: {  # type: ignore[attr-defined]
        "type": "image",
        "data": data,
        "media_type": media_type,
    }
    acp_mod.text_block = lambda text: {"type": "text", "text": text}  # type: ignore[attr-defined]
    acp_mod.spawn_agent_process = spawn_agent_process  # type: ignore[attr-defined]

    schema_mod = types.ModuleType("acp.schema")
    for name in (
        "AgentMessageChunk",
        "AllowedOutcome",
        "ClientCapabilities",
        "DeniedOutcome",
        "HttpHeader",
        "HttpMcpServer",
        "PermissionOption",
        "RequestPermissionResponse",
        "TextContentBlock",
    ):
        setattr(schema_mod, name, _ModelStub)

    saved = {k: sys.modules.get(k) for k in ("acp", "acp.schema")}
    sys.modules["acp"] = acp_mod
    sys.modules["acp.schema"] = schema_mod
    try:
        spec = importlib.util.spec_from_file_location("_test_acp_runner", RUNNER_PATH)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        for key, prev in saved.items():
            if prev is None:
                sys.modules.pop(key, None)
            else:
                sys.modules[key] = prev


def _compaction_trace() -> vf.Trace:
    """Trace with one rejected compaction summary, one accepted summary, and a resumed turn."""
    return vf.Trace(
        agent=vf.AgentInfo(config=vf.AgentConfig()),
        task=vf.TraceTask(type="Task", data=vf.TaskData(idx=0, prompt="solve")),
        nodes=[
            MessageNode(parent=None, message=UserMessage(content="work")),
            MessageNode(
                parent=0,
                message=AssistantMessage(content="working"),
                sampled=True,
                token_ids=[1],
                mask=[True],
                logprobs=[-0.1],
            ),
            MessageNode(parent=1, message=UserMessage(content="summarize")),
            MessageNode(
                parent=2,
                message=AssistantMessage(content="bad tool call"),
                sampled=True,
                token_ids=[2, 3],
                mask=[True, True],
                logprobs=[-0.2, -0.3],
            ),
            MessageNode(
                parent=2,
                message=AssistantMessage(content="accepted summary"),
                sampled=True,
                token_ids=[4, 5],
                mask=[True, True],
                logprobs=[-0.4, -0.5],
            ),
            MessageNode(parent=0, message=UserMessage(content="compacted context")),
            MessageNode(
                parent=5,
                message=AssistantMessage(content="answer"),
                sampled=True,
                token_ids=[6],
                mask=[True],
                logprobs=[-0.6],
            ),
        ],
        calls=[
            vf.ModelCall(node=1, acp=vf.ACPInfo(request_id="work")),
            vf.ModelCall(node=3, acp=vf.ACPInfo(request_id="rejected")),
            vf.ModelCall(node=4, acp=vf.ACPInfo(request_id="accepted")),
            vf.ModelCall(node=6, acp=vf.ACPInfo(request_id="resumed")),
        ],
    )


def _compaction_edges_metadata(trace: vf.Trace) -> dict[str, Any]:
    return {
        ACP_SEMANTIC_EDGES_METADATA_KEY: {
            "edges": [
                {
                    "source_request_id": "work",
                    "target_request_id": "rejected",
                    "type": "compaction_attempt",
                },
                {
                    "source_request_id": "work",
                    "target_request_id": "accepted",
                    "type": "compaction_attempt",
                },
                {
                    "source_request_id": "accepted",
                    "target_request_id": "resumed",
                    "type": "compaction",
                },
            ]
        },
        RLM_SESSION_METADATA_KEY: {
            "session_id": trace.id,
            "metrics": {"turns": 4},
            "last_stop_reason": None,
        },
    }


class _FakeACPConnection:
    """In-memory ACP connection modelling prompt cancellation and session/close."""

    def __init__(
        self,
        *,
        close_metadata: dict[str, Any] | None = None,
        prompt_metadata: dict[str, Any] | None = None,
        supports_close: bool = True,
        complete_prompt_immediately: bool = False,
        ignore_cancel: bool = False,
        on_prompt: Any = None,
    ) -> None:
        self.close_metadata = close_metadata or {}
        self.prompt_metadata = prompt_metadata or {}
        self.supports_close = supports_close
        self.complete_prompt_immediately = complete_prompt_immediately
        self.ignore_cancel = ignore_cancel
        self.on_prompt = on_prompt
        self.cancel_calls: list[str] = []
        self.close_calls: list[str] = []
        self.prompt_started = asyncio.Event()
        self._cancel_event = asyncio.Event()

    async def initialize(self, **kwargs: Any) -> Any:
        session_caps = SimpleNamespace(close={} if self.supports_close else None)
        agent_caps = SimpleNamespace(
            prompt_capabilities=SimpleNamespace(image=False),
            session_capabilities=session_caps,
        )
        return SimpleNamespace(agent_capabilities=agent_caps, field_meta={})

    async def new_session(self, **kwargs: Any) -> Any:
        return SimpleNamespace(session_id="sess-1")

    async def prompt(self, *, session_id: str, prompt: list[Any]) -> Any:
        self.prompt_started.set()
        if self.on_prompt is not None:
            self.on_prompt()
        if self.complete_prompt_immediately:
            return SimpleNamespace(
                stop_reason="end_turn", field_meta=dict(self.prompt_metadata)
            )
        if self.ignore_cancel:
            await asyncio.sleep(3600)
        await self._cancel_event.wait()
        return SimpleNamespace(
            stop_reason="cancelled", field_meta=dict(self.prompt_metadata)
        )

    async def cancel(self, *, session_id: str) -> None:
        self.cancel_calls.append(session_id)
        if not self.ignore_cancel:
            self._cancel_event.set()

    async def close_session(self, *, session_id: str) -> Any:
        self.close_calls.append(session_id)
        return SimpleNamespace(field_meta=dict(self.close_metadata))


class _PipeRunnerProcess:
    """Connects ACPHarnessSession's RuntimeProcess interface directly to runner.Server."""

    def __init__(self, runner_mod: types.ModuleType) -> None:
        self._runner = runner_mod
        self._server = runner_mod.Server()
        self._stdin = asyncio.StreamReader()
        self._stdout_queue: asyncio.Queue[bytes | None] = asyncio.Queue()
        self._done = asyncio.Event()
        self.terminated = False
        self.killed = False
        self._loop_task = asyncio.create_task(self._serve())

    async def _serve(self) -> None:
        def reply(response: dict[str, Any]) -> None:
            self._stdout_queue.put_nowait(_packet(response))

        try:
            while request := await self._runner.read_packet(self._stdin):
                if request.get("operation") == "shutdown":
                    reply(await self._server.handle(request))
                    break
                self._server.spawn(request, reply)
        finally:
            await self._server.close()
            self._stdout_queue.put_nowait(None)
            self._done.set()

    async def write(self, data: bytes) -> None:
        self._stdin.feed_data(data)

    @property
    def stdout(self):
        async def _iter():
            while True:
                chunk = await self._stdout_queue.get()
                if chunk is None:
                    return
                yield chunk

        return _iter()

    @property
    def stderr(self):
        async def _iter():
            if False:
                yield b""

        return _iter()

    async def wait(self) -> int:
        await self._done.wait()
        return 0

    async def terminate(self) -> None:
        self.terminated = True
        self._stdin.feed_eof()
        self._loop_task.cancel()

    async def kill(self) -> None:
        self.killed = True
        self._stdin.feed_eof()
        self._loop_task.cancel()


class _FakeStreamRuntime:
    def __init__(self, process: _PipeRunnerProcess) -> None:
        self._process = process
        self.config = SimpleNamespace(type="local", workdir="/tmp")
        self.env: dict[str, str] = {}

    async def prepare_uv_script(
        self, script: str, env: dict[str, str] | None = None, *, activate: bool = True
    ) -> list[str]:
        return ["python", "runner.py"]

    async def exec(self, argv: list[str], env: dict[str, str]) -> _PipeRunnerProcess:
        return self._process


def _make_session(
    trace: vf.Trace, runtime: Any, harness: RLMHarness | None = None
) -> ACPHarnessSession:
    harness = harness or RLMHarness(RLMHarnessConfig(id="rlm"))
    ctx = ModelContext(model="openai/test-model", client=EvalClientConfig())
    config = ACPConfig(
        env={},
        command=["fake-rlm", "--acp"],
        prompt="solve",
        system_prompt="",
        session_meta={},
        client_capabilities={},
    )
    return ACPHarnessSession(
        harness=harness,
        ctx=ctx,
        trace=trace,
        runtime=runtime,
        endpoint="http://127.0.0.1:1/v1",
        secret="secret",
        mcp_urls={},
        data=trace.task.data,
        config=config,
    )


async def test_acp_prompt_timeout_flushes_compaction_edges_and_marks_rejected_non_trainable():
    trace = _compaction_trace()
    conn = _FakeACPConnection(close_metadata=_compaction_edges_metadata(trace))

    @asynccontextmanager
    async def spawn_agent_process(*args: Any, **kwargs: Any):
        yield (conn, SimpleNamespace())

    runner_mod = _load_runner_module(spawn_agent_process)
    proc = _PipeRunnerProcess(runner_mod)
    session = _make_session(trace, _FakeStreamRuntime(proc))

    # Sanity check: before semantic edges arrive, the rejected attempt looks trainable.
    before = {branch.nodes[-1].message.content: branch for branch in trace.branches}
    assert before["bad tool call"].trainable is True

    with pytest.raises(TimeoutError):
        await asyncio.wait_for(session.turn(), timeout=0.2)

    assert conn.cancel_calls == ["sess-1"]
    assert conn.close_calls == ["sess-1"]
    assert proc.terminated is False
    assert proc.killed is False

    branches = {branch.nodes[-1].message.content: branch for branch in trace.branches}
    assert branches["bad tool call"].trainable is False
    assert branches["accepted summary"].trainable is True
    assert branches["answer"].trainable is True
    assert trace.metrics["turns"] == 4

    # Recording the agent timeout afterwards preserves agent_timeout and wire round-trip trainability.
    trace.record_timeout("agent")
    restored = vf.WireTrace.model_validate_json(trace.model_dump_json())
    assert restored.stop_condition == "agent_timeout"
    assert restored.is_timeout is True
    restored_branches = {
        branch.nodes[-1].message.content: branch for branch in restored.branches
    }
    assert restored_branches["bad tool call"].trainable is False
    assert restored_branches["accepted summary"].trainable is True
    assert restored_branches["answer"].trainable is True

    # Subsequent session.close() is idempotent and does not re-send close_session.
    await session.close()
    assert conn.close_calls == ["sess-1"]


async def test_acp_detached_continue_timeout_flushes_compaction_edges():
    """Detached mode (`serve_socket` + `_continue`): requests hit `Server.handle`
    directly from per-connection tasks (not via `Server.spawn`), and timeout in
    `_continue` must still send `shutdown` and flush compaction edges."""
    trace = _compaction_trace()
    conn = _FakeACPConnection(close_metadata=_compaction_edges_metadata(trace))

    @asynccontextmanager
    async def spawn_agent_process(*args: Any, **kwargs: Any):
        yield (conn, SimpleNamespace())

    runner_mod = _load_runner_module(spawn_agent_process)
    server = runner_mod.Server()

    # Mirror `serve_socket`: each socket connection runs `server.handle(req)` in its own task.
    prompt_task = asyncio.create_task(
        server.handle(
            {
                "id": "p1",
                "operation": "prompt",
                "config": {
                    "command": ["fake-rlm", "--acp"],
                    "user_contents": ["solve"],
                    "mcp_urls": {},
                    "mcp_headers": {},
                    "system_prompt": "",
                    "session_meta": {},
                    "client_capabilities": {},
                    "session_title": None,
                    "tool_interception": None,
                },
            }
        )
    )
    await asyncio.wait_for(conn.prompt_started.wait(), timeout=2.0)

    files: dict[str, bytes] = {}
    calls_seen: list[str] = []

    class _DetachedRuntime:
        def __init__(self) -> None:
            self.config = SimpleNamespace(type="local", workdir="/tmp")
            self.env: dict[str, str] = {}

        async def write(self, path: str, data: bytes) -> None:
            files[path] = data

        async def read(self, path: str) -> bytes:
            return files[path]

        async def attach(
            self, job: dict[str, Any], *, program: Any = None
        ) -> ProgramResult:
            await asyncio.sleep(3600)
            return ProgramResult(exit_code=0, stdout="", stderr="")

        async def run(
            self, argv: list[str], env: dict[str, str], *, program: Any = None
        ) -> ProgramResult:
            if "--call" in argv:
                idx = argv.index("--call")
                req_path, rep_path = argv[idx + 2], argv[idx + 3]
                req = json.loads(files[req_path].decode())
                calls_seen.append(req["operation"])
                resp = await server.handle(req)
                files[rep_path] = json.dumps(resp).encode()
            return ProgramResult(exit_code=0, stdout="", stderr="")

    session = _make_session(trace, _DetachedRuntime())
    session.memory = True
    try:
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(
                session._continue(
                    {
                        "job": {"id": "j1"},
                        "reply": "/tmp/vf-acp/reply",
                        "calls_before": 0,
                        "runner": ["python", "runner.py"],
                    }
                ),
                timeout=0.2,
            )
    finally:
        if not prompt_task.done():
            prompt_task.cancel()
        with suppress(BaseException):
            await asyncio.wait_for(prompt_task, timeout=2.0)
        await server.close()

    assert calls_seen == ["shutdown"]
    assert conn.cancel_calls == ["sess-1"]
    assert conn.close_calls == ["sess-1"]
    branches = {branch.nodes[-1].message.content: branch for branch in trace.branches}
    assert branches["bad tool call"].trainable is False
    assert branches["accepted summary"].trainable is True
    assert branches["answer"].trainable is True
    assert trace.metrics["turns"] == 4


async def test_runner_shutdown_cancels_unresponsive_prompt_and_still_closes_session(
    monkeypatch: pytest.MonkeyPatch,
):
    trace = _compaction_trace()
    conn = _FakeACPConnection(
        close_metadata=_compaction_edges_metadata(trace),
        ignore_cancel=True,
    )

    @asynccontextmanager
    async def spawn_agent_process(*args: Any, **kwargs: Any):
        yield (conn, SimpleNamespace())

    runner_mod = _load_runner_module(spawn_agent_process)
    monkeypatch.setattr(
        runner_mod, "SHUTDOWN_CANCEL_GRACE_SECONDS", 0.05, raising=False
    )

    server = runner_mod.Server()
    replies: list[dict[str, Any]] = []
    server.spawn(
        {
            "id": 1,
            "operation": "prompt",
            "config": {
                "command": ["fake-rlm", "--acp"],
                "user_contents": ["solve"],
                "mcp_urls": {},
                "mcp_headers": {},
                "system_prompt": "",
                "session_meta": {},
                "client_capabilities": {},
                "session_title": None,
                "tool_interception": None,
            },
        },
        replies.append,
    )
    await asyncio.wait_for(conn.prompt_started.wait(), timeout=2.0)

    response = await asyncio.wait_for(
        server.handle({"id": 2, "operation": "shutdown"}), timeout=2.0
    )

    assert response["ok"] is True
    assert conn.cancel_calls == ["sess-1"]
    assert conn.close_calls == ["sess-1"]
    assert ACP_SEMANTIC_EDGES_METADATA_KEY in response["result"]["response_metadata"]
    await server.close()


async def test_runner_shutdown_preserves_cancelled_prompt_metadata_without_session_close():
    trace = _compaction_trace()
    edges = {
        ACP_SEMANTIC_EDGES_METADATA_KEY: _compaction_edges_metadata(trace)[
            ACP_SEMANTIC_EDGES_METADATA_KEY
        ]
    }
    conn = _FakeACPConnection(
        prompt_metadata=edges,
        supports_close=False,
    )

    @asynccontextmanager
    async def spawn_agent_process(*args: Any, **kwargs: Any):
        yield (conn, SimpleNamespace())

    runner_mod = _load_runner_module(spawn_agent_process)
    server = runner_mod.Server()
    server.spawn(
        {
            "id": 1,
            "operation": "prompt",
            "config": {
                "command": ["fake-rlm", "--acp"],
                "user_contents": ["solve"],
                "mcp_urls": {},
                "mcp_headers": {},
                "system_prompt": "",
                "session_meta": {},
                "client_capabilities": {},
                "session_title": None,
                "tool_interception": None,
            },
        },
        lambda _: None,
    )
    await asyncio.wait_for(conn.prompt_started.wait(), timeout=2.0)

    response = await asyncio.wait_for(
        server.handle({"id": 2, "operation": "shutdown"}), timeout=2.0
    )

    assert response["ok"] is True
    assert conn.cancel_calls == ["sess-1"]
    assert conn.close_calls == []
    assert response["result"]["response_metadata"] == edges
    await server.close()

    # After a normal completed turn without session/close, shutdown does not replay turn metadata.
    completed_conn = _FakeACPConnection(
        prompt_metadata=edges,
        supports_close=False,
        complete_prompt_immediately=True,
    )

    @asynccontextmanager
    async def spawn_completed(*args: Any, **kwargs: Any):
        yield (completed_conn, SimpleNamespace())

    completed_runner = _load_runner_module(spawn_completed)
    completed_server = completed_runner.Server()
    prompt_resp = await completed_server.handle(
        {
            "id": 1,
            "operation": "prompt",
            "config": {
                "command": ["fake-rlm", "--acp"],
                "user_contents": ["solve"],
                "mcp_urls": {},
                "mcp_headers": {},
                "system_prompt": "",
                "session_meta": {},
                "client_capabilities": {},
                "session_title": None,
                "tool_interception": None,
            },
        }
    )
    assert prompt_resp["ok"] is True
    close_resp = await completed_server.handle({"id": 2, "operation": "shutdown"})
    assert close_resp["ok"] is True
    assert close_resp["result"]["response_metadata"] == {}
    assert completed_conn.cancel_calls == []
    await completed_server.close()


async def test_acp_normal_close_consumes_metadata_without_spurious_cancel():
    trace = _compaction_trace()
    # Keep the committed calls ready to be added during the turn, like real interception.
    committed_calls = list(trace.calls)
    trace.calls.clear()
    metadata = _compaction_edges_metadata(trace)
    conn = _FakeACPConnection(
        close_metadata=metadata,
        prompt_metadata={RLM_SESSION_METADATA_KEY: metadata[RLM_SESSION_METADATA_KEY]},
        complete_prompt_immediately=True,
        on_prompt=lambda: trace.calls.extend(committed_calls),
    )

    @asynccontextmanager
    async def spawn_agent_process(*args: Any, **kwargs: Any):
        yield (conn, SimpleNamespace())

    runner_mod = _load_runner_module(spawn_agent_process)
    proc = _PipeRunnerProcess(runner_mod)
    session = _make_session(trace, _FakeStreamRuntime(proc))

    # Normal turn completes cleanly (already has committed calls in trace).
    await session.turn()
    assert conn.cancel_calls == []
    assert conn.close_calls == []

    await session.close()
    assert conn.cancel_calls == []
    assert conn.close_calls == ["sess-1"]
    branches = {branch.nodes[-1].message.content: branch for branch in trace.branches}
    assert branches["bad tool call"].trainable is False
    assert branches["accepted summary"].trainable is True
    assert branches["answer"].trainable is True


async def test_acp_timeout_preserves_cancellation_when_close_metadata_is_invalid():
    trace = _compaction_trace()
    # Edge references an uncommitted request ID -> trace.add_semantic_edges raises ValueError.
    invalid_metadata = {
        ACP_SEMANTIC_EDGES_METADATA_KEY: {
            "edges": [
                {
                    "source_request_id": "work",
                    "target_request_id": "never-committed",
                    "type": "compaction_attempt",
                }
            ]
        }
    }
    conn = _FakeACPConnection(close_metadata=invalid_metadata)

    @asynccontextmanager
    async def spawn_agent_process(*args: Any, **kwargs: Any):
        yield (conn, SimpleNamespace())

    runner_mod = _load_runner_module(spawn_agent_process)
    proc = _PipeRunnerProcess(runner_mod)
    session = _make_session(trace, _FakeStreamRuntime(proc))

    # Must still surface TimeoutError rather than masking cancellation with ValueError.
    with pytest.raises(TimeoutError):
        await asyncio.wait_for(session.turn(), timeout=0.2)

    assert conn.cancel_calls == ["sess-1"]
    assert conn.close_calls == ["sess-1"]
    await session.close()


async def test_acp_crashed_runner_fails_fast_without_waiting_on_shutdown():
    trace = _compaction_trace()

    class _CrashingProcess:
        def __init__(self) -> None:
            self._done = asyncio.Event()
            self.terminated = False

        async def write(self, data: bytes) -> None:
            # Crash immediately upon receiving prompt.
            self._done.set()

        @property
        def stdout(self):
            async def _iter():
                await self._done.wait()
                return
                yield b""  # pragma: no cover

            return _iter()

        @property
        def stderr(self):
            async def _iter():
                if False:
                    yield b""

            return _iter()

        async def wait(self) -> int:
            await self._done.wait()
            return 1

        async def terminate(self) -> None:
            self.terminated = True

        async def kill(self) -> None:
            pass

    proc = _CrashingProcess()
    session = _make_session(trace, _FakeStreamRuntime(proc))  # type: ignore[arg-type]

    with pytest.raises(Exception, match="ACP connection closed"):
        await asyncio.wait_for(session.turn(), timeout=1.0)
