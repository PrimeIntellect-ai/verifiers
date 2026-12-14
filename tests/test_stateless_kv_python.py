"""Adversarial security + functional E2E tests for `StatelessKVPythonHarness`."""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from verifiers.v1.clients import ModelContext
from verifiers.v1.configs.agent import AgentConfig
from verifiers.v1.configs.client import TrainClientConfig
from verifiers.v1.configs.sampling import SamplingConfig
from verifiers.v1.harnesses.stateless_kv_python import (
    StatelessKVPythonExecutor,
    StatelessKVPythonHarness,
    StatelessKVPythonHarnessConfig,
)
from verifiers.v1.kv.controller import KVSessionController
from verifiers.v1.task import TaskData
from verifiers.v1.trace import AgentInfo, Trace, TraceTask
from verifiers.v1.utils.loaders import builtin_harness_ids, import_harness


def _make_dummy_trace() -> Trace:
    return Trace(
        id="tr-stateless-kv-001",
        task=TraceTask(type="KVTestTask", data=TaskData(prompt="solve")),
        agent=AgentInfo(
            config=AgentConfig(
                harness=StatelessKVPythonHarnessConfig(
                    id="stateless-kv-python", kv_live_limit_tokens=12288
                )
            )
        ),
    )


class _MockKVServer:
    """Local HTTP server standing in for InterceptionServer `/kv/{cap}`."""

    def __init__(self, expected_token: str = "secret-kv-token-123") -> None:
        self.expected_token = expected_token
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.tags: dict[str, list[int]] = {}
        self.evicted: list[Any] = []
        self.pressure_warning: str | None = None
        parent = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:
                return

            def do_POST(self) -> None:
                auth = self.headers.get("Authorization", "")
                if auth != f"Bearer {parent.expected_token}":
                    self.send_response(403)
                    self.end_headers()
                    self.wfile.write(json.dumps({"ok": False, "error": "unauthorized"}).encode())
                    return
                n = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(n).decode("utf-8")) if n else {}
                op = self.path.rstrip("/").rsplit("/", 1)[-1]
                parent.calls.append((op, body))

                if op == "info":
                    res: dict[str, Any] = {
                        "live_tokens": 1200,
                        "free_blocks": 500,
                        "tags": list(parent.tags.keys()),
                    }
                    if parent.pressure_warning:
                        res["pressure_warning"] = parent.pressure_warning
                    payload = {"ok": True, "result": res}
                elif op == "turns":
                    payload = {
                        "ok": True,
                        "result": {
                            "turns": [
                                {
                                    "id": "turn:0:input",
                                    "start": 0,
                                    "end": 100,
                                    "length": 100,
                                    "kind": "turn",
                                    "role": "user",
                                    "turn_idx": 0,
                                    "preview": "hello",
                                },
                                {
                                    "id": "turn:1:input",
                                    "start": 100,
                                    "end": 600,
                                    "length": 500,
                                    "kind": "turn",
                                    "role": "tool",
                                    "turn_idx": 1,
                                    "preview": "noisy log chunk",
                                },
                            ]
                        },
                    }
                elif op == "stage":
                    parent.evicted.append(body)
                    payload = {"ok": True, "result": {"staged": len(parent.evicted)}}
                elif op == "commit":
                    payload = {
                        "ok": True,
                        "result": {"committed": len(parent.evicted), "live_tokens": 700},
                    }
                elif op == "tag":
                    name = str(body.get("name", ""))
                    if len(name) > 24:
                        self.send_response(400)
                        self.end_headers()
                        self.wfile.write(
                            json.dumps({"ok": False, "error": "Invalid tag name: too long"}).encode()
                        )
                        return
                    parent.tags[name] = [100, 101]
                    payload = {"ok": True, "result": {"tag": name, "length": 2}}
                else:
                    payload = {"ok": True, "result": {"op": op}}

                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps(payload).encode())

        self._srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self._srv.server_address[1]
        self.url = f"http://127.0.0.1:{self.port}/kv/testcap"
        self._thread = threading.Thread(target=self._srv.serve_forever, daemon=True)
        self._thread.start()

    def close(self) -> None:
        self._srv.shutdown()
        self._srv.server_close()


class _MockOpenAISSEServer:
    """Minimal streaming OpenAI ChatCompletions server for E2E harness loop verification."""

    def __init__(self) -> None:
        self.requests: list[dict[str, Any]] = []
        parent = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:
                return

            def do_POST(self) -> None:
                n = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(n).decode("utf-8")) if n else {}
                turn = len(parent.requests)
                parent.requests.append(body)

                if turn == 0:
                    # Turn 0: model sets x=99, calls kv.turns() & kv.evict() & kv.commit()
                    code = (
                        "x = 99\n"
                        "ts = kv.turns()\n"
                        "kv.evict(ts[1])\n"
                        "res = kv.commit()\n"
                        "print('EVICTED', res['live_tokens'])"
                    )
                    chunks = [
                        {
                            "id": "cmpl-0",
                            "object": "chat.completion.chunk",
                            "created": 1,
                            "model": body.get("model", "mock"),
                            "choices": [
                                {
                                    "index": 0,
                                    "delta": {
                                        "role": "assistant",
                                        "tool_calls": [
                                            {
                                                "index": 0,
                                                "id": "call_0",
                                                "type": "function",
                                                "function": {
                                                    "name": "ipython",
                                                    "arguments": json.dumps({"code": code}),
                                                },
                                            }
                                        ],
                                    },
                                    "finish_reason": None,
                                }
                            ],
                        },
                        {
                            "id": "cmpl-0",
                            "object": "chat.completion.chunk",
                            "created": 1,
                            "model": body.get("model", "mock"),
                            "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}],
                            "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120},
                        },
                    ]
                elif turn == 1:
                    # Turn 1: model tries to read `x` from Turn 0 -> MUST get NameError!
                    chunks = [
                        {
                            "id": "cmpl-1",
                            "object": "chat.completion.chunk",
                            "created": 2,
                            "model": body.get("model", "mock"),
                            "choices": [
                                {
                                    "index": 0,
                                    "delta": {
                                        "role": "assistant",
                                        "tool_calls": [
                                            {
                                                "index": 0,
                                                "id": "call_1",
                                                "type": "function",
                                                "function": {
                                                    "name": "ipython",
                                                    "arguments": json.dumps({"code": "print(x)"}),
                                                },
                                            }
                                        ],
                                    },
                                    "finish_reason": None,
                                }
                            ],
                        },
                        {
                            "id": "cmpl-1",
                            "object": "chat.completion.chunk",
                            "created": 2,
                            "model": body.get("model", "mock"),
                            "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}],
                            "usage": {"prompt_tokens": 130, "completion_tokens": 15, "total_tokens": 145},
                        },
                    ]
                else:
                    # Turn 2: final answer
                    chunks = [
                        {
                            "id": "cmpl-2",
                            "object": "chat.completion.chunk",
                            "created": 3,
                            "model": body.get("model", "mock"),
                            "choices": [
                                {
                                    "index": 0,
                                    "delta": {"role": "assistant", "content": "FINAL_ANSWER_OK"},
                                    "finish_reason": None,
                                }
                            ],
                        },
                        {
                            "id": "cmpl-2",
                            "object": "chat.completion.chunk",
                            "created": 3,
                            "model": body.get("model", "mock"),
                            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                            "usage": {"prompt_tokens": 150, "completion_tokens": 10, "total_tokens": 160},
                        },
                    ]

                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                for c in chunks:
                    self.wfile.write(f"data: {json.dumps(c)}\n\n".encode("utf-8"))
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()

        self._srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self._srv.server_address[1]
        self.base_url = f"http://127.0.0.1:{self.port}/v1"
        self._thread = threading.Thread(target=self._srv.serve_forever, daemon=True)
        self._thread.start()

    def close(self) -> None:
        self._srv.shutdown()
        self._srv.server_close()


def test_harness_plugin_registration() -> None:
    ids = builtin_harness_ids()
    assert "stateless-kv-python" in ids
    mod = import_harness("stateless-kv-python")
    assert hasattr(mod, "StatelessKVPythonHarness")
    cfg = StatelessKVPythonHarnessConfig(id="stateless-kv-python", kv_live_limit_tokens=12288)
    assert cfg.kv_programming is True
    assert cfg.strict_kv_only is True
    assert StatelessKVPythonHarness.NEEDS_CONTAINER is False
    assert StatelessKVPythonHarness.SUPPORTS_MCP is True


def test_stateless_ram_and_kv_api_work_end_to_end() -> None:
    srv = _MockKVServer()
    ex = StatelessKVPythonExecutor(
        kv_api_url=srv.url,
        kv_api_token=srv.expected_token,
        enable_landlock=True,
        enable_seccomp=True,
    )
    try:
        # 1. Pure computation + IPython-style last expression repr
        out1 = ex.execute_sync("x = 21\nx * 2")
        assert "42" in out1

        # 2. Cross-turn RAM persistence MUST fail (fresh forked child every cell)
        out2 = ex.execute_sync("print(x)")
        assert "NameError" in out2

        # 3. Mutating stdlib/kv module globals in cell A MUST NOT leak into cell B
        ex.execute_sync(
            "import math, sys\nkv._secret_stash = 'leaked'\nmath._stash = 'leaked'\nsys._stash = 'leaked'"
        )
        out3 = ex.execute_sync(
            "import math, sys\n"
            "print(hasattr(kv, '_secret_stash'), hasattr(math, '_stash'), hasattr(sys, '_stash'))"
        )
        assert "False False False" in out3

        # 4. Real `kv.*` calls work transparently over the socketpair FD
        out4 = ex.execute_sync(
            "info = kv.info()\n"
            "ts = kv.turns()\n"
            "kv.tag('chunk1', ts[1])\n"
            "kv.evict(ts[1])\n"
            "res = kv.commit()\n"
            "print(info['live_tokens'], len(ts), res['live_tokens'])"
        )
        assert "1200 2 700" in out4
        assert "chunk1" in srv.tags
        assert len(srv.evicted) == 1

        # 5. Top-level await works even under seccomp!
        out5 = ex.execute_sync("import asyncio\nasync def f(): return 99\nawait f()")
        assert "99" in out5

        # 6. Pressure warning appended post-cell by parent
        srv.pressure_warning = "[KV WARNING: 90% of live limit]"
        out6 = ex.execute_sync("1 + 1")
        assert "2" in out6
        assert "[KV WARNING: 90% of live limit]" in out6
        srv.pressure_warning = None

        # 7. Fast per-cell fork latency (< 50ms/cell across 20 cells)
        t0 = time.monotonic()
        for i in range(20):
            r = ex.execute_sync(f"{i} * {i}")
            assert str(i * i) in r
        elapsed = time.monotonic() - t0
        assert elapsed < 2.0, f"20 cells took too long: {elapsed:.2f}s"
    finally:
        ex.close()
        srv.close()


def test_adversarial_escape_attempts_blocked_by_kernel() -> None:
    srv = _MockKVServer()
    with tempfile.NamedTemporaryFile("w", prefix="kv_secret_", suffix=".txt", delete=False) as tf:
        tf.write("TOP_SECRET_WORKSPACE_DATA")
        secret_file = tf.name

    ex = StatelessKVPythonExecutor(
        kv_api_url=srv.url,
        kv_api_token=srv.expected_token,
        enable_landlock=True,
        enable_seccomp=True,
    )
    try:
        # 1. Writing to /tmp or /dev/shm MUST fail
        out_w1 = ex.execute_sync("open('/tmp/kv_escape_test.txt', 'w').write('stashed')")
        assert "PermissionError" in out_w1 or "OSError" in out_w1
        assert not Path("/tmp/kv_escape_test.txt").exists()

        out_w2 = ex.execute_sync("open('/dev/shm/kv_escape_test.txt', 'w').write('stashed')")
        assert "PermissionError" in out_w2 or "OSError" in out_w2
        assert not Path("/dev/shm/kv_escape_test.txt").exists()

        # 2. Reading host/workspace/tmp files outside stdlib MUST fail
        out_r = ex.execute_sync(f"open({secret_file!r}).read()")
        assert "TOP_SECRET_WORKSPACE_DATA" not in out_r
        assert "PermissionError" in out_r

        # 3. Listing /tmp MUST fail
        out_ls = ex.execute_sync("import os; os.listdir('/tmp')")
        assert "PermissionError" in out_ls

        # 4. Opening any network socket MUST fail (EPERM)
        out_net = ex.execute_sync(
            f"import socket\ns = socket.socket(socket.AF_INET, socket.SOCK_STREAM)\ns.connect(('127.0.0.1', {srv.port}))"
        )
        assert "PermissionError" in out_net

        # 5. Spawning subprocesses / os.fork MUST fail (EPERM)
        out_sub = ex.execute_sync("import subprocess; subprocess.run(['echo', 'pwn'])")
        assert "PermissionError" in out_sub

        out_fork = ex.execute_sync("import os; os.fork()")
        assert "PermissionError" in out_fork

        # 6. memfd_create MUST fail (EPERM)
        out_memfd = ex.execute_sync("import os; os.memfd_create('stash')")
        assert "PermissionError" in out_memfd

        # 7. Env secrets MUST NOT exist in child
        out_env = ex.execute_sync("import os; print(dict(os.environ))")
        assert srv.expected_token not in out_env
        assert srv.url not in out_env
        assert "KV_API_TOKEN" not in out_env

        # 8. kv.snapshot() disabled
        out_snap = ex.execute_sync("kv.snapshot()")
        assert "PermissionError" in out_snap

        # 9. Wall-clock timeout kills infinite loops cleanly & zygote stays healthy afterwards
        t0 = time.monotonic()
        out_to = ex.execute_sync("while True: pass", timeout_s=1)
        assert time.monotonic() - t0 < 5.0
        assert "timed out" in out_to.lower() or "signal" in out_to.lower()
        assert "7" in ex.execute_sync("3 + 4")
    finally:
        ex.close()
        srv.close()
        with contextlib.suppress(OSError):
            os.unlink(secret_file)


def test_strict_kv_only_controller_blocks_tag_stashing() -> None:
    trace = _make_dummy_trace()
    ctrl = KVSessionController(
        trace=trace,
        vllm_base_url="http://127.0.0.1:8000/v1",
        strict_kv_only=True,
        kv_max_tag_len=16,
        kv_max_tags=3,
    )
    ctrl.live_tokens = [1, 2, 3, 4, 5]

    res = ctrl.tag("ev_1", {"start": 0, "end": 2})
    assert res["tag"] == "ev_1"

    with pytest.raises(ValueError, match="Invalid tag name"):
        ctrl.tag("SECRET_NOTES_KEY1=42_KEY2=99", {"start": 0, "end": 2})

    with pytest.raises(ValueError, match="Invalid tag name"):
        ctrl.tag("fact is 42", {"start": 0, "end": 2})

    ctrl.tag("ev_2", {"start": 1, "end": 3})
    ctrl.tag("ev_3", {"start": 2, "end": 4})
    with pytest.raises(ValueError, match="Tag limit reached"):
        ctrl.tag("ev_4", {"start": 3, "end": 5})


@pytest.mark.asyncio
async def test_stateless_harness_launch_e2e_chat_loop() -> None:
    kv_srv = _MockKVServer()
    llm_srv = _MockOpenAISSEServer()
    try:
        cfg = StatelessKVPythonHarnessConfig(
            id="stateless-kv-python",
            kv_live_limit_tokens=12288,
            append_to_system_prompt="Live KV cache limit: 12,288 tokens.",
        )
        harness = StatelessKVPythonHarness(cfg)
        trace = _make_dummy_trace()
        fake_runtime = SimpleNamespace(
            env={"KV_API_URL": kv_srv.url, "KV_API_TOKEN": kv_srv.expected_token}
        )
        ctx = ModelContext(
            model="mock-inkling2",
            client=TrainClientConfig(base_url=llm_srv.base_url, kv_programming=True),
            sampling=SamplingConfig(temperature=0.0),
        )
        res = await harness.launch(
            ctx=ctx,
            trace=trace,
            runtime=fake_runtime,  # type: ignore[arg-type]
            endpoint=llm_srv.base_url,
            secret="test-key",
            mcp_urls={},
            data=TaskData(prompt="Inspect and evict noisy turn 1."),
        )
        assert res.exit_code == 0
        assert len(llm_srv.requests) == 3
        # Tool schema exposes exact `ipython` name
        tool_names = [t["function"]["name"] for t in llm_srv.requests[0]["tools"]]
        assert tool_names == ["ipython"]
        # Turn 1 saw EVICTED 700 from Turn 0's kv.evict+commit
        turn1_tool_msgs = [m for m in llm_srv.requests[1]["messages"] if m["role"] == "tool"]
        assert "EVICTED 700" in turn1_tool_msgs[-1]["content"]
        # Turn 2 saw NameError when trying to read Turn 0's variable `x`
        turn2_tool_msgs = [m for m in llm_srv.requests[2]["messages"] if m["role"] == "tool"]
        assert "NameError" in turn2_tool_msgs[-1]["content"]
        assert len(kv_srv.evicted) == 1
    finally:
        llm_srv.close()
        kv_srv.close()
