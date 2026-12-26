"""Unit + full MCP E2E integration tests for `kv-stream` + `StatelessKVPythonHarness`."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import pytest

import verifiers.v1 as vf
from verifiers.v1.clients import ModelContext
from verifiers.v1.configs.agent import AgentConfig
from verifiers.v1.configs.client import TrainClientConfig
from verifiers.v1.configs.env import SingleAgentEnvConfig
from verifiers.v1.configs.runtime import SubprocessConfig
from verifiers.v1.configs.sampling import SamplingConfig
from verifiers.v1.harnesses.stateless_kv_python import StatelessKVPythonHarnessConfig
from verifiers.v1.tasksets.kv_stream import (
    FAMILIES,
    KVStreamTaskset,
    KVStreamTasksetConfig,
    generate_stream_episode,
    score_answer,
)
from verifiers.v1.utils.loaders import import_taskset, load_environment


def test_kv_stream_plugin_and_zero_overlap_splits() -> None:
    mod = import_taskset("kv-stream")
    assert hasattr(mod, "KVStreamTaskset")

    n = len(FAMILIES) * 2
    train_ts = KVStreamTaskset(KVStreamTasksetConfig(id="kv-stream", split="train", num_tasks=n))
    eval_ts = KVStreamTaskset(KVStreamTasksetConfig(id="kv-stream", split="eval", num_tasks=n))
    train_tasks = train_ts.load()
    eval_tasks = eval_ts.load()
    assert len(train_tasks) == n
    assert len(eval_tasks) == n

    # Every family present in both splits; every chunk < 20 KB MCP cap; neutral prompts (no kv/evict hints)
    assert {t.data.family for t in train_tasks} == set(FAMILIES)
    assert {t.data.family for t in eval_tasks} == set(FAMILIES)
    for t in (*train_tasks, *eval_tasks):
        assert len(t.data.chunks) == 16
        assert "evict" not in t.data.prompt.lower()
        assert "kv." not in t.data.prompt.lower()
        assert t.data.approx_total_tokens >= 20_000
        for ch in t.data.chunks:
            assert len(ch["body"].encode("utf-8")) < 20_000

    # Zero overlap in key string answers between train and eval
    train_svcs = {
        t.data.expected["root_cause_service"]
        for t in train_tasks
        if t.data.family == "incident_warroom"
    }
    eval_svcs = {
        t.data.expected["root_cause_service"]
        for t in eval_tasks
        if t.data.family == "incident_warroom"
    }
    assert train_svcs.isdisjoint(eval_svcs)

    train_regs = {
        t.data.expected["drifted_region_a"]
        for t in train_tasks
        if t.data.family == "multiregion_fleet_audit"
    }
    eval_regs = {
        t.data.expected["drifted_region_a"]
        for t in eval_tasks
        if t.data.family == "multiregion_fleet_audit"
    }
    assert train_regs.isdisjoint(eval_regs)

    train_scans = {
        t.data.expected["blind_spot_scanner_a"]
        for t in train_tasks
        if t.data.family == "multiscanner_soc_reconciliation"
    }
    eval_scans = {
        t.data.expected["blind_spot_scanner_a"]
        for t in eval_tasks
        if t.data.family == "multiscanner_soc_reconciliation"
    }
    assert train_scans.isdisjoint(eval_scans)


def test_score_answer_exact_and_partial() -> None:
    spec = generate_stream_episode(split="eval", idx=3, family="policy_amendment_stream")
    good = f"Thinking...\n<answer>{json.dumps(spec.expected)}</answer>"
    exact, frac, hits = score_answer(good, spec.expected)
    assert exact == 1.0 and frac == 1.0 and all(hits.values())

    bad = dict(spec.expected)
    bad["net_payable_usd"] = 999999
    exact2, frac2, _ = score_answer(f"<answer>{json.dumps(bad)}</answer>", spec.expected)
    assert exact2 == 0.0 and pytest.approx(frac2) == 0.75


class _MockScriptedStreamLLM:
    """Mock OpenAI SSE server driving `stream_next_chunk` + stateless `ipython` KV ops."""

    def __init__(self, expected_answer: dict[str, Any], num_chunks: int) -> None:
        self.expected_answer = expected_answer
        self.num_chunks = num_chunks
        self.requests: list[dict[str, Any]] = []
        parent = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:
                return

            def do_POST(self) -> None:
                n = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(n).decode("utf-8")) if n else {}
                if self.path.endswith("/kv_lab_rpc"):
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(b"{}")
                    return
                turn = len(parent.requests)
                parent.requests.append(body)

                # Script: read chunks 0..num_chunks-1, interleave an ipython KV cell after chunk 1,
                # check stream_status + EOF on next_chunk, then output exact <answer>.
                def _tool_resp(call_id: str, name: str, args: dict[str, Any]) -> list[dict[str, Any]]:
                    return [
                        {
                            "id": f"cmpl-{turn}",
                            "object": "chat.completion.chunk",
                            "created": turn + 1,
                            "model": body.get("model", "mock"),
                            "choices": [
                                {
                                    "index": 0,
                                    "delta": {
                                        "role": "assistant",
                                        "tool_calls": [
                                            {
                                                "index": 0,
                                                "id": call_id,
                                                "type": "function",
                                                "function": {
                                                    "name": name,
                                                    "arguments": json.dumps(args),
                                                },
                                            }
                                        ],
                                    },
                                    "finish_reason": None,
                                }
                            ],
                        },
                        {
                            "id": f"cmpl-{turn}",
                            "object": "chat.completion.chunk",
                            "created": turn + 1,
                            "model": body.get("model", "mock"),
                            "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}],
                            "usage": {"prompt_tokens": 100, "completion_tokens": 15, "total_tokens": 115},
                        },
                    ]

                if turn < parent.num_chunks:
                    chunks = _tool_resp(f"c_{turn}", "stream_next_chunk", {})
                elif turn == parent.num_chunks:
                    # Try EOF call (verify strictly read-once, never re-serves)
                    chunks = _tool_resp(f"c_{turn}", "stream_next_chunk", {})
                elif turn == parent.num_chunks + 1:
                    # Run stateless ipython: verify kv.info() works and disk write is blocked
                    code = (
                        "info = kv.info()\n"
                        "blocked = False\n"
                        "try:\n"
                        "    open('/tmp/kv_stream_test.txt', 'w').write('x')\n"
                        "except PermissionError:\n"
                        "    blocked = True\n"
                        "print('KV_OK', 'live_tokens' in info, 'DISK_BLOCKED', blocked)"
                    )
                    chunks = _tool_resp(f"c_{turn}", "ipython", {"code": code})
                else:
                    ans = f"<answer>{json.dumps(parent.expected_answer)}</answer>"
                    chunks = [
                        {
                            "id": f"cmpl-{turn}",
                            "object": "chat.completion.chunk",
                            "created": turn + 1,
                            "model": body.get("model", "mock"),
                            "choices": [
                                {
                                    "index": 0,
                                    "delta": {"role": "assistant", "content": ans},
                                    "finish_reason": None,
                                }
                            ],
                        },
                        {
                            "id": f"cmpl-{turn}",
                            "object": "chat.completion.chunk",
                            "created": turn + 1,
                            "model": body.get("model", "mock"),
                            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                            "usage": {"prompt_tokens": 120, "completion_tokens": 20, "total_tokens": 140},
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


@pytest.mark.asyncio
async def test_kv_stream_with_stateless_harness_full_single_agent_env() -> None:
    """Boots real SingleAgentEnv + real StreamToolset MCP + StatelessKVPythonHarness (no Docker!)."""
    taskset_cfg = KVStreamTasksetConfig(
        id="kv-stream",
        split="eval",
        num_tasks=1,
        family="incident_warroom",
    )
    harness_cfg = StatelessKVPythonHarnessConfig(
        id="stateless-kv-python",
        kv_live_limit_tokens=16384,
        strict_kv_only=True,
    )
    env_cfg = SingleAgentEnvConfig(
        taskset=taskset_cfg,
        agent=AgentConfig(harness=harness_cfg, runtime=SubprocessConfig()),
    )
    env = load_environment(env_cfg)
    tasks = env.taskset.load()
    task = tasks[0]

    llm_srv = _MockScriptedStreamLLM(task.data.expected, num_chunks=len(task.data.chunks))
    try:
        # Use OpenAI-compatible client pointing at our mock SSE server (no live vLLM needed)
        from verifiers.v1.configs.client import EvalClientConfig

        ctx = ModelContext(
            model="mock-inkling2",
            client=EvalClientConfig(base_url=llm_srv.base_url, api_key_var="MOCK_KEY"),
            sampling=SamplingConfig(temperature=0.0),
        )
        os.environ["MOCK_KEY"] = "test-key"

        async with env.serving():
            ep = await env.run_episode(task, ctx)

        assert ep.ok, f"Episode failed: {ep.errors}"
        tr = ep.traces[0]
        # v9 pays only for a priced KV mutation program, which the mock LLM never produces.
        assert tr.metrics["v9_correct"] == 1.0
        assert tr.metrics["v9_invalid_program"] == 1.0
        assert tr.reward == 0.0
        assert tr.metrics["exact_match"] == 1.0
        assert tr.metrics["field_accuracy"] == 1.0
        assert tr.metrics["chunks_read_fraction"] == 1.0

        # Verify tool catalog included ipython + stream_next_chunk + stream_status
        tool_names = {t["function"]["name"] for t in llm_srv.requests[0]["tools"]}
        assert {"ipython", "stream_next_chunk", "stream_status"} <= tool_names

        # Verify EOF was returned after reading every chunk (strictly read-once)
        eof_tool_msgs = [m for m in llm_srv.requests[-2]["messages"] if m["role"] == "tool"]
        assert '"eof": true' in eof_tool_msgs[-1]["content"].lower()

        # Verify stateless ipython cell ran kv.info() AND kernel blocked /tmp write!
        py_tool_msgs = [m for m in llm_srv.requests[-1]["messages"] if m["role"] == "tool"]
        assert "KV_OK True DISK_BLOCKED True" in py_tool_msgs[-1]["content"]
    finally:
        llm_srv.close()


import os  # noqa: E402
