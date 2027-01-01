"""Unit tests for H7 KV-programming upgrades:
1. Zero-loss KV API ergonomics (`kv.evict(spans=...)`, `KVInfoResult`, quick-ref prompt)
2. Penalized emergency text-compaction fallback (`kv_fallback_compaction`, 3-tier `v9` reward)
3. Cliff-aware `v9` Tier-1 ranking (`v9_cliff_aware` / `KV_V9_CLIFF_AWARE=1`)
"""

from __future__ import annotations

import json
import sys
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from openai import APIStatusError

import verifiers.v1 as vf
from verifiers.v1.agent import Agent
from verifiers.v1.configs.client import TrainClientConfig
from verifiers.v1.configs.runtime import DockerConfig
from verifiers.v1.dialects.chat import ChatDialect
from verifiers.v1.errors import ProviderError
from verifiers.v1.harnesses.rlm.harness import (
    KV_SYSTEM_PROMPT,
    RLM_RUNTIME_METADATA_KEY,
    RLM_SESSION_METADATA_KEY,
    CompactionConfig,
    RLMHarness,
    RLMHarnessConfig,
)
from verifiers.v1.harnesses.stateless_kv_python.harness import (
    STATELESS_KV_SYSTEM_PROMPT,
    StatelessKVPythonHarness,
    StatelessKVPythonHarnessConfig,
)
from verifiers.v1.kv import KV_SKILL_DIR
from verifiers.v1.kv.client import KVTrainClient
from verifiers.v1.kv.controller import KVRolloutRegistry
from verifiers.v1.kv.rank import apply as rank_apply
from verifiers.v1.kv.rank import ranks

_KV_SKILL_SRC = str(KV_SKILL_DIR / "src")
if _KV_SKILL_SRC not in sys.path:
    sys.path.insert(0, _KV_SKILL_SRC)

import kv as kv_mod
from kv.client import KVClient, KVInfoResult, Span

from verifiers.v1.kv.v9 import finalize


def _make_trace(
    *,
    budget: int = 10_000,
    base_reward: float = 1.0,
    program: dict[str, Any] | None = None,
    metrics: dict[str, float] | None = None,
    info: dict[str, Any] | None = None,
    stop_condition: str = "agent_completed",
) -> vf.Trace:
    trace = vf.Trace(
        agent=vf.AgentInfo(config=vf.AgentConfig()),
        task=vf.TraceTask(type="Task", data=vf.TaskData(idx=0, prompt="q")),
    )
    trace.stop(stop_condition)
    trace.info["v9_limit"] = budget
    if program is not None:
        trace.info["kv_mutation_program"] = program
    if info:
        trace.info.update(info)
    if metrics:
        trace.record_metrics(metrics)
    trace.record_reward("accuracy", base_reward, weight=1.0)
    return trace


def _simple_program(
    *,
    inp_lens: list[int],
    gen_lens: list[int],
    evict_blocks_after: dict[int, int] | None = None,
    evict_tokens_after: dict[int, int] | None = None,
) -> dict[str, Any]:
    evict_blocks_after = evict_blocks_after or {}
    evict_tokens_after = evict_tokens_after or {}
    segments = []
    for idx, (n_in, n_gen) in enumerate(zip(inp_lens, gen_lens, strict=True)):
        edits: list[dict[str, Any]] = []
        if idx in evict_blocks_after:
            n_blks = evict_blocks_after[idx]
            edits.append({"op": "evict_blocks", "blocks": list(range(1, 1 + n_blks))})
        if idx in evict_tokens_after:
            n_toks = evict_tokens_after[idx]
            edits.append(
                {"op": "evict_and_compact_tokens", "positions": list(range(16, 16 + n_toks))}
            )
        segments.append(
            {
                "input_token_ids": [1] * n_in,
                "generated_token_ids": [2] * n_gen,
                "edits_after_turn": edits,
            }
        )
    return {"metadata": {"unit_block_size": 16}, "segments": segments}


class _DummyTask:
    __module__ = "verifiers.v1.tasksets.dummy.taskset"
    key = "h7-dummy-task"
    data = SimpleNamespace(name="h7-dummy-task", skills=[])
    config = SimpleNamespace()

    def toolsets(self, cfg: Any) -> list[Any]:
        return []


# ---------------------------------------------------------------------------
# Feature 1: Tiny zero-loss KV API ergonomics
# ---------------------------------------------------------------------------


def test_kv_evict_accepts_positional_and_keyword_spans_and_target(monkeypatch):
    calls: list[tuple[str, dict[str, Any]]] = []
    cli = KVClient(base_url="http://127.0.0.1:9", token="tok")

    def fake_call(op: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        calls.append((op, dict(payload or {})))
        return {"ok": True, "staged": 1}

    monkeypatch.setattr(cli, "_call", fake_call)
    s1 = Span(id="m1", start=16, end=64, length=48, role="tool", _client=cli)
    s2 = Span(id="m2", start=80, end=112, length=32, role="tool", _client=cli)

    cli.evict([s1, s2])
    cli.evict(spans=[s1, s2], force=True, commit=True)
    cli.evict(target=s1, commit=False)

    assert len(calls) == 3
    assert calls[0][0] == "stage"
    assert calls[0][1]["kind"] == "evict"
    assert calls[0][1]["target"] == list(range(16, 64)) + list(range(80, 112))
    assert calls[0][1]["force"] is False and calls[0][1]["commit"] is False

    assert calls[1][1]["target"] == calls[0][1]["target"]
    assert calls[1][1]["force"] is True and calls[1][1]["commit"] is True

    assert calls[2][1]["target"] == {"start": 16, "end": 64}

    # Ambiguous or missing arguments fail clearly with TypeError
    with pytest.raises(TypeError, match="both 'target' and 'spans'"):
        cli.evict(s1, spans=s2)
    with pytest.raises(TypeError, match="missing required argument"):
        cli.evict()

    # Top-level module wrapper `kv.evict(spans=...)` forwards cleanly too
    monkeypatch.setattr(kv_mod, "get_default_client", lambda: cli)
    kv_mod.evict(spans=[s1], commit=True)
    assert calls[-1][1]["target"] == list(range(16, 64))
    assert calls[-1][1]["commit"] is True


def test_kv_info_result_raises_keyerror_with_valid_keys(monkeypatch):
    cli = KVClient(base_url="http://127.0.0.1:9", token="tok")
    raw_info = {
        "session_id": "kv_test",
        "agent_id": "root",
        "live_tokens": 4200,
        "live_limit_tokens": 12288,
        "unit_block_size": 16,
        "staged_ops": 0,
    }
    monkeypatch.setattr(cli, "_call", lambda op, payload=None: dict(raw_info))

    info = cli.info()
    assert isinstance(info, dict)
    assert isinstance(info, KVInfoResult)
    assert info["live_tokens"] == 4200
    assert info.get("live_kv_tokens") is None
    assert "live_kv_tokens" not in info
    assert json.loads(json.dumps(info)) == raw_info

    for bad_key in ("live_kv_tokens", "evict_candidates"):
        with pytest.raises(KeyError) as exc_info:
            _ = info[bad_key]
        msg = str(exc_info.value)
        assert bad_key in msg
        assert "live_tokens" in msg
        assert "live_limit_tokens" in msg


def test_kv_system_prompt_contains_mid_episode_quick_reference():
    assert "kv.info()['live_tokens']" in KV_SYSTEM_PROMPT
    assert "kv.messages()" in KV_SYSTEM_PROMPT
    assert "kv.pin(" in KV_SYSTEM_PROMPT
    assert "kv.evict(" in KV_SYSTEM_PROMPT
    assert "kv.commit()" in KV_SYSTEM_PROMPT
    assert "not just at turn 0" in KV_SYSTEM_PROMPT.lower()
    # Keep STATELESS_KV_SYSTEM_PROMPT free of deletion-biased snippets so kv.merge/probe benchmarks stay unbiased
    assert "role == 'tool'" not in STATELESS_KV_SYSTEM_PROMPT


# ---------------------------------------------------------------------------
# Feature 2: Penalized Emergency Text-Compaction Fallback
# ---------------------------------------------------------------------------


def test_rlm_config_fallback_compaction_defaults_and_opt_in(monkeypatch):
    # Default: compaction stays disabled under kv_programming=True (zero regression)
    cfg_default = RLMHarnessConfig(id="rlm", kv_programming=True, kv_live_limit_tokens=12288)
    assert cfg_default.kv_fallback_compaction is False
    assert cfg_default.kv_fallback_reward_cap == pytest.approx(0.4)
    assert cfg_default.compaction is False

    # Opt-in: compaction enabled and wired to resolved kv_live_limit_tokens
    cfg_fb = RLMHarnessConfig(
        id="rlm",
        kv_programming=True,
        kv_fallback_compaction=True,
        kv_live_limit_tokens=12288,
        kv_use_v9_budget=False,
    )
    assert isinstance(cfg_fb.compaction, CompactionConfig)
    harness = RLMHarness(cfg_fb)
    trace = _make_trace(budget=12288)
    meta = harness._runtime_metadata(
        SimpleNamespace(model="m"),
        trace,
        SimpleNamespace(config=DockerConfig(), env={}),
        "http://endpoint",
        "secret",
        None,
    )
    policy = meta[RLM_RUNTIME_METADATA_KEY]["policy"]
    assert policy["compaction"] is True
    assert policy["summarize_at_tokens"] == int(12288 * 0.90)

    # Agent._rollout_params propagates resolved budget to summarize_at_tokens and system prompt
    import verifiers.v1.agent as ag_mod

    monkeypatch.setattr(ag_mod, "resolve_runtime_config", lambda *a, **k: SimpleNamespace(type="prime"))
    monkeypatch.setattr(ag_mod, "runtime_is_local", lambda *a, **k: False)
    monkeypatch.setattr(ag_mod, "validate_pairing", lambda *a, **k: None)
    monkeypatch.setattr(ag_mod, "resolve_rollout_timeouts", lambda *a, **k: SimpleNamespace())

    ag = object.__new__(Agent)
    ag.harness = RLMHarness(
        RLMHarnessConfig(
            id="rlm",
            kv_programming=True,
            kv_fallback_compaction=True,
            kv_live_limit_tokens=10240,
            kv_use_v9_budget=False,
        )
    )
    ag.runtime_config = None
    ag.config = SimpleNamespace()
    ag.limits = None
    ag._interception_for = lambda *a, **k: None
    ag.timeout = SimpleNamespace()
    ag._warned_resources = set()

    params = ag._rollout_params(_DummyTask(), None, {}, None)
    resolved_cfg = params["harness"].config
    assert resolved_cfg.kv_live_limit_tokens == 10240
    assert isinstance(resolved_cfg.compaction, CompactionConfig)
    assert resolved_cfg.compaction.summarize_at_tokens == int(10240 * 0.90)
    assert "emergency text compaction" in (resolved_cfg.append_to_system_prompt or "").lower()

    # _consume_snapshot mirrors nano-rlm's num_compactions into kv_emergency_compactions
    harness._consume_snapshot(
        trace,
        {
            RLM_SESSION_METADATA_KEY: {
                "session_id": trace.id,
                "metrics": {"turns": 5, "num_compactions": 2},
                "last_stop_reason": "done",
            }
        },
    )
    assert trace.metrics["kv_emergency_compactions"] == 2.0


@pytest.mark.asyncio
async def test_kv_train_client_fallback_compaction_overflow_summary_and_rotation(monkeypatch):
    from verifiers.v1.clients import train as train_mod

    class _FakeRenderer:
        tokenizer = None
        supports_previous_tool_call_ids = False

        def get_stop_token_ids(self) -> list[int]:
            return []

        def render(self, messages: list[dict[str, Any]], *, tools: Any = None, add_generation_prompt: bool = True):
            # Deterministic tokens preserving Turn-0 prefix + completion [99, 100] on assistant turns
            toks: list[int] = []
            for idx, m in enumerate(messages):
                if m.get("role") == "assistant":
                    toks.extend([99, 100])
                else:
                    c = str(m.get("content") or "")
                    toks.extend([10 + idx] * max(4, len(c)))
            return SimpleNamespace(token_ids=toks, message_spans=None, message_token_spans=lambda: None, is_content=None)

        def bridge_to_next_turn(self, *args: Any, **kwargs: Any):
            return None

        def parse_response(self, completion_ids: list[int], *, prompt_ids: list[int], tools: Any = None):
            return SimpleNamespace(
                content="summary or answer",
                reasoning_content=None,
                tool_calls=[],
                reasoning_complete=True,
            )

    class _FakeSlot:
        renderer = _FakeRenderer()

        async def run(self, fn):
            return fn()

    class _FakePool:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        def acquire(self):
            class _Ctx:
                async def __aenter__(self_inner):
                    return _FakeSlot()

                async def __aexit__(self_inner, *exc: object):
                    return False

            return _Ctx()

    monkeypatch.setattr("verifiers.v1.kv.client.ElasticRendererPool", _FakePool)
    monkeypatch.setattr("verifiers.v1.kv.client.is_multimodal", lambda _r: False)
    monkeypatch.setattr(train_mod, "ElasticRendererPool", _FakePool, raising=False)

    sessions_turns: dict[str, int] = {}
    closed_sessions: list[str] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        body = json.loads(request.content.decode("utf-8")) if request.content else {}
        if path == "/kv_lab/session/turn":
            sid = body["session_id"]
            t_idx = sessions_turns.get(sid, 0)
            sessions_turns[sid] = t_idx + 1
            return httpx.Response(
                200,
                json={
                    "ok": True,
                    "result": {
                        "session_id": sid,
                        "turn_idx": t_idx,
                        "completion_ids": [99, 100],
                        "completion_logprobs": [-0.1, -0.1],
                        "finish_reason": "stop",
                        "free_blocks": 100,
                    },
                },
            )
        if path == "/kv_lab/session/close":
            closed_sessions.append(body.get("session_id", ""))
            return httpx.Response(200, json={"ok": True, "result": {}})
        return httpx.Response(200, json={"ok": True, "result": {"unit_block_size": 16}})

    transport = httpx.MockTransport(_handler)
    trace = _make_trace(budget=100)
    reg = KVRolloutRegistry(
        trace=trace,
        vllm_base_url="http://mock-vllm/v1",
        unit_block_size=16,
        kv_live_limit_tokens=100,
        kv_fallback_compaction=True,
    )
    reg._http = httpx.AsyncClient(base_url="http://mock-vllm", transport=transport)

    client = KVTrainClient(TrainClientConfig(base_url="http://mock-vllm/v1", kv_programming=True))
    client._kv_http_by_root["http://mock-vllm"] = httpx.AsyncClient(
        base_url="http://mock-vllm", transport=transport
    )
    dialect = ChatDialect()
    sampling = vf.SamplingConfig()

    try:
        # Turn 0: 70 tokens (< 98 safe_limit) -> succeeds cleanly
        await client.get_response(
            dialect,
            {"model": "m", "messages": [{"role": "user", "content": "a" * 70}]},
            sampling,
            kv_controller=reg,
            agent_id="root",
        )
        assert reg.live_limit_exceeded is False
        assert reg.emergency_compactions == 0

        # Turn 1: grows past 100 -> raises 400 overflow, does NOT latch live_limit_exceeded!
        with pytest.raises(ProviderError, match="maximum context length"):
            await client.get_response(
                dialect,
                {
                    "model": "m",
                    "messages": [
                        {"role": "user", "content": "a" * 70},
                        {"role": "assistant", "content": "b" * 10},
                        {"role": "user", "content": "c" * 40},
                    ],
                },
                sampling,
                kv_controller=reg,
                agent_id="root",
            )
        assert reg.live_limit_exceeded is False
        assert reg.agents["root"].awaiting_emergency_compaction is True

        # Emergency compaction summary call (`tool_choice="none"`): allowed past soft limit!
        summary_resp = await client.get_response(
            dialect,
            {
                "model": "m",
                "tool_choice": "none",
                "messages": [
                    {"role": "user", "content": "a" * 70},
                    {"role": "assistant", "content": "b" * 10},
                    {"role": "user", "content": "c" * 40},
                    {"role": "user", "content": "summarize"},
                ],
            },
            sampling,
            kv_controller=reg,
            agent_id="root",
        )
        assert summary_resp.message.content == "summary or answer"

        # Post-compaction turn with short rebuilt prompt -> rotates controller & records metric!
        resumed = await client.get_response(
            dialect,
            {"model": "m", "messages": [{"role": "user", "content": "short summary"}]},
            sampling,
            kv_controller=reg,
            agent_id="root",
        )
        assert resumed.message.content == "summary or answer"
        assert reg.live_limit_exceeded is False
        assert reg.emergency_compactions == 1
        assert trace.metrics["kv_emergency_compactions"] == 1.0
        assert len(closed_sessions) == 1
    finally:
        await client.close()
        await reg.close()


@pytest.mark.asyncio
async def test_stateless_kv_harness_emergency_compaction_fallback(monkeypatch):
    import verifiers.v1.harnesses.stateless_kv_python.harness as skv_mod

    call_log: list[dict[str, Any]] = []

    def _mk_completion(content: str, tool_calls: list[Any] | None = None, prompt_tokens: int = 50):
        msg = SimpleNamespace(
            content=content,
            tool_calls=tool_calls,
            model_dump=lambda exclude_none=True: {
                "role": "assistant",
                "content": content,
                **(
                    {
                        "tool_calls": [
                            {
                                "id": tc.id,
                                "type": "function",
                                "function": {
                                    "name": tc.function.name,
                                    "arguments": tc.function.arguments,
                                },
                            }
                            for tc in tool_calls
                        ]
                    }
                    if tool_calls
                    else {}
                ),
            },
        )
        return SimpleNamespace(
            choices=[SimpleNamespace(message=msg, finish_reason="stop")],
            usage=SimpleNamespace(prompt_tokens=prompt_tokens, completion_tokens=10),
        )

    async def fake_chat(client, model, messages, tools, tool_choice=None):
        call_log.append({"n_msgs": len(messages), "tool_choice": tool_choice})
        idx = len(call_log)
        if idx == 1:
            # Turn 1: emits an ipython tool call
            tc = SimpleNamespace(
                id="call_1",
                function=SimpleNamespace(name="ipython", arguments=json.dumps({"code": "print('x')"})),
            )
            return _mk_completion("checking", tool_calls=[tc], prompt_tokens=80)
        if idx == 2:
            # Turn 2: overflows kv_live_limit_tokens -> HTTP 400 context overflow!
            req = httpx.Request("POST", "http://mock/v1/chat/completions")
            resp = httpx.Response(400, request=req, json={"error": "maximum context length (100) exceeded"})
            raise APIStatusError("maximum context length (100) exceeded", response=resp, body=resp.json())
        if idx == 3:
            # Compaction checkpoint summary call (`tool_choice="none"`)
            assert tool_choice == "none"
            return _mk_completion("Handoff summary: computed x successfully.")
        # Turn 2 retry on compacted prompt -> completes cleanly!
        assert any("Handoff summary" in str(m.get("content", "")) for m in messages)
        return _mk_completion("FINAL_ANSWER")

    monkeypatch.setattr(skv_mod, "chat", fake_chat)

    class _FakeExecutor:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        async def execute(self, code: str, **kwargs: Any) -> str:
            return "huge tool output"

        def close(self) -> None:
            pass

    monkeypatch.setattr(skv_mod, "StatelessKVPythonExecutor", _FakeExecutor)

    harness = StatelessKVPythonHarness(
        StatelessKVPythonHarnessConfig(
            id="stateless-kv-python",
            kv_live_limit_tokens=100,
            kv_fallback_compaction=True,
        )
    )
    trace = vf.Trace(
        agent=vf.AgentInfo(config=vf.AgentConfig()),
        task=vf.TraceTask(type="Task", data=vf.TaskData(idx=0, prompt="solve")),
    )
    runtime = SimpleNamespace(env={"KV_API_URL": "http://127.0.0.1:9999/kv", "KV_API_TOKEN": "t"})
    res = await harness.launch(
        SimpleNamespace(model="m"),
        trace,
        runtime,
        "http://127.0.0.1:9999/v1",
        "secret",
        {},
        vf.TaskData(idx=0, prompt="solve"),
    )
    assert res.exit_code == 0
    assert trace.stop_condition != "kv_context_exceeded"
    assert trace.metrics["kv_emergency_compactions"] == 1.0
    assert trace.metrics["num_compactions"] == 1.0
    assert len(call_log) == 4


def test_v9_finalize_and_rank_three_tier_hierarchy():
    task = _DummyTask()
    budget = 10_000

    # Tier 1a: correct, zero emergency compactions, lower attention cost
    t1_fast = _make_trace(
        budget=budget,
        base_reward=1.0,
        program=_simple_program(inp_lens=[1000, 1000], gen_lens=[100, 100]),
        info={"kv_fallback_compaction": True, "kv_fallback_reward_cap": 0.4},
    )
    # Tier 1b: correct, zero emergency compactions, higher attention cost
    t1_slow = _make_trace(
        budget=budget,
        base_reward=1.0,
        program=_simple_program(inp_lens=[4000, 4000], gen_lens=[200, 200]),
        info={"kv_fallback_compaction": True, "kv_fallback_reward_cap": 0.4},
    )
    # Tier 2: correct, triggered 1 emergency compaction (even with summary turn peak > B)
    t2_fallback = _make_trace(
        budget=budget,
        base_reward=1.0,
        program=_simple_program(inp_lens=[9800, 500], gen_lens=[100, 100]),
        metrics={"kv_emergency_compactions": 1.0, "num_compactions": 1.0},
        info={"kv_fallback_compaction": True, "kv_fallback_reward_cap": 0.4},
    )
    # Tier 3: wrong answer with emergency compaction -> 0.0
    t3_wrong = _make_trace(
        budget=budget,
        base_reward=0.0,
        program=_simple_program(inp_lens=[2000], gen_lens=[100]),
        metrics={"kv_emergency_compactions": 1.0, "num_compactions": 1.0},
        info={"kv_fallback_compaction": True, "kv_fallback_reward_cap": 0.4},
    )
    # Legacy unauthorized compaction (kv_fallback_compaction=False, no kv_emergency_compactions) -> 0.0
    t_unauth = _make_trace(
        budget=budget,
        base_reward=1.0,
        program=_simple_program(inp_lens=[2000], gen_lens=[100]),
        metrics={"num_compactions": 1.0},
        info={"kv_fallback_compaction": False},
    )

    for tr in (t1_fast, t1_slow, t2_fallback, t3_wrong, t_unauth):
        finalize(task, tr)

    assert t1_fast.reward == pytest.approx(1.0)
    assert t1_slow.reward == pytest.approx(1.0)
    assert t2_fallback.reward == pytest.approx(0.4)
    assert t3_wrong.reward == pytest.approx(0.0)
    assert t_unauth.reward == pytest.approx(0.0)

    # Now apply GRPO within-prompt ranking across the 4 group traces
    rank_apply([t1_fast, t1_slow, t2_fallback, t3_wrong])
    assert t1_fast.reward == pytest.approx(1.25)
    assert t1_slow.reward == pytest.approx(1.0)
    assert t2_fallback.reward == pytest.approx(0.4)
    assert t2_fallback.metrics["rank_bonus"] == pytest.approx(0.0)
    assert t3_wrong.reward == pytest.approx(0.0)
    # Strict 3-tier invariant: every Tier-1 > every Tier-2 > every Tier-3
    assert min(t1_fast.reward, t1_slow.reward) > t2_fallback.reward > t3_wrong.reward


# ---------------------------------------------------------------------------
# Feature 3: Cliff-Aware v9 Ranking Flag (H7b A/B)
# ---------------------------------------------------------------------------


def test_v9_cliff_aware_demotes_cliff_skimmer_below_active_evictor_preserves_tiny(monkeypatch):
    task = _DummyTask()
    budget = 10_000

    def _build_group(info_extra: dict[str, Any] | None = None):
        # 1. Tiny-context solve: commits=0, peak=8000 (EXACTLY 0.80 * B -> NOT cliff!)
        #    Low attention cost (must NOT be penalized)
        tiny = _make_trace(
            budget=budget,
            base_reward=1.0,
            program=_simple_program(inp_lens=[3000], gen_lens=[100]),
            info=info_extra,
        )
        # 2. Boundary tiny-context solve: commits=0, peak=8000 (exact 0.80 * B)
        tiny_boundary = _make_trace(
            budget=budget,
            base_reward=1.0,
            program=_simple_program(inp_lens=[7900], gen_lens=[100]),
            info=info_extra,
        )
        # 3. Cliff-skimmer: commits=0, peak=9000 (> 0.80 * B), LOWER attention cost than evictor
        cliff = _make_trace(
            budget=budget,
            base_reward=1.0,
            program=_simple_program(inp_lens=[8900], gen_lens=[100]),
            info=info_extra,
        )
        # 4. Active evictor: commits=1, evicted=2048 tokens (>= 1024), HIGHER attention cost than cliff
        evictor = _make_trace(
            budget=budget,
            base_reward=1.0,
            program=_simple_program(
                inp_lens=[8500, 1000],
                gen_lens=[500, 200],
                evict_blocks_after={0: 128},  # 128 * 16 = 2048 evicted tokens
            ),
            info=info_extra,
        )
        # 5. Tier-2 fallback solve: correct with emergency compaction -> 0.4
        tier2 = _make_trace(
            budget=budget,
            base_reward=1.0,
            program=_simple_program(inp_lens=[9500, 600], gen_lens=[100, 100]),
            metrics={"kv_emergency_compactions": 1.0, "num_compactions": 1.0},
            info={"kv_fallback_compaction": True, **(info_extra or {})},
        )
        # 6. Tier-3 wrong -> 0.0
        wrong = _make_trace(
            budget=budget,
            base_reward=0.0,
            program=_simple_program(inp_lens=[2000], gen_lens=[100]),
            info=info_extra,
        )
        group = [tiny, tiny_boundary, cliff, evictor, tier2, wrong]
        for tr in group:
            finalize(task, tr)
        return group

    # Confirm test fixture setup: cliff truly has lower attention cost than evictor!
    monkeypatch.delenv("KV_V9_CLIFF_AWARE", raising=False)
    g_off = _build_group()
    tiny_off, tb_off, cliff_off, evict_off, t2_off, wrong_off = g_off
    assert tb_off.metrics["v9_peak"] == 8000
    assert cliff_off.metrics["v9_peak"] == 9000
    assert cliff_off.metrics["v9_commits"] == 0.0
    assert evict_off.metrics["v9_commits"] == 1.0
    assert evict_off.metrics["v9_evicted_tokens"] == 2048.0
    assert cliff_off.metrics["v9_attention"] < evict_off.metrics["v9_attention"]

    # Default (cliff_aware OFF): pure attention cost -> cliff beats evictor!
    rank_apply(g_off)
    assert cliff_off.reward > evict_off.reward
    assert tiny_off.reward > tb_off.reward > cliff_off.reward > evict_off.reward >= 1.0
    assert t2_off.reward == pytest.approx(0.4)
    assert wrong_off.reward == pytest.approx(0.0)

    # Enabled via env KV_V9_CLIFF_AWARE=1: evictor AND tiny_boundary BOTH beat cliff!
    monkeypatch.setenv("KV_V9_CLIFF_AWARE", "1")
    g_env = _build_group()
    tiny_on, tb_on, cliff_on, evict_on, t2_on, wrong_on = g_env
    rank_apply(g_env)
    assert tiny_on.reward > tb_on.reward > evict_on.reward > cliff_on.reward >= 1.0
    assert cliff_on.reward == pytest.approx(1.0)
    assert t2_on.reward == pytest.approx(0.4)
    assert wrong_on.reward == pytest.approx(0.0)

    # Enabled via trace.info["v9_cliff_aware"] = True (with env unset)
    monkeypatch.delenv("KV_V9_CLIFF_AWARE", raising=False)
    g_info = _build_group(info_extra={"v9_cliff_aware": True})
    rank_apply(g_info)
    assert g_info[3].reward > g_info[2].reward  # evictor > cliff

    # Explicit env KV_V9_CLIFF_AWARE=0 overrides trace.info flag
    monkeypatch.setenv("KV_V9_CLIFF_AWARE", "0")
    g_override = _build_group(info_extra={"v9_cliff_aware": True})
    rank_apply(g_override)
    assert g_override[2].reward > g_override[3].reward  # back to pure cost


def test_v9_cliff_aware_requires_genuine_eviction_and_breaks_cost_ties():
    task = _DummyTask()
    budget = 10_000

    # Equal attention costs: active evictor still strictly beats cliff-skimmer when cliff_aware=True!
    assert ranks([50_000, 50_000], cliff_flags=[False, True]) == [pytest.approx(1.25), pytest.approx(1.0)]

    # Insufficient eviction (< 1024 tokens): does NOT trigger cliff-skimmer demotion
    cliff = _make_trace(
        budget=budget,
        base_reward=1.0,
        program=_simple_program(inp_lens=[8900], gen_lens=[100]),
        info={"v9_cliff_aware": True},
    )
    small_evict = _make_trace(
        budget=budget,
        base_reward=1.0,
        program=_simple_program(
            inp_lens=[8500, 1000],
            gen_lens=[500, 200],
            evict_blocks_after={0: 32},  # 32 * 16 = 512 < 1024
        ),
        info={"v9_cliff_aware": True},
    )
    finalize(task, cliff)
    finalize(task, small_evict)
    assert small_evict.metrics["v9_evicted_tokens"] == 512.0
    rank_apply([cliff, small_evict], cliff_aware=True)
    # Without any genuine active evictor (>= 1024), pure attention cost still applies
    assert cliff.reward > small_evict.reward
