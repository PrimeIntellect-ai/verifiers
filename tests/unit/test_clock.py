"""Unit tests for modeled virtual time (`verifiers.v1.clock` & `configs.clock`)."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime
from typing import Any

import httpx
import pytest

import verifiers.v1 as vf
from verifiers.v1.clients import ModelContext, ModelRoute
from verifiers.v1.clock import (
    MODELED_TIME_INFO_KEY,
    TOOL_EVENTS_INFO_KEY,
    BackgroundJobController,
    VirtualClock,
)
from verifiers.v1.configs.agent import AgentConfig
from verifiers.v1.configs.clock import (
    ModelClockConfig,
    ModeledClockConfig,
    ToolClockConfig,
)
from verifiers.v1.dialects import ChatDialect
from verifiers.v1.graph import MessageNode
from verifiers.v1.interception.server import InterceptionServer
from verifiers.v1.session import RolloutLimits, RolloutSession
from verifiers.v1.trace import Checkpoint, ModelCall, TimeSpan, Trace
from verifiers.v1.types import (
    AssistantMessage,
    ToolCall,
    ToolMessage,
    Usage,
    UserMessage,
)


def _make_trace() -> Trace:
    return Trace(
        agent=vf.AgentInfo(config=AgentConfig()),
        task=vf.TraceTask(type="Task", data=vf.TaskData(idx=0, prompt="q")),
    )


def _append_node(trace: Trace, parent: int | None, message) -> int:
    idx = len(trace.nodes)
    trace.nodes.append(MessageNode(parent=parent, message=message))
    return idx


def test_public_exports_and_agent_config_roundtrip() -> None:
    assert vf.VirtualClock is VirtualClock
    assert vf.ModeledClockConfig is ModeledClockConfig
    assert vf.ModelClockConfig is ModelClockConfig
    assert vf.ToolClockConfig is ToolClockConfig

    cfg = AgentConfig(
        model="gpt-5",
        clock=ModeledClockConfig(
            model=ModelClockConfig(
                overhead_seconds=0.5,
                input_tokens_per_second=1000.0,
                cached_input_tokens_per_second=5000.0,
                output_tokens_per_second=100.0,
            ),
            tools=ToolClockConfig(
                default_latency_seconds=1.0,
                max_actual_gap_seconds=30.0,
                latencies={"bash": 2.5},
            ),
            start_at=datetime(2026, 1, 1, 12, 0, 0, tzinfo=UTC),
            max_seconds=120.0,
            sync_runtime_clock=True,
        ),
    )
    dumped = cfg.model_dump(mode="json")
    restored = AgentConfig.model_validate(dumped)
    assert restored.clock is not None
    assert restored.clock.max_seconds == 120.0
    assert restored.clock.tools.latencies["bash"] == 2.5
    assert restored.clock.sync_runtime_clock is True


def test_model_clock_latency_and_override_resolution() -> None:
    default_model = ModelClockConfig(
        overhead_seconds=0.5,
        input_tokens_per_second=1000.0,
        cached_input_tokens_per_second=10000.0,
        output_tokens_per_second=50.0,
    )
    # 0.5 + 500/1000 + 2000/10000 + 100/50 = 0.5 + 0.5 + 0.2 + 2.0 = 3.2s
    assert default_model.latency(
        uncached_input_tokens=500, cached_input_tokens=2000, output_tokens=100
    ) == pytest.approx(3.2)

    # Cached fallback to uncached rate when cached_input_tokens_per_second is unset
    fallback_model = ModelClockConfig(
        input_tokens_per_second=1000.0, output_tokens_per_second=100.0
    )
    assert fallback_model.latency(
        uncached_input_tokens=400, cached_input_tokens=600, output_tokens=50
    ) == pytest.approx(1.5)

    fast = ModelClockConfig(overhead_seconds=0.1, output_tokens_per_second=200.0)
    medium = ModelClockConfig(overhead_seconds=0.2, output_tokens_per_second=100.0)
    clock_cfg = ModeledClockConfig(
        model=default_model,
        model_overrides={"claude": medium, "claude-haiku": fast},
    )
    assert clock_cfg.resolve_model("claude-haiku-4.5") is fast
    assert clock_cfg.resolve_model("CLAUDE-SONNET") is medium
    assert clock_cfg.resolve_model("other-model") is default_model


def test_virtual_clock_prefix_cache_and_modeled_tool_latencies() -> None:
    cfg = ModeledClockConfig(
        model=ModelClockConfig(
            overhead_seconds=1.0,
            input_tokens_per_second=1000.0,
            cached_input_tokens_per_second=10000.0,
            output_tokens_per_second=100.0,
        ),
        tools=ToolClockConfig(latencies={"bash": 3.0, "read": 0.5}),
        start_at=1_700_000_000.0,
        max_seconds=20.0,
    )
    clock = VirtualClock(cfg)
    trace = _make_trace()

    # Turn 1: prompt=1000 (all uncached), completion=200 -> 1.0 + 1.0 + 2.0 = 4.0s
    u0 = _append_node(trace, None, UserMessage(content="solve"))
    a1 = _append_node(
        trace,
        u0,
        AssistantMessage(
            content="",
            tool_calls=[
                ToolCall(id="tc1", name="bash", arguments="{}"),
                ToolCall(id="tc2", name="read", arguments="{}"),
            ],
        ),
    )
    c1 = ModelCall(
        node=a1,
        model="m",
        usage=Usage(prompt_tokens=1000, completion_tokens=200),
        time=TimeSpan(start=100.0, end=101.0),
    )
    trace.calls.append(c1)
    snap1 = clock.observe_call(trace, c1)
    assert snap1["elapsed_seconds"] == pytest.approx(4.0)
    assert snap1["now_epoch"] == pytest.approx(1_700_000_004.0)

    # Turn 2: parallel tools bash (3.0s) & read (0.5s) -> max = 3.0s tool gap
    # prev_total = 1200 -> prompt=1700 has cached=1200 (0.12s), uncached=500 (0.5s)
    # completion=100 (1.0s) + overhead 1.0s -> model_latency = 2.62s
    # total = 4.0 + 3.0 + 2.62 = 9.62s
    t1 = _append_node(
        trace, a1, ToolMessage(tool_call_id="tc1", name="bash", content="ok")
    )
    t2 = _append_node(
        trace, t1, ToolMessage(tool_call_id="tc2", name="read", content="ok")
    )
    a2 = _append_node(trace, t2, AssistantMessage(content="done"))
    c2 = ModelCall(
        node=a2,
        model="m",
        usage=Usage(prompt_tokens=1700, completion_tokens=100),
        time=TimeSpan(
            start=150.0, end=151.0
        ),  # wall gap ignored when all tools modeled
    )
    trace.calls.append(c2)
    snap2 = clock.observe_call(trace, c2)
    assert snap2["elapsed_seconds"] == pytest.approx(9.62)
    assert snap2["remaining_seconds"] == pytest.approx(10.38)
    assert snap2["exceeded"] is False

    # Replay must reproduce exact identical result
    replayed = VirtualClock(cfg)
    assert replayed.replay(trace)["elapsed_seconds"] == pytest.approx(9.62)


def test_virtual_clock_hybrid_actual_gap_checkpoint_freeze_and_cap() -> None:
    cfg = ModeledClockConfig(
        model=ModelClockConfig(overhead_seconds=1.0),
        tools=ToolClockConfig(max_actual_gap_seconds=15.0),
    )
    clock = VirtualClock(cfg)
    trace = _make_trace()

    u0 = _append_node(trace, None, UserMessage(content="run"))
    a1 = _append_node(
        trace,
        u0,
        AssistantMessage(
            content="",
            tool_calls=[ToolCall(id="tc1", name="bash", arguments="{}")],
        ),
    )
    c1 = ModelCall(
        node=a1,
        usage=Usage(prompt_tokens=10, completion_tokens=10),
        time=TimeSpan(start=100.0, end=102.0),
    )
    trace.calls.append(c1)
    clock.observe_call(trace, c1)

    # Overlapping checkpoint freeze spans covering [105, 118] -> 13s frozen
    trace.checkpoints.extend(
        [
            Checkpoint(id="cp1", snapshots={}, time=TimeSpan(start=105.0, end=112.0)),
            Checkpoint(id="cp2", snapshots={}, time=TimeSpan(start=110.0, end=118.0)),
        ]
    )

    t1 = _append_node(
        trace, a1, ToolMessage(tool_call_id="tc1", name="bash", content="ok")
    )
    a2 = _append_node(trace, t1, AssistantMessage(content="after"))
    # Raw gap = 125 - 102 = 23s; minus 13s freeze = 10s (< 15s cap)
    c2 = ModelCall(
        node=a2,
        usage=Usage(prompt_tokens=20, completion_tokens=10),
        time=TimeSpan(start=125.0, end=126.0),
    )
    trace.calls.append(c2)
    snap2 = clock.observe_call(trace, c2)
    # 1.0 (c1) + 10.0 (gap) + 1.0 (c2) = 12.0s
    assert snap2["elapsed_seconds"] == pytest.approx(12.0)

    # Another turn with huge 90s actual gap -> capped at 15.0s
    t2 = _append_node(
        trace, a2, ToolMessage(tool_call_id="tc2", name="bash", content="ok")
    )
    a3 = _append_node(trace, t2, AssistantMessage(content="capped"))
    c3 = ModelCall(
        node=a3,
        usage=Usage(prompt_tokens=30, completion_tokens=10),
        time=TimeSpan(start=216.0, end=217.0),
    )
    trace.calls.append(c3)
    snap3 = clock.observe_call(trace, c3)
    # 12.0 + 15.0 (cap) + 1.0 = 28.0s
    assert snap3["elapsed_seconds"] == pytest.approx(28.0)


def test_virtual_clock_parallel_branches_and_background_jobs() -> None:
    cfg = ModeledClockConfig(
        model=ModelClockConfig(overhead_seconds=2.0),
        tools=ToolClockConfig(default_latency_seconds=1.0),
    )
    clock = VirtualClock(cfg)
    trace = _make_trace()
    trace.info[TOOL_EVENTS_INFO_KEY] = [
        {
            "tool_call_id": "bg_start",
            "kind": "bash_bg",
            "latency_s": 0.5,
            "job_id": "j1",
            "job_duration_s": 25.0,
        },
        {
            "tool_call_id": "bg_wait",
            "kind": "bash_wait",
            "latency_s": 0.1,
            "awaits_job_id": "j1",
        },
    ]

    u0 = _append_node(trace, None, UserMessage(content="fork"))
    root = _append_node(trace, u0, AssistantMessage(content="root"))
    c_root = ModelCall(node=root, usage=Usage(prompt_tokens=10, completion_tokens=10))
    trace.calls.append(c_root)
    clock.observe_call(trace, c_root)  # ends at 2.0

    # Branch A starts bg job j1 (ready at 2.0 + 25.0 = 27.0)
    ta = _append_node(
        trace,
        root,
        ToolMessage(tool_call_id="bg_start", name="bash", content="started"),
    )
    ba = _append_node(trace, ta, AssistantMessage(content="branch a"))
    c_a = ModelCall(node=ba, usage=Usage(prompt_tokens=10, completion_tokens=10))
    trace.calls.append(c_a)
    clock.observe_call(trace, c_a)  # 2.0 + 0.5 + 2.0 = 4.5

    # Branch B runs in parallel off root (1.0 tool + 2.0 model = 5.0 critical path, not 9.5!)
    tb = _append_node(
        trace, root, ToolMessage(tool_call_id="other", name="read", content="data")
    )
    bb = _append_node(trace, tb, AssistantMessage(content="branch b"))
    c_b = ModelCall(node=bb, usage=Usage(prompt_tokens=10, completion_tokens=10))
    trace.calls.append(c_b)
    clock.observe_call(trace, c_b)
    assert clock.elapsed_seconds == pytest.approx(5.0)

    # Branch A awaits j1 -> jumps to max(4.5 + 0.1, 27.0) = 27.0, then + 2.0 = 29.0
    tw = _append_node(
        trace, ba, ToolMessage(tool_call_id="bg_wait", name="bash", content="done")
    )
    ba2 = _append_node(trace, tw, AssistantMessage(content="joined"))
    c_a2 = ModelCall(node=ba2, usage=Usage(prompt_tokens=10, completion_tokens=10))
    trace.calls.append(c_a2)
    clock.observe_call(trace, c_a2)
    assert clock.elapsed_seconds == pytest.approx(29.0)


def test_rollout_limits_max_modeled_time() -> None:
    trace = _make_trace()
    limits = RolloutLimits(max_modeled_time=10.0)
    assert limits.reached(trace) is None

    trace.info[MODELED_TIME_INFO_KEY] = {"elapsed_seconds": 9.5}
    assert limits.reached(trace) is None

    trace.info[MODELED_TIME_INFO_KEY] = {"elapsed_seconds": 10.0}
    assert limits.reached(trace) == "max_modeled_time"


@pytest.mark.asyncio
async def test_interception_server_clock_endpoint_and_stop_enforcement() -> None:
    cfg = ModeledClockConfig(
        model=ModelClockConfig(overhead_seconds=6.0),
        start_at=1_800_000_000.0,
        max_seconds=10.0,
    )
    clock = VirtualClock(cfg)
    synced: list[float] = []

    async def _listener(epoch: float, _snap: dict) -> None:
        synced.append(epoch)

    clock.register_listener(_listener)

    trace = _make_trace()
    session = RolloutSession(
        route=ModelRoute(
            ModelContext(model="test-model", client=vf.EvalClientConfig())
        ),
        trace=trace,
        limits=RolloutLimits(max_modeled_time=cfg.max_seconds),
        clock=clock,
    )
    plain_session = RolloutSession(
        route=ModelRoute(
            ModelContext(model="test-model", client=vf.EvalClientConfig())
        ),
        trace=_make_trace(),
    )

    async with InterceptionServer() as server:
        model_secret, state_secret = server.register(session)
        plain_secret, _ = server.register(plain_session)
        try:
            async with httpx.AsyncClient() as client:
                # Unauthorized rejected
                r_unauth = await client.get(f"{server.base_url}/clock")
                assert r_unauth.status_code == 401

                # Initial modeled clock via model bearer
                r0 = await client.get(
                    f"{server.base_url}/clock",
                    headers={"Authorization": f"Bearer {model_secret}"},
                )
                assert r0.status_code == 200
                body0 = r0.json()
                assert body0["modeled"] is True
                assert body0["elapsed_seconds"] == 0.0
                assert body0["remaining_seconds"] == 10.0

                # State bearer also works (for MCP / host tool servers)
                r_state = await client.get(
                    f"{server.base_url}/clock",
                    headers={"Authorization": f"Bearer {state_secret}"},
                )
                assert r_state.status_code == 200
                assert r_state.json()["start_epoch"] == 1_800_000_000.0

                # Real-clock fallback when session.clock is None
                r_plain = await client.get(
                    f"{server.base_url}/clock",
                    headers={"Authorization": f"Bearer {plain_secret}"},
                )
                assert r_plain.status_code == 200
                assert r_plain.json()["modeled"] is False

                # Record two calls (6s + 6s = 12s >= 10s budget) -> stops trace
                u0 = _append_node(trace, None, UserMessage(content="hi"))
                a1 = _append_node(trace, u0, AssistantMessage(content="one"))
                dialect = ChatDialect()
                server.record_call(
                    session,
                    dialect,
                    {"model": "test-model"},
                    started=100.0,
                    node=a1,
                    usage=Usage(prompt_tokens=10, completion_tokens=5),
                )
                assert trace.stop_condition is None
                a2 = _append_node(trace, a1, AssistantMessage(content="two"))
                server.record_call(
                    session,
                    dialect,
                    {"model": "test-model"},
                    started=101.0,
                    node=a2,
                    usage=Usage(prompt_tokens=20, completion_tokens=5),
                )
                assert trace.stop_condition == "max_modeled_time"
                await asyncio.sleep(0)
                assert len(synced) == 2
                assert synced[-1] == pytest.approx(1_800_000_012.0)

                r1 = await client.get(
                    f"{server.base_url}/clock",
                    headers={"Authorization": f"Bearer {model_secret}"},
                )
                assert r1.json()["exceeded"] is True
                assert r1.json()["elapsed_seconds"] == pytest.approx(12.0)
        finally:
            server.unregister(model_secret, state_secret)
            server.unregister(plain_secret, "")


@pytest.mark.asyncio
async def test_prime_backend_sync_clock_monotonic_and_waits_for_unheld() -> None:
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from verifiers.v1.runtimes.backends.prime import PrimeBackend

    client = SimpleNamespace(
        execute_command=AsyncMock(return_value=SimpleNamespace(exit_code=0))
    )
    backend = object.__new__(PrimeBackend)
    backend.stopped = False
    backend.info = SimpleNamespace(id="sbx-clock-1")
    backend._client = client
    backend._clock_lock = asyncio.Lock()
    backend._latest_clock_epoch = None
    backend._awake = asyncio.Event()
    backend._awake.set()
    backend._unheld = asyncio.Event()
    backend._unheld.set()

    # Applies root clock_settime and ignores stale lower epochs monotonically.
    assert await backend.sync_clock(1_800_000_020.5) is True
    assert await backend.sync_clock(1_800_000_010.0) is True
    client.execute_command.assert_awaited_once()
    args, kwargs = client.execute_command.call_args
    assert args[0] == "sbx-clock-1"
    assert "time.clock_settime(time.CLOCK_REALTIME, 1800000020.500000)" in args[1]
    assert kwargs["user"] == "root"

    # Blocks while a VM hold is active, then proceeds once released.
    backend._unheld.clear()
    sync_task = asyncio.create_task(backend.sync_clock(1_800_000_030.0))
    await asyncio.sleep(0.02)
    assert not sync_task.done()
    assert client.execute_command.await_count == 1
    backend._unheld.set()
    assert await sync_task is True
    assert client.execute_command.await_count == 2


def test_virtual_clock_semantic_parents_compaction_and_subagents() -> None:
    cfg = ModeledClockConfig(
        model=ModelClockConfig(
            overhead_seconds=1.0,
            input_tokens_per_second=1000.0,
            cached_input_tokens_per_second=10000.0,
            output_tokens_per_second=100.0,
        ),
        tools=ToolClockConfig(default_latency_seconds=0.5),
    )
    clock = VirtualClock(cfg)
    trace = _make_trace()

    # Turn 1 (parent root): 1000 uncached + 100 out + 1.0 overhead = 3.0s
    u0 = _append_node(trace, None, UserMessage(content="start"))
    a1 = _append_node(trace, u0, AssistantMessage(content="spawning subagent"))
    c1 = ModelCall(node=a1, usage=Usage(prompt_tokens=1000, completion_tokens=100))
    trace.calls.append(c1)
    clock.observe_call(trace, c1)
    assert clock.elapsed_seconds == pytest.approx(3.0)

    # Subagent spawned with fresh physical root (parent=None) + semantic parent a1
    # Fresh KV prefix: 500 uncached (0.5s) + 200 out (2.0s) + 1.0s = 3.5s -> ends at 3.0 + 3.5 = 6.5s
    sub_u = _append_node(trace, None, UserMessage(content="subtask"))
    sub_a = len(trace.nodes)
    trace.nodes.append(
        MessageNode(
            parent=sub_u,
            message=AssistantMessage(content="subagent result"),
            semantic_parents=[vf.ParentLink(node=a1, type="subagent_spawn")],
        )
    )
    c_sub = ModelCall(node=sub_a, usage=Usage(prompt_tokens=500, completion_tokens=200))
    trace.calls.append(c_sub)
    clock.observe_call(trace, c_sub)
    assert clock.elapsed_seconds == pytest.approx(6.5)

    # Parent resumes after subagent returns (physical parent a1 -> cached=1100, uncached=200)
    # semantic_parents=[sub_a] forces turn_start = max(3.0 + 0.5, 6.5) = 6.5s
    # model_latency = 1.0 + 200/1000 + 1100/10000 + 100/100 = 2.31s -> ends at 8.81s
    t_ret = _append_node(
        trace, a1, ToolMessage(tool_call_id="sub1", name="subagent", content="done")
    )
    a2 = len(trace.nodes)
    trace.nodes.append(
        MessageNode(
            parent=t_ret,
            message=AssistantMessage(content="after subagent"),
            semantic_parents=[vf.ParentLink(node=sub_a, type="subagent_return")],
        )
    )
    c2 = ModelCall(node=a2, usage=Usage(prompt_tokens=1300, completion_tokens=100))
    trace.calls.append(c2)
    clock.observe_call(trace, c2)
    assert clock.elapsed_seconds == pytest.approx(8.81)

    # Compaction: new physical root (parent=None) linked via semantic_parents=[a2]
    # Fresh KV prefix (400 uncached = 0.4s) + 100 out (1.0s) + 1.0s = 2.4s -> ends at 8.81 + 2.4 = 11.21s
    comp_u = _append_node(trace, None, UserMessage(content="summary"))
    comp_a = len(trace.nodes)
    trace.nodes.append(
        MessageNode(
            parent=comp_u,
            message=AssistantMessage(content="continued"),
            semantic_parents=[vf.ParentLink(node=a2, type="compaction")],
        )
    )
    c3 = ModelCall(node=comp_a, usage=Usage(prompt_tokens=400, completion_tokens=100))
    trace.calls.append(c3)
    snap = clock.observe_call(trace, c3)
    assert snap["elapsed_seconds"] == pytest.approx(11.21)
    assert snap["tool_seconds"] == pytest.approx(0.0)
    assert VirtualClock(cfg).replay(trace)["elapsed_seconds"] == pytest.approx(11.21)


def test_clamp_sync_epoch_respects_max_clock_skew() -> None:
    unclamped = ModeledClockConfig()
    assert unclamped.clamp_sync_epoch(2_000.0, real_now=1_000.0) == pytest.approx(
        2_000.0
    )

    clamped = ModeledClockConfig(max_clock_skew_seconds=240.0)
    assert clamped.clamp_sync_epoch(2_000.0, real_now=1_000.0) == pytest.approx(1_240.0)
    assert clamped.clamp_sync_epoch(500.0, real_now=1_000.0) == pytest.approx(760.0)
    assert clamped.clamp_sync_epoch(1_100.0, real_now=1_000.0) == pytest.approx(1_100.0)


@pytest.mark.asyncio
async def test_background_job_controller_freezes_slow_llm_and_catches_up() -> None:
    events: list[str] = []
    job_count = 2

    async def freeze_fn() -> int:
        events.append("freeze")
        return job_count

    async def unfreeze_fn() -> bool:
        events.append("unfreeze")
        return True

    async def count_fn() -> int:
        return job_count

    controller = BackgroundJobController(
        freeze_fn=freeze_fn,
        unfreeze_fn=unfreeze_fn,
        count_fn=count_fn,
        catch_up=True,
        poll_interval=0.02,
    )
    # Slow LLM: budget=0.03s, real LLM waits 0.12s -> freezes at ~0.03s.
    # Exact T_mod = 0.09s -> after unfreeze, tops up ~0.06s.
    guard = controller.start_turn(0.03)
    await asyncio.sleep(0.10)
    assert guard.did_freeze is True
    assert controller.is_frozen is True
    assert events == ["freeze"]

    t_before_finish = asyncio.get_running_loop().time()
    await guard.finish(0.09)
    finish_elapsed = asyncio.get_running_loop().time() - t_before_finish

    assert controller.is_frozen is False
    assert events == ["freeze", "unfreeze"]
    assert finish_elapsed >= 0.03  # caught up remaining T_mod - t_ran


@pytest.mark.asyncio
async def test_background_job_controller_fast_llm_exits_early_when_job_finishes() -> (
    None
):
    calls = {"freeze": 0, "unfreeze": 0, "count": 0}
    job_alive = True

    async def freeze_fn() -> int:
        calls["freeze"] += 1
        return 1 if job_alive else 0

    async def unfreeze_fn() -> bool:
        calls["unfreeze"] += 1
        return True

    async def count_fn() -> int:
        calls["count"] += 1
        return 1 if job_alive else 0

    controller = BackgroundJobController(
        freeze_fn=freeze_fn,
        unfreeze_fn=unfreeze_fn,
        count_fn=count_fn,
        catch_up=True,
        poll_interval=0.02,
    )
    guard = controller.start_turn(5.0)  # Fast LLM finishes well before budget

    async def stop_job_soon() -> None:
        nonlocal job_alive
        await asyncio.sleep(0.04)
        job_alive = False

    stopper = asyncio.create_task(stop_job_soon())
    t0 = asyncio.get_running_loop().time()
    await guard.finish(2.0)  # Would wait 2s if job stayed alive, but exits early!
    elapsed = asyncio.get_running_loop().time() - t0
    await stopper

    assert calls["freeze"] == 0
    assert calls["unfreeze"] == 0
    assert elapsed < 0.5


@pytest.mark.asyncio
async def test_background_job_controller_noop_when_no_jobs() -> None:
    calls = {"freeze": 0, "unfreeze": 0}

    async def freeze_fn() -> int:
        calls["freeze"] += 1
        return 0  # No background jobs running

    async def unfreeze_fn() -> bool:
        calls["unfreeze"] += 1
        return True

    async def count_fn() -> int:
        return 0

    controller = BackgroundJobController(
        freeze_fn=freeze_fn,
        unfreeze_fn=unfreeze_fn,
        count_fn=count_fn,
        catch_up=True,
    )
    guard = controller.start_turn(0.02)
    await asyncio.sleep(0.06)
    assert guard.did_freeze is False
    assert controller.is_frozen is False

    t0 = asyncio.get_running_loop().time()
    await guard.finish(2.0)
    assert asyncio.get_running_loop().time() - t0 < 0.2
    assert calls["freeze"] == 1
    assert calls["unfreeze"] == 0


@pytest.mark.asyncio
async def test_background_job_controller_streaming_extends_deadline() -> None:
    frozen = False

    async def freeze_fn() -> int:
        nonlocal frozen
        frozen = True
        return 1

    async def unfreeze_fn() -> bool:
        return True

    async def count_fn() -> int:
        return 0

    controller = BackgroundJobController(
        freeze_fn=freeze_fn,
        unfreeze_fn=unfreeze_fn,
        count_fn=count_fn,
        catch_up=False,
    )
    model_cfg = ModelClockConfig(output_tokens_per_second=20.0)  # 0.05s / token
    guard = controller.start_turn(0.04, model_cfg=model_cfg)
    for _ in range(4):
        await asyncio.sleep(0.02)
        guard.extend_tokens(1)
    await guard.finish(0.24)
    assert frozen is False
    assert guard.did_freeze is False


@pytest.mark.asyncio
async def test_background_job_controller_abort_and_parallel_subagent_unfreeze() -> None:
    events: list[str] = []

    async def freeze_fn() -> int:
        events.append("freeze")
        return 1

    async def unfreeze_fn() -> bool:
        events.append("unfreeze")
        return True

    async def count_fn() -> int:
        return 0

    controller = BackgroundJobController(
        freeze_fn=freeze_fn,
        unfreeze_fn=unfreeze_fn,
        count_fn=count_fn,
        catch_up=False,
    )
    # Parallel subagents: A freezes, B finishes first -> immediately unfreezes so B can run tools.
    guard_a = controller.start_turn(0.02)
    guard_b = controller.start_turn(5.0)
    await asyncio.sleep(0.05)
    assert controller.is_frozen is True

    await guard_b.finish(0.05)
    assert controller.is_frozen is False
    assert events == ["freeze", "unfreeze"]

    # Abort path (error/cancel) + teardown safety net
    await guard_a.abort()
    await controller.ensure_unfrozen()
    assert controller.is_frozen is False


@pytest.mark.asyncio
async def test_prime_backend_hold_release_renew_and_fallbacks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from verifiers.v1.configs.runtime import PrimeConfig
    from verifiers.v1.runtimes.backends import prime as prime_mod
    from verifiers.v1.runtimes.backends.prime import PrimeBackend

    class _FakeAPIError(Exception):
        def __init__(self, message: str, *, status_code: int, code: str = "") -> None:
            super().__init__(message)
            self.status_code = status_code
            self.code = code

    def _new_backend(sbx_id: str, client: Any) -> PrimeBackend:
        backend = PrimeBackend(PrimeConfig())
        backend.info.id = sbx_id
        backend._client = client
        return backend

    # 1) Happy path: uses prime-sandboxes hold()/release() with caller-generated lease_id,
    #    re-entrant freeze is a no-op, and long holds renew before TTL expires.
    monkeypatch.setattr(prime_mod, "_HOLD_RENEW_INTERVAL_SECONDS", 0.02)
    hold_calls: list[dict[str, Any]] = []
    release_calls: list[tuple[str, str]] = []

    async def fake_hold(
        sandbox_id: str, *, ttl_seconds: int = 60, lease_id: str | None = None
    ) -> Any:
        hold_calls.append(
            {"sandbox_id": sandbox_id, "ttl_seconds": ttl_seconds, "lease_id": lease_id}
        )
        return SimpleNamespace(
            sandbox_id=sandbox_id,
            lease_id=lease_id,
            held=True,
            held_total_ms=500,
            cap_ms=240_000,
        )

    async def fake_release(sandbox_id: str, lease_id: str) -> Any:
        release_calls.append((sandbox_id, lease_id))
        return SimpleNamespace(
            sandbox_id=sandbox_id,
            lease_id=lease_id,
            held=False,
            held_total_ms=500,
            cap_ms=240_000,
        )

    backend = _new_backend(
        "sbx-hold-1",
        SimpleNamespace(hold=fake_hold, release=fake_release),
    )
    assert await backend.freeze_processes() == 1
    assert not backend._unheld.is_set()
    # Re-entrant freeze does not open a conflicting second lease.
    assert await backend.freeze_processes() == 1
    first_lease = hold_calls[0]["lease_id"]
    assert first_lease is not None
    assert len(hold_calls) == 1
    # Wait for at least one renewal with the same lease_id.
    await asyncio.sleep(0.05)
    assert len(hold_calls) >= 2
    assert all(call["lease_id"] == first_lease for call in hold_calls)
    assert await backend.unfreeze_processes() is True
    assert backend._unheld.is_set()
    assert release_calls == [("sbx-hold-1", first_lease)]

    # 2) 409 cap/GPU/disabled disables hold for this sandbox launch and falls back to in-guest freeze.
    exec_mock = AsyncMock(
        side_effect=[
            SimpleNamespace(
                exit_code=0,
                stdout='{"frozen": true, "process_count": 2}\n',
                stderr="",
            ),
            SimpleNamespace(
                exit_code=0,
                stdout='{"frozen": false, "process_count": 2}\n',
                stderr="",
            ),
            SimpleNamespace(
                exit_code=0,
                stdout='{"frozen": true, "process_count": 1}\n',
                stderr="",
            ),
        ]
    )
    hold_409 = AsyncMock(
        side_effect=_FakeAPIError(
            "hold cap reached", status_code=409, code="HOLD_CAP_EXCEEDED"
        )
    )
    backend_cap = _new_backend(
        "sbx-hold-cap",
        SimpleNamespace(hold=hold_409, release=AsyncMock(), execute_command=exec_mock),
    )
    assert await backend_cap.freeze_processes() == 2
    assert backend_cap._hold_disabled is True
    assert backend_cap._unheld.is_set()
    assert await backend_cap.unfreeze_processes() is True
    # Subsequent turn skips hold() and goes straight to in-guest fallback.
    assert await backend_cap.freeze_processes() == 1
    assert hold_409.await_count == 1
    assert backend_cap._client.release.await_count == 0

    # 3) Mid-flight cancellation during hold() runs shielded idempotent release with the same lease_id.
    hold_started = asyncio.Event()
    cancel_releases: list[tuple[str, str]] = []

    async def slow_hold(
        sandbox_id: str, *, ttl_seconds: int = 60, lease_id: str | None = None
    ) -> Any:
        hold_started.set()
        await asyncio.sleep(10.0)
        return SimpleNamespace(held=True, lease_id=lease_id)

    async def track_release(sandbox_id: str, lease_id: str) -> Any:
        cancel_releases.append((sandbox_id, lease_id))
        return SimpleNamespace(held=False, lease_id=lease_id)

    backend_cancel = _new_backend(
        "sbx-hold-cancel",
        SimpleNamespace(hold=slow_hold, release=track_release),
    )
    task = asyncio.create_task(backend_cancel.freeze_processes())
    await hold_started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert len(cancel_releases) == 1
    assert cancel_releases[0][0] == "sbx-hold-cancel"
    assert backend_cancel._hold_lease_id is None
    assert backend_cancel._unheld.is_set()

    # 4) Fallback execute_command path on older prime-sandboxes SDK without hold().
    backend_legacy = _new_backend(
        "sbx-frz-legacy",
        SimpleNamespace(
            execute_command=AsyncMock(
                side_effect=[
                    SimpleNamespace(
                        exit_code=0, stdout='{"pids": [1, 50]}\n', stderr=""
                    ),
                    SimpleNamespace(
                        exit_code=0,
                        stdout='{"frozen": true, "process_count": 3}\n',
                        stderr="",
                    ),
                    SimpleNamespace(
                        exit_code=0,
                        stdout='{"frozen": false, "process_count": 3}\n',
                        stderr="",
                    ),
                ]
            )
        ),
    )
    assert await backend_legacy.snapshot_process_ids() == [1, 50]
    assert await backend_legacy.freeze_processes() == 3
    assert await backend_legacy.unfreeze_processes() is True
    assert all(
        call.kwargs["user"] == "root"
        for call in backend_legacy._client.execute_command.await_args_list
    )
