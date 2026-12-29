"""Host-authoritative opt-in budget notices on post-compaction handoff messages."""

import verifiers.v1 as vf
from verifiers.v1.clients import EvalClientConfig
from verifiers.v1.graph import MessageNode
from verifiers.v1.harnesses.bash.harness import BashHarnessConfig
from verifiers.v1.harnesses.utils.compaction import POST_COMPACTION_FRAMING
from verifiers.v1.harnesses.utils.launch import CompactionConfig
from verifiers.v1.session import (
    ModelContext,
    ModelRoute,
    RolloutLimits,
    RolloutSession,
    format_compaction_budget_notice,
)
from verifiers.v1.trace import ModelCall, TraceTask
from verifiers.v1.types import AssistantMessage, Request, Usage, UserMessage


def _make_trace_with_usage(
    *,
    turns: int = 2,
    input_tokens: int = 1200,
    output_tokens: int = 300,
) -> vf.Trace:
    trace = vf.Trace(
        agent=vf.AgentInfo(config=vf.AgentConfig()),
        task=TraceTask(type="Task", data=vf.TaskData(idx=0, prompt="solve")),
    )
    parent: int | None = None
    per_in = input_tokens // max(1, turns)
    per_out = output_tokens // max(1, turns)
    for i in range(turns):
        trace.nodes.append(
            MessageNode(parent=parent, message=UserMessage(content=f"u{i}"))
        )
        parent = len(trace.nodes) - 1
        trace.nodes.append(
            MessageNode(
                parent=parent,
                message=AssistantMessage(content=f"a{i}"),
                sampled=True,
            )
        )
        parent = len(trace.nodes) - 1
        prompt_tokens = per_in * (i + 1) + per_out * i
        trace.calls.append(
            ModelCall(
                node=parent,
                usage=Usage(
                    prompt_tokens=prompt_tokens,
                    completion_tokens=per_out,
                    total_tokens=prompt_tokens + per_out,
                ),
            )
        )
    return trace


def _make_session(
    trace: vf.Trace,
    *,
    limits: RolloutLimits,
    budget_notice: bool,
    time_remaining_s: float | None = None,
) -> RolloutSession:
    return RolloutSession(
        route=ModelRoute(
            ModelContext(
                model="test-model",
                client=EvalClientConfig(base_url="http://127.0.0.1:9/v1"),
            )
        ),
        trace=trace,
        limits=limits,
        compaction_budget_notice=budget_notice,
        time_remaining=(lambda: time_remaining_s)
        if time_remaining_s is not None
        else None,
    )


def test_compaction_budget_notice_is_opt_in() -> None:
    assert CompactionConfig().budget_notice is False
    assert BashHarnessConfig().compaction is not None
    assert BashHarnessConfig().compaction.budget_notice is False
    assert CompactionConfig(budget_notice=True).budget_notice is True


def test_format_compaction_budget_notice_matches_rollout_limits() -> None:
    trace = _make_trace_with_usage(turns=2, input_tokens=1000, output_tokens=200)
    limits = RolloutLimits(
        max_turns=10,
        max_input_tokens=5000,
        max_output_tokens=1000,
        max_total_tokens=6000,
    )
    assert limits.reached(trace) is None
    notice = format_compaction_budget_notice(1, limits, trace, time_remaining_s=185.0)
    assert notice.startswith("[Context checkpoint #1 — ")
    assert f"{10 - trace.num_turns} of 10 turns remaining" in notice
    assert (
        f"{5000 - trace.num_input_tokens:,} of 5,000 input tokens remaining" in notice
    )
    assert (
        f"{1000 - trace.num_output_tokens:,} of 1,000 output tokens remaining" in notice
    )
    assert (
        f"{6000 - trace.num_total_tokens:,} of 6,000 total tokens remaining" in notice
    )
    assert "~3m 5s remaining" in notice

    # Without any configured caps or timer, falls back to checkpoint counter only.
    assert (
        format_compaction_budget_notice(2, RolloutLimits(), trace)
        == "[Context checkpoint #2]"
    )

    # Exceeded caps clamp cleanly at 0 rather than reporting negative numbers.
    tight = RolloutLimits(max_turns=1, max_input_tokens=10)
    assert tight.reached(trace) == "max_turns"
    clamped = format_compaction_budget_notice(3, tight, trace, time_remaining_s=-5.0)
    assert "0 of 1 turns remaining" in clamped
    assert "0 of 10 input tokens remaining" in clamped
    assert "~0s remaining" in clamped


async def test_session_rewrite_request_injects_budget_notice_when_enabled() -> None:
    trace = _make_trace_with_usage(turns=2, input_tokens=1000, output_tokens=200)
    handoff = UserMessage(content=f"{POST_COMPACTION_FRAMING}Summary of progress.")
    req = Request(messages=[handoff])

    # Disabled (default): leaves handoff completely untouched.
    disabled = _make_session(
        trace,
        limits=RolloutLimits(max_turns=10),
        budget_notice=False,
        time_remaining_s=90.0,
    )
    out_off, rewrites_off, stop_off = await disabled.rewrite_request(req)
    assert out_off == req
    assert rewrites_off == []
    assert stop_off is None

    # Enabled: appends authoritative host notice while keeping POST_COMPACTION_FRAMING prefix.
    enabled = _make_session(
        trace,
        limits=RolloutLimits(max_turns=10, max_input_tokens=4000),
        budget_notice=True,
        time_remaining_s=90.0,
    )
    out_on, rewrites_on, stop_on = await enabled.rewrite_request(req)
    assert rewrites_on == []
    assert stop_on is None
    content = out_on.messages[0].content
    assert isinstance(content, str)
    assert content.startswith(POST_COMPACTION_FRAMING)
    assert "[Context checkpoint #1 — 8 of 10 turns remaining" in content
    assert "~1m 30s remaining]" in content
    assert enabled.compaction_checkpoints == 1

    # Re-running on an already-stamped message is idempotent.
    out_again, _, _ = await enabled.rewrite_request(out_on)
    assert out_again == out_on
    assert enabled.compaction_checkpoints == 1

    # Checkpoint / restore preserves compaction_checkpoints count.
    snap = enabled.checkpoint()
    enabled.compaction_checkpoints = 99
    enabled.restore(snap)
    assert enabled.compaction_checkpoints == 1
