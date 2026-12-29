"""Context compaction reports checkpoint count and remaining rollout budgets."""

from types import SimpleNamespace

from verifiers.v1.configs.agent import AgentConfig, TimeoutConfig
from verifiers.v1.harnesses.utils import compaction
from verifiers.v1.harnesses.utils.compaction import (
    POST_COMPACTION_FRAMING,
    Compactor,
    format_budget_notice,
)
from verifiers.v1.harnesses.utils.launch import (
    CHAT_PROGRAM_SOURCE,
    CompactionConfig,
    compaction_args,
)


def _fake_completion(
    content: str,
    *,
    prompt_tokens: int,
    completion_tokens: int,
    finish_reason: str = "stop",
):
    message = SimpleNamespace(content=content, tool_calls=None)
    choice = SimpleNamespace(message=message, finish_reason=finish_reason)
    usage = SimpleNamespace(
        prompt_tokens=prompt_tokens, completion_tokens=completion_tokens
    )
    return SimpleNamespace(choices=[choice], usage=usage)


def test_format_budget_notice_variants():
    assert format_budget_notice(1) == "[Context checkpoint #1]"
    assert (
        format_budget_notice(
            2,
            turns_used=10,
            max_turns=24,
            output_tokens_used=23_800,
            max_output_tokens=72_000,
            total_tokens_used=50_000,
            max_total_tokens=200_000,
            elapsed_seconds=155.0,
            timeout_seconds=345.0,
        )
        == "[Context checkpoint #2 — turns remaining: 14/24, "
        "output tokens remaining: ~48,200/72,000, "
        "total tokens remaining: ~150,000/200,000, "
        "time remaining: ~3m 10s]"
    )
    # Over-budget values clamp cleanly at 0 and short times format in seconds.
    assert (
        format_budget_notice(
            3,
            turns_used=30,
            max_turns=24,
            elapsed_seconds=310.0,
            timeout_seconds=345.0,
        )
        == "[Context checkpoint #3 — turns remaining: 0/24, time remaining: ~35s]"
    )


async def test_compactor_tracks_incremental_usage_and_emits_budget_notice(monkeypatch):
    replies = iter(
        [
            # Turn 1: prompt=100, comp=50 -> total=150, prev_seq=150
            _fake_completion("step 1", prompt_tokens=100, completion_tokens=50),
            # Turn 2: prompt=200 (+50 new input), comp=60 -> total=260, output=110
            _fake_completion("step 2", prompt_tokens=200, completion_tokens=60),
            # Compaction 1 summary: prompt=270 (+10 new input), comp=40 -> total=310, output=150
            _fake_completion("summary one", prompt_tokens=270, completion_tokens=40),
            # Post-compaction turn: prompt=80 (fresh prefix after reset -> +80 new), comp=30 -> total=420, output=180
            _fake_completion("step 3", prompt_tokens=80, completion_tokens=30),
            # Compaction 2 summary: prompt=120 (+10 new), comp=20 -> total=450, output=200
            _fake_completion("summary two", prompt_tokens=120, completion_tokens=20),
        ]
    )

    async def fake_chat(*args, **kwargs):
        return next(replies)

    monkeypatch.setattr(compaction, "chat", fake_chat, raising=False)
    now = [1000.0]
    monkeypatch.setattr(compaction.time, "monotonic", lambda: now[0])

    compactor = Compactor(
        client=None,
        model="test-model",
        tools=[],
        enabled=True,
        threshold=1000,
        attempts=3,
        budget_notice=True,
        max_turns=20,
        max_output_tokens=1000,
        max_total_tokens=2000,
        rollout_timeout=300.0,
    )
    messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "task"},
    ]
    _, messages = await compactor.complete(messages)
    messages.append({"role": "assistant", "content": "step 1"})
    _, messages = await compactor.complete(messages)
    messages.append({"role": "assistant", "content": "step 2"})

    now[0] = 1060.0
    rebuilt = await compactor.compact(messages)
    assert compactor.compaction_count == 1
    assert compactor.turns_used == 3
    assert compactor.output_tokens_used == 150
    assert compactor.total_tokens_used == 310
    assert rebuilt[0] == {"role": "system", "content": "sys"}
    expected_1 = (
        POST_COMPACTION_FRAMING
        + "\n\nsummary one\n\n"
        + "[Context checkpoint #1 — turns remaining: 17/20, "
        "output tokens remaining: ~850/1,000, "
        "total tokens remaining: ~1,690/2,000, "
        "time remaining: ~4m]"
    )
    assert rebuilt[1] == {"role": "user", "content": expected_1}

    _, rebuilt = await compactor.complete(rebuilt)
    rebuilt.append({"role": "assistant", "content": "step 3"})
    now[0] = 1120.0
    rebuilt_2 = await compactor.compact(rebuilt)
    assert compactor.compaction_count == 2
    assert compactor.turns_used == 5
    assert compactor.output_tokens_used == 200
    assert compactor.total_tokens_used == 450
    assert rebuilt_2[1]["content"].startswith(
        POST_COMPACTION_FRAMING + "\n\nsummary two\n\n[Context checkpoint #2 — "
    )
    assert "turns remaining: 15/20" in rebuilt_2[1]["content"]
    assert "total tokens remaining: ~1,550/2,000" in rebuilt_2[1]["content"]
    assert "time remaining: ~3m" in rebuilt_2[1]["content"]


async def test_compactor_omits_notice_when_disabled(monkeypatch):
    async def fake_chat(*args, **kwargs):
        return _fake_completion(
            "plain summary", prompt_tokens=100, completion_tokens=20
        )

    monkeypatch.setattr(compaction, "chat", fake_chat, raising=False)
    compactor = Compactor(
        client=None,
        model="test-model",
        tools=[],
        enabled=True,
        threshold=1000,
        attempts=3,
        budget_notice=False,
    )
    rebuilt = await compactor.compact(
        [{"role": "user", "content": "task"}, {"role": "assistant", "content": "work"}]
    )
    assert rebuilt == [
        {"role": "user", "content": POST_COMPACTION_FRAMING + "\n\nplain summary"}
    ]


def test_compaction_args_and_bundled_program():
    agent = AgentConfig(
        max_turns=24,
        max_output_tokens=72_000,
        max_total_tokens=256_000,
        timeout=TimeoutConfig(rollout=345.0),
    )
    args = compaction_args(CompactionConfig(), agent_config=agent)
    assert "--compaction" in args
    assert "--compaction-budget-notice" in args
    assert "--max-turns=24" in args
    assert "--max-output-tokens=72000" in args
    assert "--max-total-tokens=256000" in args
    assert "--rollout-timeout=345.0" in args

    disabled_args = compaction_args(
        CompactionConfig(budget_notice=False), agent_config=agent
    )
    assert disabled_args == ["--compaction"]

    # Bundled script compiles and exposes format_budget_notice cleanly.
    program: dict = {"__name__": "chat_program"}
    exec(  # noqa: S102
        compile(CHAT_PROGRAM_SOURCE, "chat_program.py", "exec"), program
    )
    assert program["format_budget_notice"](1, turns_used=4, max_turns=10) == (
        "[Context checkpoint #1 — turns remaining: 6/10]"
    )
