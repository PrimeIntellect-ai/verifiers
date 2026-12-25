"""`Task` hooks: config-plugged functions merge with decorated ones, and scoring can be deferred."""

from types import SimpleNamespace

import pytest

import verifiers.v1 as vf
from verifiers.v1.configs.scoring import ScoringConfig
from verifiers.v1.graph import MessageNode
from verifiers.v1.rollout import Rollout
from verifiers.v1.types import AssistantMessage, UserMessage

PLUGGED_FNS_PY = """
from verifiers.v1 import Trace


async def reply_length(trace) -> float:
    return float(len(trace.last_reply or ""))


async def exact_match(task, trace) -> float:
    return float(task.answer in (trace.last_reply or ""))


async def marker(trace) -> float:
    return 0.125


async def two_turns(trace: Trace) -> bool:
    return trace.num_turns >= 2
"""


class HookData(vf.TaskData):
    answer: str = ""


class HookTask(vf.Task[HookData]):
    @vf.stop
    async def single_turn(self, trace: vf.Trace) -> bool:
        return trace.num_turns >= 1

    @vf.stop(skip_scoring=True)
    async def no_reply(self, trace: vf.Trace) -> bool:
        return trace.last_reply is None

    @vf.reward
    async def lcs(self, trace: vf.Trace) -> float:
        return 0.5

    @vf.reward(weight=0.0)
    async def fmt(self, trace: vf.Trace) -> float:
        return 1.0


async def test_config_plugged_fns_merge_and_override(tmp_path) -> None:
    fns = tmp_path / "fns.py"
    fns.write_text(PLUGGED_FNS_PY)
    config = vf.TaskConfig(
        stops={"single_turn": vf.StopFunctionConfig(fn=f"{fns}:two_turns")},
        metrics={"reply_length": vf.DecoratedFunctionConfig(fn=f"{fns}:reply_length")},
        rewards={
            "exact_match": vf.RewardFunctionConfig(fn=f"{fns}:exact_match", weight=0.5),
            "lcs": vf.RewardFunctionConfig(fn=f"{fns}:marker", weight=2.0),
            "fmt": vf.RewardFunctionConfig(weight=1.0),
        },
    )
    task = HookTask(HookData(idx=0, prompt="abc", answer="cba"), config)
    trace = vf.Trace(
        agent=vf.AgentInfo(config=vf.AgentConfig()),
        task=vf.TraceTask(type="HookTask", data=task.data),
        nodes=[
            MessageNode(parent=None, message=UserMessage(content="abc"), sampled=False),
            MessageNode(
                parent=0, message=AssistantMessage(content="cba"), sampled=True
            ),
        ],
    )

    # the plugged `single_turn` replaces the decorated one: no stop after one turn
    no_reply, stop = task.hooks("stop")
    assert stop.__name__ == "single_turn"
    assert not await stop(trace)
    assert no_reply.stop_skip_scoring and not stop.stop_skip_scoring

    await task.score(trace)
    # `lcs` scored by the plugged marker (config wins the name clash), config weight
    assert trace.rewards["lcs"].score == 0.125
    assert trace.rewards["lcs"].weight == 2.0
    assert trace.rewards["exact_match"].score == 1.0
    assert trace.rewards["exact_match"].weight == 0.5
    assert trace.metrics["reply_length"] == 3.0
    # `fmt` keeps the decorated body, only its weight is overridden (0.0 -> 1.0)
    assert trace.rewards["fmt"].score == 1.0
    assert trace.rewards["fmt"].weight == 1.0

    # a fn-less entry must name an existing decorated method
    config = vf.TaskConfig(rewards={"nope": vf.RewardFunctionConfig(weight=1.0)})
    with pytest.raises(ValueError, match="no @vf.reward method named 'nope'"):
        HookTask(HookData(idx=0, prompt="abc"), config).hooks("reward")


async def test_defer_scoring_defers_only_task_scoring() -> None:
    task = HookTask(HookData(idx=0, prompt="abc"))
    trace = vf.Trace(
        agent=vf.AgentInfo(config=vf.AgentConfig()),
        task=vf.TraceTask(type="HookTask", data=task.data),
    )

    await task.defer_scoring().score(trace)
    assert trace.rewards == {}
    invalid = trace.model_copy(deep=True)
    invalid.stop("format_violation")
    await task.score(invalid)
    assert invalid.rewards == {}
    assert invalid.reward == 0.0
    await task.score(trace)
    assert set(trace.rewards) == {"fmt", "lcs"}

    trace.stop("format_violation")
    trace.ok = True
    await task.rescore(trace)
    assert trace.rewards == {}
    assert trace.reward == 0.0


class ReplyTask(vf.Task):
    @vf.reward(weight=-1)
    async def empty(self, trace: vf.Trace) -> float:
        return float(not trace.last_reply)

    @vf.reward
    async def stats(self, trace: vf.Trace) -> dict[str, float | None]:
        reply = trace.last_reply
        return {
            "characters": float(len(reply)),
            "ascii": float(reply.isascii()) if reply else None,
        }


@pytest.mark.parametrize("duplicate_first", [True, False])
async def test_duplicate_rejects_the_whole_reward_mapping(
    duplicate_first: bool,
) -> None:
    class OverlappingTask(ReplyTask):
        @vf.reward
        async def stats(self, trace: vf.Trace) -> dict[str, float | None]:
            reply = trace.last_reply
            scores = {"empty": float(not reply), "ascii": float(reply.isascii())}
            return scores if duplicate_first else dict(reversed(scores.items()))

    task = OverlappingTask(vf.TaskData(idx=0, prompt=None))
    trace = vf.Trace(
        agent=vf.AgentInfo(config=vf.AgentConfig()),
        task=vf.TraceTask(type="OverlappingTask", data=task.data),
    )
    with pytest.raises(vf.TaskError, match="reward key 'empty'"):
        await task.score(trace)

    assert set(trace.rewards) == {"empty"}
    assert trace.reward == -1.0


async def test_skipped_mapping_key_can_overlap_an_earlier_reward() -> None:
    class AsciiTask(ReplyTask):
        @vf.reward
        async def ascii(self, trace: vf.Trace) -> float:
            return float(trace.last_reply.isascii())

    task = AsciiTask(vf.TaskData(idx=0, prompt=None))
    trace = vf.Trace(
        agent=vf.AgentInfo(config=vf.AgentConfig()),
        task=vf.TraceTask(type="AsciiTask", data=task.data),
    )
    # On an empty reply stats returns None for the already scored ascii key.
    await task.score(trace)
    assert set(trace.rewards) == {"ascii", "empty", "characters"}
    assert trace.rewards["ascii"] is not None
    assert trace.rewards["ascii"].score == 1.0


@pytest.mark.parametrize("key", ["empty", "characters"])
async def test_judge_cannot_overwrite_a_task_reward(key: str) -> None:
    task = ReplyTask(
        vf.TaskData(idx=0, prompt=None),
        vf.TaskConfig(judges=[vf.DecisionJudgeConfig(name=key)]),
    )
    trace = vf.Trace(
        agent=vf.AgentInfo(config=vf.AgentConfig()),
        task=vf.TraceTask(type="ReplyTask", data=task.data),
    )
    # The decision judge scores an empty reply as zero without a model call.
    with pytest.raises(vf.TaskError, match=f"reward key '{key}'"):
        await task.score(trace)
    assert trace.reward == -1.0


@pytest.mark.parametrize("key", ["stats", "ascii"])
async def test_judge_can_use_an_unscored_key_on_rescore(key: str) -> None:
    task = ReplyTask(
        vf.TaskData(idx=0, prompt=None),
        vf.TaskConfig(judges=[vf.DecisionJudgeConfig(name=key)]),
    )
    trace = vf.Trace(
        agent=vf.AgentInfo(config=vf.AgentConfig()),
        task=vf.TraceTask(type="ReplyTask", data=task.data),
    )
    # Only concrete keys in the current scoring pass count as duplicates.
    for _ in range(2):
        await task.score(trace)
        assert set(trace.rewards) == {"empty", "characters", key}
        assert trace.rewards[key].score == 0.0
        assert trace.reward == -1.0


def test_plugged_stops_set_skip_scoring(tmp_path) -> None:
    fns = tmp_path / "fns.py"
    fns.write_text(PLUGGED_FNS_PY)
    data = HookData(idx=0, prompt="abc")

    def skips(stops: dict) -> dict[str, bool]:
        config = vf.TaskConfig(stops=stops)
        return {
            fn.__name__: fn.stop_skip_scoring
            for fn in HookTask(data, config).hooks("stop")
        }

    # a fresh plugged stop scores by default; a fn-less entry keeps or overrides the decorator's
    assert skips({"two": vf.StopFunctionConfig(fn=f"{fns}:two_turns")})["two"] is False
    assert skips(
        {"two": vf.StopFunctionConfig(fn=f"{fns}:two_turns", skip_scoring=True)}
    )["two"]
    assert skips({"no_reply": vf.StopFunctionConfig()})["no_reply"] is True
    assert (
        skips({"no_reply": vf.StopFunctionConfig(skip_scoring=False)})["no_reply"]
        is False
    )


def test_skip_scoring_takes_a_reward(tmp_path) -> None:
    fns = tmp_path / "fns.py"
    fns.write_text(PLUGGED_FNS_PY)
    config = vf.TaskConfig(stops={"no_reply": vf.StopFunctionConfig(skip_scoring=-1)})
    stops = HookTask(HookData(idx=0, prompt="abc"), config).hooks("stop")
    assert {fn.__name__: fn.stop_skip_scoring for fn in stops}["no_reply"] == -1.0
    assert vf.StopFunctionConfig(skip_scoring=True).skip_scoring is True
    with pytest.raises(ValueError, match="must be finite"):
        vf.stop(skip_scoring=float("nan"))


def test_a_nan_reward_is_an_error() -> None:
    trace = vf.Trace(
        agent=vf.AgentInfo(config=vf.AgentConfig()),
        task=vf.TraceTask(type="HookTask", data=HookData(idx=0, prompt="abc")),
    )
    with pytest.raises(ValueError, match="must be finite"):
        trace.record_reward("judge", float("nan"))


def test_failed_scoring_rolls_back_its_drop() -> None:
    from verifiers.v1.grading import scoring_transaction

    trace = vf.Trace(
        agent=vf.AgentInfo(config=vf.AgentConfig()),
        task=vf.TraceTask(type="HookTask", data=HookData(idx=0, prompt="abc")),
    )
    with pytest.raises(RuntimeError), scoring_transaction(trace):
        trace.drop("judge: outcome=task_defect")
        raise RuntimeError("the judge failed")
    assert not trace.is_dropped


@pytest.mark.parametrize(
    "stop,skip,expected",
    [
        ("max_turn_tokens", {"max_turn_tokens": -1.0}, ("max_turn_tokens", -1.0)),
        (
            "max_turn_tokens",
            {"max_turn_tokens": -1.0, "truncated": 0.0},
            ("max_turn_tokens", -1.0),
        ),
        ("max_turns", {"max_turn_tokens": -1.0, "truncated": 0.0}, ("truncated", 0.0)),
        ("max_turns", {"max_turn_tokens": -1.0}, None),
    ],
)
def test_skip_reason_per_limit(stop, skip, expected) -> None:
    trace = vf.Trace(
        agent=vf.AgentInfo(config=vf.AgentConfig()),
        task=vf.TraceTask(type="Task", data=vf.TaskData(idx=0, prompt=None)),
    )
    trace.stop(stop)
    rollout = SimpleNamespace(
        trace=trace, _scoring_policy=ScoringConfig(skip=skip), _skip_scoring_stops={}
    )
    assert Rollout._scoring_skip(rollout) == expected


class SignedTask(vf.Task[HookData]):
    @vf.reward
    async def correct(self, trace: vf.Trace) -> float:
        return float(trace.info["correct"])

    @vf.reward(weight=-0.6)
    async def tool_errors(self, trace: vf.Trace) -> float:
        return 1.0

    def passed(self, trace: vf.Trace) -> bool:
        return trace.rewards["correct"].score == 1.0


def signed_trace(task: vf.Task, *, correct: bool, ok: bool = True) -> vf.Trace:
    return vf.Trace(
        agent=vf.AgentInfo(config=vf.AgentConfig()),
        task=vf.TraceTask(type=type(task).__name__, data=task.data),
        info={"correct": correct},
        ok=ok,
    )


async def test_rescore_stamps_passed() -> None:
    task = SignedTask(HookData(idx=0, prompt="abc"))
    solved, unsolved = (signed_trace(task, correct=c) for c in (True, False))
    for trace in (solved, unsolved):
        await task.rescore(trace)
    assert (solved.reward, solved.passed) == (pytest.approx(0.4), True)
    assert (unsolved.reward, unsolved.passed) == (-0.6, False)
    # a task that does not override the hook gives no verdict
    assert vf.Task.passed(task, solved) is None


async def test_run_episode_stamps_passed_after_finalize() -> None:
    task = SignedTask(HookData(idx=0, prompt="abc"))
    solved, unsolved, failed, judged, seat, unknown = (
        signed_trace(task, correct=True),
        signed_trace(task, correct=False),
        signed_trace(task, correct=True, ok=False),
        signed_trace(task, correct=False),
        signed_trace(task, correct=True),
        signed_trace(task, correct=True),
    )
    for trace in (solved, unsolved, failed, judged):
        trace._task = task

    class SeatTask(vf.Task[HookData]):
        def passed(self, trace: vf.Trace) -> bool:
            return False

    # a seat that ran its own task is judged by it, not by the episode's task
    seat._task = SeatTask(HookData(idx=0, prompt="abc"))
    # a trace whose task is unknown is not judged by the episode's task either

    class StampEnv:
        config = vf.EnvConfig()

        def _episode_agents(self, ctx, completed, *_):
            self.completed = completed

        async def setup(self, agents) -> None:
            pass

        async def run(self, task, agents) -> None:
            self.completed.extend([solved, unsolved, failed, judged, seat, unknown])

        async def finalize(self, task, episode) -> None:
            for trace in episode.traces:
                if trace.ok:
                    await task.score(trace)
            judged.passed = True

    await vf.Env.run_episode(StampEnv(), task, ctx=None)
    assert [t.passed for t in (solved, unsolved, failed, judged, seat, unknown)] == [
        True,
        False,
        None,
        True,
        False,
        None,
    ]


def test_a_signal_named_passed_is_refused() -> None:
    with pytest.raises(TypeError, match="pass verdict hook"):

        class LegacyTask(vf.Task[HookData]):
            @vf.reward
            async def passed(self, trace: vf.Trace) -> float:
                return 1.0


async def test_a_raising_verdict_fails_the_episode() -> None:
    class BrokenTask(vf.Task[HookData]):
        def passed(self, trace: vf.Trace) -> bool:
            return trace.rewards["missing"].score == 1.0

    task = BrokenTask(HookData(idx=0, prompt="abc"))
    trace = signed_trace(task, correct=True)
    trace._task = task

    class OneTraceEnv:
        config = vf.EnvConfig()

        def _episode_agents(self, ctx, completed, *_):
            self.completed = completed

        async def setup(self, agents) -> None:
            pass

        async def run(self, task, agents) -> None:
            self.completed.append(trace)

        async def finalize(self, task, episode) -> None:
            pass

    episode = await vf.Env.run_episode(OneTraceEnv(), task, ctx=None)
    assert not episode.ok
    assert "BrokenTask.passed()" in episode.errors[-1].message
