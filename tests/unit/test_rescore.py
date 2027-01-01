"""`Task.rescore` on traces a real `Rollout.close` finished, saved and read back. A trace
whose rollout skipped scoring keeps its scores and verdict. Every other trace is scored
again, whatever its task, its data or its policy says, and so is a file saved before
`Trace.scoring_skipped`."""

import asyncio
import json
import pickle
import random
from types import SimpleNamespace

import pytest

import verifiers.v1 as vf
import verifiers.v1.rollout as rollout_module
from verifiers.v1.clients import ModelContext, ModelRoute
from verifiers.v1.configs.client import EvalClientConfig
from verifiers.v1.graph import MessageNode
from verifiers.v1.rollout import Rollout, RolloutTimeouts
from verifiers.v1.session import RolloutLimits
from verifiers.v1.types import AssistantMessage, UserMessage


class RowData(vf.TaskData):
    scoring_skipped: str | None = None
    """A dataset column with the name of the framework's key, copied to `trace.info`."""
    slow: str = ""


class RowTask(vf.Task[RowData]):
    async def finalize(self, trace: vf.Trace) -> None:
        if self.data.scoring_skipped is not None:
            trace.info["scoring_skipped"] = self.data.scoring_skipped
        if self.data.slow == "finalize":
            await asyncio.sleep(60)

    @vf.stop(skip_scoring=-1.0)
    async def gave_up(self, trace: vf.Trace) -> bool:
        return False

    @vf.stop(skip_scoring=True)
    async def silent(self, trace: vf.Trace) -> bool:
        return False

    @vf.stop
    async def done(self, trace: vf.Trace) -> bool:
        return False

    @vf.reward
    async def correct(self, trace: vf.Trace) -> float:
        return 1.0

    @vf.reward
    async def outcome(self, trace: vf.Trace) -> dict[str, float]:
        # named as a skip names its fixed reward
        reason = trace.info.get("scoring_skipped") or trace.stop_condition
        return {reason or "none": 0.0}

    def passed(self, trace: vf.Trace) -> bool:
        reward = trace.rewards.get("correct")
        return reward is not None and reward.score == 1.0


class Reweighted(RowTask):
    @vf.reward
    async def correct(self, trace: vf.Trace) -> float:
        return 0.25


class SkipNames(RowTask):
    """Uses names the framework might want for itself."""

    @vf.reward
    async def _skip_rewards(self, trace: vf.Trace) -> float:
        return 0.5

    @vf.metric
    async def scoring_skipped(self, trace: vf.Trace) -> float:
        return 1.0


class StopsSwapped(Reweighted):
    """`done` skips scoring now, and `gave_up` no longer does."""

    @vf.stop(skip_scoring=0.0)
    async def done(self, trace: vf.Trace) -> bool:
        return False

    @vf.stop
    async def gave_up(self, trace: vf.Trace) -> bool:
        return False


class ReadsInfo(RowTask):
    """Scores by the info key, with a verdict that needs its own reward."""

    @vf.reward
    async def correct(self, trace: vf.Trace) -> float:
        return 0.75 if trace.info.get("scoring_skipped") else 0.1

    def passed(self, trace: vf.Trace) -> bool:
        return trace.rewards["correct"].score > 0.5


class FetchedScoring(RowTask):
    @property
    def scoring(self) -> vf.ScoringConfig:
        raise OSError("offline")


class MetricsOnly(vf.Task[RowData]):
    finalize = RowTask.finalize

    @vf.metric
    async def length(self, trace: vf.Trace) -> float:
        return float(len(trace.last_reply))


MISSING_PLUGIN = vf.TaskConfig(
    stops={"quiet": vf.StopFunctionConfig(fn="/missing/stops.py:quiet")}
)
LATER = {
    "same": lambda data: RowTask(data),
    "missing plugin": lambda data: Reweighted(data, MISSING_PLUGIN),
    **{
        cls.__name__: cls
        for cls in (Reweighted, SkipNames, StopsSwapped, ReadsInfo, FetchedScoring)
    },
}
"""What may rescore a saved trace: the task as it was, or after a change."""


@pytest.fixture
def finish(monkeypatch):
    """Close a real rollout of `task` that ended with `stop`, and tell whether it skipped
    scoring. Only the box, the harness and the scoring session are fake."""
    scored: list[vf.Task] = []

    async def score_shared(task, trace, *args, **kwargs):
        scored.append(task)
        await task.score(trace)
        if task.data.slow == "scoring":
            await asyncio.sleep(60)

    monkeypatch.setattr(rollout_module, "score_shared", score_shared)

    async def nothing(*args, **kwargs):
        return None

    async def finish(
        task: vf.Task[RowData], stop: str, *, skip=None, length=False
    ) -> tuple[vf.Trace, bool]:
        scored.clear()
        slow = task.data.slow
        run = Rollout(
            task=task,
            harness=SimpleNamespace(  # type: ignore[arg-type]
                SUPPORTS_TOOL_INTERCEPTION=False,
                replay_view=None,
                config=None,
                score=nothing,
                cleanup=nothing,
            ),
            runtime_config=vf.SubprocessConfig(),
            agent_config=vf.AgentConfig(scoring={} if skip is None else {"skip": skip}),
            route=ModelRoute(ModelContext(model="m", client=EvalClientConfig())),
            timeouts=RolloutTimeouts(**({slow: 0.02} if slow else {})),
            limits=RolloutLimits(),
        )
        run._opened = True
        run.runtime = SimpleNamespace(backend=SimpleNamespace(stray_snapshots=[]))  # type: ignore[assignment]
        run.deployment = SimpleNamespace(close=nothing)  # type: ignore[assignment]
        trace = run.trace
        trace.nodes = [
            MessageNode(parent=None, message=UserMessage(content="q"), sampled=False),
            MessageNode(parent=0, message=AssistantMessage(content="a"), sampled=True),
        ]
        if length:
            trace.stop("max_turns")
        trace.stop(stop)
        await run.close()
        assert trace.ok, trace.errors
        trace.passed = task.passed(trace)
        return trace, not scored

    return finish


def reload(trace: vf.Trace, *, marked: bool = True) -> vf.Trace:
    """The trace saved and read back; not `marked`, as a version before the field saved it."""
    row = json.loads(trace.to_json())
    if not marked:
        row.pop("scoring_skipped", None)
    return vf.WireTrace.model_validate(row)


async def rescored(task: vf.Task, trace: vf.Trace) -> dict | str:
    """What `Task.rescore` leaves, or the error of the task's own code."""
    try:
        await task.rescore(trace)
    except (KeyError, OSError) as e:
        return repr(e)
    return trace.model_dump()


async def scored_afresh(task: vf.Task, trace: vf.Trace) -> dict | str:
    """The same for a scoring pass that knows nothing of skips."""
    trace = trace.model_copy(deep=True)
    trace.info.pop("judge_calls", None)
    trace.rewards, trace.metrics, trace.extra_usage = {}, {}, []
    trace.dropped = None
    try:
        await task.score(trace)
        trace.passed = task.passed(trace)
    except (KeyError, OSError) as e:
        return repr(e)
    return trace.model_dump()


@pytest.mark.parametrize(
    "stop,skip,rewards",
    [
        ("gave_up", {}, {"gave_up": -1.0}),
        ("silent", {}, {}),
        ("max_turns", {"max_turns": 1.0}, {"max_turns": 1.0}),
        ("max_turns", {"truncated": 0.0}, {"truncated": 0.0}),
        ("format_violation", {}, {}),
        ("format_violation", {"format_violation": -1.0}, {"format_violation": -1.0}),
    ],
)
@pytest.mark.parametrize("later", LATER)
async def test_a_skipped_trace_keeps_its_scores(
    finish, later, stop, skip, rewards
) -> None:
    trace, skipped = await finish(RowTask(RowData(prompt="q")), stop, skip=skip)
    assert skipped
    trace = reload(trace)
    before = trace.model_dump()
    await LATER[later](RowData(prompt="q")).rescore(trace)
    assert trace.model_dump() == before
    assert {k: r.score for k, r in trace.rewards.items()} == rewards
    assert trace.passed is False


@pytest.mark.parametrize(
    "ran,stop,column,skips,later",
    [
        # a name of the task's own
        (RowTask, "agent_completed", None, ({}, None), "SkipNames"),
        # the agent's `skip` replaced the task's, so the truncated trace was scored
        (RowTask, "max_turns", "truncated", ({"truncated": 0.0}, {}), "Reweighted"),
        (
            RowTask,
            "max_turns",
            "truncated",
            ({"truncated": 0.0}, {"timeout": -0.5}),
            "Reweighted",
        ),
        # a stop that skips scoring only since the run
        (RowTask, "done", "done", ({}, None), "StopsSwapped"),
        # a finalize timeout, and a column that names a reason
        (
            MetricsOnly,
            "agent_completed",
            "format_violation",
            ({}, None),
            "Reweighted",
        ),
        # task code that cannot run offline, and that rescoring does not need
        (RowTask, "done", "done", ({}, None), "missing plugin"),
        (RowTask, "max_turns", "truncated", ({}, None), "FetchedScoring"),
    ],
)
async def test_a_scored_trace_is_scored_again(
    finish, ran, stop, column, skips, later
) -> None:
    in_task, in_agent = skips
    data = RowData(
        prompt="q",
        scoring_skipped=column,
        slow="finalize" if ran is MetricsOnly else "",
        scoring={"skip": in_task},
    )
    trace, skipped = await finish(ran(data), stop, skip=in_agent)
    assert not skipped
    trace = reload(trace)
    task = LATER[later](data)
    expected = await scored_afresh(task, trace)
    assert isinstance(expected, dict)
    assert await rescored(task, trace) == expected


@pytest.mark.parametrize("later", LATER)
async def test_a_skipped_trace_saved_before_the_field_is_scored_again(
    finish, later
) -> None:
    trace, skipped = await finish(RowTask(RowData(prompt="q")), "gave_up")
    assert skipped
    trace = reload(trace, marked=False)
    assert trace.info["scoring_skipped"] == "gave_up"
    legacy = vf.Trace.model_validate_json(trace.to_json())
    task = LATER[later](RowData(prompt="q"))
    expected = await scored_afresh(task, trace)
    assert isinstance(expected, dict)
    assert await rescored(task, trace) == expected

    # Unpickling restores the attributes without filling in defaults.
    del legacy.scoring_skipped
    unpickled = pickle.loads(pickle.dumps(legacy))
    assert not hasattr(unpickled, "scoring_skipped")
    expected = await scored_afresh(task, unpickled)
    assert isinstance(expected, dict)
    assert await rescored(task, unpickled) == expected


@pytest.mark.parametrize("seed", range(20))
async def test_only_the_rollouts_own_mark_keeps_scores(finish, seed) -> None:
    rng = random.Random(seed)
    policy = {"truncated": 0.0, "timeout": -0.5, "max_turns": -1.0}

    def some_skips() -> dict[str, float]:
        return {k: v for k, v in policy.items() if rng.random() < 0.3}

    for _ in range(20):
        stop = rng.choice(
            ["gave_up", "silent", "done", "agent_completed", "format_violation"]
        )
        column = rng.choice([None, "", "false", stop, "format_violation", *policy])
        data = RowData(
            prompt="q",
            scoring_skipped=column,
            slow=rng.choice(["", "", "", "finalize", "scoring"]),
            scoring={"skip": some_skips()},
        )
        skip = rng.choice([None, some_skips()])
        length = rng.random() < 0.3
        ran = rng.choice([RowTask, RowTask, MetricsOnly])
        log = [ran.__name__, stop, data.model_dump(include={"slow"}), column]
        log += [data.scoring.skip, skip, length]
        trace, kept = await finish(ran(data), stop, skip=skip, length=length)
        for _ in range(rng.randint(2, 5)):
            step = rng.choice(["reload", "old file", "env reward", *LATER])
            log.append(step)
            if step == "env reward":
                for reward in trace.rewards.values():
                    reward.weight = 0.0
                trace.record_reward("judge", rng.choice([0.0, 0.5, 1.0]))
            elif step in ("reload", "old file"):
                kept = kept and step == "reload"
                trace = reload(trace, marked=step == "reload")
            else:
                task = LATER[step](data.model_copy(update={"slow": ""}))
                expected = (
                    trace.model_dump() if kept else await scored_afresh(task, trace)
                )
                assert await rescored(task, trace) == expected, log
