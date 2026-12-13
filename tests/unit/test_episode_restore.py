"""An episode's agent calls are keyed by seat and call number, and a continued episode
replays them from its restore point: a finished call returns its saved trace without
running, a running call continues from its saved trace, and a call that made no turn
runs fresh."""

import asyncio
import pickle
from collections import defaultdict
from contextlib import asynccontextmanager
from types import SimpleNamespace

import pytest
from pydantic import TypeAdapter

import verifiers.v1 as vf
from verifiers.v1.agent import Agent, _EpisodeAgent
from verifiers.v1.env import Env, RunSlot
from verifiers.v1.restore import (
    EpisodeCalls,
    ReplayDiverged,
    episode_restore_point,
    fingerprint,
)


def task(prompt: str) -> vf.Task:
    return vf.Task(vf.TaskData(idx=0, prompt=prompt))


def new_trace(prompt: str) -> vf.Trace:
    return vf.Trace(
        agent=vf.AgentInfo(config=vf.AgentConfig()),
        task=vf.TraceTask(
            type="Task", data=vf.TaskData(idx=0, prompt=prompt), key="k", hash="h"
        ),
    )


def saved_trace(trace: vf.Trace) -> dict:
    """`trace` as `save_all` returns it: its dump, with the checkpoint it continues from."""
    data = trace.model_dump(context={"token_arrays": True})
    data["checkpoints"] = [
        {
            "id": f"c-{trace.id}",
            "snapshots": {"workspace": {"id": f"s-{trace.id}"}},
            "session": {},
        }
    ]
    return data


class Runs:
    """Stands in for the base agent's runs: each mints a trace, runs its scoring hook, and
    finishes when its seat's gate opens."""

    def __init__(self, monkeypatch) -> None:
        self.started: list[tuple[str, str, bool]] = []
        self.gates: dict[str, asyncio.Event] = {}
        self.running: defaultdict[str, asyncio.Event] = defaultdict(asyncio.Event)
        runs = self

        async def run(
            self, handle, task, *, on_trace=None, on_score=None, restore=None, **_
        ):
            trace = (
                vf.Trace.model_validate(restore)
                if restore is not None
                else new_trace(task.data.prompt_text)
            )
            runs.started.append(
                (self._name, task.data.prompt_text, restore is not None)
            )
            on_trace(trace)
            runs.running[self._name].set()
            if (gate := runs.gates.get(self._name)) is not None:
                await gate.wait()
            if on_score is not None:
                await on_score(trace, None)
            trace.ok = True
            return trace

        monkeypatch.setattr(Agent, "_run", run)


def agents(
    calls: EpisodeCalls, completed: list[vf.Trace], *seats: str
) -> dict[str, _EpisodeAgent]:
    return {
        seat: _EpisodeAgent(
            vf.AgentConfig(model="m"),
            interception=None,
            name=seat,
            shared_tools={},
            task_cls=vf.Task,
            gate=None,
            completed=completed,
            on_trace=None,
            on_discard=None,
            warned_resources=set(),
            calls=calls,
        )
        for seat in seats
    }


async def judged(seats: dict[str, _EpisodeAgent]) -> vf.Trace:
    """A solver whose scoring runs a judge, as the agentic judge env does."""

    async def judge(solution, runtime):
        await seats["judge"].run(task(f"judge {solution.task.data.prompt_text}"))

    return await seats["solver"].run(task("solve"), on_score=judge)


@pytest.mark.asyncio
async def test_calls_are_keyed_by_seat_in_the_order_they_start(monkeypatch):
    Runs(monkeypatch)
    calls, completed = EpisodeCalls(), []
    seats = agents(calls, completed, "a", "b", "solver", "judge")
    await asyncio.gather(
        seats["a"].run(task("x")), seats["a"].run(task("y")), seats["b"].run(task("z"))
    )
    await judged(seats)
    keys = {key: call.parent for key, call in calls.calls.items()}
    assert keys == {
        ("a", 0): None,
        ("a", 1): None,
        ("b", 0): None,
        ("solver", 0): None,
        ("judge", 0): ("solver", 0),
    }
    assert [calls.calls[("a", n)].trace.task.data.prompt_text for n in (0, 1)] == [
        "x",
        "y",
    ]


@pytest.mark.asyncio
async def test_a_continued_episode_replays_finished_calls_and_continues_running_ones(
    monkeypatch,
):
    runs = Runs(monkeypatch)
    calls, completed = EpisodeCalls(), []
    seats = agents(calls, completed, "a", "b")
    first = await seats["a"].run(task("first"))
    runs.gates["b"] = asyncio.Event()
    second = asyncio.ensure_future(seats["b"].run(task("second")))
    await runs.running["b"].wait()
    running = calls.calls[("b", 0)].trace
    point, reason = episode_restore_point(
        SimpleNamespace(id="e1", calls=calls), [saved_trace(running)]
    )
    runs.gates["b"].set()
    await second
    assert reason is None
    point = pickle.loads(pickle.dumps(point))
    assert [(c["seat"], c["n"], c["state"]) for c in point["calls"]] == [
        ("a", 0, "finished"),
        ("b", 0, "running"),
    ]
    assert point["snapshots"] == [{"id": f"s-{running.id}"}]

    runs.started.clear()
    calls, completed = EpisodeCalls.continuing(point), []
    seats = agents(calls, completed, "a", "b")
    replayed = await seats["a"].run(task("first"))
    continued = await seats["b"].run(task("second"))
    # The finished call did not run again; the running one continued its saved trace.
    assert runs.started == [("b", "second", True)]
    assert replayed.id == first.id and continued.id == running.id
    assert [t.id for t in completed] == [first.id, running.id]


@pytest.mark.asyncio
async def test_a_replayed_call_brings_the_calls_its_scoring_made(monkeypatch):
    runs = Runs(monkeypatch)
    calls, completed = EpisodeCalls(), []
    await judged(agents(calls, completed, "solver", "judge"))
    point, _ = episode_restore_point(SimpleNamespace(id="e1", calls=calls), [])
    assert [(c["seat"], c["parent"]) for c in point["calls"]] == [
        ("solver", None),
        ("judge", ["solver", 0]),
    ]

    runs.started.clear()
    calls, completed = EpisodeCalls.continuing(point), []
    seats = agents(calls, completed, "solver", "judge")
    await judged(seats)
    assert runs.started == []
    # As in the saved episode, the judge's trace joins first.
    assert [t.task.data.prompt_text for t in completed] == ["judge solve", "solve"]
    # The judge's key is taken: a later judge call is its second.
    await seats["judge"].run(task("again"))
    assert ("judge", 1) in calls.calls


@pytest.mark.asyncio
async def test_a_call_asked_for_another_task_stops_the_replay(monkeypatch):
    Runs(monkeypatch)
    calls, completed = EpisodeCalls(), []
    await agents(calls, completed, "a")["a"].run(task("first"))
    point, _ = episode_restore_point(SimpleNamespace(id="e1", calls=calls), [])
    calls = EpisodeCalls.continuing(point)
    with pytest.raises(ReplayDiverged):
        await agents(calls, [], "a")["a"].run(task("changed"))
    assert calls.diverged is not None


def test_an_episode_with_a_finished_interaction_has_no_restore_point():
    calls = EpisodeCalls()
    key, _ = calls.start("user", task("x"), None, interaction=True)
    calls.finished(key, new_trace("x"))
    point, reason = episode_restore_point(SimpleNamespace(id="e1", calls=calls), [])
    assert point is None and "it is a finished interaction" in reason


class Interactions:
    """Stands in for the base agent's interactions: each mints a trace (the saved one
    when it restores), records the hooks it got, and completes when its context ends."""

    def __init__(self, monkeypatch) -> None:
        self.restores: list[dict | None] = []
        self.hooks: list[dict] = []
        interactions = self

        @asynccontextmanager
        async def interaction(self, task, *, on_trace=None, restore=None, **hooks):
            trace = (
                vf.Trace.model_validate(restore)
                if restore is not None
                else new_trace(task.data.prompt_text)
            )
            interactions.restores.append(restore)
            interactions.hooks.append(hooks)
            on_trace(trace)
            yield SimpleNamespace(trace=trace)
            trace.is_completed = trace.ok = True

        monkeypatch.setattr(Agent, "_interaction", interaction)


@pytest.mark.asyncio
async def test_a_running_interaction_continues_from_its_saved_trace(monkeypatch):
    fake = Interactions(monkeypatch)
    calls = EpisodeCalls()
    async with agents(calls, [], "user")["user"].interaction(task("x")) as running:
        point, reason = episode_restore_point(
            SimpleNamespace(id="e1", calls=calls), [saved_trace(running.trace)]
        )
    assert point is not None, reason
    (entry,) = point["calls"]
    assert entry["state"] == "running" and entry["trace"]["id"] == running.trace.id
    assert [s["id"] for s in point["snapshots"]] == [f"s-{running.trace.id}"]

    calls = EpisodeCalls.continuing(pickle.loads(pickle.dumps(point)))
    completed: list[vf.Trace] = []
    async with agents(calls, completed, "user")["user"].interaction(task("x")):
        pass
    assert fake.restores[-1] == entry["trace"]
    assert [t.id for t in completed] == [running.trace.id]
    assert calls.calls[("user", 0)].finished


@pytest.mark.asyncio
async def test_an_interaction_that_diverges_or_leads_nowhere_stops_the_replay(
    monkeypatch,
):
    fake = Interactions(monkeypatch)
    for hook, reason in [
        ("on_diverged", "user call 0: segment 1 changed"),
        (
            "on_lost",
            "user call 0: its saved point led nowhere after its turns replayed",
        ),
    ]:
        calls = EpisodeCalls()
        async with agents(calls, [], "user")["user"].interaction(task("x")):
            callback = fake.hooks[-1][hook]
            callback("segment 1 changed") if hook == "on_diverged" else callback()
        assert calls.diverged == reason
        with pytest.raises(ReplayDiverged):
            calls.start("user", task("y"), None, interaction=True)


def test_a_single_saved_rollout_continues_the_first_call_of_its_seat():
    trace = new_trace("x")
    trace.agent.name = "solver"
    calls = EpisodeCalls.continuing(saved_trace(trace))
    assert calls.start("judge", task("y"), None) == (("judge", 0), None)
    key, saved = calls.start("solver", task("anything"), None)
    assert (
        key == ("solver", 0)
        and saved["state"] == "running"
        and saved["trace"]["id"] == trace.id
    )


@pytest.mark.asyncio
async def test_a_diverged_attempt_starts_over_and_keeps_its_retries():
    seen: list[bool] = []

    class FakeEnv:
        config = vf.EnvConfig()

        async def run_episode(self, task, ctx, *, episode_id, attempt, calls, **_):
            seen.append(bool(calls.memo))
            if calls.memo:
                calls.diverged = "a call 0 was asked for another task than at the save"
            episode = vf.Episode(
                id=episode_id,
                attempt=attempt,
                task=new_trace("x").task,
                traces=[new_trace("x")],
            )
            episode.ok = True
            return episode

    point = {
        "episode_point": 1,
        "calls": [
            {
                "seat": "a",
                "n": 0,
                "fingerprint": "f",
                "parent": None,
                "state": "running",
                "trace": {},
            }
        ],
    }
    slot = RunSlot(task("x"), restore=point)
    episode = await Env.run_slot(FakeEnv(), slot, ctx=None)
    assert seen == [True, False]
    assert episode.attempt == 1 and episode.ok


def in_box(trace: vf.Trace, box: str) -> vf.Trace:
    trace.agent.runtime = TypeAdapter(vf.RuntimeInfo).validate_python(
        {"type": "prime", "id": box}
    )
    return trace


def test_a_run_in_scoring_with_tool_server_vms_has_no_restore_point():
    """A judge's snapshot holds the box, not the solver's tool server VMs."""
    calls = EpisodeCalls()
    calls.start("solver", task("solve"), None)
    calls.start("judge", task("judge"), ("solver", 0), borrowed=True)
    vm = SimpleNamespace(tool_snapshots=lambda: {"ticker": {"id": "s-vm"}})
    calls.minted(
        ("solver", 0),
        SimpleNamespace(
            id="t-s", num_turns=3, agent=SimpleNamespace(runtime=None), checkpoints=[vm]
        ),
    )
    point, reason = episode_restore_point(SimpleNamespace(id="e1", calls=calls), [])
    assert point is None and "tool server VMs have no snapshot" in reason


def test_a_run_in_scoring_continues_from_the_box_its_judge_saved():
    """An agentic judge runs in the solver's box during the solver's scoring: the
    judge's snapshot of that box continues both, the solver by scoring again."""
    from verifiers.v1 import grading

    calls = EpisodeCalls()
    calls.start("solver", task("solve"), None)
    calls.start("judge", task("judge"), ("solver", 0), borrowed=True)
    solver = in_box(new_trace("solve"), "box-1")
    solver.stop("agent_completed")
    solver.timing.finalize.end = 1.0
    solver.is_timeout, solver.root_reply = True, "#### 4"
    judge = in_box(new_trace("judge"), "box-1")
    calls.minted(("solver", 0), solver)
    calls.minted(("judge", 0), judge)

    def solver_checkpoint() -> dict:
        point, reason = episode_restore_point(
            SimpleNamespace(id="e1", calls=calls), [saved_trace(judge)]
        )
        assert reason is None
        point = pickle.loads(pickle.dumps(point))
        # One box: both calls continue from the same snapshot.
        assert point["snapshots"] == [{"id": f"s-{judge.id}"}]
        (entry,) = [c for c in point["calls"] if c["seat"] == "solver"]
        (checkpoint,) = entry["trace"]["checkpoints"]
        assert checkpoint["snapshots"] == {"workspace": {"id": f"s-{judge.id}"}}
        return checkpoint["session"]

    session = solver_checkpoint()
    assert session["stage"] == "scoring" and session["box"] == "own"
    # What the rewind to the snapshot clears, the session gives back.
    assert session["finalized"] and session["stop"][0] == "agent_completed"
    assert session["timeout"] is True and session["root_reply"] == "#### 4"

    # Isolated scoring: the judge runs in the grading box, which its snapshot holds,
    # with the state that staging gave the graded copy.
    in_box(judge, "grading-box")
    staged = solver.model_copy(deep=True)
    staged.state.artifacts = {"/app/answer.txt": b"42"}
    grader = task("solve")
    grader.verifier_staged = True
    grading._grading[id(solver)] = (staged, grader, task("solve"))
    try:
        session = solver_checkpoint()
    finally:
        grading._grading.pop(id(solver))
    assert session["box"] == "grading" and session["grading_state"]["artifacts"]
    assert session["grading_task"] == {"verifier_staged": True}

    # A judge in a box of its own holds nothing of the solver's scoring.
    calls.calls[("judge", 0)].borrowed = False
    point, reason = episode_restore_point(
        SimpleNamespace(id="e1", calls=calls), [saved_trace(judge)]
    )
    assert point is None and "inside another run's scoring" in reason


@pytest.mark.asyncio
async def test_a_call_that_starts_over_runs_the_calls_of_its_scoring_fresh(monkeypatch):
    """The solver's restore led nowhere and it starts over in a new box: its judge's
    saved call belongs to the box it no longer continues, so the judge runs fresh."""
    calls = EpisodeCalls()
    calls.start("solver", task("solve"), None)
    calls.start("judge", task("judge solve"), ("solver", 0), borrowed=True)
    calls.start("helper", task("help"), ("judge", 0))
    for key, box in [(("solver", 0), "box-1"), (("judge", 0), "box-1")]:
        calls.minted(key, in_box(new_trace(key[0]), box))
    calls.minted(("helper", 0), in_box(new_trace("helper"), "box-2"))
    saved = [saved_trace(calls.calls[k].trace) for k in [("judge", 0), ("helper", 0)]]
    point, reason = episode_restore_point(SimpleNamespace(id="e1", calls=calls), saved)
    assert reason is None

    started: list[tuple[str, bool]] = []

    async def run(
        self,
        handle,
        task,
        *,
        on_trace=None,
        on_score=None,
        restore=None,
        on_retry=None,
        **_,
    ):
        started.append((self._name, restore is not None))
        if restore is not None and self._name == "solver":
            on_retry(False)  # its snapshot is gone: the solver starts over
        trace = new_trace(task.data.prompt_text)
        on_trace(trace)
        if on_score is not None:
            await on_score(trace, None)
        trace.ok = True
        return trace

    monkeypatch.setattr(Agent, "_run", run)
    calls = EpisodeCalls.continuing(pickle.loads(pickle.dumps(point)))
    await judged(agents(calls, [], "solver", "judge"))
    assert started == [("solver", True), ("judge", False)]
    assert calls.memo == {}


def finished_call(calls: EpisodeCalls, seat: str, prompt: str, parent=None):
    key, _ = calls.start(seat, task(prompt), parent)
    trace = new_trace(prompt)
    calls.minted(key, trace)
    calls.finished(key, trace)
    return key, trace


def test_a_replay_brings_back_nested_calls_at_any_depth_in_the_order_they_finished():
    calls = EpisodeCalls()
    calls.start("solver", task("solve"), None)
    # The helper (inside the judge's scoring) finishes before the judge.
    calls.start("judge", task("judge"), ("solver", 0), borrowed=True)
    finished_call(calls, "helper", "help", ("judge", 0))
    judge = new_trace("judge")
    calls.minted(("judge", 0), judge)
    calls.finished(("judge", 0), judge)
    solver = new_trace("solve")
    calls.minted(("solver", 0), solver)
    calls.finished(("solver", 0), solver)
    point, _ = episode_restore_point(SimpleNamespace(id="e1", calls=calls), [])

    calls = EpisodeCalls.continuing(pickle.loads(pickle.dumps(point)))
    key, saved = calls.start("solver", task("solve"), None)
    _, nested = calls.replay(key, saved, task("solve"))
    assert [t.task.data.prompt_text for t in nested] == ["help", "judge"]
    assert calls.memo == {} and calls.counts["helper"] == 1
    assert type(nested[0].state) is vf.State


@pytest.mark.asyncio
async def test_a_diverged_attempt_stops_its_calls_that_still_run():
    calls = EpisodeCalls()
    stopped = asyncio.Event()

    async def sibling():
        calls.start("b", task("y"), None)
        try:
            await asyncio.sleep(60)
        finally:
            stopped.set()

    running = asyncio.ensure_future(sibling())
    await asyncio.sleep(0)
    await calls.cancel_running()
    assert stopped.is_set() and running.cancelled()


def scoring_episode():
    """A solver in scoring whose judge runs in the solver's box, saved."""
    calls = EpisodeCalls()
    calls.start("solver", task("solve"), None)
    calls.start("judge", task("judge"), ("solver", 0), borrowed=True)
    solver = in_box(new_trace("solve"), "box-1")
    judge = in_box(new_trace("judge"), "box-1")
    calls.minted(("solver", 0), solver)
    calls.minted(("judge", 0), judge)
    point, _ = episode_restore_point(
        SimpleNamespace(id="e1", calls=calls), [saved_trace(judge)]
    )
    return point


def test_a_save_during_a_replay_keeps_the_saved_calls():
    """A save before the replay reaches a saved call, while the solver's box restores,
    or while the judge waits for its agent permit still holds both calls."""
    point = scoring_episode()
    calls = EpisodeCalls.continuing(point)

    def saved_again() -> None:
        again, reason = episode_restore_point(SimpleNamespace(id="e1", calls=calls), [])
        assert reason is None and again["snapshots"] == point["snapshots"]
        assert sorted((c["seat"], c["n"]) for c in again["calls"]) == [
            ("judge", 0),
            ("solver", 0),
        ]

    saved_again()
    key, saved = calls.start("solver", task("solve"), None)
    calls.minted(key, vf.Trace.model_validate(saved["trace"]))
    saved_again()
    calls.start("judge", task("judge"), ("solver", 0))
    saved_again()


def test_a_continued_call_whose_box_still_restores_keeps_its_saved_point():
    """Its trace is minted before its box restores, so a save then has no newer point
    of it: the episode keeps the one it continues from, until the call starts over."""
    point = scoring_episode()
    calls = EpisodeCalls.continuing(point)
    key, saved = calls.start("solver", task("solve"), None)
    calls.minted(key, vf.Trace.model_validate(saved["trace"]))
    judge, judged = calls.start("judge", task("judge"), ("solver", 0))
    calls.minted(judge, vf.Trace.model_validate(judged["trace"]))
    again, reason = episode_restore_point(SimpleNamespace(id="e1", calls=calls), [])
    assert reason is None and again["snapshots"] == point["snapshots"]

    # Once its judge finished, the box holds the verdict the saved point lacks.
    calls.finished(judge, calls.calls[judge].trace)
    again, _ = episode_restore_point(SimpleNamespace(id="e1", calls=calls), [])
    assert again is None

    # It starts over in a new box: no saved point of it holds anymore.
    calls.retry_nested(key, from_saved=False)
    again, reason = episode_restore_point(SimpleNamespace(id="e1", calls=calls), [])
    assert reason is None and again["snapshots"] == []
    assert [(c["seat"], c["state"]) for c in again["calls"]] == [("solver", "fresh")]


def test_a_call_of_its_scoring_that_only_replayed_keeps_the_saved_point():
    """The helper had finished at the save and replays; the judge waits for its
    permit: the solver did nothing since, and its point still holds."""
    calls = EpisodeCalls()
    calls.start("solver", task("solve"), None)
    finished_call(calls, "helper", "help", ("solver", 0))
    calls.start("judge", task("judge"), ("solver", 0), borrowed=True)
    solver = in_box(new_trace("solve"), "box-1")
    judge = in_box(new_trace("judge"), "box-1")
    calls.minted(("solver", 0), solver)
    calls.minted(("judge", 0), judge)
    point, _ = episode_restore_point(
        SimpleNamespace(id="e1", calls=calls), [saved_trace(judge)]
    )

    calls = EpisodeCalls.continuing(point)
    key, saved = calls.start("solver", task("solve"), None)
    calls.minted(key, vf.Trace.model_validate(saved["trace"]))
    helper, replayed = calls.start("helper", task("help"), ("solver", 0))
    calls.replay(helper, replayed, task("help"))
    calls.start("judge", task("judge"), ("solver", 0))
    again, reason = episode_restore_point(SimpleNamespace(id="e1", calls=calls), [])
    assert reason is None and again["snapshots"] == point["snapshots"]


def test_a_continued_call_that_made_turns_since_keeps_no_older_point():
    """The call went on past the point it continued from, and a later save took no
    point of it: the old point would rewind it, so the episode has none."""
    running = new_trace("x")
    calls = EpisodeCalls()
    calls.start("a", task("x"), None)
    calls.minted(("a", 0), running)
    point, _ = episode_restore_point(
        SimpleNamespace(id="e1", calls=calls), [saved_trace(running)]
    )
    calls = EpisodeCalls.continuing(point)
    key, saved = calls.start("a", task("x"), None)
    trace = vf.Trace.model_validate(saved["trace"])
    calls.minted(key, trace)
    assert episode_restore_point(SimpleNamespace(id="e1", calls=calls), [])[0]
    calls.calls[key].trace = SimpleNamespace(
        id=trace.id, num_turns=trace.num_turns + 1, agent=trace.agent, checkpoints=[]
    )
    again, _ = episode_restore_point(SimpleNamespace(id="e1", calls=calls), [])
    assert again is None


def test_a_call_in_a_box_the_env_lent_leaves_no_restore_point():
    """A replayed call does not touch the new box the env lends: the calls after it
    would run on a box without its work."""
    calls = EpisodeCalls()
    finished_call(calls, "a", "x")
    calls.calls[("a", 0)].borrowed = True
    calls.start("b", task("y"), None, borrowed=True)
    point, reason = episode_restore_point(SimpleNamespace(id="e1", calls=calls), [])
    assert point is None and reason == "a call 0: it runs in a box the env lent it"


def test_running_calls_in_one_box_have_no_restore_point():
    """Each judge snapshots the shared box at its own moment: no restore continues
    both from one box."""
    calls = EpisodeCalls()
    calls.start("solver", task("solve"), None)
    judges = []
    for prompt in ("judge a", "judge b"):
        key, _ = calls.start("judge", task(prompt), ("solver", 0), borrowed=True)
        judges.append(in_box(new_trace(prompt), "box-1"))
        calls.minted(key, judges[-1])
    calls.minted(("solver", 0), in_box(new_trace("solve"), "box-1"))
    point, reason = episode_restore_point(
        SimpleNamespace(id="e1", calls=calls), [saved_trace(j) for j in judges]
    )
    assert point is None and reason.endswith("they run in one box")


def test_a_saved_point_lost_in_a_borrowed_box_stops_the_replay():
    calls = EpisodeCalls.continuing(scoring_episode())
    calls.start("solver", task("solve"), None)
    key, _ = calls.start("judge", task("judge"), ("solver", 0))
    calls.lost(key)
    assert "led nowhere in a borrowed box" in calls.diverged
    with pytest.raises(ReplayDiverged):
        calls.start("judge", task("judge"), ("solver", 0))


def test_a_trace_the_caller_hands_over_is_logged_but_not_replayed():
    calls = EpisodeCalls.continuing(scoring_episode())
    key, saved = calls.start("solver", task("solve"), None, replay=False)
    assert key == ("solver", 0) and saved is None and ("solver", 0) not in calls.memo


def test_a_scoring_retry_offers_again_the_nested_calls_not_reached_or_replayed():
    calls = EpisodeCalls()
    calls.start("solver", task("solve"), None)
    finished_call(calls, "helper", "help", ("solver", 0))
    calls.start("judge", task("judge"), ("solver", 0), borrowed=True)
    solver = in_box(new_trace("solve"), "box-1")
    judge = in_box(new_trace("judge"), "box-1")
    calls.minted(("solver", 0), solver)
    calls.minted(("judge", 0), judge)
    point, _ = episode_restore_point(
        SimpleNamespace(id="e1", calls=calls), [saved_trace(judge)]
    )

    calls = EpisodeCalls.continuing(point)
    calls.start("solver", task("solve"), None)
    # The scoring replays the finished helper, fails before the judge starts, and
    # retries from the saved snapshot: both are offered again.
    key, saved = calls.start("helper", task("help"), ("solver", 0))
    calls.replay(key, saved, task("help"))
    calls.retry_nested(("solver", 0), from_saved=True)
    assert sorted(calls.memo) == [("helper", 0), ("judge", 0)]


def test_a_grading_retry_offers_the_nested_saved_calls_again():
    calls = EpisodeCalls.continuing(scoring_episode())
    seats = agents(calls, [], "solver", "judge")
    calls.start("solver", task("solve"), None)

    async def judge(solution, runtime):
        pass

    score = seats["solver"]._scoring_callback(judge, ("solver", 0))
    key, saved = calls.start("judge", task("judge"), ("solver", 0))
    assert saved is not None and key not in calls.memo
    score.retry_saved()
    assert calls.memo[key] == saved


def test_a_call_that_runs_fresh_keeps_its_key_for_later_calls_of_its_seat():
    """Call 0 had not started its trace at the save, call 1 had: call 0 is saved as
    fresh. On replay, call 0 runs fresh under its own key and call 1 still finds its
    saved point."""
    calls = EpisodeCalls()
    calls.start("a", task("x"), None)
    calls.start("a", task("y"), None)
    point, reason = episode_restore_point(SimpleNamespace(id="e1", calls=calls), [])
    assert reason is None
    assert [(c["n"], c["state"]) for c in point["calls"]] == [
        (0, "fresh"),
        (1, "fresh"),
    ]
    later = {**point["calls"][1], "state": "running", "trace": {}}
    calls = EpisodeCalls.continuing({**point, "calls": [point["calls"][0], later]})
    assert calls.start("a", task("x"), None) == (("a", 0), None)
    assert calls.start("a", task("y"), None) == (("a", 1), later)

    calls = EpisodeCalls.continuing(point)
    with pytest.raises(ReplayDiverged):
        calls.start("a", task("y"), None)

    # Once it made a turn, a call without a saved trace leaves no restore point.
    calls = EpisodeCalls()
    calls.start("a", task("x"), None)
    calls.minted(("a", 0), SimpleNamespace(id="t-a", num_turns=2))
    point, reason = episode_restore_point(SimpleNamespace(id="e1", calls=calls), [])
    assert point is None and reason == "a call 0: it took no memory snapshot"


def test_a_scoring_retry_offers_a_fresh_nested_call_its_key_again():
    """Judge 0 had not started its trace at the save, judge 1 had. After a retry from
    the saved snapshot, judge 0 still runs fresh under its own key."""
    point = scoring_episode()
    judge = next(c for c in point["calls"] if c["seat"] == "judge")
    fresh = {**judge, "fingerprint": fingerprint(task("first")), "state": "fresh"}
    point = {**point, "calls": [*point["calls"], fresh]}
    judge["n"] = 1
    calls = EpisodeCalls.continuing(point)
    calls.start("solver", task("solve"), None)
    for _ in range(2):
        assert calls.start("judge", task("first"), ("solver", 0)) == (
            ("judge", 0),
            None,
        )
        assert calls.start("judge", task("judge"), ("solver", 0))[0] == ("judge", 1)
        calls.retry_nested(("solver", 0), from_saved=True)


def test_a_saved_call_of_another_calls_scoring_keeps_its_key():
    """Solver 0's scoring retries and rewinds the judge counter. Meanwhile solver 1's
    judge starts: it skips the key of solver 0's saved judge, which still takes it."""
    calls = EpisodeCalls.continuing(scoring_episode())
    calls.start("solver", task("solve"), None)
    calls.start("judge", task("judge"), ("solver", 0))
    calls.retry_nested(("solver", 0), from_saved=True)
    other, saved = calls.start("judge", task("other"), ("solver", 1))
    assert other == ("judge", 1) and saved is None
    key, saved = calls.start("judge", task("judge"), ("solver", 0))
    assert key == ("judge", 0) and saved is not None
    assert calls.start("judge", task("next"), None)[0] == ("judge", 2)


def test_a_saved_call_continues_only_a_call_of_its_kind():
    calls = EpisodeCalls()
    key, _ = calls.start("user", task("x"), None, interaction=True)
    calls.minted(key, new_trace("x"))
    point, reason = episode_restore_point(
        SimpleNamespace(id="e1", calls=calls), [saved_trace(calls.calls[key].trace)]
    )
    assert point is not None, reason
    calls = EpisodeCalls.continuing(point)
    with pytest.raises(ReplayDiverged, match="is a run, unlike at the save"):
        calls.start("user", task("x"), None)


def test_a_divergence_keeps_its_reason_over_a_later_lost_point():
    calls = EpisodeCalls()
    calls.diverge("user call 0: interaction segment 1 got another user message")
    calls.lost(("user", 0), "after its turns replayed")
    assert (
        calls.diverged == "user call 0: interaction segment 1 got another user message"
    )
