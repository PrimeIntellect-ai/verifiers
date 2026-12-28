"""`Task` hooks: config-plugged functions merge with decorated ones, and scoring can be deferred."""

from types import SimpleNamespace

import pytest

import verifiers.v1 as vf
from verifiers.v1.configs.scoring import ScoringConfig
from verifiers.v1.graph import MessageNode
from verifiers.v1.rollout import Rollout
from verifiers.v1.types import AssistantMessage, UserMessage

PLUGGED_FNS_PY = """
from __future__ import annotations

import verifiers.v1 as vf
from verifiers.v1 import Request, Response, Trace


async def reply_length(trace) -> float:
    return float(len(trace.last_reply or ""))


async def exact_match(task, trace) -> float:
    return float(task.answer in (trace.last_reply or ""))


async def marker(trace) -> float:
    return 0.125


async def two_turns(trace: Trace) -> bool:
    return trace.num_turns >= 2


def tag_request(request: vf.Request) -> vf.Request | None:
    last = request.messages[-1]
    if isinstance(last, vf.UserMessage) and isinstance(last.content, str):
        updated = last.model_copy(update={"content": f"{last.content}:plugged"})
        return request.model_copy(update={"messages": [*request.messages[:-1], updated]})
    return None


async def block_response(response: Response, trace: Trace) -> Response | None:
    if response.message.content == "secret":
        return response.model_copy(
            update={"message": vf.AssistantMessage(content="blocked")}
        )
    return None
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

    @vf.intercept(priority=5)
    def prefix_request(self, request: vf.Request) -> vf.Request | None:
        last = request.messages[-1]
        if isinstance(last, vf.UserMessage) and isinstance(last.content, str):
            updated = last.model_copy(update={"content": f"orig:{last.content}"})
            return request.model_copy(
                update={"messages": [*request.messages[:-1], updated]}
            )
        return None

    @vf.intercept
    def suffix_request(self, request: vf.Request) -> vf.Request | None:
        last = request.messages[-1]
        if isinstance(last, vf.UserMessage) and isinstance(last.content, str):
            updated = last.model_copy(update={"content": f"{last.content}:suffix"})
            return request.model_copy(
                update={"messages": [*request.messages[:-1], updated]}
            )
        return None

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


async def test_plugged_interceptors_merge_override_and_wire_into_rollout(
    tmp_path,
) -> None:
    from verifiers.v1.harnesses.null import NullHarness, NullHarnessConfig
    from verifiers.v1.rollout import RolloutTimeouts
    from verifiers.v1.session import RolloutLimits

    fns = tmp_path / "fns.py"
    fns.write_text(PLUGGED_FNS_PY)
    config = vf.TaskConfig(
        interceptors={
            "prefix_request": vf.DecoratedFunctionConfig(
                fn=f"{fns}:tag_request", priority=1
            ),
            "suffix_request": vf.DecoratedFunctionConfig(priority=10),
            "guard": vf.DecoratedFunctionConfig(fn=f"{fns}:block_response"),
        }
    )
    task = HookTask(HookData(idx=0, prompt="abc"), config)
    agent_config = vf.AgentConfig(runtime=vf.SubprocessConfig())
    route = vf.ModelRoute(
        vf.ModelContext(
            client=vf.EvalClientConfig(),
            model="test-model",
            sampling=vf.SamplingConfig(),
        )
    )
    rollout = Rollout(
        task=task,
        agent_config=agent_config,
        harness=NullHarness(NullHarnessConfig(id="null")),
        route=route,
        runtime_config=agent_config.runtime,
        timeouts=RolloutTimeouts(),
        limits=RolloutLimits(),
    )

    assert [fn.__name__ for fn in rollout._session.request_interceptors] == [
        "suffix_request",
        "prefix_request",
    ]
    assert [fn.__name__ for fn in rollout._session.response_interceptors] == ["guard"]

    rewritten_req, req_records, req_stopped = await rollout._session.rewrite_request(
        vf.Request(messages=[UserMessage(content="hi")])
    )
    assert req_stopped is None
    assert rewritten_req.messages[-1].content == "hi:suffix:plugged"
    assert [r.handler for _, r in req_records] == ["suffix_request", "prefix_request"]

    (
        rewritten_resp,
        resp_records,
        resp_stopped,
    ) = await rollout._session.rewrite_response(
        vf.Response(
            id="resp_1",
            created=0,
            model="test-model",
            finish_reason="stop",
            message=AssistantMessage(content="secret"),
        )
    )
    assert resp_stopped is None
    assert rewritten_resp.message.content == "blocked"
    assert [r.handler for r in resp_records] == ["guard"]

    # a fn-less entry must name an existing decorated @vf.intercept method
    missing = vf.TaskConfig(interceptors={"nope": vf.DecoratedFunctionConfig()})
    with pytest.raises(ValueError, match="no @vf.intercept method named 'nope'"):
        HookTask(HookData(idx=0, prompt="abc"), missing).hooks("intercept")

    # a Trace-only hook is valid for @vf.stop, not for @vf.intercept
    bad_boundary = vf.TaskConfig(
        interceptors={"bad": vf.DecoratedFunctionConfig(fn=f"{fns}:two_turns")}
    )
    with pytest.raises(TypeError, match="Request or Response"):
        Rollout(
            task=HookTask(HookData(idx=0, prompt="abc"), bad_boundary),
            agent_config=agent_config,
            harness=NullHarness(NullHarnessConfig(id="null")),
            route=route,
            runtime_config=agent_config.runtime,
            timeouts=RolloutTimeouts(),
            limits=RolloutLimits(),
        )


async def test_env_level_interceptors_and_stops_apply_to_all_agents(
    tmp_path,
) -> None:
    from verifiers.v1.harnesses.null import NullHarnessConfig

    fns = tmp_path / "fns.py"
    fns.write_text(PLUGGED_FNS_PY)

    class MonitoredEnvConfig(vf.EnvConfig):
        solver: vf.AgentConfig = vf.AgentConfig(
            harness=NullHarnessConfig(id="null"),
            runtime=vf.SubprocessConfig(),
        )
        helper: vf.AgentConfig = vf.AgentConfig(
            harness=NullHarnessConfig(id="null"),
            runtime=vf.SubprocessConfig(),
        )

    class MonitoredEnv(vf.Env[MonitoredEnvConfig]):
        @vf.intercept(priority=2)
        def env_prefix(self, request: vf.Request) -> vf.Request | None:
            last = request.messages[-1]
            if isinstance(last, vf.UserMessage) and isinstance(last.content, str):
                updated = last.model_copy(update={"content": f"env:{last.content}"})
                return request.model_copy(
                    update={"messages": [*request.messages[:-1], updated]}
                )
            return None

        @vf.stop(skip_scoring=True)
        def env_stop(self, trace: vf.Trace) -> bool:
            return trace.num_turns >= 3

        async def run(self, task: vf.Task, agents: vf.Agents) -> None:
            pass

    cfg = MonitoredEnvConfig(
        taskset=vf.TasksetConfig(id="gsm8k"),
        interceptors={
            "env_prefix": vf.DecoratedFunctionConfig(priority=20),
            "prefix_request": vf.DecoratedFunctionConfig(
                fn=f"{fns}:tag_request", priority=1
            ),
            "guard": vf.DecoratedFunctionConfig(fn=f"{fns}:block_response"),
        },
        stops={
            "single_turn": vf.StopFunctionConfig(
                fn=f"{fns}:two_turns", skip_scoring=-0.5
            ),
            "env_stop": vf.StopFunctionConfig(skip_scoring=False),
        },
    )
    env = MonitoredEnv(cfg)
    ctx = vf.ModelContext(
        client=vf.EvalClientConfig(),
        model="test-model",
        sampling=vf.SamplingConfig(),
    )
    agents = env._episode_agents(ctx, [], None, None)

    # Env hooks flow to every role, including on an env-minted plain Task.
    plain_task = vf.Task(vf.TaskData(idx=0, prompt="hi"))
    helper_params = agents.helper._rollout_params(
        plain_task, None, {}, vf.ModelRoute(ctx)
    )
    helper_rollout = Rollout(task=plain_task, **helper_params)
    assert [fn.__name__ for fn in helper_rollout._session.request_interceptors] == [
        "env_prefix",
        "prefix_request",
    ]
    assert [fn.__name__ for fn in helper_rollout._session.response_interceptors] == [
        "guard"
    ]
    assert [fn.__name__ for fn in helper_rollout._session.trace_stops] == [
        "env_stop",
        "single_turn",
    ]
    assert helper_rollout._skip_scoring_stops == {"single_turn": -0.5}

    # On a task with its own hooks, env hooks merge and win on name clash.
    task = HookTask(HookData(idx=0, prompt="hi"))
    solver_params = agents.solver._rollout_params(task, None, {}, vf.ModelRoute(ctx))
    solver_rollout = Rollout(task=task, **solver_params)
    assert [fn.__name__ for fn in solver_rollout._session.request_interceptors] == [
        "env_prefix",
        "prefix_request",
        "suffix_request",
    ]
    rewritten, records, stopped = await solver_rollout._session.rewrite_request(
        vf.Request(messages=[UserMessage(content="hi")])
    )
    assert stopped is None
    assert rewritten.messages[-1].content == "env:hi:plugged:suffix"
    assert [r.handler for _, r in records] == [
        "env_prefix",
        "prefix_request",
        "suffix_request",
    ]
    # Env `single_turn` overrides HookTask's `single_turn` (and carries skip_scoring=-0.5).
    assert solver_rollout._skip_scoring_stops == {
        "no_reply": None,
        "single_turn": -0.5,
    }

    # SharedEnvConfig propagates env-level interceptors and stops through merge_defaults.
    shared = vf.SharedEnvConfig(
        interceptors={"guard": vf.DecoratedFunctionConfig(fn=f"{fns}:block_response")},
        stops={"limit": vf.StopFunctionConfig(fn=f"{fns}:two_turns")},
    )
    merged = vf.merge_defaults(shared, {"taskset": {"id": "gsm8k"}})
    assert merged["interceptors"] == {
        "guard": {"fn": f"{fns}:block_response", "priority": None}
    }
    assert merged["stops"] == {
        "limit": {"fn": f"{fns}:two_turns", "priority": None, "skip_scoring": None}
    }

    # Invalid env-level interceptor boundary fails at Env construction.
    with pytest.raises(TypeError, match="Request or Response"):
        MonitoredEnv(
            MonitoredEnvConfig(
                taskset=vf.TasksetConfig(id="gsm8k"),
                interceptors={"bad": vf.DecoratedFunctionConfig(fn=f"{fns}:two_turns")},
            )
        )

    # A fn-less env entry must match an @vf.intercept / @vf.stop on the Env.
    with pytest.raises(
        ValueError, match="env has no @vf.intercept method named 'nope'"
    ):
        MonitoredEnv(
            MonitoredEnvConfig(
                taskset=vf.TasksetConfig(id="gsm8k"),
                interceptors={"nope": vf.DecoratedFunctionConfig()},
            )
        )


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
