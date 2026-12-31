"""Unit tests for BestOfNEnv.finalize() sibling ranking."""

import verifiers.v1 as vf
from verifiers.v1.envs.best_of_n.env import BestOfNEnv
from verifiers.v1.utils.loaders import resolve_env_config


def make_env(**overrides) -> BestOfNEnv:
    data = {
        "id": "best-of-n",
        "n": 3,
        "taskset": {"id": "reverse-text"},
        "agent": {"harness": {"id": "null"}},
        **overrides,
    }
    return BestOfNEnv(resolve_env_config(data))


def make_episode(traces: list[vf.Trace]) -> vf.Episode:
    return vf.Episode(
        task=vf.TraceTask(type="Task", data=vf.TaskData(prompt="go")),
        traces=traces,
    )


async def test_finalize_ignores_crashed_sibling_against_negative_rewards(make_trace):
    env = make_env(threshold=0.0)
    scored_high = make_trace()
    scored_high.ok = True
    scored_high.record_reward("score", -0.5)

    scored_low = make_trace()
    scored_low.ok = True
    scored_low.record_reward("score", -1.0)

    crashed = make_trace()
    crashed.ok = False  # never scored; reward defaults to 0.0

    traces = [scored_high, scored_low, crashed]
    await env.finalize(vf.Task(vf.TaskData(prompt="go")), make_episode(traces))

    assert [t.metrics["best"] for t in traces] == [1.0, 0.0, 0.0]
    assert [t.metrics["pass_at_n"] for t in traces] == [0.0, 0.0, 0.0]


async def test_finalize_does_not_mark_crashed_sibling_best_on_zero_tie(make_trace):
    env = make_env(threshold=0.0)
    scored_zero = make_trace()
    scored_zero.ok = True
    scored_zero.record_reward("score", 0.0)

    crashed = make_trace()
    crashed.ok = False

    traces = [scored_zero, crashed]
    await env.finalize(vf.Task(vf.TaskData(prompt="go")), make_episode(traces))

    assert [t.metrics["best"] for t in traces] == [1.0, 0.0]
    assert [t.metrics["pass_at_n"] for t in traces] == [1.0, 1.0]


async def test_finalize_all_crashed_records_zeros(make_trace):
    env = make_env(threshold=0.0)
    crashed_a = make_trace()
    crashed_a.ok = False
    crashed_b = make_trace()
    crashed_b.ok = False

    traces = [crashed_a, crashed_b]
    await env.finalize(vf.Task(vf.TaskData(prompt="go")), make_episode(traces))

    assert [t.metrics["best"] for t in traces] == [0.0, 0.0]
    assert [t.metrics["pass_at_n"] for t in traces] == [0.0, 0.0]
