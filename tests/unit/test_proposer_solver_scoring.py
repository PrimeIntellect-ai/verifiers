import pytest
from proposer_solver.taskset import (
    ProposerSolverEnv,
    ProposerSolverEnvConfig,
    SolveData,
    SolveTask,
)

import verifiers.v1 as vf


def _trace(task: vf.Task, role: str, reply: str) -> vf.Trace:
    return vf.Trace(
        task=vf.TraceTask.from_task(task),
        agent=vf.AgentInfo(name=role, config=vf.AgentConfig()),
        root_reply=reply,
        ok=True,
    )


@pytest.mark.parametrize(
    "reply,answer,expected",
    [
        ("2", "2", True),
        ("I subtracted 3.\n  -1,234  \n", "-1234", True),
        ("+2", "2", True),
        ("-2", "2", False),
        ("1.2", "2", False),
        ("1/2", "2", False),
        ("1 / 2", "2", False),
        ("1e2", "2", False),
        ("12,34", "1234", False),
        ("I considered 2.\nNo answer", "2", False),
        ("", "2", False),
    ],
)
async def test_solver_requires_a_complete_final_integer(reply, answer, expected):
    task = SolveTask(SolveData(prompt="Solve", answer=answer))
    trace = _trace(task, "solver", reply)
    await task.score(trace)
    assert trace.reward == float(expected)
    assert task.passed(trace) is expected


@pytest.mark.parametrize(
    "replies,solve_rate,learnability",
    [
        (["1.2", "1/2", "7", "11"], 0.0, 0.0),
        (["2", "2", "7", "11"], 0.5, 1.0),
    ],
)
async def test_proposer_reward_counts_only_correct_integers(
    replies, solve_rate, learnability
):
    env = ProposerSolverEnv(
        ProposerSolverEnvConfig(taskset=vf.TasksetConfig(id="proposer-solver"))
    )
    seed = next(iter(env.taskset))
    proposer = _trace(seed, "proposer", '{"problem": "1 + 1?", "answer": 2}')
    task = SolveTask.from_trace(proposer)
    solvers = [_trace(task, "solver", reply) for reply in replies]
    for trace in solvers:
        await task.score(trace)

    episode = vf.Episode(task=proposer.task, traces=[proposer, *solvers])
    await env.finalize(seed, episode)
    assert proposer.metrics["solve_rate"] == solve_rate
    assert proposer.reward == learnability
