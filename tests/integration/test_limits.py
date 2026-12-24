"""The seat's caps stop a rollout that would run on: the counter task wants three tool
turns (counter-tool), and each cap ends it after the first with its own stop
condition. The turn cap also runs across the harness x runtime grid, since each program
handles a refused request in its own way."""

import pytest
from grid import grid

CAPS = [
    pytest.param({"max_turns": 1}, "max_turns", id="max-turns"),
    pytest.param({"max_input_tokens": 1}, "max_input_tokens", id="max-input-tokens"),
    pytest.param({"max_output_tokens": 1}, "max_output_tokens", id="max-output-tokens"),
    pytest.param({"max_total_tokens": 1}, "max_total_tokens", id="max-total-tokens"),
]


@pytest.mark.parametrize("cap,stop_condition", CAPS)
async def test_cap(run, cap, stop_condition):
    (episode,) = await run(
        "counter-tool",
        harness="null",
        runtime={"type": "prime"},
        env={"agent": cap},
    )
    (trace,) = episode.traces
    assert trace.num_branches == 1
    assert trace.stop_condition == stop_condition
    assert trace.is_truncated
    assert trace.num_turns == 1


@pytest.mark.prime
@pytest.mark.mini_swe_agent
async def test_mini_swe_agent_stops_before_timeout_on_token_cap(run, scripted_model):
    # The harness VM rejects retries locally, so the evaluator cannot count them.
    (episode,) = await run(
        "echo",
        harness="mini-swe-agent",
        runtime={"type": "prime"},
        client=scripted_model,
        env={"agent": {"max_output_tokens": 1}},
        rollout_timeout=30,
    )
    (trace,) = episode.traces
    assert trace.ok and trace.stop_condition == "max_output_tokens", trace.errors
    assert trace.num_turns == 1 and not trace.is_timeout


async def test_rollout_timeout(run):
    (episode,) = await run(
        "counter-tool",
        harness="null",
        runtime={"type": "prime"},
        rollout_timeout=1,
    )
    (trace,) = episode.traces
    assert trace.is_timeout
    assert trace.stop_condition == "agent_timeout"


@pytest.mark.parametrize(
    "skip", [{}, {"truncated": 0.0}, {"truncated": -1.0}], ids=["scored", "0", "-1"]
)
async def test_skip_scoring_on_truncated(run, skip):
    (episode,) = await run(
        "counter-tool",
        harness="null",
        runtime={"type": "prime"},
        taskset_overrides={"task": {"constant_reward": True}},
        env={"agent": {"max_turns": 1, "scoring": {"skip": skip}}},
    )
    (trace,) = episode.traces
    assert trace.is_truncated and trace.ok
    if skip:
        assert trace.reward == skip["truncated"]
        assert set(trace.rewards) == {"truncated"}
        assert trace.info["scoring_skipped"] == "truncated"
    else:
        assert trace.reward == 1
        assert "scoring_skipped" not in trace.info


@pytest.mark.parametrize(
    "skip,reward",
    [
        ({"max_turns": -1.0}, -1.0),
        ({"max_turns": -1.0, "truncated": 0.0}, -1.0),
        ({"max_turn_tokens": -1.0}, 1.0),
    ],
    ids=["limit", "limit-over-truncated", "other-limit"],
)
async def test_skip_scoring_on_limit(run, skip, reward):
    (episode,) = await run(
        "counter-tool",
        harness="null",
        runtime={"type": "prime"},
        taskset_overrides={"task": {"constant_reward": True}},
        env={"agent": {"max_turns": 1, "scoring": {"skip": skip}}},
    )
    (trace,) = episode.traces
    assert trace.stop_condition == "max_turns" and trace.ok
    assert trace.reward == reward
    if reward == 1.0:
        assert "scoring_skipped" not in trace.info
    else:
        assert set(trace.rewards) == {"max_turns"}
        assert trace.info["scoring_skipped"] == "max_turns"


@pytest.mark.parametrize(
    "skip", [{}, {"timeout": 0.0}, {"timeout": -1.0}], ids=["scored", "0", "-1"]
)
async def test_skip_scoring_on_timeout(run, skip):
    (episode,) = await run(
        "counter-tool",
        harness="null",
        runtime={"type": "prime"},
        rollout_timeout=1,
        taskset_overrides={"task": {"constant_reward": True}},
        env={"agent": {"scoring": {"skip": skip}}},
    )
    (trace,) = episode.traces
    assert trace.is_timeout and trace.ok
    if skip:
        assert trace.reward == skip["timeout"]
        assert set(trace.rewards) == {"timeout"}
        assert trace.info["scoring_skipped"] == "timeout"
    else:
        assert trace.reward == 1


@pytest.mark.parametrize("harness,harness_runtime", grid(needs=("mcp",)), indirect=True)
async def test_max_turns(run, harness, harness_runtime):
    (episode,) = await run(
        "counter-tool",
        harness=harness,
        runtime=harness_runtime,
        max_turns=1,
        max_tokens=8192,
    )
    (trace,) = episode.traces
    assert trace.num_branches == 1
    assert trace.stop_condition == "max_turns", [e.message for e in trace.errors]
    assert trace.num_turns == 1


@pytest.mark.parametrize(
    "skip", [False, True, -1.0], ids=["scored", "skipped", "skipped-reward"]
)
async def test_skip_scoring_on_stop(run, scripted_model, skip):
    import shutil

    from verifiers.v1.runtimes.backends.docker import cli

    if shutil.which("docker") is None or (await cli("docker", "info")).exit_code:
        pytest.skip("Docker CLI or daemon unavailable")
    stop = {"fn": "counter_tool:any_response", "skip_scoring": skip}
    (episode,) = await run(
        "counter-tool",
        harness="null",
        runtime={"type": "docker"},
        client=scripted_model,
        taskset_overrides={
            "task": {"constant_reward": True, "stops": {"any_response": stop}}
        },
    )
    (trace,) = episode.traces
    assert trace.stop_condition == "any_response" and trace.ok
    if not isinstance(skip, bool):
        assert trace.reward == -1 and set(trace.rewards) == {"any_response"}
        assert trace.info["scoring_skipped"] == "any_response"
    elif skip:
        assert trace.reward == 0 and trace.rewards == {}
        assert trace.info["scoring_skipped"] == "any_response"
    else:
        assert trace.reward == 1
        assert "scoring_skipped" not in trace.info
