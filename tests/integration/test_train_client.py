"""Response hooks under the train client, whose responses carry the turn's token ids and MoE
routing: a response stop ends the run with the stopped turn's routing on the trace, and a
rewriting `@intercept` replaces the reply. The engine is scripted, so no GPU is needed."""

import shutil

import numpy as np
import pytest

from verifiers.v1.runtimes.backends.docker import cli


async def _require_docker() -> None:
    if shutil.which("docker") is None or (await cli("docker", "info")).exit_code:
        pytest.skip("Docker CLI or daemon unavailable")


async def test_response_stop_keeps_routing(run, scripted_engine):
    await _require_docker()
    stop = {"fn": "counter_tool:any_response"}
    (episode,) = await run(
        "counter-tool",
        harness="null",
        runtime={"type": "docker"},
        client=scripted_engine,
        taskset_overrides={"task": {"stops": {"any_response": stop}}},
    )
    (trace,) = episode.traces
    assert trace.ok and trace.stop_condition == "any_response", [
        e.message for e in trace.errors
    ]
    branch = trace.branches[-1]
    assert branch.routed_experts is not None
    # The engine fills row `i` with `i % 251`; the final position, which no forward pass
    # follows, repeats the row before it.
    expected = np.arange(len(branch.token_ids)) % 251
    expected[-1] = expected[-2]
    assert (branch.routed_experts[:, 0, 0] == expected).all()


async def test_rewriting_intercept(run, scripted_engine):
    await _require_docker()
    (episode,) = await run(
        "interception",
        harness="null",
        runtime={"type": "docker"},
        client=scripted_engine,
    )
    (trace,) = episode.traces
    assert trace.ok, [e.message for e in trace.errors]
    assert [r.handler for r in trace.response_rewrites] == ["deterministic_guard"]
