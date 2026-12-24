"""A paired memory restore continues a registered workspace process on its PTY."""

import asyncio

import pytest
from conftest import _eval_config
from test_rollout_checkpoint import saved_rollout

from verifiers.v1.clients import ModelContext
from verifiers.v1.env import RunSlot
from verifiers.v1.restore import restore_entry
from verifiers.v1.runtimes import PrimeBackend, Snapshot
from verifiers.v1.utils.loaders import load_environment


@pytest.mark.prime
@pytest.mark.usefixtures("live_ctx")
async def test_process_pty_survives_paired_restore(taken, models):
    """The traced child retains its counter and receives a resize after restore."""
    models.scripts["scripted"] = [("say", "after")]
    models.hold("scripted", 1)
    config = _eval_config(
        "echo",
        taskset_overrides={"phrases": ["after"]},
        harness="pty-restore",
        runtime={"type": "prime", "idle_timeout": 300},
        env={"retries": {}, "agent": {"retries": {}}},
        model="scripted",
        client={"api_key_var": "", **models.client},
    )
    ctx = ModelContext(
        model=config.model, client=config.client, sampling=config.sampling
    )
    async with asyncio.timeout(420):
        slot, point = await saved_rollout(
            config, ctx, ready=lambda _: models.arrived["scripted", 1].is_set()
        )
        models.release()
        pair = restore_entry(point)["snapshots"]
        snapshots = [Snapshot.model_validate(s) for s in pair.values()]
        try:
            assert set(pair) == {"workspace", "harness"}
            assert set(taken) == {s.id for s in snapshots}
            second = load_environment(config.env)
            (task,) = list(second.taskset)
            async with second.serving():
                fork = RunSlot(task, id=slot.id, restore=point)
                (trace,) = (await second.run_slot(fork, ctx)).traces
            assert trace.ok and not trace.is_timeout, trace.errors
            assert trace.has_restored and trace.attempt == 2
            assert trace.agent.runtime.checkpoint == pair["workspace"]["id"]
            assert trace.agent.harness_runtime.checkpoint == pair["harness"]["id"]
            assert trace.num_turns == 1 and trace.reward == 1.0
        finally:
            await PrimeBackend.discard(snapshots)
