"""The `vf-run` entrypoint: run a taskset's episodes in-process and save their traces.

Prints one summary line and exits non-zero when any episode is not ok, so CI can call
it directly. For full evaluations, use prime-rl's `uv run eval`.
"""

import asyncio
import os
import sys
from pathlib import Path
from typing import Literal, overload

from pydantic_config import cli

from verifiers.v1.cli.output import output_path, save_config, write_config
from verifiers.v1.cli.resolve import (
    extract_id,
    narrow_config,
    plugin_errors,
    references_config_file,
    with_positional_taskset,
)
from verifiers.v1.clients import ModelContext
from verifiers.v1.configs.cli.run import RunnerConfig
from verifiers.v1.episode import Episode
from verifiers.v1.trace import EvalRunInfo
from verifiers.v1.utils.concurrency import gather_owned
from verifiers.v1.utils.interrupt import preparing_taskset, run_interruptible
from verifiers.v1.utils.loaders import load_environment
from verifiers.v1.utils.logging import get_logger, setup_logging
from verifiers.v1.utils.trace_store import TRACES_FILE, append_episode

logger = get_logger(__name__)

USAGE = "usage: uv run vf-run [<taskset-id>] [--env.id <id>] [-m <model>] [-n <tasks>] [-r <rollouts>] [options] [@ file.toml]"


def ensure_fresh(out: Path) -> None:
    """Refuse a run directory that already holds episodes: a new run would truncate them."""
    traces_file = out / TRACES_FILE
    if traces_file.exists() and traces_file.stat().st_size > 0:
        raise FileExistsError(
            f"{out} already contains results - pick another --run.dir"
        )


@overload
async def run_episodes(
    config: RunnerConfig, *, collect: Literal[True] = True
) -> list[Episode]: ...


@overload
async def run_episodes(
    config: RunnerConfig, *, collect: Literal[False]
) -> tuple[int, int, float]: ...


async def run_episodes(
    config: RunnerConfig, *, collect: bool = True
) -> list[Episode] | tuple[int, int, float]:
    """Run `num_rollouts` episodes per selected task and append each to `traces.jsonl`
    as it completes. With `collect=False`, stream-aggregate `(ok, episodes, mean_reward)`
    and drop each finished episode immediately instead of keeping them all in memory."""
    with preparing_taskset():
        env = load_environment(config.env)
        taskset = env.taskset.select(config.select)
    if not taskset.bounded:
        raise ValueError(
            f"{type(taskset).__name__} is infinite - bound the run with -n"
        )
    out = output_path(config)
    ensure_fresh(out)
    save_config(config, out, "run.json")
    ctx = ModelContext(
        client=config.client, model=config.model, sampling=config.sampling
    )
    semaphore = (
        asyncio.Semaphore(config.max_concurrent) if config.max_concurrent else None
    )
    write_lock = asyncio.Lock()
    ok = episodes = traces = 0
    reward_sum = 0.0

    async def on_complete(episode: Episode) -> None:
        nonlocal ok, episodes, traces, reward_sum
        episode.record_run(EvalRunInfo(id=config.run.id, name=config.run.name))
        await append_episode(out, episode, write_lock)
        episodes += 1
        ok += int(episode.ok)
        traces += len(episode.traces)
        reward_sum += sum(trace.reward for trace in episode.traces)

    async def run_one(slot) -> Episode | None:
        episode = await env.run_slot(slot, ctx, semaphore, on_complete)
        if collect:
            return episode
        slot.episode = None
        slot.traces.clear()
        return None

    def slots():
        for task in taskset:
            yield from env.slots(task, config.num_rollouts)

    def rollouts():
        pending = slots()
        while True:
            # Keep the synchronous interrupt scope out of create_task and the
            # handoff to gather_owned. A generator keeps its context across yield.
            with preparing_taskset():
                slot = next(pending, None)
            if slot is None:
                return
            yield run_one(slot)

    # Allow one window of writes alongside the active episodes. An episode
    # retry releases its permit during backoff. Keep admitting work in that
    # case so sleeping retries cannot stall the whole run.
    retries = config.env.retries
    window = None
    if config.max_concurrent and not (
        retries.max_retries or any(rule.max_retries for rule in retries.rules)
    ):
        window = 2 * config.max_concurrent
    async with env.serving():
        results = await gather_owned(rollouts(), max_pending=window, collect=collect)
    if collect:
        return [episode for episode in results if episode is not None]
    return ok, episodes, reward_sum / traces if traces else 0.0


def main(argv: list[str] | None = None) -> None:
    argv = with_positional_taskset(list(sys.argv[1:]) if argv is None else list(argv))
    if not argv or any(arg in ("-h", "--help") for arg in argv):
        print(USAGE)
        sys.argv = [sys.argv[0], "--help"]
        with plugin_errors():
            cli(narrow_config(RunnerConfig, argv))
        return
    if (
        not extract_id(argv, "env.taskset")
        and not references_config_file(argv)
        and not any(a.startswith("--env.") for a in argv)
    ):
        raise SystemExit(USAGE)

    with plugin_errors():
        config_type = narrow_config(RunnerConfig, argv)
        sys.argv = [sys.argv[0], *argv]
        config = cli(config_type)
    setup_logging("DEBUG" if config.verbose else "INFO")
    out = output_path(config)
    try:
        ensure_fresh(out)
    except FileExistsError as e:
        raise SystemExit(str(e)) from e
    if config.dry_run:
        logger.info("wrote config to %s", write_config(config, out, "run.json"))
        return

    # The run identity: every process this run spawns inherits it.
    os.environ.setdefault("VF_RUN_ID", config.run.id)
    try:
        ok, total, reward = run_interruptible(run_episodes(config, collect=False))
    except KeyboardInterrupt:
        raise SystemExit(130)
    print(f"{ok}/{total} episodes ok, mean reward {reward:.3f}: {out}")
    if ok < total:
        raise SystemExit(1)
