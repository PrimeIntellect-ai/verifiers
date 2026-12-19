"""The `vf-run` entrypoint: run a taskset's episodes in-process and save their traces.

Prints one summary line and exits non-zero when any episode is not ok, so CI can call
it directly. For full evaluations, use prime-rl's `uv run eval`.
"""

import asyncio
import os
import sys
from collections import defaultdict
from dataclasses import dataclass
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
from verifiers.v1.utils.interrupt import install_interrupt
from verifiers.v1.utils.loaders import load_environment
from verifiers.v1.utils.logging import get_logger, setup_logging
from verifiers.v1.utils.trace_store import TRACES_FILE, append_episode

logger = get_logger(__name__)

USAGE = "usage: uv run vf-run [<taskset-id>] [--env.id <id>] [-m <model>] [-n <tasks>] [-r <rollouts>] [options] [@ file.toml]"


@dataclass
class _Rewards:
    total: float = 0.0
    count: int = 0
    dropped: int = 0

    @property
    def mean(self) -> float | None:
        return self.total / self.count if self.count else None


def _display(mean: float | None) -> str:
    return f"{mean:.3f}" if mean is not None else "n/a"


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
) -> tuple[int, int, float | None]: ...


async def run_episodes(
    config: RunnerConfig, *, collect: bool = True
) -> list[Episode] | tuple[int, int, float | None]:
    """Run `num_rollouts` episodes per selected task and append each to `traces.jsonl`
    as it completes. With `collect=False`, return `(ok, episodes, mean_reward)`
    over all kept traces across agents (None when there are no kept traces)
    and drop each finished episode immediately instead of keeping them all in memory."""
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
    ok = episodes = 0
    rewards: dict[str, _Rewards] = defaultdict(_Rewards)

    async def on_complete(episode: Episode) -> None:
        nonlocal ok, episodes
        episode.record_run(EvalRunInfo(id=config.run.id, name=config.run.name))
        await append_episode(out, episode, write_lock)
        if collect:
            return
        episodes += 1
        ok += int(episode.ok)
        for trace in episode.traces:
            seat = rewards[trace.agent.name]
            if trace.is_dropped:
                seat.dropped += 1
            else:
                seat.total += trace.reward
                seat.count += 1

    async def run_one(slot) -> Episode | None:
        episode = await env.run_slot(slot, ctx, semaphore, on_complete)
        if collect:
            return episode
        slot.episode = None
        slot.traces.clear()
        return None

    async with env.serving():
        rollouts: list[asyncio.Future[Episode | None]] = []
        try:
            # Scheduled inside the try: a lazy taskset can raise after earlier tasks started.
            for task in taskset:
                for slot in env.slots(task, config.num_rollouts):
                    rollouts.append(asyncio.ensure_future(run_one(slot)))
            results = await asyncio.gather(*rollouts)
        except BaseException:
            # Unwind every sibling before `serving()` tears down the resources they use.
            for rollout in rollouts:
                rollout.cancel()
            await asyncio.gather(*rollouts, return_exceptions=True)
            raise
    if collect:
        return [episode for episode in results if episode is not None]
    for name, seat in sorted(rewards.items()):
        logger.info(
            "agent %s mean reward %s (sum %g, %d kept, %d dropped)",
            name,
            _display(seat.mean),
            seat.total,
            seat.count,
            seat.dropped,
        )
    count = sum(seat.count for seat in rewards.values())
    total = sum(seat.total for seat in rewards.values())
    return ok, episodes, total / count if count else None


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
    # A first Ctrl-C raises KeyboardInterrupt so each rollout's teardown still runs.
    install_interrupt()
    try:
        ok, total, reward = asyncio.run(run_episodes(config, collect=False))
    except KeyboardInterrupt:
        raise SystemExit(130)
    print(
        f"{ok}/{total} episodes ok, mean reward per kept trace {_display(reward)}: {out}"
    )
    if ok < total:
        raise SystemExit(1)
