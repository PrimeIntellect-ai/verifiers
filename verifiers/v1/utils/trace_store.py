"""Read and write standard saved traces."""

from __future__ import annotations

import asyncio
from functools import cache
from pathlib import Path

from pydantic import TypeAdapter
from pydantic_core import from_json, to_json

from verifiers.v1.delta import TRAINING_ARRAY_FIELDS
from verifiers.v1.episode import EnvInfo, Episode
from verifiers.v1.state import StateT
from verifiers.v1.task import DataT
from verifiers.v1.trace import AgentConfigT, Trace
from verifiers.v1.utils.aio import run_shielded
from verifiers.v1.utils.artifacts import save_artifacts
from verifiers.v1.utils.blobs import externalize_blobs

TRACES_FILE = "traces.jsonl"
type_adapter = cache(TypeAdapter)
# Training arrays serialize as raw bytes for a binary wire, which JSON can't hold.
RECORD_EXCLUDE = {"traces": {"__all__": {"nodes": {"__all__": TRAINING_ARRAY_FIELDS}}}}


def _prepare_episode(
    results_dir: Path,
    episode: Episode[DataT, StateT, AgentConfigT],
    *,
    blobs_dir: Path | None = None,
) -> bytes:
    """Serialize one rollout episode and write its per-trace artifacts."""
    # Preserve fields declared by typed Trace subclasses nested in the episode.
    data = type_adapter(type(episode)).dump_json(
        episode, exclude_none=True, exclude=RECORD_EXCLUDE
    )
    if blobs_dir is not None and b"data:image/" in data:
        data = to_json(
            externalize_blobs(from_json(data), blobs_dir), inf_nan_mode="null"
        )
    for trace in episode.traces:
        if trace.state.artifacts:
            if trace.id == ".." or Path(trace.id).parts != (trace.id,):
                raise ValueError(
                    f"trace ID must be a single path component: {trace.id!r}"
                )
            save_artifacts(
                results_dir / "artifacts" / trace.id,
                trace.state.artifacts,
                trace.task.data.artifacts,
                workdir=getattr(trace.agent.runtime, "workdir", None) or "/",
            )
    return data + b"\n"


def _append_line(results_dir: Path, line: bytes) -> None:
    with (results_dir / TRACES_FILE).open("ab") as f:
        f.write(line)


def write_episode(
    results_dir: Path,
    episode: Episode[DataT, StateT, AgentConfigT],
    *,
    blobs_dir: Path | None = None,
) -> None:
    """Serialize and append one rollout episode."""
    _append_line(
        results_dir, _prepare_episode(results_dir, episode, blobs_dir=blobs_dir)
    )


async def append_episode(
    results_dir: Path,
    episode: Episode[DataT, StateT, AgentConfigT],
    lock: asyncio.Lock,
    *,
    blobs_dir: Path | None = None,
) -> None:
    """Append one finished rollout episode without blocking the event loop. Serialization
    and per-trace artifact writes run concurrently; the shared lock only serializes the
    `traces.jsonl` append so whole lines stay intact."""

    async def persist() -> None:
        line = await asyncio.to_thread(
            _prepare_episode, results_dir, episode, blobs_dir=blobs_dir
        )
        async with lock:
            await asyncio.to_thread(_append_line, results_dir, line)

    # Run preparation, lock acquisition, and the append to completion even under
    # cancellation, so finalized episodes are never lost mid-write (`run_shielded`
    # re-raises the cancellation).
    await run_shielded(persist())


async def append_trace(
    results_dir: Path,
    trace: Trace,
    lock: asyncio.Lock,
    env: str = "",
    *,
    blobs_dir: Path | None = None,
) -> None:
    """Append one finished trace as a single-agent rollout episode, for callers that
    complete trace-at-a-time (debug)."""
    episode = Episode(
        env=EnvInfo(id=env),
        task=trace.task,
        traces=[trace],
        ok=trace.ok,
    )
    await append_episode(results_dir, episode, lock, blobs_dir=blobs_dir)
