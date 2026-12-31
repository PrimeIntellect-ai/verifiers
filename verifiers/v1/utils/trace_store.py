"""Read and write standard saved traces."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

from verifiers.v1.episode import EnvInfo, Episode
from verifiers.v1.state import StateT
from verifiers.v1.task import DataT
from verifiers.v1.trace import EXCLUDE_FIELDS, AgentConfigT, Trace
from verifiers.v1.utils.aio import run_shielded
from verifiers.v1.utils.artifacts import save_artifacts
from verifiers.v1.utils.blobs import DATA_IMAGE_PREFIX, store_data_uri

TRACES_FILE = "traces.jsonl"
# Training arrays serialize as raw bytes for a binary wire, which JSON can't hold.
RECORD_EXCLUDE = {"traces": {"__all__": EXCLUDE_FIELDS}}


def _externalize_uris(value: Any, blobs_dir: Path, cache: dict[str, str]) -> Any:
    """Replace inline raster `data:image/` URIs with blob refs, sharing `cache` across calls."""
    if isinstance(value, str):
        if not value.startswith(DATA_IMAGE_PREFIX):
            return value
        if (cached := cache.get(value)) is not None:
            return cached
        result = store_data_uri(blobs_dir, value)
        if result is not value:
            cache[value] = result
        return result
    if isinstance(value, dict):
        out = value
        for key, child in value.items():
            mapped = _externalize_uris(child, blobs_dir, cache)
            if mapped is not child:
                if out is value:
                    out = dict(value)
                out[key] = mapped
        return out
    if isinstance(value, list):
        out = value
        for index, child in enumerate(value):
            mapped = _externalize_uris(child, blobs_dir, cache)
            if mapped is not child:
                if out is value:
                    out = list(value)
                out[index] = mapped
        return out
    return value


def _prepare_episode(
    results_dir: Path,
    episode: Episode[DataT, StateT, AgentConfigT],
    *,
    blobs_dir: Path | None = None,
) -> bytes:
    """Serialize one rollout episode and write its per-trace artifacts."""
    if blobs_dir is None:
        data = episode.to_json()
    else:
        cache: dict[str, str] = {}

        def transform(record: dict[str, Any]) -> dict[str, Any]:
            return _externalize_uris(record, blobs_dir, cache)

        data = episode._encode_json(transform=transform)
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
