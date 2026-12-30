"""Owen-scrambled 1D randomized quasi-Monte Carlo (RQMC) task ordering.

Ranks tasks by prior per-task mean reward and traverses the ranked order via a
1D Owen-scrambled van der Corput (base-2 dyadic) sequence, keeping every prefix
balanced across baseline difficulty without reweighting.
"""

from __future__ import annotations

import hashlib
import importlib
import io
import json
import math
import random
import shutil
import subprocess
from collections import defaultdict
from collections.abc import Iterable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any, TypeGuard

from pydantic_core import from_json

from verifiers.v1.task import TaskT, task_key
from verifiers.v1.utils.logging import get_logger
from verifiers.v1.utils.trace_store import TRACES_FILE

logger = get_logger(__name__)

_TRACE_SUBDIRS = (Path("monitors") / "file" / "traces", Path("traces"))


def _stable_digest(seed: int, *parts: object) -> bytes:
    """Process-independent deterministic digest keyed by `seed` and `parts`."""
    payload = "\0".join([str(seed), *(str(part) for part in parts)])
    return hashlib.sha256(payload.encode("utf-8")).digest()


def _stable_rng(seed: int, *parts: object) -> random.Random:
    """Process-independent deterministic RNG keyed by `seed` and `parts`."""
    digest = _stable_digest(seed, *parts)
    return random.Random(int.from_bytes(digest[:8], "big"))


def _owen_permutation(n: int, seed: int) -> list[int]:
    """Return an unbiased 1D Owen-scrambled dyadic traversal of `range(n)`.

    Recursively splits `[lo, lo + m)` in half, scrambling child visit order at each
    internal node `(level, node_id)` under `seed`. When `m` is a power of two this
    reduces identically to 1D Owen-scrambled van der Corput; when `m` is odd it splits
    into `m // 2` and `m // 2 + 1` (randomizing which side holds the extra element)
    and interleaves the two streams with a uniformly chosen cyclic offset, preserving
    exact `k / n` inclusion probability for every rank across every prefix length `k`.
    """
    if n <= 1:
        return list(range(n))

    def build(lo: int, m: int, level: int, node_id: int) -> list[int]:
        if m == 1:
            return [lo]
        rng = _stable_rng(seed, "owen", level, node_id)
        half = m // 2
        if m % 2 == 0:
            left = build(lo, half, level + 1, node_id * 2)
            right = build(lo + half, half, level + 1, node_id * 2 + 1)
            first, second = (left, right) if rng.getrandbits(1) == 0 else (right, left)
            out: list[int] = []
            for a, b in zip(first, second, strict=True):
                out.append(a)
                out.append(b)
            return out

        left_size = half + rng.getrandbits(1)
        right_size = m - left_size
        left = build(lo, left_size, level + 1, node_id * 2)
        right = build(lo + left_size, right_size, level + 1, node_id * 2 + 1)
        big, small = (left, right) if left_size > right_size else (right, left)
        offset = rng.randrange(m)
        ib = is_ = 0
        out = []
        for t in range(m):
            if ((t + offset) % m) % 2 == 0:
                out.append(big[ib])
                ib += 1
            else:
                out.append(small[is_])
                is_ += 1
        return out

    return build(0, n, 0, 0)


def _is_number(value: Any) -> TypeGuard[int | float]:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def _trace_reward(trace: Mapping[str, Any]) -> float | None:
    """Extract a trace's scalar reward, returning `None` if dropped or unscored."""
    if trace.get("dropped") is not None:
        return None
    rewards = trace.get("rewards")
    if isinstance(rewards, Mapping):
        total = 0.0
        found = False
        for entry in rewards.values():
            if not isinstance(entry, Mapping):
                continue
            score = entry.get("score")
            if not _is_number(score):
                continue
            raw_weight = entry.get("weight", 1.0)
            weight = float(raw_weight) if _is_number(raw_weight) else 1.0
            total += float(score) * weight
            found = True
        return total if found and math.isfinite(total) else None
    reward = trace.get("reward")
    if _is_number(reward):
        return float(reward)
    return None


def _task_identifiers(task_obj: Any) -> list[str]:
    """Return every task identifier (`key`, `hash`, and data-derived fallbacks) on a record."""
    if not isinstance(task_obj, Mapping):
        return []
    ids: list[str] = []
    for field in ("key", "hash"):
        value = task_obj.get(field)
        if isinstance(value, str) and value and value not in ids:
            ids.append(value)
    if not ids:
        data = task_obj.get("data")
        if isinstance(data, Mapping):
            cleaned = {k: v for k, v in data.items() if v is not None}
            data_no_idx = {k: v for k, v in cleaned.items() if k != "idx"}
            for candidate in (task_key(data_no_idx), task_key(cleaned)):
                if candidate not in ids:
                    ids.append(candidate)
    return ids


def _record_rewards(record: Mapping[str, Any]) -> tuple[list[str], list[float]]:
    """Extract `(task_identifiers, rewards)` from one Episode or Trace JSON record."""
    traces = record.get("traces")
    if isinstance(traces, list):
        task_ids = _task_identifiers(record.get("task"))
        if not task_ids:
            for trace in traces:
                if isinstance(trace, Mapping):
                    task_ids = _task_identifiers(trace.get("task"))
                    if task_ids:
                        break
        if not task_ids:
            return [], []

        valid_traces = [t for t in traces if isinstance(t, Mapping)]
        # Multi-agent episodes can run non-trainable auxiliary agents (e.g. an agentic
        # judge or user simulator) or minted child tasks (e.g. proposer-solver).
        # Filter to trainable traces first so non-trainable seats cannot shadow a
        # transformed policy task, then prefer traces matching the episode's own task.
        trainable = [
            t
            for t in valid_traces
            if isinstance(agent := t.get("agent"), Mapping)
            and agent.get("trainable") is True
        ]
        candidates = trainable or valid_traces
        episode_id_set = set(task_ids)
        same_task = [
            t
            for t in candidates
            if episode_id_set.intersection(_task_identifiers(t.get("task")))
        ]
        pool = same_task or candidates
        rewards = [r for t in pool if (r := _trace_reward(t)) is not None]
        return task_ids, rewards

    # Standalone Trace record.
    task_ids = _task_identifiers(record.get("task"))
    if not task_ids:
        return [], []
    reward = _trace_reward(record)
    return (task_ids, [reward]) if reward is not None else ([], [])


def _iter_zst_lines(path: Path) -> Iterator[bytes]:
    """Stream lines from a `.zst` file using stdlib `compression.zstd`, `zstandard`,
    or the `zstd` CLI."""
    try:
        std_zstd = importlib.import_module("compression.zstd")
    except ImportError:
        std_zstd = None
    if std_zstd is not None:
        with std_zstd.open(path, "rb") as f:
            yield from f
        return

    try:
        zstandard = importlib.import_module("zstandard")
    except ImportError:
        zstandard = None
    if zstandard is not None:
        with (
            path.open("rb") as raw,
            zstandard.ZstdDecompressor().stream_reader(raw) as reader,
            io.BufferedReader(reader) as buffered,
        ):
            yield from buffered
        return

    zstd_bin = shutil.which("zstd")
    if zstd_bin is not None:
        proc = subprocess.Popen(
            [zstd_bin, "-dc", "--", str(path)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        assert proc.stdout is not None and proc.stderr is not None
        try:
            yield from proc.stdout
            stderr = proc.stderr.read()
            code = proc.wait()
        except BaseException:
            proc.kill()
            proc.wait()
            raise
        if code != 0:
            raise RuntimeError(
                f"zstd decompression failed for {path}: "
                f"{stderr.decode(errors='replace').strip()}"
            )
        return

    raise RuntimeError(
        f"cannot read zstd-compressed traces at {path}: install `zstandard`, "
        "use Python 3.14+, or make the `zstd` CLI available on PATH"
    )


def _iter_jsonl_lines(path: Path) -> Iterator[bytes]:
    if path.suffix == ".zst":
        yield from _iter_zst_lines(path)
    else:
        with path.open("rb") as f:
            yield from f


def _is_trace_stream(path: Path) -> bool:
    name = path.name
    return name.endswith((".jsonl", ".jsonl.zst"))


def _dedupe_trace_streams(paths: Iterable[Path]) -> list[Path]:
    """Deduplicate coexisting `.jsonl` and `.jsonl.zst` copies of the same chunk,
    preferring the sealed `.jsonl.zst` file when both exist."""
    by_base: dict[tuple[Path, str], Path] = {}
    for path in sorted(paths):
        base = (
            path.name.removesuffix(".zst")
            if path.name.endswith(".jsonl.zst")
            else path.name
        )
        key = (path.parent, base)
        existing = by_base.get(key)
        if existing is None or path.name.endswith(".jsonl.zst"):
            by_base[key] = path
    return sorted(by_base.values())


def _resolve_trace_files(directory: Path) -> list[Path]:
    """Locate trace stream files inside a results or traces directory."""
    direct = directory / TRACES_FILE
    if direct.is_file():
        return [direct]
    direct_zst = directory / f"{TRACES_FILE}.zst"
    if direct_zst.is_file():
        return [direct_zst]

    for subdir in _TRACE_SUBDIRS:
        candidate = directory / subdir
        if candidate.is_dir():
            files = _dedupe_trace_streams(
                p for p in candidate.iterdir() if p.is_file() and _is_trace_stream(p)
            )
            if files:
                return files

    files = _dedupe_trace_streams(
        p for p in directory.iterdir() if p.is_file() and _is_trace_stream(p)
    )
    if files:
        return files

    return _dedupe_trace_streams(
        p for p in directory.rglob("*") if p.is_file() and _is_trace_stream(p)
    )


def _load_json_scores(path: Path) -> dict[str, float]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, Mapping):
        raise TypeError(
            f"expected a JSON object mapping task keys to numeric scores in {path}"
        )
    scores: dict[str, float] = {}
    for key, value in data.items():
        if not isinstance(key, str):
            continue
        if _is_number(value):
            scores[key] = float(value)
        elif isinstance(value, Mapping):
            # Also tolerate {"task_key": {"reward": ...}} / {"score": ...} / {"mean_reward": ...}.
            for field in ("score", "reward", "mean_reward"):
                if _is_number(value.get(field)):
                    scores[key] = float(value[field])
                    break
    return scores


def _load_jsonl_scores(paths: Iterable[Path]) -> dict[str, float]:
    totals: dict[str, float] = defaultdict(float)
    counts: dict[str, int] = defaultdict(int)
    # Episode/Trace IDs are stable across retries; keep the highest attempt seen
    # per scored record ID so duplicate chunks don't double-count and later retries
    # supersede earlier attempts.
    by_id: dict[str, tuple[int, list[str], list[float]]] = {}
    for path in paths:
        for line in _iter_jsonl_lines(path):
            if not line.strip():
                continue
            try:
                record = from_json(line)
            except ValueError:
                continue
            if not isinstance(record, Mapping):
                continue
            task_ids, rewards = _record_rewards(record)
            if not task_ids or not rewards:
                continue
            record_id = record.get("id")
            if isinstance(record_id, str) and record_id:
                raw_attempt = record.get("attempt")
                attempt = (
                    raw_attempt
                    if isinstance(raw_attempt, int)
                    and not isinstance(raw_attempt, bool)
                    else 0
                )
                prev = by_id.get(record_id)
                if prev is None or attempt >= prev[0]:
                    by_id[record_id] = (attempt, task_ids, rewards)
                continue
            episode_sum = sum(rewards)
            episode_count = len(rewards)
            for task_id in task_ids:
                totals[task_id] += episode_sum
                counts[task_id] += episode_count

    for _, task_ids, rewards in by_id.values():
        episode_sum = sum(rewards)
        episode_count = len(rewards)
        for task_id in task_ids:
            totals[task_id] += episode_sum
            counts[task_id] += episode_count

    return {task_id: totals[task_id] / counts[task_id] for task_id in totals}


def load_rqmc_scores(source: Path) -> dict[str, float]:
    """Load per-task baseline scores from a trace file, results directory, or JSON map.

    Supports:
    - a `traces.jsonl` or `.jsonl` / `.jsonl.zst` trace stream file,
    - a results/run directory containing `traces.jsonl`, chunked `.jsonl`/`.jsonl.zst`
      streams (directly or under `monitors/file/traces` or `traces/`), and
    - a plain JSON file mapping task keys or hashes to numeric scores.
    """
    path = Path(source)
    if not path.exists():
        raise FileNotFoundError(f"RQMC scores path does not exist: {path}")

    if path.is_dir():
        files = _resolve_trace_files(path)
        if not files:
            raise FileNotFoundError(
                f"no trace files (.jsonl or .jsonl.zst) found in {path}"
            )
        return _load_jsonl_scores(files)

    if path.suffix == ".json":
        return _load_json_scores(path)

    return _load_jsonl_scores([path])


def _task_score(task: TaskT, scores: Mapping[str, float]) -> float | None:
    """Look up a task's prior score by `task.key`, falling back to `task.hash`."""
    key = task.key
    if key in scores:
        val = scores[key]
        if _is_number(val):
            return float(val)
    task_hash = task.hash
    if task_hash in scores:
        val = scores[task_hash]
        if _is_number(val):
            return float(val)
    return None


def order_tasks_rqmc(
    tasks: Sequence[TaskT],
    scores: Mapping[str, float],
    *,
    seed: int = 0,
) -> list[TaskT]:
    """Order `tasks` by 1D Owen-scrambled dyadic stratification over prior `scores`.

    Matched tasks are ranked by baseline score (breaking ties deterministically with
    `seed` and task identity) and traversed in Owen-scrambled van der Corput order.
    Tasks absent from `scores` are appended deterministically under `seed`. If no
    tasks match `scores`, logs a warning and falls back to a deterministic shuffle.
    """
    if len(tasks) <= 1:
        return list(tasks)

    matched: list[tuple[float, bytes, int, TaskT]] = []
    unmatched: list[tuple[bytes, int, TaskT]] = []

    for position, task in enumerate(tasks):
        score = _task_score(task, scores)
        tie = _stable_digest(seed, "tie", task.key, position)
        if score is not None:
            matched.append((score, tie, position, task))
        else:
            unmatched.append((tie, position, task))

    if not matched:
        logger.warning(
            "RQMC scores matched 0/%d tasks; falling back to deterministic shuffle (seed=%d)",
            len(tasks),
            seed,
        )
        fallback = list(tasks)
        random.Random(seed).shuffle(fallback)
        return fallback

    matched.sort(key=lambda item: (item[0], item[1], item[2]))
    permutation = _owen_permutation(len(matched), seed)
    ordered = [matched[pos][3] for pos in permutation]

    if unmatched:
        logger.warning(
            "RQMC scores matched %d/%d tasks; appending %d unmatched task(s) deterministically",
            len(matched),
            len(tasks),
            len(unmatched),
        )
        unmatched.sort(key=lambda item: (item[0], item[1]))
        ordered.extend(task for _, _, task in unmatched)

    return ordered
