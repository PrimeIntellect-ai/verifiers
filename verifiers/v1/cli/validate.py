"""Model-free task-validation CLI."""

import asyncio
import contextlib
import json
import os
import shutil
import sys
import time
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any
from uuid import uuid4

from pydantic_config import cli
from pydantic_core import from_json

import verifiers.v1 as vf
from verifiers.v1.cli.output import output_path, write_config
from verifiers.v1.cli.resolve import (
    extract_id,
    narrow_taskset_config,
    plugin_errors,
    references_config_file,
    with_positional_taskset,
)
from verifiers.v1.configs.cli.validate import ValidateConfig
from verifiers.v1.errors import TaskError, boundary
from verifiers.v1.grading import (
    grade_task,
    score_shared,
    verifier_runtime,
)
from verifiers.v1.runtimes import make_backend
from verifiers.v1.runtimes.deployment import Deployment
from verifiers.v1.runtimes.private_network import tool_vms
from verifiers.v1.state import state_cls
from verifiers.v1.task import Task, task_key
from verifiers.v1.trace import Trace, TraceTask
from verifiers.v1.utils.aio import run_shielded
from verifiers.v1.utils.artifacts import collect
from verifiers.v1.utils.compile import resolve_runtime_config
from verifiers.v1.utils.concurrency import gather_owned
from verifiers.v1.utils.decorators import invoke
from verifiers.v1.utils.format import format_time
from verifiers.v1.utils.interrupt import preparing_taskset, run_interruptible
from verifiers.v1.utils.logging import get_logger, setup_logging

logger = get_logger(__name__)

RESULTS_FILE = "results.jsonl"
SUMMARY_FILE = "summary.json"
LOG_FILE = "logs/validate.log"
FINAL_VALUES = {"valid": True, "invalid": False, "unchecked": None}
REASONS = ("valid", "invalid", "unchecked", "error", "timeout")
SOLVED = 1.0
"""An untouched task whose reward reaches this already passes: its noop check is
invalid. Lower (partial) rewards are recorded but pass the check."""

ResultRow = dict[str, Any]

USAGE = (
    "usage: uv run vf-validate [<taskset-id>] [--only-setup | --only-gold | --only-noop] "
    "[-o <output-dir>] [--runtime.type subprocess] [options] [@ file.toml]\n"
    "       uv run vf-validate @ <run-dir>/configs/resolved/validate.json --resume   (re-run missing/errored/timed-out tasks)\n"
    "       runs persisted gold and noop (untouched scoring) checks per task (no agent)"
)


def _narrow(argv: list[str]) -> type[ValidateConfig]:
    """`ValidateConfig` with `taskset` narrowed to the config type of the id on the CLI — so
    the single `cli()` parse stays typed and `-h` renders the taskset's fields. Absent an id
    (a `@ file.toml` may carry it) the base type is left for the validator to resolve."""
    return narrow_taskset_config(ValidateConfig, extract_id(argv, "taskset"))


def validation_mode(config: ValidateConfig) -> str:
    if config.only_gold:
        return "gold"
    if config.only_setup:
        return "setup"
    if config.only_noop:
        return "noop"
    return "all"


def _write_rows(path: Path, rows: Sequence[ResultRow]) -> None:
    tmp = path.with_suffix(f"{path.suffix}.tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n")
    tmp.replace(path)


def append_result(results_dir: Path, row: ResultRow) -> None:
    data = json.dumps(row, sort_keys=True, separators=(",", ":")).encode()
    with (results_dir / RESULTS_FILE).open("ab") as f:
        f.write(data + b"\n")


class _ResumePolicyError(ValueError):
    """The saved checks belong to an incompatible or unknown policy."""


def _validation_keys(
    tasks: Sequence[Task], config: ValidateConfig, mode: str
) -> list[str]:
    """Digest the scoring policy separately from each task's wire data."""
    if not tasks:
        return []
    shared = {
        "version": 1,
        "mode": mode,
        "taskset": config.taskset.id,
        "runtime": config.runtime.model_dump(mode="json"),
        "deployment": config.deployment.model_dump(mode="json"),
        "solved": SOLVED,
    }
    keys = []
    previous = marker = None
    for task in tasks:
        policy = {
            "task": f"{type(task).__module__}.{type(task).__qualname__}",
            "scoring": task.scoring.model_dump(mode="json"),
            "config": task.config.model_dump(mode="json"),
        }
        # Adjacent tasks often share one policy. Compare JSON because Python
        # treats True, 1 and 1.0 as equal but their saved digests differ.
        if policy == previous:
            if marker is None:
                marker = json.dumps(previous)
            if json.dumps(policy) == marker:
                keys.append(keys[-1])
                continue
        keys.append(task_key({**shared, **policy}))
        previous, marker = policy, None
    return keys


def _is_final(row: ResultRow, mode: str) -> bool:
    reason = row.get("reason")
    if (
        row.get("mode") != mode
        or not isinstance(reason, str)
        or reason not in FINAL_VALUES
        or "valid" not in row
        or row["valid"] is not FINAL_VALUES[reason]
    ):
        return False
    if mode == "all":
        gold, noop = row.get("gold"), row.get("noop")
        return (
            isinstance(gold, dict)
            and isinstance(noop, dict)
            and _is_final(gold, "gold")
            and _is_final(noop, "noop")
            and reason == _all_reason([gold, noop])
        )
    # A noop check records its untouched scoring; a row without it never scored.
    return mode != "noop" or isinstance(row.get("rewards"), dict)


def load_results(
    results_dir: Path,
    selected_keys: list[str],
    mode: str,
    *,
    policies: list[str] | None = None,
) -> list[ResultRow]:
    """Assign one final row per selected occurrence, returning rows in selection order."""
    path = results_dir / RESULTS_FILE
    selected = set(selected_keys)
    keys = [
        (key, policies[i] if policies is not None else None)
        for i, key in enumerate(selected_keys)
    ]
    remaining = Counter(keys)
    good: dict[tuple[str, str | None], list[ResultRow]] = defaultdict(list)
    if path.exists():
        with path.open("rb") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    row = from_json(line)
                except ValueError:
                    continue
                if not isinstance(row, dict):
                    continue
                task_hash = row.get("task_key")
                if not isinstance(task_hash, str) or task_hash not in selected:
                    continue
                policy = row.get("validation_key") if policies is not None else None
                key = (task_hash, policy if isinstance(policy, str) else None)
                if key not in remaining:
                    if row.get("reason") not in REASONS:
                        continue  # Ignore malformed rows, including a damaged tail.
                    raise _ResumePolicyError(
                        f"cannot resume {path}: missing or incompatible validation policy "
                        "- use the original configuration or start a new run with --run.dir"
                    )
                if len(good[key]) < remaining[key] and _is_final(row, mode):
                    good[key].append(row)

    # Reserve the earliest occurrences for retries when selected tasks share a hash.
    rows = []
    for position, key in enumerate(keys):
        saved = good.get(key)
        if saved and len(saved) >= remaining[key]:
            row = saved[len(saved) - remaining[key]]
            row["task_position"] = position
            rows.append(row)
        remaining[key] -= 1
    _write_rows(path, rows)
    return rows


def summarize(rows: Sequence[ResultRow], total: int, mode: str) -> dict[str, Any]:
    """Seed the running summary from the rows retained on resume."""
    outcomes = dict.fromkeys(REASONS, 0)
    outcomes["missing"] = total
    summary: dict[str, Any] = {
        "mode": mode,
        "total": total,
        "recorded": 0,
        "terminal": 0,
        "owed": total,
        "outcomes": outcomes,
        "valid_rate": None,
    }
    if mode == "all":
        summary["checks"] = {check: outcomes.copy() for check in ("gold", "noop")}
    for row in rows:
        _add_result(summary, row)
    return summary


def _add_result(summary: dict[str, Any], row: ResultRow) -> None:
    """Count one persisted result without scanning the previous rows."""
    summary["recorded"] += 1
    missing = max(0, summary["total"] - summary["recorded"])
    outcomes = summary["outcomes"]
    outcomes["missing"] = missing
    if (reason := row.get("reason")) in REASONS:
        outcomes[reason] += 1
    for check, counts in summary.get("checks", {}).items():
        counts["missing"] = missing
        result = row.get(check)
        if isinstance(result, dict) and (reason := result.get("reason")) in REASONS:
            counts[reason] += 1
    checked = outcomes["valid"] + outcomes["invalid"]
    summary["terminal"] = checked + outcomes["unchecked"]
    summary["owed"] = missing + outcomes["error"] + outcomes["timeout"]
    if checked:
        summary["valid_rate"] = round(
            outcomes["valid"] / (summary["total"] - outcomes["unchecked"]), 6
        )


def write_summary(results_dir: Path, summary: Mapping[str, Any]) -> None:
    path = results_dir / SUMMARY_FILE
    tmp = path.with_suffix(f"{path.suffix}.tmp")
    tmp.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    tmp.replace(path)


def _classify(valid: bool | None, exc: BaseException | None) -> str:
    if valid is True:
        return "valid"
    if isinstance(exc, asyncio.TimeoutError):
        return "timeout"
    if exc is not None:
        return "error"
    if valid is None:
        return "unchecked"
    return "invalid"


def _row(
    task, mode: str, valid: bool | None, exc: BaseException | None, start: float
) -> ResultRow:
    return {
        "index": task.data.idx,
        "name": task.data.name,
        "mode": mode,
        "valid": valid,
        "reason": _classify(valid, exc),
        "elapsed": round(time.time() - start, 2),
        "error": str(exc) if exc is not None else None,
        "error_type": type(exc).__name__ if exc is not None else None,
    }


async def _setup_only() -> bool:
    """Setup completing is the whole check."""
    return True


async def _gold(task: Task, trace: Trace, runtime) -> bool | None:
    """Apply and check the reference answer."""
    return await invoke(task.validate, {"trace": trace, "runtime": runtime})


async def _score_untouched(
    task: Task, trace: Trace, runtime, deployment: Deployment, config: ValidateConfig
) -> bool | None:
    """Finalize and score the freshly set-up task exactly as a rollout would, with no
    agent turn in between. Valid iff it does not already pass; `None` when the task
    declares no reward to check."""
    policy = task.scoring
    isolated = policy.mode == "isolated"
    grader = task.grading_task(runtime, scoring=policy)
    grading_config = (
        verifier_runtime(grader, runtime, config.runtime, policy) if isolated else None
    )
    if not isolated and policy.runtime is not None:
        raise TaskError("verifier runtime overrides require isolated verification")
    async with (
        asyncio.timeout(task.data.timeout.finalize),
        boundary(TaskError, "task finalize"),
    ):
        await invoke(
            task.finalize,
            {"trace": trace, "runtime": runtime, "deployment": deployment},
        )
        if isolated:
            if not trace.state.artifacts:
                trace.state.artifacts = await collect(
                    runtime, task.data.artifacts, max_bytes=task.data.artifact_max_bytes
                )
            await deployment.stop_execution()
            await task.finalize_services(
                trace,
                {name: deployment.target(name) for name in deployment.target_backends},
            )
    if isolated:
        timeouts = task.data.timeout
        if config.timeout.setup is not None:
            timeouts = timeouts.model_copy(update={"setup": config.timeout.setup})
        await grade_task(grader, trace, grading_config, timeouts, policy, deployment)
    else:
        async with asyncio.timeout(task.data.timeout.scoring):
            await score_shared(
                grader, trace, runtime, config.runtime, policy, deployment
            )
    if not trace.rewards:
        return None
    return trace.reward < SOLVED


CHECKS = {"setup": _setup_only, "gold": _gold, "noop": _score_untouched}
"""What each check runs after `Task.setup`, in the check's own fresh runtime."""


async def _run_check(task: Task, config: ValidateConfig, mode: str) -> ResultRow:
    start = time.time()
    backend = make_backend(
        resolve_runtime_config(config.runtime, task),
        name=f"validate-{mode}-{task.data.idx}-{uuid4().hex[:8]}",
    )
    setup_timeout = (
        config.timeout.setup
        if config.timeout.setup is not None
        else task.data.timeout.setup
    )
    valid: bool | None = False
    exc = None
    trace: Trace | None = None
    deployment: Deployment | None = None
    try:
        toolsets = task.toolsets(task.config)
        deployment = backend.deploy(
            spec=task.deployment_spec(),
            tool_vms=tool_vms(toolsets, backend.config, borrowed=False),
            env=task.runtime_env(),
            config=config.deployment,
        )
        trace = Trace(
            task=TraceTask.from_task(task),
            state=state_cls(type(task))(),
            # No agent runs here — the info only records the runtime policy.
            agent=vf.AgentInfo(
                config=vf.AgentConfig(runtime=config.runtime),
                name="validate",
                trainable=False,
            ),
        )
        await deployment.start()
        runtime = deployment.workspace
        await runtime.backend.prepare_setup()
        await asyncio.wait_for(
            invoke(
                task.setup,
                {"trace": trace, "runtime": runtime, "deployment": deployment},
            ),
            setup_timeout,
        )
        valid = await asyncio.wait_for(
            invoke(
                CHECKS[mode],
                {
                    "task": task,
                    "trace": trace,
                    "runtime": runtime,
                    "deployment": deployment,
                    "config": config,
                },
            ),
            config.timeout.total,
        )
    except Exception as e:  # noqa: BLE001 - validation reports plugin failures per task
        exc = e
    finally:
        try:
            if deployment is not None:
                await deployment.close()
            else:
                await backend.stop()
        except Exception:
            logger.warning(
                "runtime teardown failed (task %s)", task.data.idx, exc_info=True
            )
    row = _row(task, mode, valid, exc, start)
    if mode == "noop":
        rewards = trace.rewards if trace is not None else {}
        row["reward"] = trace.reward if exc is None and rewards else None
        row["rewards"] = {
            name: reward.score if reward is not None else None
            for name, reward in rewards.items()
        }
    return row


def _describe(row: ResultRow) -> str | None:
    if row["mode"] == "noop" and row["reason"] == "invalid":
        return f"passes untouched (reward={row['reward']:g})"
    return row["error"]


def _all_reason(rows: list[ResultRow]) -> str:
    if all(row["valid"] for row in rows):
        return "valid"
    reasons = {str(row["reason"]) for row in rows}
    if "error" in reasons:
        return "error"
    if "timeout" in reasons:
        return "timeout"
    if "invalid" in reasons:
        return "invalid"
    return "unchecked"


def _all_error(rows: list[ResultRow]) -> tuple[str | None, str | None]:
    failed = [row for row in rows if row["reason"] not in ("valid", "unchecked")]
    parts = [f"{row['mode']}: {_describe(row) or row['reason']}" for row in failed]
    error_types = {str(row["error_type"]) for row in failed if row["error_type"]}
    return ("; ".join(parts) or None, "+".join(sorted(error_types)) or None)


async def _run_all(task: Task, config: ValidateConfig) -> ResultRow:
    start = time.time()
    gold = await _run_check(task, config, "gold")
    noop = await _run_check(task, config, "noop")
    rows = [gold, noop]
    reason = _all_reason(rows)
    error, error_type = _all_error(rows)
    return {
        "index": task.data.idx,
        "name": task.data.name,
        "mode": "all",
        "valid": None if reason == "unchecked" else reason == "valid",
        "reason": reason,
        "elapsed": round(time.time() - start, 2),
        "error": error,
        "error_type": error_type,
        "gold": gold,
        "noop": noop,
    }


async def _validate_task(task: Task, config: ValidateConfig) -> ResultRow:
    mode = validation_mode(config)
    return (
        await _run_all(task, config)
        if mode == "all"
        else await _run_check(task, config, mode)
    )


def _check_unique_task_keys(tasks: Sequence[Task]) -> None:
    """Enforce `Task.key` uniqueness before running validation checks."""
    positions_by_key: dict[str, list[int]] = defaultdict(list)
    for position, task in enumerate(tasks):
        idx = task.data.idx if task.data.idx is not None else position
        positions_by_key[task.key].append(idx)
    duplicates = {key: idxs for key, idxs in positions_by_key.items() if len(idxs) > 1}
    if not duplicates:
        return
    sample = ", ".join(
        f"{key[:12]} (idx={idxs})" for key, idxs in list(duplicates.items())[:5]
    )
    extra = f" (+{len(duplicates) - 5} more)" if len(duplicates) > 5 else ""
    raise ValueError(
        f"Task keys must be unique within a taskset; found duplicate keys: "
        f"{sample}{extra}. Set distinct TaskData.id values or override Task.key "
        "to distinguish identical rows."
    )


async def run_validate(config: ValidateConfig) -> list[dict]:
    with preparing_taskset():
        taskset = vf.load_taskset(config.taskset).select(config.select)
        if not taskset.bounded:
            raise ValueError(
                f"{type(taskset).__name__} is infinite - bound the run with -n"
            )
        tasks = list(taskset)
    _check_unique_task_keys(tasks)
    if isinstance(config.runtime, vf.SubprocessConfig) and any(
        type(t).NEEDS_CONTAINER or t.data.image for t in tasks
    ):
        raise SystemExit(
            "taskset needs a container runtime to validate - pass --runtime.type docker (or prime)"
        )
    mode = validation_mode(config)
    checks = "gold+noop" if mode == "all" else mode
    out = output_path(config)
    selected_keys = [task.hash for task in tasks]
    policies = _validation_keys(tasks, config, mode)
    if config.resume:
        rows = load_results(out, selected_keys, mode, policies=policies)
    else:
        write_config(config, out, "validate.json")
        (out / RESULTS_FILE).write_text("")
        rows = []
    summary = summarize(rows, len(tasks), mode)
    write_summary(out, summary)
    completed = {row["task_position"] for row in rows}
    plan = [
        (position, task, key)
        for position, (task, key) in enumerate(zip(tasks, selected_keys))
        if position not in completed
    ]
    logger.info(
        "%s %d/%d task(s) from %s on the %s runtime (%s)",
        "resuming" if config.resume else "validating",
        len(plan),
        len(tasks),
        config.name,
        config.runtime.type,
        checks,
    )
    logger.info("results: %s", out)

    sem = asyncio.Semaphore(config.max_concurrent) if config.max_concurrent else None
    write_lock = asyncio.Lock()

    async def _one(position: int, task: Task, key: str) -> None:
        async with sem or contextlib.nullcontext():
            row = await _validate_task(task, config)
        row["task_position"] = position
        row["task_key"] = key
        row["validation_key"] = policies[position]

        def flush() -> None:
            append_result(out, row)
            rows.append(row)
            _add_result(summary, row)
            write_summary(out, summary)

        async def persist() -> None:
            async with write_lock:
                await asyncio.to_thread(flush)

        await run_shielded(persist())
        detail = f" - {note}" if (note := _describe(row)) else ""
        logger.info(
            "idx=%s valid=%s reason=%s (%s)%s",
            row["index"],
            row["valid"],
            row["reason"],
            format_time(row["elapsed"]),
            detail,
        )

    if not plan:
        logger.info("nothing to resume: all %d task(s) are terminal", len(tasks))
        return rows
    await gather_owned(_one(position, task, key) for position, task, key in plan)
    rows.sort(key=lambda row: row["task_position"])
    return rows


def main(argv: list[str] | None = None) -> None:
    # The run identity: every process this run spawns inherits it.
    os.environ.setdefault("VF_RUN_ID", uuid4().hex)
    argv = with_positional_taskset(
        list(sys.argv[1:]) if argv is None else list(argv), flag="--taskset.id"
    )

    if not argv or any(arg in ("-h", "--help") for arg in argv):
        print(USAGE)
        sys.argv = [sys.argv[0], "--help"]
        with plugin_errors():
            cli(_narrow(argv))  # full option help, narrowed to the given taskset
        return
    if not extract_id(argv, "taskset") and not references_config_file(argv):
        raise SystemExit(
            USAGE
        )  # need a taskset (positional / --taskset.id) or a @ file.toml

    with plugin_errors():
        config_type = _narrow(argv)
        sys.argv = [
            sys.argv[0],
            *argv,
        ]  # let prime-pydantic-config render help/errors
        config = cli(config_type)
    out = output_path(config)
    # A named run directory is re-entered only by `--resume` or wiped by `--clean`: any
    # other write into it would overwrite the previous run's results.
    if config.clean and not config.resume and out.exists():
        output_dir = config.output_dir.resolve()
        resolved_out = out.resolve()
        if resolved_out == output_dir or not resolved_out.is_relative_to(output_dir):
            raise SystemExit("--clean requires run.dir to name a child of output_dir")
        shutil.rmtree(out)
    results_file = out / RESULTS_FILE
    if not config.resume and results_file.exists() and results_file.stat().st_size > 0:
        raise SystemExit(
            f"run directory {out} already contains results - append --resume to re-run "
            "its missing/errored tasks, overwrite it with --clean, or pick another --run.name"
        )
    setup_logging("DEBUG" if config.verbose else "INFO", log_file=str(out / LOG_FILE))
    try:
        run_interruptible(run_validate(config))
    except KeyboardInterrupt:
        print(f"interrupted; partial results: {out}", file=sys.stderr)
        raise SystemExit(130)
    except _ResumePolicyError as error:
        raise SystemExit(str(error)) from error
    summary = json.loads((out / SUMMARY_FILE).read_text())
    print(f"results: {out}")
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
