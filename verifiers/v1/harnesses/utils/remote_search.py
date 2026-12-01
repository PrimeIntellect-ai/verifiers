"""Workspace text search: uses `rg` when present, else falls back to `grep`."""

from __future__ import annotations

import asyncio
import contextlib
import shlex

from verifiers.v1.runtimes import Runtime

_MAX_OUTPUT_BYTES = 100_000


async def _has_rg(runtime: Runtime) -> bool:
    cache = getattr(getattr(runtime, "backend", None), "cache", None)
    if cache is not None:
        if "search:rg" in cache.installed:
            return True
        if "search:no-rg" in cache.installed:
            return False
    res = await runtime.run(["sh", "-c", "command -v rg >/dev/null 2>&1"], {})
    found = res.exit_code == 0
    if cache is not None:
        cache.installed.add("search:rg" if found else "search:no-rg")
    return found


def _build_rg_args(args: dict, target: str, before: int, after: int) -> list[str]:
    mode = args["output_mode"]
    cmd = [
        "rg",
        "--no-config",
        "--no-messages",
        "--no-ignore",
        "--hidden",
        "--sort=path",
        "--color=never",
        "--glob",
        "!.git",
        "--glob",
        "!**/.git/**",
    ]
    if args["glob"]:
        cmd.extend(["--glob", args["glob"]])
    if args["ignore_case"]:
        cmd.append("--ignore-case")
    if args["literal"]:
        cmd.append("--fixed-strings")
    if args["multiline"]:
        cmd.extend(["--multiline", "--multiline-dotall"])
    if mode == "files_with_matches":
        cmd.append("--files-with-matches")
    elif mode in {"count", "count_matches"}:
        cmd.extend(["--count-matches", "--with-filename"])
    else:
        cmd.extend(["--line-number", "--with-filename", "--no-heading"])
        if before:
            cmd.extend(["-B", str(before)])
        if after:
            cmd.extend(["-A", str(after)])
    cmd.extend(["-e", args["pattern"], "--", target])
    return cmd


def _build_grep_args(args: dict, target: str, before: int, after: int) -> list[str]:
    mode = args["output_mode"]
    cmd = ["grep", "-r", "-I", "--exclude-dir=.git"]
    if args["glob"]:
        # GNU grep `--include` only matches basenames; strip leading path globs.
        glob_pat = args["glob"].rsplit("/", 1)[-1]
        if glob_pat:
            cmd.append(f"--include={glob_pat}")
    if args["ignore_case"]:
        cmd.append("-i")
    cmd.append("-F" if args["literal"] else "-E")
    if mode == "files_with_matches":
        cmd.append("-l")
    elif mode in {"count", "count_matches"}:
        cmd.extend(["-c", "-H"])
    else:
        cmd.extend(["-n", "-H"])
        if before:
            cmd.extend(["-B", str(before)])
        if after:
            cmd.extend(["-A", str(after)])
    cmd.extend(["-e", args["pattern"], "--", target])
    return cmd


async def search(runtime: Runtime, cwd: str, args: dict) -> str:
    mode = args["output_mode"]
    target = "./-" if args["path"] == "-" else args["path"]
    before, after = (
        max(args["before"], args["context"]),
        max(args["after"], args["context"]),
    )
    use_rg = await _has_rg(runtime)
    cmd = (
        _build_rg_args(args, target, before, after)
        if use_rg
        else _build_grep_args(args, target, before, after)
    )
    script = f'CDPATH= cd -- "$1" || exit 1; exec {shlex.join(cmd)}'
    # Stream stdout and stop early once output exceeds cap so huge workspaces
    # never buffer megabytes into the evaluator.
    process = await runtime.exec(["sh", "-c", script, "search", cwd or "."], {})
    out_chunks = bytearray()
    err_chunks = bytearray()
    cap = _MAX_OUTPUT_BYTES * 2 if args["offset"] else _MAX_OUTPUT_BYTES + 1024
    capped = False

    async def drain_stdout() -> None:
        nonlocal capped
        async for chunk in process.stdout:
            out_chunks.extend(chunk)
            if len(out_chunks) >= cap:
                capped = True
                with contextlib.suppress(Exception):
                    await process.kill()
                return

    async def drain_stderr() -> None:
        async for chunk in process.stderr:
            if len(err_chunks) < 4096:
                err_chunks.extend(chunk)

    try:
        async with asyncio.timeout(60):
            await asyncio.gather(drain_stdout(), drain_stderr())
            exit_code = await process.wait()
    except TimeoutError as error:
        with contextlib.suppress(Exception):
            await process.kill()
        raise ValueError("workspace search timed out after 60s") from error

    if not capped and exit_code not in (0, 1):
        reason = err_chunks.decode(errors="replace").strip()[-1000:]
        if exit_code != 2 or reason:
            raise ValueError(reason or f"search exited with status {exit_code}")

    lines = out_chunks.decode(errors="replace").splitlines()
    if mode in {"count", "count_matches"}:
        lines = [line for line in lines if not line.endswith(":0")]
    if args["offset"]:
        lines = lines[args["offset"] :]
    if args["limit"]:
        lines = lines[: args["limit"]]
    return "\n".join(lines)
