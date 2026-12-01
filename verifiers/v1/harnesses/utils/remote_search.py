"""Workspace text search: uses `rg` when present, else falls back to `grep`."""

from __future__ import annotations

import asyncio

from verifiers.v1.runtimes import Runtime


async def search(runtime: Runtime, cwd: str, args: dict) -> str:
    mode = args["output_mode"]
    target = "./-" if args["path"] == "-" else args["path"]
    before, after = (
        max(args["before"], args["context"]),
        max(args["after"], args["context"]),
    )

    rg_args = [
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
        rg_args.extend(["--glob", args["glob"]])
    if args["ignore_case"]:
        rg_args.append("--ignore-case")
    if args["literal"]:
        rg_args.append("--fixed-strings")
    if args["multiline"]:
        rg_args.extend(["--multiline", "--multiline-dotall"])
    if mode == "files_with_matches":
        rg_args.append("--files-with-matches")
    elif mode in {"count", "count_matches"}:
        rg_args.extend(["--count-matches", "--with-filename"])
    else:
        rg_args.extend(["--line-number", "--with-filename", "--no-heading"])
        if before:
            rg_args.extend(["-B", str(before)])
        if after:
            rg_args.extend(["-A", str(after)])
    rg_args.extend(["-e", args["pattern"], "--", target])

    grep_args = ["-r", "-I", "--exclude-dir=.git"]
    if args["glob"]:
        grep_args.append(f"--include={args['glob']}")
    if args["ignore_case"]:
        grep_args.append("-i")
    grep_args.append("-F" if args["literal"] else "-E")
    if mode == "files_with_matches":
        grep_args.append("-l")
    elif mode in {"count", "count_matches"}:
        grep_args.extend(["-c", "-H"])
    else:
        grep_args.extend(["-n", "-H"])
        if before:
            grep_args.extend(["-B", str(before)])
        if after:
            grep_args.extend(["-A", str(after)])
    grep_args.extend(["-e", args["pattern"], "--", target])

    script = (
        'CDPATH= cd -- "$1" || exit 1; shift; n=$1; shift; '
        "if command -v rg >/dev/null 2>&1; then "
        "total=$#; keep=$n; "
        'while [ "$total" -gt "$keep" ]; do '
        '  i=1; for a in "$@"; do [ "$i" -eq 1 ] && set --; [ "$i" -lt "$total" ] && set -- "$@" "$a"; i=$((i+1)); done; '
        "  total=$((total-1)); "
        "done; "
        'exec rg "$@"; '
        "else "
        'shift "$n"; exec grep "$@"; '
        "fi"
    )
    try:
        async with asyncio.timeout(60):
            res = await runtime.run(
                [
                    "sh",
                    "-c",
                    script,
                    "search",
                    cwd or ".",
                    str(len(rg_args)),
                    *rg_args,
                    *grep_args,
                ],
                {},
            )
    except TimeoutError as error:
        raise ValueError("workspace search timed out after 60s") from error
    if res.exit_code not in (0, 1):
        reason = res.stderr.strip()[-1000:]
        if res.exit_code != 2 or reason:
            raise ValueError(reason or f"search exited with status {res.exit_code}")
    lines = res.stdout.splitlines()
    if mode in {"count", "count_matches"}:
        # grep -c prints `file:0` for non-matching files; drop zeros to match rg.
        lines = [line for line in lines if not line.endswith(":0")]
    if args["offset"]:
        lines = lines[args["offset"] :]
    if args["limit"]:
        lines = lines[: args["limit"]]
    out, size = [], 0
    for line in lines:
        size += len(line) + 1
        if size > 100000:
            break
        out.append(line)
    return "\n".join(out)
