"""Adapt Claude's shell completion file and Poppler handles across VM roots."""

import os
import re
import uuid
from pathlib import Path

from verifiers.v1.harnesses.utils.process_proxy import (
    relay_exec,
    run_process,
    run_proxy,
    run_with_output_prefix,
)
from verifiers.v1.runtimes.session_client import SessionClient


def _publish(path: Path, data: bytes) -> None:
    with path.open("xb") as file:
        file.write(data)


async def shell(client: SessionClient, root: Path, script: str) -> int:
    # Claude appends this redirection to its generated script. Redirect only
    # that final report, never a path mentioned inside the user's command.
    match = re.search(r" && pwd -P >\| (/tmp/claude-[0-9a-f]+-cwd)\Z", script)
    scratch = None
    if match:
        scratch = f"/tmp/vf-{uuid.uuid4().hex}"
        script = script[: match.start(1)] + f"{scratch}/cwd"
    status, files = await run_process(
        client,
        {
            "argv": ["/bin/bash", "-c", script],
            "cwd": os.getcwd(),
            "output_dir": scratch,
            "output_limit": 4096,
        },
        root=root,
    )
    if match and not status and "cwd" in files:
        raw = files["cwd"]
        if len(raw) > 4096 or b"\0" in raw:
            raise ValueError("invalid shell directory report")
        cwd = Path(os.fsdecode(raw.removesuffix(b"\n")))
        if not cwd.is_relative_to(root) or ".." in cwd.parts:
            cwd = root
        _publish(Path(match[1]), os.fsencode(cwd) + b"\n")
    return status


async def render(
    client: SessionClient, root: Path, config: Path, args: list[str]
) -> int:
    if args == ["-v"]:
        status, _ = await run_process(
            client, {"argv": ["pdftoppm", "-v"], "cwd": os.getcwd()}, root=root
        )
        return status
    target = Path(args[-1])
    directory = target.parent.resolve(strict=True)
    if (
        target.name != "page"
        or not directory.is_relative_to(config / "projects")
        or directory.parent.name != "tool-results"
        or not directory.name.startswith("pdf-")
        or not re.fullmatch(r"/(?:proc/self|dev)/fd/(?:[3-9]|[1-9][0-9]+)", args[-2])
    ):
        raise ValueError("unexpected PDF input or output path")
    status, files = await run_with_output_prefix(
        client, root, ["pdftoppm", *args[:-1]], target.name
    )
    if status:
        return status
    if not files or not all(re.fullmatch(r"page-[0-9]+\.jpg", name) for name in files):
        raise ValueError("unexpected PDF renderer output")
    for path, data in files.items():
        _publish(directory / path, data)
    return status


async def execute(
    client: SessionClient, root: Path, config: Path, argv: list[str]
) -> int:
    if argv[0] == "--exec":
        _, _, exe, _, *args = argv
        if Path(exe).name == "pdftoppm":
            return await render(client, root, config, args)
        if Path(exe).name == "bash" and args and args[-1].endswith("-cwd"):
            return await shell(client, root, args[-1])
        return await relay_exec(client, root, argv[1:])
    if argv[0] == "bash":
        return await shell(client, root, argv[1])
    return await render(client, root, config, argv[1:])


if __name__ == "__main__":
    run_proxy(execute)
