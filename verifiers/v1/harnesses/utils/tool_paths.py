"""Keep native file tools inside the directories the rollout shares."""

import asyncio
import json
import posixpath
from collections.abc import Awaitable, Callable
from pathlib import Path, PurePosixPath
from typing import Any

# Normalize plugin argument spellings (file_path, filePath, Path, Cwd, ...).
_FILE_KEYS = {"filepath", "path", "notebookpath", "target"}
_PATH_KEYS = _FILE_KEYS | {"directory", "dir", "root", "cwd", "workspace"}
_PATCH_KEYS = {"patch", "patchtext", "input"}
_WRITE_KEYS = (
    _PATCH_KEYS
    | {"oldstr", "newstr", "oldstring", "newstring"}
    | {"content", "contents", "text", "edits", "newsource"}
)
_PATCH_HEADERS = {"Add File", "Update File", "Delete File", "Move to", "Move File"}
_READ_ONLY_TOOL_NAMES = (
    {"read", "read_file", "cat"}
    | {"view", "view_file", "view_file_outline", "view_code_item"}
    | {"glob", "grep", "rg", "ripgrep", "search", "find", "find_by_name", "grep_search"}
    | {"list", "ls", "list_dir", "list_directory"}
)


async def validate_workspace_tool_paths(
    arguments: str | dict[str, Any] | None,
    workspace_root: str,
    *,
    tool_name: str | None = None,
    allowed_roots: tuple[str, ...] = (),
    check_volume: Callable[[dict[str, str]], Awaitable[bool]] | None = None,
) -> str | None:
    """Confine native file tools to the mount and read-only skill directories."""
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except ValueError:
            return None
    if not isinstance(arguments, dict):
        return None

    read_only = (tool_name or "").lower() in _READ_ONLY_TOOL_NAMES
    paths: list[str] = []
    for name, value in arguments.items():
        key = name.replace("_", "").lower()
        if key == "cwd" and "command" in arguments:
            continue  # The command itself runs in the workspace.
        if key in _WRITE_KEYS:
            read_only = False
        if not isinstance(value, str) or not value:
            continue
        if key in _PATH_KEYS:
            paths.append(value)
        elif key in _PATCH_KEYS:
            if key == "input" and "***" not in value and tool_name != "apply_patch":
                continue
            before = len(paths)
            move_line = None
            for index, line in enumerate(value.split("\n")):
                marker = line.lstrip()
                if not marker.startswith("***"):
                    continue
                header, _, target = marker[3:].partition(":")
                op = " ".join(header.split())
                # A space marks unchanged text inside an update. Some tools
                # also accept an indented Move to immediately after its header.
                context = move_line is not None and line.startswith(" ")
                if context and (op != "Move to" or index != move_line):
                    continue
                if op in {"Begin Patch", "End Patch", "End of File"}:
                    continue
                if op != "Move to":
                    move_line = index + 1 if op == "Update File" else None
                endpoints = target.split("->") if op == "Move File" else [target]
                endpoints = [p.strip() for p in endpoints]
                valid_move = op != "Move File" or len(endpoints) == 2
                if op not in _PATCH_HEADERS or not valid_move or not all(endpoints):
                    return "access denied: unrecognized patch header"
                paths.extend(endpoints)
            if len(paths) == before:
                return "access denied: no patch path"

    roots = (workspace_root, *allowed_roots) if read_only else (workspace_root,)
    volume_paths = {}
    for raw in paths:
        path = posixpath.join(workspace_root, raw)
        target = PurePosixPath(posixpath.normpath(path))
        root = next((r for r in roots if target.is_relative_to(r)), None)
        if not root or raw.startswith("~") or "\x00" in raw:
            return (
                f"access denied: path {raw!r} is outside workspace {workspace_root!r}"
            )
        # Docker resolves links in the harness mount namespace. FUSE confines
        # links itself, but a parent traversal can depend on a link's target.
        if check_volume:
            volume_paths[path] = root
        elif ".." in raw.split("/"):
            resolved = await asyncio.to_thread(Path(path).resolve)
            if not resolved.is_relative_to(root):
                return f"access denied: path {raw!r} leaves {root!r}"
    if check_volume and volume_paths:
        try:
            if not await check_volume(volume_paths):
                return "access denied: links outside the workspace and named pipes require a workspace shell"
        except (RuntimeError, OSError):
            return "access denied: could not check the shared workspace"
    return None
