"""Read regular task files relative to an open directory without following symlinks."""

from __future__ import annotations

import errno
import os
import stat
from pathlib import Path, PurePosixPath

FLAGS = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC


def _open(root: Path | str, rel: str) -> int | None:
    """`rel` under `root` opened one component at a time, none followed through a link; None when there is none."""
    path = PurePosixPath(rel)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError(f"{rel}: not a path inside the task folder")
    try:
        fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
    except FileNotFoundError:
        return None
    for part in path.parts:
        try:
            child = os.open(part, FLAGS, dir_fd=fd)
        except FileNotFoundError:
            return None
        except OSError as error:
            if error.errno == errno.ELOOP:
                raise ValueError(f"{rel}: {part} is a link") from None
            raise
        finally:
            os.close(fd)
        fd = child
    return fd


def _content(fd: int, rel: str) -> bytes:
    info = os.fstat(fd)
    if not stat.S_ISREG(info.st_mode):
        raise ValueError(f"{rel}: not a regular file")
    if info.st_nlink > 1:
        raise ValueError(f"{rel}: the file has {info.st_nlink} names (a hard link)")
    with os.fdopen(os.dup(fd), "rb") as handle:
        return handle.read()


def read(root: Path | str, rel: str) -> bytes | None:
    """The file `rel` of the task folder `root`, None when it has none."""
    fd = _open(root, rel)
    if fd is None:
        return None
    try:
        return _content(fd, rel)
    finally:
        os.close(fd)


def files(root: Path | str, rel: str) -> dict[str, bytes]:
    """The regular files at `rel` of the task folder `root` by their path in it: `rel` itself when it is a file, else
    every file under it (in path order); empty when there is nothing there. A link anywhere under it raises."""
    name = PurePosixPath(rel).as_posix()
    fd = _open(root, name)
    if fd is None:
        return {}
    found: dict[str, bytes] = {}
    try:
        if stat.S_ISDIR(os.fstat(fd).st_mode):
            _walk(fd, name, found)
        else:
            found[name] = _content(fd, name)
    finally:
        os.close(fd)
    return dict(sorted(found.items()))


def _walk(directory: int, name: str, found: dict[str, bytes]) -> None:
    with os.scandir(directory) as entries:
        names = [(entry.name, entry.is_symlink()) for entry in entries]
    for entry, link in names:
        path = f"{name}/{entry}"
        if link:
            raise ValueError(f"{path}: a link")
        fd = os.open(entry, FLAGS, dir_fd=directory)
        try:
            if stat.S_ISDIR(os.fstat(fd).st_mode):
                _walk(fd, path, found)
            else:
                found[path] = _content(fd, path)
        finally:
            os.close(fd)
