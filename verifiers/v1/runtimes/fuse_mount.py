"""FUSE workspace mount backed by `WorkspaceFSClient` and `fusepy`.

Mounts the workspace VM's `workdir` (e.g. `/workspace` or `/app`) inside the Harness VM
at the same path using `fusepy` (`libfuse2` + `/dev/fuse`):
1. `WorkspaceFSClient` executes POSIX workspace FS ops on a `Runtime` via a persistent
   `vf_workspace_fs` stdio worker over `ExecutionConnection`, falling back to POSIX `sh`.
2. `WorkspaceFuseMount` runs `fuse_mount.py` in an isolated child process (`RLIMIT_DATA`),
   forwarding FUSE ops over loopback HTTP to `HarnessSessionServer` `/workspace-fs`.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import contextlib
import errno
import http.client
import itertools
import json
import os
import posixpath
import shlex
import shutil
import stat as stat_mod
import sys
import tempfile
import threading
import time
import urllib.parse
import uuid
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from verifiers.v1.runtimes.runtime import Runtime

_DEFAULT_CACHE_TTL = 15.0
_MAX_STAT_CACHE_ENTRIES = 8192
_MAX_DIR_CACHE_ENTRIES = 512
_FUSE_SUBPROCESS_MEMORY_BYTES = 512 * 1024 * 1024
_FUSE_OP_TIMEOUT = 20.0
_CIRCUIT_BREAKER_THRESHOLD = 3
_CIRCUIT_BREAKER_COOLDOWN = 5.0
_STAT_FMT = "%f %s %h %u %g %X %Y %Z"
_ROOT_SYNTHETIC_ST = {
    "st_mode": stat_mod.S_IFDIR | 0o755,
    "st_size": 4096,
    "st_nlink": 2,
    "st_uid": 0,
    "st_gid": 0,
    "st_atime": 0,
    "st_mtime": 0,
    "st_ctime": 0,
}

FUSE_START_SECONDS = 30


def _b64e(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


def _within_root(path: str, root: str) -> bool:
    return path == root or path.startswith(f"{root}/")


def _prepare_mountpoint(mountpoint: str) -> None:
    """Keep process cwd outside `mountpoint` before mounting/statting to avoid FUSE self-deadlock."""
    with contextlib.suppress(OSError):
        if _within_root(os.getcwd(), mountpoint):
            os.chdir("/")
    os.makedirs(mountpoint, exist_ok=True)


def _parse_stat_line(line: str) -> dict[str, int]:
    f_hex, sz, nl, uid, gid, at, mt, ct = line.split()[:8]
    return {
        "mode": int(f_hex, 16),
        "size": int(sz),
        "nlink": int(nl),
        "uid": int(uid),
        "gid": int(gid),
        "atime": int(at),
        "mtime": int(mt),
        "ctime": int(ct),
    }


def _to_fuse_stat(st: dict[str, Any]) -> dict[str, int]:
    size = int(st.get("size", 0))
    mtime = int(st.get("mtime", 0))
    return {
        "st_mode": int(st["mode"]),
        "st_size": size,
        "st_blocks": (size + 511) // 512,
        "st_nlink": int(st.get("nlink", 1)),
        "st_uid": int(st.get("uid", 0)),
        "st_gid": int(st.get("gid", 0)),
        "st_atime": int(st.get("atime", 0)),
        "st_mtime": mtime,
        "st_ctime": int(st.get("ctime", mtime)),
    }


# ---------------------------------------------------------------------------
# Workspace POSIX FS executor (`vf_workspace_fs` worker + POSIX `sh` fallback)
# ---------------------------------------------------------------------------

_FS_WORKER_NAME = "vf_workspace_fs"
_FS_WORKER_PID = "vf-workspace-fs-0"
_FS_WORKER_SCRIPT = r"""
import base64, errno, itertools, json, os, posixpath, stat, sys

ROOT = os.path.realpath(sys.argv[1])
handles = {}
next_handle = itertools.count(1)
_ST_KEYS = ("mode", "size", "nlink", "uid", "gid", "atime", "mtime", "ctime")

def _st_dict(s):
    return {k: int(getattr(s, f"st_{k}")) for k in _ST_KEYS}

def _abs_path(rel):
    rel = (rel or "").lstrip("/")
    full = posixpath.normpath(posixpath.join(ROOT, rel)) if rel else ROOT
    if full != ROOT and not full.startswith(ROOT + "/"):
        raise OSError(errno.EACCES, "path escapes workspace root")
    return full

def _guard_resolved(full, must_exist, require_regular=False):
    resolved = os.path.realpath(full)
    if resolved != ROOT and not resolved.startswith(ROOT + "/"):
        raise OSError(errno.EACCES, f"resolved path escapes workspace root: {full}")
    exists = os.path.exists(resolved)
    if must_exist and not exists:
        raise OSError(errno.ENOENT, full)
    if require_regular and exists and not stat.S_ISREG(os.stat(resolved).st_mode):
        raise OSError(errno.EINVAL, f"not a regular file: {full}")
    return resolved

def _guard_parent(full):
    parent, base = os.path.split(full)
    return os.path.join(_guard_resolved(parent, must_exist=True), base)

def _handle(req):
    op = req["op"]
    if op in ("read", "write", "fstat", "ftruncate", "fsync", "release"):
        fh = req["fh"]
        if fh not in handles:
            raise OSError(errno.EBADF, "unknown workspace file handle")
        fd = handles[fh]
        if op == "read":
            data = os.pread(fd, int(req["size"]), int(req["offset"]))
            return {"data": base64.b64encode(data).decode("ascii")}
        if op == "write":
            data = base64.b64decode(req["data"])
            # Linux honors O_APPEND on pwrite, including concurrent workspace appends.
            return {"written": os.pwrite(fd, data, int(req["offset"]))}
        if op == "fstat":
            return {"st": _st_dict(os.fstat(fd))}
        if op == "ftruncate":
            os.ftruncate(fd, int(req["size"]))
        elif op == "fsync":
            (os.fdatasync if req["datasync"] else os.fsync)(fd)
        else:
            os.close(handles.pop(fh))
        return {}
    full = _abs_path(req.get("path", ""))
    if op == "open":
        flags = int(req["flags"])
        if flags & os.O_CREAT and flags & os.O_EXCL:
            # Never follow a dangling symlink for exclusive creation.
            safe = _guard_parent(full)
        else:
            safe = _guard_resolved(full, not flags & os.O_CREAT, require_regular=True)
        fd = os.open(safe, flags | os.O_NOFOLLOW | os.O_NONBLOCK, int(req["mode"]) & 0o7777)
        fh = next(next_handle)
        handles[fh] = fd
        return {"fh": fh}
    if op == "stat":
        return {"st": _st_dict(os.lstat(_guard_parent(full)))}
    if op == "readdir":
        resolved = _guard_resolved(full, must_exist=True)
        entries = []
        with os.scandir(resolved) as it:
            for entry in it:
                try:
                    s = entry.stat(follow_symlinks=False)
                except OSError:
                    continue
                entries.append({"name": entry.name, "st": _st_dict(s)})
        return {"entries": entries}
    if op == "readlink":
        return {"target": os.readlink(_guard_parent(full))}
    if op == "truncate":
        os.truncate(_guard_resolved(full, must_exist=True, require_regular=True), int(req["size"]))
        return {}
    if op == "chmod":
        os.chmod(_guard_resolved(full, must_exist=True), int(req["mode"]) & 0o7777)
        return {}
    if op == "chown":
        os.lchown(_guard_parent(full), int(req["uid"]), int(req["gid"]))
        return {}
    if op == "utimens":
        times = req["times"]
        os.utime(_guard_parent(full), tuple(times) if times else None, follow_symlinks=False)
        return {}
    if op == "mkdir":
        os.mkdir(_guard_parent(full), int(req["mode"]) & 0o7777)
        return {}
    if op == "symlink":
        os.symlink(req["target"], _guard_parent(full))
        return {}
    if op == "unlink":
        os.unlink(_guard_parent(full))
        return {}
    if op == "rmdir":
        os.rmdir(_guard_parent(full))
        return {}
    if op == "rename":
        os.replace(_guard_parent(full), _guard_parent(_abs_path(req["dst"])))
        return {}
    raise OSError(errno.ENOSYS, op)

out = sys.stdout.buffer
for raw in sys.stdin.buffer:
    if not raw.strip():
        continue
    req_id = ""
    try:
        req = json.loads(raw)
        req_id = req.get("id", "")
        resp = {"id": req_id, "ok": True, **_handle(req)}
    except OSError as exc:
        resp = {"id": req_id, "ok": False, "errno": exc.errno or errno.EIO, "error": str(exc)}
    except Exception as exc:
        resp = {"id": req_id, "ok": False, "errno": errno.EIO, "error": str(exc)}
    out.write((json.dumps(resp) + "\n").encode())
    out.flush()
"""


@dataclass
class _ShellFile:
    path: str
    identity: str
    flags: int

    def pin(self, *, write: bool) -> str:
        # Each shell invocation must reopen the file. Pin it for this command
        # and fail stale rather than operate on a replacement at the same path.
        q = shlex.quote(self.path)
        redirect = ">>" if write else "<"
        return (
            f"[ -f {q} ] && exec 3{redirect}{q} || exit {errno.ESTALE}; "
            f"[ \"$(stat -Lc '%d:%i' /proc/self/fd/3)\" = {shlex.quote(self.identity)} ] || exit {errno.ESTALE}; "
        )


class WorkspaceFSClient:
    """Async POSIX executor on a workspace `Runtime`.

    Uses a persistent stdio Python worker registered on `ExecutionConnection` when
    Python 3 is available in the workspace (0 process spawns per FUSE RPC, checkpoint/restore
    safe via `ExecutionConnection`), falling back to portable POSIX `sh` otherwise.
    """

    def __init__(
        self,
        runtime: Runtime,
        root: str,
        *,
        bridge: Any = None,
        op_timeout: float = _FUSE_OP_TIMEOUT,
    ) -> None:
        self.runtime = runtime
        self.root = posixpath.normpath(root or "/app")
        self.bridge = bridge
        self.op_timeout = op_timeout
        self._worker_state: str = "unprobed" if bridge is not None else "disabled"
        self._worker_init_lock = asyncio.Lock()
        self._pending: dict[str, asyncio.Future[dict[str, Any]]] = {}
        self._reader_task: asyncio.Task[None] | None = None
        self._stream_seq: int = 0
        self._shell_files: dict[int, _ShellFile] = {}
        # Disjoint from the worker's handles even if the worker exits mid-run.
        self._next_shell_fh = itertools.count(1 << 63)
        self.worker_calls: int = 0
        self.shell_calls: int = 0

    def _abs_path(self, rel: str) -> str:
        rel = (rel or "").lstrip("/")
        full = posixpath.normpath(posixpath.join(self.root, rel)) if rel else self.root
        if not _within_root(full, self.root):
            raise OSError(errno.EACCES, "path escapes workspace root")
        return full

    async def _guard_resolved(
        self, full: str, *, must_exist: bool, require_regular: bool = False
    ) -> str:
        """Ensure symlinks inside the workspace cannot escape `self.root` or target special files."""
        q, root_q = shlex.quote(full), shlex.quote(self.root)
        check_reg = (
            ' && { [ ! -e "$r" ] || [ -f "$r" ] || exit 4; }' if require_regular else ""
        )
        mode = "-e" if must_exist else "-m"
        script = (
            f"r=$(realpath {mode} -- {q} 2>/dev/null || readlink -f -- {q} 2>/dev/null) || exit 2; "
            f'case "$r" in {root_q}|{root_q}/*) ;; *) exit 3;; esac'
            f"{check_reg}; printf '%s' \"$r\""
        )
        res = await self.runtime.run(["sh", "-c", script], {})
        if res.exit_code == 2:
            if must_exist:
                raise OSError(errno.ENOENT, full)
            return full
        if res.exit_code == 3:
            raise OSError(errno.EACCES, f"resolved path escapes workspace root: {full}")
        if res.exit_code == 4:
            raise OSError(errno.EINVAL, f"not a regular file: {full}")
        if res.exit_code != 0:
            raise OSError(errno.EIO, res.stderr)
        return res.stdout or full

    async def _guard_parent(self, full: str) -> str:
        """Confine `dirname(full)` within `self.root` without following a leaf symlink."""
        parent, base = posixpath.split(full)
        return posixpath.join(await self._guard_resolved(parent, must_exist=True), base)

    async def _sh(self, argv: list[str], err_no: int = errno.EIO) -> str:
        res = await self.runtime.run(argv, {})
        if res.exit_code == errno.ESTALE:
            raise OSError(errno.ESTALE, "workspace file was replaced")
        if res.exit_code != 0:
            raise OSError(err_no, res.stderr)
        return res.stdout

    async def _read_range(self, file: _ShellFile, offset: int, size: int) -> bytes:
        if size <= 0:
            return b""
        script = file.pin(write=False) + (
            "dd if=/proc/self/fd/3 bs=65536 iflag=skip_bytes,count_bytes "
            f"skip={offset} count={size} status=none 2>/dev/null || "
            f"tail -c +{offset + 1} -- /proc/self/fd/3 | head -c {size}"
        )
        proc = await self.runtime.exec(["sh", "-c", script], {})
        chunks: list[bytes] = []
        stderr_chunks: list[bytes] = []
        try:

            async def _drain(stream: Any, target: list[bytes]) -> None:
                async for part in stream:
                    target.append(part)

            _, _, rc = await asyncio.gather(
                _drain(proc.stdout, chunks),
                _drain(proc.stderr, stderr_chunks),
                proc.wait(),
            )
            if rc == errno.ESTALE:
                raise OSError(errno.ESTALE, file.path)
            if rc != 0:
                err = b"".join(stderr_chunks).decode(errors="replace")
                raise OSError(errno.EIO, err or f"read_range failed ({rc})")
            return b"".join(chunks)
        finally:
            with contextlib.suppress(Exception):
                await proc.abandon()

    async def _write_range(self, file: _ShellFile, offset: int, data: bytes) -> int:
        tmp = f"/tmp/.vf-wr-{uuid.uuid4().hex}"
        qt = shlex.quote(tmp)
        try:
            await self.runtime.write(tmp, data)
            script = file.pin(write=True)
            if file.flags & os.O_APPEND:
                script += f"cat {qt} >&3"
            else:
                script += (
                    f"dd if={qt} of=/proc/self/fd/3 bs=65536 seek={offset} "
                    "oflag=seek_bytes conv=notrunc status=none 2>/dev/null || "
                    f"dd if={qt} of=/proc/self/fd/3 bs=1 seek={offset} conv=notrunc"
                )
            await self._sh(["sh", "-c", script])
            return len(data)
        finally:
            with contextlib.suppress(Exception):
                await self.runtime.run(["rm", "-f", "--", tmp], {})

    async def close_reader(self) -> None:
        task, self._reader_task = self._reader_task, None
        if task is not None and not task.done():
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await task

    def _start_reader(self) -> bool:
        if self._reader_task is None or self._reader_task.done():
            self._reader_task = asyncio.create_task(self._pump_worker_stdout())
        return True

    async def _ensure_worker(self) -> bool:
        if self._worker_state == "disabled" or self.bridge is None:
            return False
        if self._worker_state == "ready":
            return self._start_reader()
        async with self._worker_init_lock:
            if self._worker_state == "ready":
                return self._start_reader()
            if self._worker_state == "disabled":
                return False
            probe = await self.runtime.run(
                [
                    "sh",
                    "-c",
                    (
                        "for p in python3 /usr/bin/python3 /usr/local/bin/python3; do "
                        'if command -v "$p" >/dev/null 2>&1; then command -v "$p"; exit 0; fi; '
                        "done; exit 1"
                    ),
                ],
                {},
            )
            py = (
                probe.stdout.strip().splitlines()[0]
                if probe.exit_code == 0 and probe.stdout.strip()
                else ""
            )
            if not py:
                self._worker_state = "disabled"
                return False
            if _FS_WORKER_NAME not in self.bridge.commands:
                self.bridge.register(
                    _FS_WORKER_NAME,
                    [py, "-I", "-u", "-c", _FS_WORKER_SCRIPT, self.root],
                    {},
                )
            try:
                await self.bridge.handle(
                    {
                        "request_id": f"fs-open-{uuid.uuid4().hex}",
                        "operation": "open",
                        "process_id": _FS_WORKER_PID,
                        "worker": _FS_WORKER_NAME,
                    },
                    retain_receipt=False,
                )
            except Exception:  # noqa: BLE001
                self._worker_state = "disabled"
                return False
            self._worker_state = "ready"
            return self._start_reader()

    async def _pump_worker_stdout(self) -> None:
        buf = bytearray()
        try:
            while self.bridge is not None and not getattr(self.bridge, "closed", False):
                try:
                    async for seq, chunk in self.bridge.iter_stream(
                        _FS_WORKER_PID, "stdout", after_seq=self._stream_seq
                    ):
                        self._stream_seq = seq
                        buf.extend(chunk)
                        while (nl := buf.find(b"\n")) != -1:
                            line = bytes(buf[:nl])
                            del buf[: nl + 1]
                            if not line.strip():
                                continue
                            try:
                                msg = json.loads(line)
                            except ValueError:
                                continue
                            fut = self._pending.pop(str(msg.get("id", "")), None)
                            if fut is not None and not fut.done():
                                fut.set_result(msg)
                    self._worker_state = "disabled"
                    break
                except asyncio.CancelledError:
                    raise
                except Exception:  # noqa: BLE001
                    await asyncio.sleep(0.05)
        finally:
            for fut in list(self._pending.values()):
                if not fut.done():
                    fut.set_exception(
                        OSError(errno.EIO, "workspace fs worker stream closed")
                    )
            self._pending.clear()

    async def _call_worker(
        self, op: str, path: str = "", **kwargs: Any
    ) -> dict[str, Any]:
        assert self.bridge is not None
        req_id = uuid.uuid4().hex
        line = (
            json.dumps({"id": req_id, "op": op, "path": path, **kwargs}) + "\n"
        ).encode()
        fut: asyncio.Future[dict[str, Any]] = asyncio.get_running_loop().create_future()
        self._pending[req_id] = fut
        try:
            await self.bridge.handle(
                {
                    "request_id": f"fs-req-{req_id}",
                    "operation": "write",
                    "process_id": _FS_WORKER_PID,
                    "data": _b64e(line),
                },
                retain_receipt=False,
            )
            resp = await fut
        finally:
            self._pending.pop(req_id, None)
        if not resp.get("ok", False):
            raise OSError(
                int(resp.get("errno") or errno.EIO), str(resp.get("error") or op)
            )
        self.worker_calls += 1
        resp.pop("id", None)
        resp.pop("ok", None)
        return resp

    async def call(self, op: str, path: str = "", **kwargs: Any) -> dict[str, Any]:
        try:
            async with asyncio.timeout(self.op_timeout):
                if await self._ensure_worker():
                    return await self._call_worker(op, path, **kwargs)
                self.shell_calls += 1
                return await self._call_inner(op, path, **kwargs)
        except TimeoutError as exc:
            raise OSError(errno.ETIMEDOUT, f"workspace-fs {op} timed out") from exc

    async def _call_inner(
        self, op: str, path: str = "", **kwargs: Any
    ) -> dict[str, Any]:
        full = self._abs_path(path)
        if op == "open":
            flags = int(kwargs["flags"])
            create = bool(flags & os.O_CREAT)
            exclusive = create and bool(flags & os.O_EXCL)
            if exclusive:
                safe = await self._guard_parent(full)
            else:
                safe = await self._guard_resolved(
                    full, must_exist=not create, require_regular=True
                )
            q = shlex.quote(safe)
            script = ""
            if create:
                mode = int(kwargs["mode"]) & 0o7777
                # Shell noclobber only protects regular files. Never redirect
                # into an existing FIFO or follow a dangling symlink.
                script = (
                    f"if [ ! -e {q} ] && [ ! -L {q} ] && "
                    f"(umask 077; set -C; : > {q}) 2>/dev/null; then "
                    f"chmod {mode:o} -- {q} || exit 1; "
                )
                if exclusive:
                    script += (
                        f"elif [ -e {q} ] || [ -L {q} ]; then exit {errno.EEXIST}; "
                    )
                script += "fi; "
            else:
                script += f"[ -e {q} ] || exit {errno.ENOENT}; "
            if flags & os.O_TRUNC:
                script += f"truncate -c -s 0 -- {q} || exit 1; "
            if flags & os.O_ACCMODE != os.O_WRONLY:
                script += f"[ -r {q} ] || exit 1; "
            if flags & os.O_ACCMODE != os.O_RDONLY:
                script += f"[ -w {q} ] || exit 1; "
            res = await self.runtime.run(
                ["sh", "-c", script + f"stat -Lc '%d:%i' -- {q}"], {}
            )
            if res.exit_code in (errno.EEXIST, errno.ENOENT):
                raise OSError(res.exit_code, full)
            if res.exit_code:
                raise OSError(errno.EACCES, full)
            fh = next(self._next_shell_fh)
            self._shell_files[fh] = _ShellFile(safe, res.stdout.strip(), flags)
            return {"fh": fh}
        if op in ("read", "write", "fstat", "ftruncate", "fsync", "release"):
            fh = kwargs["fh"]
            file = self._shell_files.get(fh)
            if file is None:
                raise OSError(errno.EBADF, "unknown workspace file handle")
            if op == "release":
                del self._shell_files[fh]
                return {}
            access = file.flags & os.O_ACCMODE
            if op == "read":
                if access == os.O_WRONLY:
                    raise OSError(errno.EBADF, file.path)
                data = await self._read_range(
                    file, int(kwargs["offset"]), int(kwargs["size"])
                )
                return {"data": _b64e(data)}
            if op in ("write", "ftruncate") and access == os.O_RDONLY:
                raise OSError(errno.EBADF, file.path)
            if op == "write":
                written = await self._write_range(
                    file, int(kwargs["offset"]), base64.b64decode(kwargs["data"])
                )
                return {"written": written}
            script = file.pin(write=access != os.O_RDONLY)
            if op == "fstat":
                out = await self._sh(
                    ["sh", "-c", script + f"stat -Lc '{_STAT_FMT}' /proc/self/fd/3"]
                )
                return {"st": _parse_stat_line(out)}
            if op == "fsync":
                script += "sync /proc/self/fd/3"
            else:
                script += f"truncate -s {int(kwargs['size'])} /proc/self/fd/3"
            await self._sh(["sh", "-c", script])
            return {}
        if op == "stat":
            safe = await self._guard_parent(full)
            sq = shlex.quote(safe)
            res = await self.runtime.run(
                ["sh", "-c", f"stat -c '{_STAT_FMT}' -- {sq} 2>/dev/null"], {}
            )
            if res.exit_code != 0 or not res.stdout.strip():
                raise OSError(errno.ENOENT, full)
            return {"st": _parse_stat_line(res.stdout.strip())}
        if op == "readdir":
            resolved = await self._guard_resolved(full, must_exist=True)
            rq = shlex.quote(resolved)
            script = (
                f"cd -- {rq} 2>/dev/null || exit 2; "
                f"find . -maxdepth 1 -mindepth 1 -exec stat --printf='{_STAT_FMT}\\t%n\\0' -- {{}} + 2>/dev/null || "
                "for e in * .*; do "
                '[ "$e" = "." ] || [ "$e" = ".." ] || [ ! -e "$e" -a ! -L "$e" ] && continue; '
                f"s=$(stat -c '{_STAT_FMT}' -- \"$e\" 2>/dev/null) || continue; "
                'printf "%s\\t%s\\0" "$s" "$e"; done'
            )
            res = await self.runtime.run(["sh", "-c", script], {})
            if res.exit_code == 2:
                raise OSError(errno.ENOENT, full)
            raw_out = res.stdout
            records = raw_out.split("\0") if "\0" in raw_out else raw_out.splitlines()
            return {
                "entries": [
                    {"name": name.removeprefix("./"), "st": _parse_stat_line(meta)}
                    for rec in records
                    if "\t" in rec
                    for meta, name in (rec.split("\t", 1),)
                ]
            }
        if op == "truncate":
            resolved = await self._guard_resolved(
                full, must_exist=True, require_regular=True
            )
            await self._sh(["truncate", "-s", str(int(kwargs["size"])), "--", resolved])
            return {}
        if op == "readlink":
            safe = await self._guard_parent(full)
            out = await self._sh(["readlink", "--", safe], errno.EINVAL)
            return {"target": out.rstrip("\n")}
        if op == "chmod":
            resolved = await self._guard_resolved(full, must_exist=True)
            await self._sh(
                ["chmod", f"{int(kwargs['mode']) & 0o7777:o}", "--", resolved]
            )
            return {}
        if op == "chown":
            safe = await self._guard_parent(full)
            uid, gid = int(kwargs["uid"]), int(kwargs["gid"])
            owner = f"{uid if uid != -1 else ''}:{gid if gid != -1 else ''}"
            await self._sh(["chown", "-h", owner, "--", safe], errno.EPERM)
            return {}
        if op == "utimens":
            safe = await self._guard_parent(full)
            if times := kwargs["times"]:
                for flag, t in zip(("-a", "-m"), times, strict=True):
                    await self._sh(["touch", "-ch", flag, "-d", f"@{t}", "--", safe])
            else:
                await self._sh(["touch", "-ch", "--", safe])
            return {}
        if op == "mkdir":
            safe = await self._guard_parent(full)
            mode = int(kwargs["mode"]) & 0o7777
            await self._sh(["mkdir", "-m", f"{mode:o}", "--", safe], errno.EEXIST)
            return {}
        if op == "symlink":
            safe = await self._guard_parent(full)
            await self._sh(["ln", "-s", "--", kwargs["target"], safe])
            return {}
        if op == "unlink":
            safe = await self._guard_parent(full)
            await self._sh(["unlink", "--", safe], errno.EACCES)
            return {}
        if op == "rmdir":
            safe = await self._guard_parent(full)
            await self._sh(["rmdir", "--", safe], errno.ENOTEMPTY)
            return {}
        if op == "rename":
            safe_src = await self._guard_parent(full)
            safe_dst = await self._guard_parent(self._abs_path(kwargs["dst"]))
            await self._sh(["mv", "-fT", "--", safe_src, safe_dst])
            for file in self._shell_files.values():
                if _within_root(file.path, safe_src):
                    file.path = safe_dst + file.path[len(safe_src) :]
            return {}
        raise OSError(errno.ENOSYS, op)


# ---------------------------------------------------------------------------
# Subprocess FUSE daemon (`WorkspaceFuseMount` -> loopback `/workspace-fs`)
# ---------------------------------------------------------------------------


@dataclass
class _CacheEntry:
    value: Any
    expires_at: float


class _HttpFSClient:
    """Thread-safe keep-alive HTTP client posting FUSE ops to local `/workspace-fs`."""

    def __init__(
        self, url: str, secret: str, *, timeout: float = _FUSE_OP_TIMEOUT + 5.0
    ) -> None:
        parts = urllib.parse.urlsplit(url)
        self._host = parts.hostname or "127.0.0.1"
        self._port = parts.port or 80
        self._path = parts.path or "/workspace-fs"
        self._timeout = timeout
        self._headers = {
            "Authorization": f"Bearer {secret}",
            "Content-Type": "application/json",
        }
        self._local = threading.local()

    def call(self, op: str, path: str = "", **kwargs: Any) -> dict[str, Any]:
        body = json.dumps({"op": op, "path": path, **kwargs}).encode()
        for attempt in range(2):
            try:
                conn = getattr(self._local, "conn", None)
                if conn is None:
                    conn = http.client.HTTPConnection(
                        self._host, self._port, timeout=self._timeout
                    )
                    self._local.conn = conn
                conn.request("POST", self._path, body=body, headers=self._headers)
                resp = conn.getresponse()
                data = json.loads(resp.read())
                break
            except TimeoutError as exc:
                self._reset()
                raise OSError(
                    errno.ETIMEDOUT, str(exc or "workspace-fs timeout")
                ) from exc
            except (OSError, http.client.HTTPException, ValueError) as exc:
                self._reset()
                # A lost reply doesn't mean the workspace didn't apply the
                # request. Replaying even an open can leak a handle or truncate.
                if attempt or op not in (
                    "stat",
                    "fstat",
                    "readdir",
                    "readlink",
                    "read",
                ):
                    raise OSError(errno.EIO, str(exc)) from exc
        if resp.status >= 400 or not data.get("ok"):
            raise OSError(
                int(data.get("errno") or errno.EIO),
                str(data.get("error") or f"HTTP {resp.status}"),
            )
        return data

    def _reset(self) -> None:
        conn, self._local.conn = getattr(self._local, "conn", None), None
        if conn is not None:
            with contextlib.suppress(Exception):
                conn.close()


def _lru_put(cache: OrderedDict[Any, Any], key: Any, value: Any, cap: int) -> None:
    cache[key] = value
    cache.move_to_end(key)
    while len(cache) > cap:
        cache.popitem(last=False)


def _make_fuse_ops(
    rpc: Any,
    *,
    ready_path: str = "",
    pid_path: str = "",
    mountpoint: str = "/workspace",
    invalidate_file: str | None = None,
    cache_ttl: float = _DEFAULT_CACHE_TTL,
) -> Any:
    """Build a `fuse.Operations` instance lazily so host imports do not require libfuse."""
    from fuse import FuseOSError, Operations

    mount_root = posixpath.normpath(mountpoint or "/workspace")

    class _WorkspaceFuseOps(Operations):
        def __init__(self) -> None:
            self.rpc = rpc
            self.ready_path = ready_path
            self.pid_path = pid_path
            self.mountpoint = mount_root
            self.invalidate_file = invalidate_file
            self.cache_ttl = cache_ttl
            self._seen_invalidate_ns = 0
            self._cache_epoch = 0
            self._cache_lock = threading.Lock()
            self._stat_cache: OrderedDict[str, _CacheEntry] = OrderedDict()
            self._dir_cache: OrderedDict[str, _CacheEntry] = OrderedDict()
            self._consecutive_failures = 0
            self._circuit_open_until = 0.0

        def init(self, path: str) -> None:
            if self.pid_path:
                Path(self.pid_path).write_text(str(os.getpid()))
            if self.ready_path:
                ready_tmp = f"{self.ready_path}.tmp"
                Path(ready_tmp).write_text("OK\n")
                os.replace(ready_tmp, self.ready_path)

        def _check_invalidation(self) -> None:
            if not self.invalidate_file:
                return
            try:
                mtime = os.stat(self.invalidate_file).st_mtime_ns
            except OSError:
                return
            with self._cache_lock:
                if mtime != self._seen_invalidate_ns:
                    self._seen_invalidate_ns = mtime
                    self._cache_epoch += 1
                    self._stat_cache.clear()
                    self._dir_cache.clear()
                    self._consecutive_failures = 0
                    self._circuit_open_until = 0.0

        def invalidate_cache(self) -> None:
            self._invalidate(None)
            with self._cache_lock:
                self._consecutive_failures = 0
                self._circuit_open_until = 0.0

        def _invalidate(
            self, rel_path: str | None = None, *, subtree: bool = False
        ) -> None:
            with self._cache_lock:
                self._cache_epoch += 1
                if rel_path is None:
                    self._stat_cache.clear()
                    self._dir_cache.clear()
                    return
                rel = rel_path.lstrip("/")
                parent = posixpath.dirname(rel) if rel else ""
                for key in (rel, parent):
                    self._stat_cache.pop(key, None)
                    self._dir_cache.pop(key, None)
                if subtree and rel:
                    prefix = f"{rel}/"
                    for cache in (self._stat_cache, self._dir_cache):
                        for k in [k for k in cache if k.startswith(prefix)]:
                            cache.pop(k, None)

        def _record_failure(self, transport_error: bool) -> None:
            with self._cache_lock:
                if transport_error:
                    self._consecutive_failures += 1
                    if self._consecutive_failures >= _CIRCUIT_BREAKER_THRESHOLD:
                        self._circuit_open_until = (
                            time.monotonic() + _CIRCUIT_BREAKER_COOLDOWN
                        )
                else:
                    self._consecutive_failures = 0

        def _rpc(self, op: str, path: str = "", **kwargs: Any) -> dict[str, Any]:
            with self._cache_lock:
                if op != "release" and time.monotonic() < self._circuit_open_until:
                    raise FuseOSError(errno.EIO)
            try:
                res = self.rpc.call(op, path.lstrip("/"), **kwargs)
            except OSError as exc:
                code = exc.errno or errno.EIO
                self._record_failure(code in (errno.EIO, errno.ETIMEDOUT))
                raise FuseOSError(code) from exc
            except Exception as exc:
                self._record_failure(True)
                raise FuseOSError(errno.EIO) from exc
            with self._cache_lock:
                self._consecutive_failures = 0
                self._circuit_open_until = 0.0
            return res

        def _lookup_cached_stat(
            self, rel: str, parent: str, now: float
        ) -> dict[str, int] | None:
            with self._cache_lock:
                cached = self._stat_cache.get(rel)
                dir_cached = self._dir_cache.get(parent) if rel else None
            if cached is not None and cached.expires_at > now:
                return cached.value
            if dir_cached is not None and dir_cached.expires_at > now:
                leaf = posixpath.basename(rel)
                for item in dir_cached.value:
                    if item["name"] == leaf:
                        st = _to_fuse_stat(item["st"])
                        with self._cache_lock:
                            _lru_put(
                                self._stat_cache,
                                rel,
                                _CacheEntry(st, dir_cached.expires_at),
                                _MAX_STAT_CACHE_ENTRIES,
                            )
                        return st
            # A background workspace job can create files between tool calls.
            # A cached directory listing is never authoritative for absence.
            return None

        def _cached_stat(self, path: str) -> dict[str, int]:
            self._check_invalidation()
            rel = path.lstrip("/")
            now = time.monotonic()
            parent = posixpath.dirname(rel) if rel else ""
            if (hit := self._lookup_cached_stat(rel, parent, now)) is not None:
                return hit
            if rel and "/" not in rel:
                try:
                    self._cached_readdir("")
                except FuseOSError as exc:
                    if exc.errno in (errno.ETIMEDOUT, errno.EIO):
                        raise
                else:
                    if (hit := self._lookup_cached_stat(rel, "", now)) is not None:
                        return hit
            with self._cache_lock:
                epoch = self._cache_epoch
            st = _to_fuse_stat(self._rpc("stat", rel)["st"])
            self._check_invalidation()
            with self._cache_lock:
                if self._cache_epoch == epoch:
                    _lru_put(
                        self._stat_cache,
                        rel,
                        _CacheEntry(st, now + self.cache_ttl),
                        _MAX_STAT_CACHE_ENTRIES,
                    )
            return st

        def _cached_readdir(self, path: str) -> list[dict[str, Any]]:
            self._check_invalidation()
            rel = path.lstrip("/")
            now = time.monotonic()
            with self._cache_lock:
                cached = self._dir_cache.get(rel)
                epoch = self._cache_epoch
            if cached is not None and cached.expires_at > now:
                return cached.value
            entries = self._rpc("readdir", rel)["entries"]
            exp = now + self.cache_ttl
            self._check_invalidation()
            with self._cache_lock:
                if self._cache_epoch == epoch:
                    _lru_put(
                        self._dir_cache,
                        rel,
                        _CacheEntry(entries, exp),
                        _MAX_DIR_CACHE_ENTRIES,
                    )
                    for item in entries:
                        child = f"{rel}/{item['name']}" if rel else item["name"]
                        _lru_put(
                            self._stat_cache,
                            child,
                            _CacheEntry(_to_fuse_stat(item["st"]), exp),
                            _MAX_STAT_CACHE_ENTRIES,
                        )
            return entries

        def getattr(self, path: str, fi: Any = None) -> dict[str, int]:
            if path == "/":
                return dict(_ROOT_SYNTHETIC_ST)
            if fi and fi.fh:
                return _to_fuse_stat(self._rpc("fstat", fh=fi.fh)["st"])
            return self._cached_stat(path)

        def access(self, path: str, amode: int) -> int:
            if path != "/":
                self._cached_stat(path)
            return 0

        def readdir(self, path: str, fh: int) -> list[str]:
            return [".", "..", *(item["name"] for item in self._cached_readdir(path))]

        def open(self, path: str, fi: Any) -> int:
            fi.fh = self._rpc("open", path, flags=fi.flags, mode=0o666)["fh"]
            if fi.flags & (os.O_TRUNC | os.O_CREAT):
                self._invalidate(path)
            return 0

        def create(self, path: str, mode: int, fi: Any) -> int:
            # Reserve the name in the workspace before returning success to the kernel.
            fi.fh = self._rpc("open", path, flags=fi.flags | os.O_CREAT, mode=mode)[
                "fh"
            ]
            self._invalidate(path)
            return 0

        def read(self, path: str, size: int, offset: int, fi: Any) -> bytes:
            res = self._rpc("read", fh=fi.fh, offset=offset, size=size)
            return base64.b64decode(res["data"])

        def write(self, path: str, data: bytes, offset: int, fi: Any) -> int:
            res = self._rpc("write", fh=fi.fh, offset=offset, data=_b64e(data))
            self._invalidate(path)
            return res["written"]

        def release(self, path: str, fi: Any) -> int:
            self._rpc("release", fh=fi.fh)
            return 0

        def truncate(self, path: str, length: int, fi: Any = None) -> int:
            if fi is None:
                self._rpc("truncate", path, size=length)
            else:
                self._rpc("ftruncate", fh=fi.fh, size=length)
            self._invalidate(path)
            return 0

        def chmod(self, path: str, mode: int) -> int:
            self._rpc("chmod", path, mode=mode)
            self._invalidate(path)
            return 0

        def fsync(self, path: str, datasync: int, fi: Any) -> int:
            self._rpc("fsync", fh=fi.fh, datasync=datasync)
            return 0

        def chown(self, path: str, uid: int, gid: int) -> int:
            self._rpc("chown", path, uid=uid, gid=gid)
            self._invalidate(path)
            return 0

        def mkdir(self, path: str, mode: int) -> int:
            self._rpc("mkdir", path, mode=mode)
            self._invalidate(path)
            return 0

        def unlink(self, path: str) -> int:
            self._rpc("unlink", path)
            self._invalidate(path)
            return 0

        def rmdir(self, path: str) -> int:
            self._rpc("rmdir", path)
            self._invalidate(path, subtree=True)
            return 0

        def rename(self, old: str, new: str) -> int:
            self._rpc("rename", old, dst=new.lstrip("/"))
            self._invalidate(old, subtree=True)
            self._invalidate(new, subtree=True)
            return 0

        def _confine_symlink_target(self, link_path: str, raw_target: str) -> str:
            """Ensure a symlink resolved by the harness kernel stays inside `self.mountpoint`."""
            if not raw_target:
                raise FuseOSError(errno.EINVAL)
            rel_dir = posixpath.dirname(link_path.lstrip("/"))
            link_dir = (
                posixpath.normpath(posixpath.join(self.mountpoint, rel_dir))
                if rel_dir
                else self.mountpoint
            )
            resolved = (
                posixpath.normpath(raw_target)
                if raw_target.startswith("/")
                else posixpath.normpath(posixpath.join(link_dir, raw_target))
            )
            if not _within_root(resolved, self.mountpoint):
                raise FuseOSError(errno.EACCES)
            return raw_target

        def readlink(self, path: str) -> str:
            return self._confine_symlink_target(
                path, str(self._rpc("readlink", path)["target"])
            )

        def symlink(self, target: str, source: str) -> int:
            self._confine_symlink_target(target, source)
            self._rpc("symlink", target, target=source)
            self._invalidate(target)
            return 0

        def utimens(self, path: str, times: Any = None) -> int:
            self._rpc("utimens", path, times=times)
            self._invalidate(path)
            return 0

        def getxattr(self, path: str, name: str, position: int = 0) -> bytes:
            raise FuseOSError(errno.ENODATA)

        def listxattr(self, path: str) -> list[str]:
            return []

        def statfs(self, path: str) -> dict[str, int]:
            return {
                "f_bsize": 4096,
                "f_frsize": 4096,
                "f_blocks": 1024 * 1024,
                "f_bfree": 512 * 1024,
                "f_bavail": 512 * 1024,
                "f_files": 1024 * 1024,
                "f_ffree": 512 * 1024,
                "f_favail": 512 * 1024,
                "f_namemax": 255,
            }

    return _WorkspaceFuseOps()


class WorkspaceFuseMount:
    """Isolated subprocess `fusepy` mount managed by `HarnessSessionServer` inside the Harness VM."""

    def __init__(
        self,
        *,
        remote_root: str = "/app",
        mountpoint: str | None = None,
        cache_ttl: float = _DEFAULT_CACHE_TTL,
        url: str = "",
        secret: str = "",
        max_memory_bytes: int = _FUSE_SUBPROCESS_MEMORY_BYTES,
    ) -> None:
        self.remote_root = posixpath.normpath(remote_root or "/app")
        self.mountpoint = posixpath.normpath(mountpoint or self.remote_root)
        self.cache_ttl = cache_ttl
        self.url = url
        self.secret = secret
        self.max_memory_bytes = max_memory_bytes
        self._proc: asyncio.subprocess.Process | None = None
        self._tmp_dir: str | None = None
        self._invalidate_path: str | None = None
        self._mounted = False
        self._stats_lock = threading.Lock()
        self._calls: int = 0
        self._total_s: float = 0.0
        self._ops_count: dict[str, int] = {}

    def record_op(self, op: str, dt: float) -> None:
        with self._stats_lock:
            self._calls += 1
            self._total_s += dt
            self._ops_count[op] = self._ops_count.get(op, 0) + 1

    def snapshot_stats(self) -> dict[str, Any]:
        with self._stats_lock:
            return {
                "calls": self._calls,
                "total_s": round(self._total_s, 3),
                "ops": dict(self._ops_count),
            }

    def invalidate_cache(self) -> None:
        if self._invalidate_path:
            with contextlib.suppress(OSError):
                Path(self._invalidate_path).write_text(f"{time.time_ns()}\n")

    async def mount(self) -> None:
        if self._mounted:
            return
        if not self.url:
            raise ValueError("WorkspaceFuseMount requires a loopback /workspace-fs url")
        _prepare_mountpoint(self.mountpoint)

        tmp_dir = self._tmp_dir = tempfile.mkdtemp(prefix="vf-fuse-subproc-")
        ready_path = f"{tmp_dir}/ready"
        pid_path = f"{tmp_dir}/pid"
        invalidate_path = self._invalidate_path = f"{tmp_dir}/invalidate"

        cmd = [
            sys.executable,
            "-I",
            str(Path(__file__).resolve()),
            "--mountpoint",
            self.mountpoint,
            "--url",
            self.url,
            "--invalidate",
            invalidate_path,
            "--ready",
            ready_path,
            "--pid",
            pid_path,
            "--cache-ttl",
            str(self.cache_ttl),
            "--max-memory-bytes",
            str(self.max_memory_bytes),
        ]
        log_fd = os.open(
            f"{tmp_dir}/fuse.log", os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600
        )
        try:
            self._proc = await asyncio.create_subprocess_exec(
                *cmd,
                stdout=log_fd,
                stderr=log_fd,
                env={**os.environ, "VF_FUSE_SECRET": self.secret},
                cwd="/",
                start_new_session=True,
            )
        finally:
            os.close(log_fd)

        deadline = time.monotonic() + FUSE_START_SECONDS
        while True:
            if Path(ready_path).exists():
                if Path(ready_path).read_text().strip() == "OK":
                    self._mounted = True
                    return
                break
            if self._proc.returncode is not None or time.monotonic() > deadline:
                break
            await asyncio.sleep(0.05)

        log_tail = ""
        with contextlib.suppress(OSError):
            log_tail = Path(f"{tmp_dir}/fuse.log").read_text(errors="replace")[-800:]
        await self.unmount()
        raise RuntimeError(
            f"subprocess workspace FUSE mount at {self.mountpoint} failed: {log_tail.strip() or 'timeout'}"
        )

    async def pause(self) -> None:
        self.invalidate_cache()

    async def resume(self) -> None:
        self.invalidate_cache()

    async def unmount(self) -> None:
        was_mounted, self._mounted = self._mounted, False
        self.invalidate_cache()
        if was_mounted:
            for cmd in (
                ["fusermount3", "-uz", self.mountpoint],
                ["fusermount", "-uz", self.mountpoint],
                ["umount", "-l", self.mountpoint],
            ):
                with contextlib.suppress(OSError, TimeoutError):
                    proc = await asyncio.create_subprocess_exec(
                        *cmd,
                        stdout=asyncio.subprocess.DEVNULL,
                        stderr=asyncio.subprocess.DEVNULL,
                    )
                    if await asyncio.wait_for(proc.wait(), timeout=5) == 0:
                        break
        if self._proc is not None and self._proc.returncode is None:
            with contextlib.suppress(ProcessLookupError):
                self._proc.terminate()
            try:
                await asyncio.wait_for(self._proc.wait(), timeout=3)
            except TimeoutError:
                with contextlib.suppress(ProcessLookupError):
                    self._proc.kill()
                with contextlib.suppress(Exception):
                    await asyncio.wait_for(self._proc.wait(), timeout=2)
        self._proc = None
        if self._tmp_dir:
            shutil.rmtree(self._tmp_dir, ignore_errors=True)
            self._tmp_dir = None


def _main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mountpoint", required=True)
    parser.add_argument("--url", required=True)
    parser.add_argument("--invalidate", default="")
    parser.add_argument("--ready", required=True)
    parser.add_argument("--pid", required=True)
    parser.add_argument("--cache-ttl", type=float, default=_DEFAULT_CACHE_TTL)
    parser.add_argument(
        "--max-memory-bytes", type=int, default=_FUSE_SUBPROCESS_MEMORY_BYTES
    )
    args = parser.parse_args()
    from fuse import FUSE

    if args.max_memory_bytes > 0:
        with contextlib.suppress(Exception):
            import resource

            _soft, hard = resource.getrlimit(resource.RLIMIT_DATA)
            cap = (
                args.max_memory_bytes
                if hard == resource.RLIM_INFINITY
                else min(args.max_memory_bytes, hard)
            )
            resource.setrlimit(resource.RLIMIT_DATA, (cap, hard))

    mountpoint = posixpath.normpath(args.mountpoint)
    _prepare_mountpoint(mountpoint)

    rpc = _HttpFSClient(args.url, os.environ.pop("VF_FUSE_SECRET", ""))
    ops = _make_fuse_ops(
        rpc,
        ready_path=args.ready,
        pid_path=args.pid,
        mountpoint=mountpoint,
        invalidate_file=args.invalidate or None,
        cache_ttl=args.cache_ttl,
    )
    FUSE(
        ops,
        mountpoint,
        raw_fi=True,
        foreground=True,
        nothreads=False,
        allow_other=True,
        nonempty=True,
        direct_io=True,
        entry_timeout=0,
        attr_timeout=0,
        negative_timeout=0,
    )


if __name__ == "__main__":
    _main()
