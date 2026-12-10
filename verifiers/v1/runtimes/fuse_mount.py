"""FUSE workspace mount backed by portable POSIX `sh` via `fusepy`.

Mounts the workspace VM's `workdir` (e.g. `/workspace` or `/app`) directly inside the
Harness VM at the same path using `fusepy` (`libfuse2` + `/dev/fuse`). Harnesses then
run their own native file, search, patch, image, notebook, and PDF tools directly on
POSIX paths while shell commands run in the Workspace VM.

This file is both:
1. A host-side module (`WorkspaceFSClient` executes sh-only POSIX ops on a `Runtime`,
   and `WorkspaceFuseHandle` launches/stops the mount inside a remote Harness VM).
2. A self-contained Python script uploaded into the Harness VM and run as
   `python3 -I fuse_mount.py --mountpoint /workspace --url http://127.0.0.1:<relay>/workspace-fs ...`,
   forwarding FUSE ops through the harness's loopback `Relay` to `/workspace-fs`.
"""

from __future__ import annotations

import argparse
import base64
import contextlib
import errno
import http.client
import json
import os
import posixpath
import shlex
import stat as stat_mod
import threading
import time
import urllib.parse
import uuid
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from verifiers.v1.runtimes.runtime import Runtime

_DEFAULT_CACHE_TTL = 15.0
_LARGE_FILE_THRESHOLD = 2 * 1024 * 1024
"""Files up to 2 MiB buffer whole-file in memory; larger files use ranged chunk I/O."""
_RANGE_CHUNK_SIZE = 1024 * 1024
"""Aligned 1 MiB read window for large files."""
_RANGE_CACHE_CHUNKS = 4
"""Per-handle LRU chunk count (4 MiB max read cache per open large file)."""
_WRITE_FLUSH_BYTES = 2 * 1024 * 1024
"""Flush contiguous dirty range writes on large files once buffered bytes reach 2 MiB."""
_MAX_STAT_CACHE_ENTRIES = 8192
"""Maximum cached stat entries before LRU eviction."""
_MAX_DIR_CACHE_ENTRIES = 512
"""Maximum cached directory listings before LRU eviction."""
_MAX_TOTAL_BUFFERED_BYTES = 64 * 1024 * 1024
"""Maximum aggregate in-memory file buffer across open FUSE handles before promoting to ranged I/O."""
_FUSE_SUBPROCESS_MEMORY_BYTES = 512 * 1024 * 1024
"""Virtual/resident address-space ceiling for the isolated FUSE daemon subprocess."""
_FUSE_OP_TIMEOUT = 20.0
"""Per-operation workspace FS timeout (seconds) so hung workspace VMs fail fast."""
_CIRCUIT_BREAKER_THRESHOLD = 3
"""Consecutive transport/timeout failures before short-circuiting FUSE RPCs."""
_CIRCUIT_BREAKER_COOLDOWN = 5.0
"""Seconds to fast-fail FUSE RPCs with EIO while the workspace circuit is open."""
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

FUSE_ROOT = "/tmp/vf-fuse"
FUSE_START_SECONDS = 30
FUSE_INVALIDATE_HEADER = "x-vf-fs-invalidate"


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
# Host-side sh-only workspace FS executor
# ---------------------------------------------------------------------------


_FS_WORKER_NAME = "vf_workspace_fs"
_FS_WORKER_PID = "vf-workspace-fs-0"
_FS_WORKER_SCRIPT = r"""
import base64, errno, json, os, posixpath, stat, sys

ROOT = os.path.realpath(sys.argv[1])

def _st_dict(s):
    return {
        "mode": int(s.st_mode),
        "size": int(s.st_size),
        "nlink": int(s.st_nlink),
        "uid": int(s.st_uid),
        "gid": int(s.st_gid),
        "atime": int(s.st_atime),
        "mtime": int(s.st_mtime),
        "ctime": int(s.st_ctime),
    }

def _abs_path(rel):
    rel = (rel or "").lstrip("/")
    full = posixpath.normpath(posixpath.join(ROOT, rel)) if rel else ROOT
    if full != ROOT and not full.startswith(ROOT + "/"):
        raise OSError(errno.EACCES, "path escapes workspace root")
    return full

def _guard_resolved(full, must_exist, require_regular=False):
    if must_exist and not os.path.exists(full):
        raise OSError(errno.ENOENT, full)
    resolved = os.path.realpath(full)
    if resolved != ROOT and not resolved.startswith(ROOT + "/"):
        raise OSError(errno.EACCES, f"resolved path escapes workspace root: {full}")
    if require_regular and os.path.exists(resolved):
        if not stat.S_ISREG(os.stat(resolved).st_mode):
            raise OSError(errno.EINVAL, f"not a regular file: {full}")
    return resolved

def _handle(req):
    op = req["op"]
    full = _abs_path(req.get("path", ""))
    if op == "stat":
        return {"st": _st_dict(os.lstat(full))}
    if op == "readdir":
        entries = []
        with os.scandir(full) as it:
            for entry in it:
                try:
                    s = entry.stat(follow_symlinks=False)
                except OSError:
                    continue
                entries.append({"name": entry.name, "st": _st_dict(s)})
        return {"entries": entries}
    if op in ("read_all", "read_bytes"):
        resolved = _guard_resolved(full, must_exist=True, require_regular=True)
        max_b = int(req.get("max_bytes", 2 * 1024 * 1024))
        with open(resolved, "rb") as f:
            data = f.read(max_b + 1)
        if len(data) > max_b:
            raise OSError(errno.EFBIG, "file exceeds inline buffer limit")
        return {"data": base64.b64encode(data).decode("ascii")}
    if op in ("read_range", "read_range_bytes", "read"):
        resolved = _guard_resolved(full, must_exist=True, require_regular=True)
        off = int(req.get("offset", 0))
        size = int(req.get("size", 1048576))
        if size <= 0:
            return {"data": ""}
        with open(resolved, "rb") as f:
            f.seek(off)
            data = f.read(size)
        return {"data": base64.b64encode(data).decode("ascii")}
    if op in ("write_all", "write_bytes"):
        resolved = _guard_resolved(full, must_exist=False, require_regular=True)
        os.makedirs(os.path.dirname(resolved) or "/", exist_ok=True)
        data = base64.b64decode(req["data"])
        with open(resolved, "wb") as f:
            f.write(data)
        return {"size": len(data)}
    if op in ("write_range", "write_range_bytes", "write"):
        resolved = _guard_resolved(full, must_exist=False, require_regular=True)
        os.makedirs(os.path.dirname(resolved) or "/", exist_ok=True)
        off = int(req.get("offset", 0))
        data = base64.b64decode(req["data"])
        trunc = bool(req.get("truncate", False))
        flags = os.O_WRONLY | os.O_CREAT | (os.O_TRUNC if trunc else 0)
        fd = os.open(resolved, flags, 0o644)
        try:
            if data:
                os.lseek(fd, off, os.SEEK_SET)
                written = 0
                mv = memoryview(data)
                while written < len(data):
                    written += os.write(fd, mv[written:])
        finally:
            os.close(fd)
        return {"written": len(data)}
    if op == "create_excl":
        resolved = _guard_resolved(full, must_exist=False, require_regular=True)
        os.makedirs(os.path.dirname(resolved) or "/", exist_ok=True)
        fd = os.open(resolved, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
        os.close(fd)
        return {}
    if op == "create":
        resolved = _guard_resolved(full, must_exist=False, require_regular=True)
        os.makedirs(os.path.dirname(resolved) or "/", exist_ok=True)
        with open(resolved, "wb"):
            pass
        return {}
    if op == "readlink":
        return {"target": os.readlink(full)}
    if op == "truncate":
        resolved = _guard_resolved(full, must_exist=True, require_regular=True)
        os.truncate(resolved, int(req["size"]))
        return {}
    if op == "chmod":
        resolved = _guard_resolved(full, must_exist=True)
        os.chmod(resolved, int(req["mode"]) & 0o7777)
        return {}
    if op == "mkdir":
        os.mkdir(full, int(req.get("mode", 0o755)) & 0o7777)
        return {}
    if op == "symlink":
        os.symlink(req["target"], full)
        return {}
    if op == "unlink":
        try:
            os.unlink(full)
        except FileNotFoundError:
            pass
        return {}
    if op == "rmdir":
        os.rmdir(full)
        return {}
    if op == "rename":
        dst = _abs_path(req["dst"])
        os.replace(full, dst)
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


class WorkspaceFSClient:
    """Async POSIX executor on a workspace `Runtime`.

    Uses a persistent stdio Python worker registered on `ExecutionConnection` when
    Python 3 is available in the workspace (0 process spawns per FUSE RPC,checkpoint/restore
    safe via `ExecutionConnection`), and falls back transparently to portable POSIX `sh`
    on minimal Python-free images.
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
        self._worker_init_lock: Any = None
        self._pending: dict[str, Any] = {}
        self._reader_task: Any = None
        self._stream_seq: int = 0
        self.worker_calls: int = 0
        self.shell_calls: int = 0

    def _abs_path(self, rel: str) -> str:
        rel = (rel or "").lstrip("/")
        full = posixpath.normpath(posixpath.join(self.root, rel)) if rel else self.root
        if full != self.root and not full.startswith(self.root + "/"):
            raise OSError(errno.EACCES, "path escapes workspace root")
        return full

    async def _guard_resolved(
        self, full: str, *, must_exist: bool, require_regular: bool = False
    ) -> str:
        """Ensure symlinks inside the workspace cannot escape `self.root` or target special files."""
        q = shlex.quote(full)
        root_q = shlex.quote(self.root)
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

    async def _sh(self, argv: list[str], err_no: int = errno.EIO) -> str:
        res = await self.runtime.run(argv, {})
        if res.exit_code != 0:
            raise OSError(err_no, res.stderr)
        return res.stdout

    async def _read_range(self, full: str, offset: int, size: int) -> bytes:
        if size <= 0:
            return b""
        q = shlex.quote(full)
        # Try GNU `dd` with exact byte skip/count first; fall back to portable `tail | head`
        # for minimal BusyBox/Alpine images that lack `iflag=skip_bytes,count_bytes`.
        script = (
            f"dd if={q} bs=65536 iflag=skip_bytes,count_bytes "
            f"skip={offset} count={size} status=none 2>/dev/null || "
            f"tail -c +{offset + 1} -- {q} | head -c {size}"
        )
        proc = await self.runtime.exec(["sh", "-c", script], {})
        chunks: list[bytes] = []
        stderr_chunks: list[bytes] = []
        try:

            async def _drain(stream: Any, target: list[bytes]) -> None:
                async for part in stream:
                    target.append(part)

            import asyncio

            _, _, rc = await asyncio.gather(
                _drain(proc.stdout, chunks),
                _drain(proc.stderr, stderr_chunks),
                proc.wait(),
            )
            if rc != 0:
                err = b"".join(stderr_chunks).decode(errors="replace")
                raise OSError(errno.EIO, err or f"read_range failed ({rc})")
            return b"".join(chunks)
        finally:
            with contextlib.suppress(Exception):
                await proc.abandon()

    async def _write_range(
        self, full: str, offset: int, data: bytes, *, truncate: bool = False
    ) -> int:
        if not data and not truncate:
            return 0
        q = shlex.quote(full)
        if offset == 0 and truncate:
            await self.runtime.write(full, data)
            return len(data)
        tmp = f"/tmp/.vf-wr-{uuid.uuid4().hex}"
        qt = shlex.quote(tmp)
        try:
            await self.runtime.write(tmp, data)
            if truncate:
                await self._sh(["sh", "-c", f"truncate -s 0 -- {q}"])
            if not data:
                return 0
            # GNU `dd` supports exact byte seek; fall back to `bs=1` for BusyBox/Alpine.
            script = (
                f"dd if={qt} of={q} bs=65536 seek={offset} "
                "oflag=seek_bytes conv=notrunc status=none 2>/dev/null || "
                f"dd if={qt} of={q} bs=1 seek={offset} conv=notrunc 2>/dev/null"
            )
            await self._sh(["sh", "-c", script])
            return len(data)
        finally:
            with contextlib.suppress(Exception):
                await self.runtime.run(["rm", "-f", "--", tmp], {})

    async def close_reader(self) -> None:
        import asyncio

        task, self._reader_task = self._reader_task, None
        if task is not None and not task.done():
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await task

    async def _ensure_worker(self) -> bool:
        import asyncio

        if self._worker_state == "disabled" or self.bridge is None:
            return False
        if self._worker_state == "ready":
            if self._reader_task is None or self._reader_task.done():
                self._reader_task = asyncio.create_task(self._pump_worker_stdout())
            return True
        if self._worker_init_lock is None:
            self._worker_init_lock = asyncio.Lock()
        async with self._worker_init_lock:
            if self._worker_state == "ready":
                if self._reader_task is None or self._reader_task.done():
                    self._reader_task = asyncio.create_task(self._pump_worker_stdout())
                return True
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
                    }
                )
            except Exception:  # noqa: BLE001
                self._worker_state = "disabled"
                return False
            self._worker_state = "ready"
            self._reader_task = asyncio.create_task(self._pump_worker_stdout())
            return True

    async def _pump_worker_stdout(self) -> None:
        import asyncio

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
                    # EOF means worker exited; disable persistent worker and wake waiters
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
        import asyncio

        assert self.bridge is not None
        req_id = uuid.uuid4().hex
        wire_kwargs = dict(kwargs)
        want_raw = op in ("read_bytes", "read_range_bytes")
        if "raw" in wire_kwargs:
            wire_kwargs["data"] = base64.b64encode(wire_kwargs.pop("raw")).decode(
                "ascii"
            )
        payload = {"id": req_id, "op": op, "path": path, **wire_kwargs}
        line = (json.dumps(payload) + "\n").encode()
        fut = asyncio.get_running_loop().create_future()
        self._pending[req_id] = fut
        try:
            await self.bridge.handle(
                {
                    "request_id": f"fs-req-{req_id}",
                    "operation": "write",
                    "process_id": _FS_WORKER_PID,
                    "data": base64.b64encode(line).decode("ascii"),
                }
            )
            resp = await fut
        finally:
            self._pending.pop(req_id, None)
        if not resp.get("ok", False):
            raise OSError(
                int(resp.get("errno") or errno.EIO), str(resp.get("error") or op)
            )
        self.worker_calls += 1
        if want_raw:
            return {"raw": base64.b64decode(resp["data"])}
        resp.pop("id", None)
        resp.pop("ok", None)
        return resp

    async def call(self, op: str, path: str = "", **kwargs: Any) -> dict[str, Any]:
        import asyncio

        try:
            async with asyncio.timeout(self.op_timeout):
                if await self._ensure_worker():
                    try:
                        return await self._call_worker(op, path, **kwargs)
                    except OSError as exc:
                        if exc.errno not in (errno.EIO,):
                            raise
                        if self._worker_state != "disabled":
                            raise
                self.shell_calls += 1
                return await self._call_inner(op, path, **kwargs)
        except TimeoutError as exc:
            raise OSError(errno.ETIMEDOUT, f"workspace-fs {op} timed out") from exc

    async def _call_inner(
        self, op: str, path: str = "", **kwargs: Any
    ) -> dict[str, Any]:
        full = self._abs_path(path)
        q = shlex.quote(full)
        if op == "stat":
            res = await self.runtime.run(
                ["sh", "-c", f"stat -c '{_STAT_FMT}' -- {q} 2>/dev/null"], {}
            )
            if res.exit_code != 0 or not res.stdout.strip():
                raise OSError(errno.ENOENT, full)
            return {"st": _parse_stat_line(res.stdout.strip())}
        if op == "readdir":
            script = (
                f"cd -- {q} 2>/dev/null || exit 2; "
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
            entries = [
                {"name": name.removeprefix("./"), "st": _parse_stat_line(meta)}
                for rec in records
                if "\t" in rec
                for meta, name in (rec.split("\t", 1),)
            ]
            return {"entries": entries}
        if op == "read_all":
            resolved = await self._guard_resolved(
                full, must_exist=True, require_regular=True
            )
            max_b = int(kwargs.get("max_bytes", _LARGE_FILE_THRESHOLD))
            try:
                data = await self.runtime.read(resolved, max_bytes=max_b)
            except Exception as exc:
                if "byte limit" in str(exc).lower():
                    raise OSError(errno.EFBIG, str(exc)) from exc
                raise
            return {"data": base64.b64encode(data).decode("ascii")}
        if op == "read_bytes":
            resolved = await self._guard_resolved(
                full, must_exist=True, require_regular=True
            )
            max_b = int(kwargs.get("max_bytes", _LARGE_FILE_THRESHOLD))
            try:
                raw = await self.runtime.read(resolved, max_bytes=max_b)
            except Exception as exc:
                if "byte limit" in str(exc).lower():
                    raise OSError(errno.EFBIG, str(exc)) from exc
                raise
            return {"raw": raw}
        if op == "read_range":
            resolved = await self._guard_resolved(
                full, must_exist=True, require_regular=True
            )
            off = int(kwargs.get("offset", 0))
            size = int(kwargs.get("size", _RANGE_CHUNK_SIZE))
            data = await self._read_range(resolved, off, size)
            return {"data": base64.b64encode(data).decode("ascii")}
        if op == "read_range_bytes":
            resolved = await self._guard_resolved(
                full, must_exist=True, require_regular=True
            )
            off = int(kwargs.get("offset", 0))
            size = int(kwargs.get("size", _RANGE_CHUNK_SIZE))
            return {"raw": await self._read_range(resolved, off, size)}
        if op == "write_all":
            resolved = await self._guard_resolved(
                full, must_exist=False, require_regular=True
            )
            data = base64.b64decode(kwargs["data"])
            await self.runtime.write(resolved, data)
            return {"size": len(data)}
        if op == "write_bytes":
            resolved = await self._guard_resolved(
                full, must_exist=False, require_regular=True
            )
            data = kwargs["raw"]
            await self.runtime.write(resolved, data)
            return {"size": len(data)}
        if op == "write_range":
            resolved = await self._guard_resolved(
                full, must_exist=False, require_regular=True
            )
            off = int(kwargs.get("offset", 0))
            data = base64.b64decode(kwargs["data"])
            written = await self._write_range(
                resolved, off, data, truncate=bool(kwargs.get("truncate", False))
            )
            return {"written": written}
        if op == "write_range_bytes":
            resolved = await self._guard_resolved(
                full, must_exist=False, require_regular=True
            )
            off = int(kwargs.get("offset", 0))
            data = kwargs["raw"]
            written = await self._write_range(
                resolved, off, data, truncate=bool(kwargs.get("truncate", False))
            )
            return {"written": written}
        if op == "read":
            resolved = await self._guard_resolved(
                full, must_exist=True, require_regular=True
            )
            off, size = int(kwargs.get("offset", 0)), int(kwargs.get("size", 131072))
            data = await self._read_range(resolved, off, size)
            return {"data": base64.b64encode(data).decode("ascii")}
        if op == "write":
            resolved = await self._guard_resolved(
                full, must_exist=False, require_regular=True
            )
            off = int(kwargs.get("offset", 0))
            chunk = base64.b64decode(kwargs["data"])
            written = await self._write_range(resolved, off, chunk)
            return {"written": written}
        if op == "create_excl":
            resolved = await self._guard_resolved(
                full, must_exist=False, require_regular=True
            )
            rq = shlex.quote(resolved)
            res = await self.runtime.run(
                [
                    "sh",
                    "-c",
                    f"mkdir -p -- {shlex.quote(posixpath.dirname(resolved))} && (set -C; : > {rq}) 2>/dev/null",
                ],
                {},
            )
            if res.exit_code != 0:
                raise OSError(errno.EEXIST, full)
            return {}
        if op == "create":
            resolved = await self._guard_resolved(
                full, must_exist=False, require_regular=True
            )
            await self.runtime.write(resolved, b"")
            return {}
        if op == "readlink":
            out = await self._sh(["readlink", "--", full], errno.EINVAL)
            return {"target": out.rstrip("\n")}
        if op == "truncate":
            resolved = await self._guard_resolved(
                full, must_exist=True, require_regular=True
            )
            rq = shlex.quote(resolved)
            await self._sh(["sh", "-c", f"truncate -s {int(kwargs['size'])} -- {rq}"])
            return {}
        if op == "chmod":
            resolved = await self._guard_resolved(full, must_exist=True)
            await self._sh(
                ["chmod", f"{int(kwargs['mode']) & 0o7777:o}", "--", resolved]
            )
            return {}
        if op == "mkdir":
            await self._sh(["mkdir", "--", full], errno.EEXIST)
            return {}
        if op == "symlink":
            await self._sh(["ln", "-s", "--", kwargs["target"], full])
            return {}
        if op == "unlink":
            await self._sh(["rm", "-f", "--", full])
            return {}
        if op == "rmdir":
            await self._sh(["rmdir", "--", full], errno.ENOTEMPTY)
            return {}
        if op == "rename":
            await self._sh(["mv", "-f", "--", full, self._abs_path(kwargs["dst"])])
            return {}
        raise OSError(errno.ENOSYS, op)


# ---------------------------------------------------------------------------
# Standalone Harness-VM FUSE daemon (talks to loopback Relay /workspace-fs)
# ---------------------------------------------------------------------------


@dataclass
class _CacheEntry:
    value: Any
    expires_at: float


@dataclass
class _OpenFile:
    path: str
    buf: bytearray | None = None
    dirty: bool = False
    truncated: bool = False
    append: bool = False
    uid: int = 0
    gid: int = 0
    mode: int = 0o644
    ranged: bool = False
    known_size: int | None = None
    chunks: OrderedDict[int, bytes] = field(default_factory=OrderedDict)
    dirty_offset: int | None = None
    dirty_buf: bytearray = field(default_factory=bytearray)
    pending_truncate: bool = False
    mode_dirty: bool = False
    lock: threading.Lock = field(default_factory=threading.Lock)


class _RelayFSClient:
    """Thread-safe keep-alive HTTP client posting FUSE ops to loopback `Relay` `/workspace-fs`."""

    def __init__(
        self, url: str, secret: str, *, timeout: float = _FUSE_OP_TIMEOUT + 5.0
    ) -> None:
        parts = urllib.parse.urlsplit(url)
        self._host = parts.hostname or "127.0.0.1"
        self._port = parts.port or (443 if parts.scheme == "https" else 80)
        self._path = parts.path or "/workspace-fs"
        self._timeout = timeout
        self._headers = {
            "Authorization": f"Bearer {secret}",
            "Content-Type": "application/json",
        }
        self._local = threading.local()

    def call(self, op: str, path: str = "", **kwargs: Any) -> dict[str, Any]:
        body = json.dumps({"op": op, "path": path, **kwargs}).encode()
        last_err: Exception | None = None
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
                raw = resp.read()
                data = json.loads(raw) if raw else {}
                if resp.status >= 400 or not data.get("ok", True):
                    err_no = int(data.get("errno") or errno.EIO)
                    raise OSError(
                        err_no, str(data.get("error") or f"HTTP {resp.status}")
                    )
                return data
            except TimeoutError as exc:
                self._reset()
                raise OSError(
                    errno.ETIMEDOUT, str(exc or "workspace-fs timeout")
                ) from exc
            except OSError as exc:
                if (
                    exc.errno
                    and exc.errno != errno.EPIPE
                    and not isinstance(exc, ConnectionError)
                ):
                    raise
                last_err = exc
                self._reset()
                if attempt == 1:
                    break
            except Exception as exc:  # noqa: BLE001
                last_err = exc
                self._reset()
        raise OSError(errno.EIO, str(last_err or "workspace-fs rpc failed"))

    def _reset(self) -> None:
        conn = getattr(self._local, "conn", None)
        self._local.conn = None
        if conn is not None:
            with contextlib.suppress(Exception):
                conn.close()


def _make_fuse_ops(
    rpc: _RelayFSClient,
    *,
    ready_path: str,
    pid_path: str,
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
            self._cache_lock = threading.Lock()
            self._stat_cache: OrderedDict[str, _CacheEntry] = OrderedDict()
            self._dir_cache: OrderedDict[str, _CacheEntry] = OrderedDict()
            self._next_fh = 1
            self._handles: dict[int, _OpenFile] = {}
            self._consecutive_failures = 0
            self._circuit_open_until = 0.0

        def _put_stat_locked(self, rel: str, entry: _CacheEntry) -> None:
            self._stat_cache[rel] = entry
            self._stat_cache.move_to_end(rel)
            while len(self._stat_cache) > _MAX_STAT_CACHE_ENTRIES:
                self._stat_cache.popitem(last=False)

        def _put_dir_locked(self, rel: str, entry: _CacheEntry) -> None:
            self._dir_cache[rel] = entry
            self._dir_cache.move_to_end(rel)
            while len(self._dir_cache) > _MAX_DIR_CACHE_ENTRIES:
                self._dir_cache.popitem(last=False)

        def _total_buffered_bytes(self) -> int:
            with self._cache_lock:
                return sum(
                    len(h.buf) for h in self._handles.values() if h.buf is not None
                )

        def init(self, path: str) -> None:
            Path(self.pid_path).write_text(str(os.getpid()))
            ready_tmp = f"{self.ready_path}.tmp"
            Path(ready_tmp).write_text("OK\n")
            os.replace(ready_tmp, self.ready_path)

        def _alloc_handle(self, handle: _OpenFile) -> int:
            with self._cache_lock:
                fh = self._next_fh
                self._next_fh += 1
                self._handles[fh] = handle
                return fh

        def _get_handle(self, fh: int, path: str) -> _OpenFile:
            with self._cache_lock:
                handle = self._handles.get(fh)
            if handle is not None:
                return handle
            return _OpenFile(path=path)

        def _active_dirty_handle(self, path: str) -> _OpenFile | None:
            rel = path.lstrip("/")
            with self._cache_lock:
                for h in reversed(self._handles.values()):
                    if h.path.lstrip("/") == rel and (
                        (h.dirty and h.buf is not None)
                        or (
                            h.ranged
                            and (
                                bool(h.dirty_buf) or h.pending_truncate or h.mode_dirty
                            )
                        )
                    ):
                        return h
            return None

        def _handle_size(self, handle: _OpenFile) -> int:
            if not handle.ranged and handle.buf is not None:
                return len(handle.buf)
            size = handle.known_size or 0
            if handle.dirty_offset is not None and handle.dirty_buf:
                size = max(size, handle.dirty_offset + len(handle.dirty_buf))
            return size

        def _rpc_read_range(self, path: str, offset: int, size: int) -> bytes:
            if getattr(self.rpc, "RAW_BYTES", False):
                return self._rpc("read_range_bytes", path, offset=offset, size=size)[
                    "raw"
                ]
            resp = self._rpc("read_range", path, offset=offset, size=size)
            return base64.b64decode(resp["data"])

        def _rpc_write_range(
            self, path: str, offset: int, data: bytes, *, truncate: bool = False
        ) -> None:
            if getattr(self.rpc, "RAW_BYTES", False):
                self._rpc(
                    "write_range_bytes",
                    path,
                    offset=offset,
                    raw=data,
                    truncate=truncate,
                )
            else:
                self._rpc(
                    "write_range",
                    path,
                    offset=offset,
                    data=base64.b64encode(data).decode("ascii"),
                    truncate=truncate,
                )

        def _flush_dirty_range(self, handle: _OpenFile) -> None:
            """Flush buffered contiguous range writes on a large file (caller holds lock)."""
            if not handle.dirty_buf and not handle.pending_truncate:
                return
            off = handle.dirty_offset if handle.dirty_offset is not None else 0
            data = bytes(handle.dirty_buf)
            trunc = handle.pending_truncate
            self._rpc_write_range(handle.path, off, data, truncate=trunc)
            handle.dirty_offset = None
            handle.dirty_buf.clear()
            handle.pending_truncate = False
            handle.chunks.clear()
            if trunc:
                handle.known_size = off + len(data)
            elif handle.known_size is not None:
                handle.known_size = max(handle.known_size, off + len(data))

        def _promote_to_ranged(self, handle: _OpenFile) -> None:
            """Promote a buffered handle to ranged streaming once it exceeds 2 MiB."""
            assert handle.buf is not None
            data = bytes(handle.buf)
            handle.buf = None
            handle.dirty = False
            handle.ranged = True
            handle.chunks.clear()
            handle.pending_truncate = False
            self._rpc_write_range(handle.path, 0, data, truncate=True)
            handle.known_size = len(data)
            if handle.mode & 0o7777 != 0o644:
                handle.mode_dirty = True

        def _read_ranged(self, handle: _OpenFile, offset: int, size: int) -> bytes:
            if size <= 0:
                return b""
            # Flush pending range writes before reading so read-after-write is consistent.
            if handle.dirty_buf or handle.pending_truncate:
                self._flush_dirty_range(handle)
            out = bytearray()
            pos = offset
            remaining = size
            while remaining > 0:
                if handle.known_size is not None and pos >= handle.known_size:
                    break
                chunk_idx = pos // _RANGE_CHUNK_SIZE
                chunk_start = chunk_idx * _RANGE_CHUNK_SIZE
                chunk = handle.chunks.get(chunk_idx)
                if chunk is None:
                    chunk = self._rpc_read_range(
                        handle.path, chunk_start, _RANGE_CHUNK_SIZE
                    )
                    handle.chunks[chunk_idx] = chunk
                    if len(handle.chunks) > _RANGE_CACHE_CHUNKS:
                        handle.chunks.popitem(last=False)
                else:
                    handle.chunks.move_to_end(chunk_idx)
                in_off = pos - chunk_start
                if in_off >= len(chunk):
                    break
                take = min(remaining, len(chunk) - in_off)
                out.extend(chunk[in_off : in_off + take])
                pos += take
                remaining -= take
                if len(chunk) < _RANGE_CHUNK_SIZE:
                    break
            return bytes(out)

        def _write_ranged(self, handle: _OpenFile, data: bytes, offset: int) -> int:
            if not data:
                return 0
            if handle.dirty_offset is not None:
                cur_end = handle.dirty_offset + len(handle.dirty_buf)
                if offset == cur_end:
                    handle.dirty_buf.extend(data)
                else:
                    self._flush_dirty_range(handle)
                    handle.dirty_offset = offset
                    handle.dirty_buf.extend(data)
            else:
                handle.dirty_offset = offset
                handle.dirty_buf.extend(data)
            if handle.known_size is not None:
                handle.known_size = max(handle.known_size, offset + len(data))
            if len(handle.dirty_buf) >= _WRITE_FLUSH_BYTES:
                self._flush_dirty_range(handle)
            return len(data)

        def _load_buf(self, handle: _OpenFile) -> bytearray | None:
            if handle.buf is not None:
                return handle.buf
            if handle.truncated:
                handle.buf = bytearray()
                return handle.buf
            if self._total_buffered_bytes() >= _MAX_TOTAL_BUFFERED_BYTES:
                handle.ranged = True
                handle.known_size = None
                return None
            try:
                if getattr(self.rpc, "RAW_BYTES", False):
                    resp = self._rpc(
                        "read_bytes", handle.path, max_bytes=_LARGE_FILE_THRESHOLD
                    )
                    handle.buf = bytearray(resp["raw"])
                else:
                    resp = self._rpc(
                        "read_all", handle.path, max_bytes=_LARGE_FILE_THRESHOLD
                    )
                    handle.buf = bytearray(base64.b64decode(resp["data"]))
            except FuseOSError as exc:
                if exc.errno == errno.EFBIG:
                    # File grew past 2 MiB since stat cache; fall back to ranged I/O.
                    handle.ranged = True
                    handle.known_size = None
                    return None
                raise
            return handle.buf

        def _update_stat_after_write(self, handle: _OpenFile, size: int) -> None:
            now = time.time()
            rel = handle.path.lstrip("/")
            parent = posixpath.dirname(rel) if rel else ""
            st = {
                "st_mode": stat_mod.S_IFREG | (handle.mode & 0o7777),
                "st_size": size,
                "st_blocks": (size + 511) // 512,
                "st_nlink": 1,
                "st_uid": handle.uid,
                "st_gid": handle.gid,
                "st_atime": int(now),
                "st_mtime": int(now),
                "st_ctime": int(now),
            }
            with self._cache_lock:
                self._put_stat_locked(
                    rel, _CacheEntry(st, time.monotonic() + self.cache_ttl)
                )
                self._dir_cache.pop(parent, None)

        def _flush_handle(self, handle: _OpenFile) -> None:
            with handle.lock:
                if handle.ranged:
                    changed = bool(handle.dirty_buf) or handle.pending_truncate
                    self._flush_dirty_range(handle)
                    if handle.mode_dirty:
                        with contextlib.suppress(FuseOSError):
                            self._rpc("chmod", handle.path, mode=handle.mode)
                        handle.mode_dirty = False
                        changed = True
                    if changed and handle.known_size is not None:
                        self._update_stat_after_write(handle, handle.known_size)
                    return
                if not handle.dirty or handle.buf is None:
                    return
                data = bytes(handle.buf)
                if getattr(self.rpc, "RAW_BYTES", False):
                    self._rpc("write_bytes", handle.path, raw=data)
                else:
                    self._rpc(
                        "write_all",
                        handle.path,
                        data=base64.b64encode(data).decode("ascii"),
                    )
                if handle.mode & 0o7777 != 0o644:
                    with contextlib.suppress(FuseOSError):
                        self._rpc("chmod", handle.path, mode=handle.mode)
                handle.dirty = False
                self._update_stat_after_write(handle, len(data))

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
                    for k in [k for k in self._stat_cache if k.startswith(prefix)]:
                        self._stat_cache.pop(k, None)
                    for k in [k for k in self._dir_cache if k.startswith(prefix)]:
                        self._dir_cache.pop(k, None)

        def _rpc(self, op: str, path: str = "", **kwargs: Any) -> dict[str, Any]:
            now = time.monotonic()
            with self._cache_lock:
                if now < self._circuit_open_until:
                    raise FuseOSError(errno.EIO)
            try:
                res = self.rpc.call(op, path.lstrip("/"), **kwargs)
            except OSError as exc:
                code = exc.errno or errno.EIO
                if code in (errno.EIO, errno.ETIMEDOUT):
                    with self._cache_lock:
                        self._consecutive_failures += 1
                        if self._consecutive_failures >= _CIRCUIT_BREAKER_THRESHOLD:
                            self._circuit_open_until = (
                                time.monotonic() + _CIRCUIT_BREAKER_COOLDOWN
                            )
                else:
                    with self._cache_lock:
                        self._consecutive_failures = 0
                raise FuseOSError(code) from exc
            except Exception as exc:
                with self._cache_lock:
                    self._consecutive_failures += 1
                    if self._consecutive_failures >= _CIRCUIT_BREAKER_THRESHOLD:
                        self._circuit_open_until = (
                            time.monotonic() + _CIRCUIT_BREAKER_COOLDOWN
                        )
                raise FuseOSError(errno.EIO) from exc
            with self._cache_lock:
                self._consecutive_failures = 0
                self._circuit_open_until = 0.0
            return res

        def _cached_stat(self, path: str) -> dict[str, int]:
            self._check_invalidation()
            rel = path.lstrip("/")
            now = time.monotonic()
            parent = posixpath.dirname(rel) if rel else ""
            with self._cache_lock:
                cached = self._stat_cache.get(rel)
                dir_cached = self._dir_cache.get(parent) if rel else None
            if cached is not None and cached.expires_at > now:
                if cached.value is None:
                    raise FuseOSError(errno.ENOENT)
                return cached.value
            if dir_cached is not None and dir_cached.expires_at > now:
                # Parent directory was already listed and cached; any entry missing
                # from `_stat_cache` does not exist — answer ENOENT with 0 RPCs.
                raise FuseOSError(errno.ENOENT)
            if rel and "/" not in rel:
                # Prefetch root directory entries on the first top-level stat so
                # harness startup probes (.git, AGENTS.md, CLAUDE.md, etc.) cost
                # 1 readdir RPC instead of 20-100 individual stat RPCs.
                try:
                    self._cached_readdir("")
                except FuseOSError as exc:
                    if exc.errno in (errno.ETIMEDOUT, errno.EIO):
                        raise
                else:
                    with self._cache_lock:
                        cached = self._stat_cache.get(rel)
                        dir_cached = self._dir_cache.get("")
                    if cached is not None and cached.expires_at > now:
                        if cached.value is None:
                            raise FuseOSError(errno.ENOENT)
                        return cached.value
                    if dir_cached is not None and dir_cached.expires_at > now:
                        raise FuseOSError(errno.ENOENT)
            try:
                st = _to_fuse_stat(self._rpc("stat", rel)["st"])
            except FuseOSError as exc:
                if exc.errno == errno.ENOENT:
                    with self._cache_lock:
                        self._put_stat_locked(
                            rel, _CacheEntry(None, now + self.cache_ttl)
                        )
                raise
            with self._cache_lock:
                self._put_stat_locked(rel, _CacheEntry(st, now + self.cache_ttl))
            return st

        def _cached_readdir(self, path: str) -> list[dict[str, Any]]:
            self._check_invalidation()
            rel = path.lstrip("/")
            now = time.monotonic()
            with self._cache_lock:
                cached = self._dir_cache.get(rel)
            if cached is not None and cached.expires_at > now:
                return cached.value
            entries = self._rpc("readdir", rel)["entries"]
            with self._cache_lock:
                self._put_dir_locked(rel, _CacheEntry(entries, now + self.cache_ttl))
                for item in entries:
                    child = f"{rel}/{item['name']}" if rel else item["name"]
                    self._put_stat_locked(
                        child,
                        _CacheEntry(_to_fuse_stat(item["st"]), now + self.cache_ttl),
                    )
            return entries

        def _known_file_stat(self, path: str) -> dict[str, int] | None:
            rel = path.lstrip("/")
            now = time.monotonic()
            with self._cache_lock:
                cached = self._stat_cache.get(rel)
            if (
                cached is not None
                and cached.expires_at > now
                and cached.value is not None
            ):
                return cached.value
            with contextlib.suppress(FuseOSError):
                return self._cached_stat(path)
            return None

        def getattr(self, path: str, fh: int | None = None) -> dict[str, int]:
            # Answer root dir locally so sandboxd chdir/stat on /workspace during
            # checkpoint restore never blocks waiting for the relay to reconnect.
            if path == "/":
                return dict(_ROOT_SYNTHETIC_ST)
            if (dirty := self._active_dirty_handle(path)) is not None:
                now = int(time.time())
                size = self._handle_size(dirty)
                return {
                    "st_mode": stat_mod.S_IFREG | (dirty.mode & 0o7777),
                    "st_size": size,
                    "st_blocks": (size + 511) // 512,
                    "st_nlink": 1,
                    "st_uid": dirty.uid,
                    "st_gid": dirty.gid,
                    "st_atime": now,
                    "st_mtime": now,
                    "st_ctime": now,
                }
            return self._cached_stat(path)

        def access(self, path: str, amode: int) -> int:
            if path != "/" and self._active_dirty_handle(path) is None:
                self._cached_stat(path)
            return 0

        def readdir(self, path: str, fh: int) -> list[str]:
            return [".", "..", *(item["name"] for item in self._cached_readdir(path))]

        def open(self, path: str, flags: int) -> int:
            st = self._known_file_stat(path)
            if (flags & os.O_CREAT) and (flags & os.O_EXCL):
                if st is not None or self._active_dirty_handle(path) is not None:
                    raise FuseOSError(errno.EEXIST)
                self._rpc("create_excl", path)
                self._invalidate(path)
                handle = _OpenFile(
                    path=path,
                    buf=bytearray(),
                    dirty=False,
                    truncated=True,
                    append=bool(flags & os.O_APPEND),
                )
                return self._alloc_handle(handle)
            if st is not None:
                fmode = int(st["st_mode"])
                if stat_mod.S_ISDIR(fmode):
                    raise FuseOSError(errno.EISDIR)
                if not stat_mod.S_ISREG(fmode) and not stat_mod.S_ISLNK(fmode):
                    # Reject FIFOs, sockets, and device nodes so reads/writes cannot hang.
                    raise FuseOSError(errno.EINVAL)
            mode = (int(st["st_mode"]) & 0o7777) if st is not None else 0o644
            uid = int(st.get("st_uid", 0)) if st is not None else 0
            gid = int(st.get("st_gid", 0)) if st is not None else 0
            size = (
                int(st["st_size"])
                if st is not None and stat_mod.S_ISREG(int(st["st_mode"]))
                else None
            )
            is_append = bool(flags & os.O_APPEND)
            if flags & os.O_TRUNC:
                handle = _OpenFile(
                    path=path,
                    buf=bytearray(),
                    dirty=True,
                    truncated=True,
                    append=is_append,
                    uid=uid,
                    gid=gid,
                    mode=mode,
                )
            elif (
                size is None
                or size > _LARGE_FILE_THRESHOLD
                or self._total_buffered_bytes() >= _MAX_TOTAL_BUFFERED_BYTES
            ):
                handle = _OpenFile(
                    path=path,
                    ranged=True,
                    known_size=size,
                    append=is_append,
                    uid=uid,
                    gid=gid,
                    mode=mode,
                )
            else:
                handle = _OpenFile(
                    path=path,
                    known_size=size,
                    append=is_append,
                    uid=uid,
                    gid=gid,
                    mode=mode,
                )
            return self._alloc_handle(handle)

        def create(self, path: str, mode: int, fi: Any = None) -> int:
            flags = int(getattr(fi, "flags", 0)) if fi is not None else 0
            if flags & os.O_EXCL:
                if (
                    self._known_file_stat(path) is not None
                    or self._active_dirty_handle(path) is not None
                ):
                    raise FuseOSError(errno.EEXIST)
                self._rpc("create_excl", path)
                self._invalidate(path)
            # Buffer the newly created file in memory and upload once on flush/release
            # instead of writing an empty file + stat + read + rewrite per chunk.
            handle = _OpenFile(
                path=path,
                buf=bytearray(),
                dirty=True,
                truncated=True,
                append=bool(flags & os.O_APPEND),
                mode=mode,
            )
            return self._alloc_handle(handle)

        def read(self, path: str, size: int, offset: int, fh: int) -> bytes:
            handle = self._get_handle(fh, path)
            with handle.lock:
                if handle.ranged:
                    return self._read_ranged(handle, offset, size)
                buf = self._load_buf(handle)
                if buf is None:
                    return self._read_ranged(handle, offset, size)
                return bytes(buf[offset : offset + size])

        def write(self, path: str, data: bytes, offset: int, fh: int) -> int:
            handle = self._get_handle(fh, path)
            with handle.lock:
                if handle.ranged:
                    if handle.append:
                        if handle.known_size is None:
                            st = self._known_file_stat(handle.path)
                            handle.known_size = int(st["st_size"]) if st else 0
                        offset = self._handle_size(handle)
                    return self._write_ranged(handle, data, offset)
                buf = self._load_buf(handle)
                if buf is None:
                    if handle.append:
                        st = self._known_file_stat(handle.path)
                        handle.known_size = int(st["st_size"]) if st else 0
                        offset = self._handle_size(handle)
                    return self._write_ranged(handle, data, offset)
                if handle.append:
                    offset = len(buf)
                end = offset + len(data)
                if end > _LARGE_FILE_THRESHOLD:
                    if handle.truncated:
                        self._promote_to_ranged(handle)
                    else:
                        # Existing file being grown past 2 MiB: flush buffered bytes once,
                        # then switch to ranged streaming so memory stays bounded.
                        if handle.dirty:
                            self._promote_to_ranged(handle)
                        else:
                            handle.known_size = len(buf)
                            handle.buf = None
                            handle.ranged = True
                    return self._write_ranged(handle, data, offset)
                if end > len(buf):
                    buf.extend(b"\x00" * (end - len(buf)))
                buf[offset:end] = data
                handle.dirty = True
                return len(data)

        def flush(self, path: str, fh: int) -> int:
            with self._cache_lock:
                handle = self._handles.get(fh)
            if handle is not None:
                self._flush_handle(handle)
            return 0

        def release(self, path: str, fh: int) -> int:
            with self._cache_lock:
                handle = self._handles.pop(fh, None)
            if handle is not None:
                self._flush_handle(handle)
            return 0

        def truncate(self, path: str, length: int, fh: int | None = None) -> int:
            target = None
            if fh is not None:
                with self._cache_lock:
                    target = self._handles.get(fh)
            if target is None:
                target = self._active_dirty_handle(path)
            if target is not None:
                with target.lock:
                    if not target.ranged:
                        buf = self._load_buf(target)
                        if buf is not None and length <= _LARGE_FILE_THRESHOLD:
                            if length < len(buf):
                                del buf[length:]
                            elif length > len(buf):
                                buf.extend(b"\x00" * (length - len(buf)))
                            target.dirty = True
                            return 0
                        if buf is not None:
                            self._promote_to_ranged(target)
                    self._flush_dirty_range(target)
                    self._rpc("truncate", path, size=length)
                    target.known_size = length
                    target.chunks.clear()
                    self._invalidate(path)
                    return 0
            self._rpc("truncate", path, size=length)
            self._invalidate(path)
            return 0

        def chmod(self, path: str, mode: int) -> int:
            if (dirty := self._active_dirty_handle(path)) is not None:
                with dirty.lock:
                    dirty.mode = mode & 0o7777
                    if dirty.ranged:
                        dirty.mode_dirty = True
                return 0
            self._rpc("chmod", path, mode=mode)
            self._invalidate(path)
            return 0

        def fsync(self, path: str, datasync: int, fh: int) -> int:
            with self._cache_lock:
                handle = self._handles.get(fh)
            if handle is not None:
                self._flush_handle(handle)
            return 0

        def chown(self, path: str, uid: int, gid: int) -> int:
            return 0

        def mkdir(self, path: str, mode: int) -> int:
            self._rpc("mkdir", path, mode=mode)
            self._invalidate(path)
            return 0

        def unlink(self, path: str) -> int:
            rel = path.lstrip("/")
            # Drop any buffered dirty writes on an unlinked open handle.
            with self._cache_lock:
                for h in self._handles.values():
                    if h.path.lstrip("/") == rel:
                        h.dirty = False
                        h.dirty_buf.clear()
                        h.dirty_offset = None
                        h.pending_truncate = False
                        h.mode_dirty = False
            with contextlib.suppress(FuseOSError):
                self._rpc("unlink", path)
            self._invalidate(path)
            return 0

        def rmdir(self, path: str) -> int:
            self._rpc("rmdir", path)
            self._invalidate(path, subtree=True)
            return 0

        def rename(self, old: str, new: str) -> int:
            # Flush any open dirty handle on `old` before renaming on the workspace VM
            # (e.g. OpenClaw @openclaw/fs-safe renames an open staged temp fd before close).
            if (dirty := self._active_dirty_handle(old)) is not None:
                self._flush_handle(dirty)
                dirty.path = new
            old_rel = old.lstrip("/")
            new_rel = new.lstrip("/")
            if old_rel:
                old_prefix = f"{old_rel}/"
                with self._cache_lock:
                    for h in self._handles.values():
                        h_rel = h.path.lstrip("/")
                        if h_rel.startswith(old_prefix):
                            h.path = f"/{new_rel}/{h_rel[len(old_prefix) :]}"
            self._rpc("rename", old, dst=new_rel)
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
            if resolved != self.mountpoint and not resolved.startswith(
                self.mountpoint + "/"
            ):
                raise FuseOSError(errno.EACCES)
            return raw_target

        def readlink(self, path: str) -> str:
            target = str(self._rpc("readlink", path)["target"])
            return self._confine_symlink_target(path, target)

        def symlink(self, target: str, source: str) -> int:
            # fusepy passes (link_path, link_target) as (target, source).
            self._confine_symlink_target(target, source)
            self._rpc("symlink", target, target=source)
            self._invalidate(target)
            return 0

        def utimens(self, path: str, times: Any = None) -> int:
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


# ---------------------------------------------------------------------------
# In-process FUSE mount for `HarnessSessionServer` (0 host hops, direct sandboxd)
# ---------------------------------------------------------------------------


class _AsyncLoopFSClient:
    """Thread-safe bridge from `fusepy` worker threads to an async `WorkspaceFSClient`."""

    RAW_BYTES = True

    def __init__(
        self,
        fs_client: WorkspaceFSClient,
        loop: Any,
        *,
        timeout: float = _FUSE_OP_TIMEOUT,
    ) -> None:
        self._fs = fs_client
        self._loop = loop
        self._timeout = timeout
        self._stats_lock = threading.Lock()
        self.calls: int = 0
        self.total_s: float = 0.0
        self.ops: dict[str, int] = {}

    def call(self, op: str, path: str = "", **kwargs: Any) -> dict[str, Any]:
        import asyncio
        import concurrent.futures

        t0 = time.perf_counter()
        fut = asyncio.run_coroutine_threadsafe(
            self._fs.call(op, path, **kwargs), self._loop
        )
        try:
            return fut.result(timeout=self._timeout)
        except (TimeoutError, concurrent.futures.TimeoutError) as exc:
            self._loop.call_soon_threadsafe(fut.cancel)
            raise OSError(errno.ETIMEDOUT, f"workspace-fs {op} timed out") from exc
        finally:
            dt = time.perf_counter() - t0
            with self._stats_lock:
                self.calls += 1
                self.total_s += dt
                self.ops[op] = self.ops.get(op, 0) + 1

    def snapshot_stats(self) -> dict[str, Any]:
        with self._stats_lock:
            return {
                "calls": self.calls,
                "total_s": round(self.total_s, 3),
                "ops": dict(self.ops),
            }


class WorkspaceFuseMount:
    """Isolated subprocess `fusepy` mount managed by `HarnessSessionServer` inside the Harness VM.

    Runs the FUSE daemon in a dedicated child process (with an address-space ceiling)
    talking over loopback HTTP to `HarnessSessionServer`'s `/workspace-fs` endpoint
    (Harness VM → Workspace `sandboxd` directly, 0 Evaluator Host hops), so a FUSE
    stall or OOM never brings down `HarnessSessionServer`.
    """

    def __init__(
        self,
        ws_runtime: Runtime | None = None,
        *,
        remote_root: str = "/app",
        mountpoint: str | None = None,
        cache_ttl: float = _DEFAULT_CACHE_TTL,
        url: str = "",
        secret: str = "",
        max_memory_bytes: int = _FUSE_SUBPROCESS_MEMORY_BYTES,
    ) -> None:
        self.runtime = ws_runtime
        self.remote_root = posixpath.normpath(remote_root or "/app")
        self.mountpoint = posixpath.normpath(mountpoint or self.remote_root)
        self.cache_ttl = cache_ttl
        self.url = url
        self.secret = secret
        self.max_memory_bytes = max_memory_bytes
        self._ops: Any = None
        self._rpc: _AsyncLoopFSClient | None = None
        self._thread: threading.Thread | None = None
        self._proc: Any = None
        self._tmp_dir: str | None = None
        self._invalidate_path: str | None = None
        self._ready = threading.Event()
        self._error: BaseException | None = None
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
        if self._rpc is not None:
            return self._rpc.snapshot_stats()
        with self._stats_lock:
            return {
                "calls": self._calls,
                "total_s": round(self._total_s, 3),
                "ops": dict(self._ops_count),
            }

    def invalidate_cache(self) -> None:
        if self._ops is not None:
            self._ops.invalidate_cache()
        if self._invalidate_path:
            with contextlib.suppress(OSError):
                Path(self._invalidate_path).write_text(f"{time.time_ns()}\n")

    async def mount(self) -> None:
        import asyncio
        import shutil
        import sys
        import tempfile

        if self._mounted:
            return
        with contextlib.suppress(OSError):
            cwd = os.getcwd()
            if cwd == self.mountpoint or cwd.startswith(self.mountpoint + "/"):
                os.chdir("/")
        os.makedirs(self.mountpoint, exist_ok=True)

        tmp_dir = self._tmp_dir = tempfile.mkdtemp(prefix="vf-fuse-subproc-")
        ready_path = f"{tmp_dir}/ready"
        pid_path = f"{tmp_dir}/pid"
        invalidate_path = self._invalidate_path = f"{tmp_dir}/invalidate"

        if self.url:
            script_path = str(Path(__file__).resolve())
            cmd = [
                sys.executable,
                "-I",
                script_path,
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
                "--max-memory-bytes",
                str(self.max_memory_bytes),
            ]
            env = {**os.environ, "VF_FUSE_SECRET": self.secret}
            log_fd = os.open(
                f"{tmp_dir}/fuse.log", os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600
            )
            try:
                self._proc = await asyncio.create_subprocess_exec(
                    *cmd,
                    stdout=log_fd,
                    stderr=log_fd,
                    env=env,
                    cwd="/",
                    start_new_session=True,
                )
            finally:
                os.close(log_fd)
            deadline = time.monotonic() + FUSE_START_SECONDS
            while True:
                if Path(ready_path).exists():
                    status = Path(ready_path).read_text().strip()
                    if status == "OK":
                        self._mounted = True
                        return
                    break
                if self._proc.returncode is not None or time.monotonic() > deadline:
                    break
                await asyncio.sleep(0.05)
            log_tail = ""
            with contextlib.suppress(OSError):
                log_tail = Path(f"{tmp_dir}/fuse.log").read_text(errors="replace")[
                    -800:
                ]
            await self.unmount()
            shutil.rmtree(tmp_dir, ignore_errors=True)
            raise RuntimeError(
                f"subprocess workspace FUSE mount at {self.mountpoint} failed: {log_tail.strip() or 'timeout'}"
            )

        from fuse import FUSE

        assert self.runtime is not None
        loop = asyncio.get_running_loop()
        rpc = self._rpc = _AsyncLoopFSClient(
            WorkspaceFSClient(self.runtime, self.remote_root), loop
        )
        ops = _make_fuse_ops(
            rpc,  # type: ignore[arg-type]
            ready_path=ready_path,
            pid_path=pid_path,
            mountpoint=self.mountpoint,
            invalidate_file=None,
            cache_ttl=self.cache_ttl,
        )
        orig_init = ops.init

        def _on_init(path: str) -> None:
            orig_init(path)
            self._ready.set()

        ops.init = _on_init
        self._ops = ops
        self._ready.clear()
        self._error = None

        def _serve() -> None:
            try:
                FUSE(
                    ops,
                    self.mountpoint,
                    foreground=True,
                    nothreads=False,
                    allow_other=True,
                    nonempty=True,
                    direct_io=False,
                    auto_cache=True,
                    entry_timeout=0,
                    attr_timeout=0,
                    negative_timeout=0,
                )
            except BaseException as exc:  # noqa: BLE001
                self._error = exc
                self._ready.set()

        self._thread = threading.Thread(
            target=_serve,
            name=f"vf-fuse-{os.path.basename(self.mountpoint)}",
            daemon=True,
        )
        self._thread.start()

        deadline = time.monotonic() + FUSE_START_SECONDS
        while not self._ready.is_set():
            if time.monotonic() > deadline:
                raise RuntimeError(
                    f"in-process workspace FUSE mount at {self.mountpoint} timed out"
                )
            await asyncio.sleep(0.05)
        if self._error is not None:
            raise RuntimeError(
                f"in-process workspace FUSE mount at {self.mountpoint} failed: {self._error}"
            ) from self._error
        self._mounted = True

    async def pause(self) -> None:
        # Cached metadata may be stale after snapshot restore; clear immediately.
        self.invalidate_cache()

    async def resume(self) -> None:
        self.invalidate_cache()

    async def unmount(self) -> None:
        import asyncio
        import shutil

        was_mounted = self._mounted
        self._mounted = False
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
                    rc = await asyncio.wait_for(proc.wait(), timeout=5)
                    if rc == 0:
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


# ---------------------------------------------------------------------------
# Host-side launcher for the Harness-VM FUSE daemon
# ---------------------------------------------------------------------------

FUSE_SCRIPT_SOURCE = Path(__file__).read_text() if __name__ != "__main__" else ""


class WorkspaceFuseHandle:
    """Starts and tears down the standalone FUSE daemon inside a Prime Harness VM."""

    def __init__(
        self,
        harness_runtime: Runtime,
        name: str,
        mountpoint: str,
        invalidate_file: str,
    ) -> None:
        self.runtime = harness_runtime
        self.dir = f"{FUSE_ROOT}/{name}"
        self.mountpoint = posixpath.normpath(mountpoint)
        self.invalidate_file = invalidate_file
        self.pid_path = f"{self.dir}/pid"
        self.log_path = f"{self.dir}/fuse.log"
        self.script_path = f"{self.dir}/fuse_mount.py"
        self._started = False

    async def start(self, relay_url: str, box_secret: str) -> None:
        import asyncio

        from verifiers.v1.errors import RelayError

        ready = f"{self.dir}/ready"
        await self.runtime.write(self.script_path, FUSE_SCRIPT_SOURCE.encode())
        # Keep the box secret out of argv / /proc/<pid>/cmdline.
        await self.runtime.run_background(
            [
                "sh",
                "-c",
                (
                    f"python3 -I {shlex.quote(self.script_path)} "
                    f"--mountpoint {shlex.quote(self.mountpoint)} "
                    f"--url {shlex.quote(relay_url.rstrip('/') + '/workspace-fs')} "
                    f"--invalidate {shlex.quote(self.invalidate_file)} "
                    f"--ready {shlex.quote(ready)} --pid {shlex.quote(self.pid_path)} "
                    f"--max-memory-bytes {_FUSE_SUBPROCESS_MEMORY_BYTES} "
                    f'|| printf "ERR:%s\\n" "$?" > {shlex.quote(ready)}'
                ),
            ],
            {"VF_FUSE_SECRET": box_secret},
            self.log_path,
        )
        deadline = time.monotonic() + FUSE_START_SECONDS
        while True:
            res = await self.runtime.run(["cat", ready], {})
            status = res.stdout.strip()
            if status == "OK":
                self._started = True
                return
            if status.startswith("ERR:") or time.monotonic() > deadline:
                log = (
                    await self.runtime.run(["tail", "-n", "40", self.log_path], {})
                ).stdout
                raise RelayError(
                    f"workspace FUSE mount failed ({status or 'timeout'}): {log.strip()[-800:]}"
                )
            await asyncio.sleep(0.1)

    async def stop(self) -> None:
        if not self._started or self.runtime.backend.stopped:
            return
        self._started = False
        with contextlib.suppress(Exception):
            await self.runtime.run(
                [
                    "sh",
                    "-c",
                    (
                        f"if [ -f {shlex.quote(self.pid_path)} ]; then "
                        f'kill "$(cat {shlex.quote(self.pid_path)})" 2>/dev/null || true; fi'
                    ),
                ],
                {},
            )


def _main() -> None:
    from fuse import FUSE

    parser = argparse.ArgumentParser()
    parser.add_argument("--mountpoint", required=True)
    parser.add_argument("--url", required=True)
    parser.add_argument("--invalidate", default="")
    parser.add_argument("--ready", required=True)
    parser.add_argument("--pid", required=True)
    parser.add_argument(
        "--max-memory-bytes", type=int, default=_FUSE_SUBPROCESS_MEMORY_BYTES
    )
    args = parser.parse_args()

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
    # Keep our own cwd outside the mountpoint to avoid self-deadlock on FUSE_INIT.
    with contextlib.suppress(OSError):
        cwd = os.getcwd()
        if cwd == mountpoint or cwd.startswith(mountpoint + "/"):
            os.chdir("/")
    os.makedirs(mountpoint, exist_ok=True)

    secret = os.environ.pop("VF_FUSE_SECRET", "")
    rpc = _RelayFSClient(args.url, secret)
    ops = _make_fuse_ops(
        rpc,
        ready_path=args.ready,
        pid_path=args.pid,
        mountpoint=mountpoint,
        invalidate_file=args.invalidate or None,
    )
    FUSE(
        ops,
        mountpoint,
        foreground=True,
        nothreads=False,
        allow_other=True,
        nonempty=True,
        direct_io=False,
        auto_cache=True,
        entry_timeout=0,
        attr_timeout=0,
        negative_timeout=0,
    )


if __name__ == "__main__":
    _main()
