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
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from verifiers.v1.runtimes.runtime import Runtime

_DEFAULT_CACHE_TTL = 15.0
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


class WorkspaceFSClient:
    """Async POSIX executor on a workspace `Runtime` using only portable `sh`."""

    def __init__(self, runtime: Runtime, root: str) -> None:
        self.runtime = runtime
        self.root = posixpath.normpath(root or "/app")

    def _abs_path(self, rel: str) -> str:
        rel = (rel or "").lstrip("/")
        full = posixpath.normpath(posixpath.join(self.root, rel)) if rel else self.root
        if full != self.root and not full.startswith(self.root + "/"):
            raise OSError(errno.EACCES, "path escapes workspace root")
        return full

    async def _sh(self, argv: list[str], err_no: int = errno.EIO) -> str:
        res = await self.runtime.run(argv, {})
        if res.exit_code != 0:
            raise OSError(err_no, res.stderr)
        return res.stdout

    async def call(self, op: str, path: str = "", **kwargs: Any) -> dict[str, Any]:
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
                f"find . -maxdepth 1 -mindepth 1 -exec stat -c '{_STAT_FMT}\t%n' -- {{}} + 2>/dev/null || "
                "for e in * .*; do "
                '[ "$e" = "." ] || [ "$e" = ".." ] || [ ! -e "$e" -a ! -L "$e" ] && continue; '
                f"s=$(stat -c '{_STAT_FMT}' -- \"$e\" 2>/dev/null) || continue; "
                'printf "%s\\t%s\\n" "$s" "$e"; done'
            )
            res = await self.runtime.run(["sh", "-c", script], {})
            if res.exit_code == 2:
                raise OSError(errno.ENOENT, full)
            entries = [
                {"name": name.removeprefix("./"), "st": _parse_stat_line(meta)}
                for line in res.stdout.splitlines()
                if "\t" in line
                for meta, name in (line.split("\t", 1),)
            ]
            return {"entries": entries}
        if op == "read_all":
            data = await self.runtime.read(full)
            return {"data": base64.b64encode(data).decode("ascii")}
        if op == "read_bytes":
            return {"raw": await self.runtime.read(full)}
        if op == "write_all":
            data = base64.b64decode(kwargs["data"])
            await self.runtime.write(full, data)
            return {"size": len(data)}
        if op == "write_bytes":
            data = kwargs["raw"]
            await self.runtime.write(full, data)
            return {"size": len(data)}
        if op == "read":
            data = await self.runtime.read(full)
            off, size = int(kwargs.get("offset", 0)), int(kwargs.get("size", 131072))
            return {"data": base64.b64encode(data[off : off + size]).decode("ascii")}
        if op == "write":
            off = int(kwargs.get("offset", 0))
            chunk = base64.b64decode(kwargs["data"])
            try:
                existing = bytearray(await self.runtime.read(full))
            except Exception:  # noqa: BLE001 - new file has no prior bytes
                existing = bytearray()
            end = off + len(chunk)
            if end > len(existing):
                existing.extend(b"\x00" * (end - len(existing)))
            existing[off:end] = chunk
            await self.runtime.write(full, bytes(existing))
            return {"written": len(chunk)}
        if op == "create":
            await self.runtime.write(full, b"")
            return {}
        if op == "readlink":
            out = await self._sh(["readlink", "--", full], errno.EINVAL)
            return {"target": out.rstrip("\n")}
        if op == "truncate":
            await self._sh(["sh", "-c", f"truncate -s {int(kwargs['size'])} -- {q}"])
            return {}
        if op == "chmod":
            await self._sh(["chmod", f"{int(kwargs['mode']) & 0o7777:o}", "--", full])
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
    mode: int = 0o644
    lock: threading.Lock = field(default_factory=threading.Lock)


class _RelayFSClient:
    """Thread-safe keep-alive HTTP client posting FUSE ops to loopback `Relay` `/workspace-fs`."""

    def __init__(self, url: str, secret: str) -> None:
        parts = urllib.parse.urlsplit(url)
        self._host = parts.hostname or "127.0.0.1"
        self._port = parts.port or (443 if parts.scheme == "https" else 80)
        self._path = parts.path or "/workspace-fs"
        self._headers = {
            "Authorization": f"Bearer {secret}",
            "Content-Type": "application/json",
        }
        self._local = threading.local()

    def call(self, op: str, path: str = "", **kwargs: Any) -> dict[str, Any]:
        body = json.dumps({"op": op, "path": path, **kwargs}).encode()
        last_err: Exception | None = None
        for _ in range(2):
            try:
                conn = getattr(self._local, "conn", None)
                if conn is None:
                    conn = http.client.HTTPConnection(
                        self._host, self._port, timeout=120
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
            except OSError as exc:
                if (
                    exc.errno
                    and exc.errno != errno.EPIPE
                    and not isinstance(exc, (ConnectionError, TimeoutError))
                ):
                    raise
                last_err = exc
                self._reset()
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
    invalidate_file: str | None = None,
    cache_ttl: float = _DEFAULT_CACHE_TTL,
) -> Any:
    """Build a `fuse.Operations` instance lazily so host imports do not require libfuse."""
    from fuse import FuseOSError, Operations

    class _WorkspaceFuseOps(Operations):
        def __init__(self) -> None:
            self.rpc = rpc
            self.ready_path = ready_path
            self.pid_path = pid_path
            self.invalidate_file = invalidate_file
            self.cache_ttl = cache_ttl
            self._seen_invalidate_ns = 0
            self._cache_lock = threading.Lock()
            self._stat_cache: dict[str, _CacheEntry] = {}
            self._dir_cache: dict[str, _CacheEntry] = {}
            self._next_fh = 1
            self._handles: dict[int, _OpenFile] = {}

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
                    if h.path.lstrip("/") == rel and h.dirty and h.buf is not None:
                        return h
            return None

        def _load_buf(self, handle: _OpenFile) -> bytearray:
            if handle.buf is not None:
                return handle.buf
            if handle.truncated:
                handle.buf = bytearray()
                return handle.buf
            if getattr(self.rpc, "RAW_BYTES", False):
                resp = self._rpc("read_bytes", handle.path)
                handle.buf = bytearray(resp["raw"])
            else:
                resp = self._rpc("read_all", handle.path)
                handle.buf = bytearray(base64.b64decode(resp["data"]))
            return handle.buf

        def _flush_handle(self, handle: _OpenFile) -> None:
            with handle.lock:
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
                now = time.time()
                rel = handle.path.lstrip("/")
                parent = posixpath.dirname(rel) if rel else ""
                st = {
                    "st_mode": stat_mod.S_IFREG | (handle.mode & 0o7777),
                    "st_size": len(data),
                    "st_nlink": 1,
                    "st_uid": 0,
                    "st_gid": 0,
                    "st_atime": int(now),
                    "st_mtime": int(now),
                    "st_ctime": int(now),
                }
                with self._cache_lock:
                    self._stat_cache[rel] = _CacheEntry(
                        st, time.monotonic() + self.cache_ttl
                    )
                    self._dir_cache.pop(parent, None)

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

        def invalidate_cache(self) -> None:
            self._invalidate(None)

        def _invalidate(self, rel_path: str | None = None) -> None:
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

        def _rpc(self, op: str, path: str = "", **kwargs: Any) -> dict[str, Any]:
            try:
                return self.rpc.call(op, path.lstrip("/"), **kwargs)
            except OSError as exc:
                raise FuseOSError(exc.errno or errno.EIO) from exc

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
                with contextlib.suppress(FuseOSError):
                    self._cached_readdir("")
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
                        self._stat_cache[rel] = _CacheEntry(None, now + self.cache_ttl)
                raise
            with self._cache_lock:
                self._stat_cache[rel] = _CacheEntry(st, now + self.cache_ttl)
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
                self._dir_cache[rel] = _CacheEntry(entries, now + self.cache_ttl)
                for item in entries:
                    child = f"{rel}/{item['name']}" if rel else item["name"]
                    self._stat_cache[child] = _CacheEntry(
                        _to_fuse_stat(item["st"]), now + self.cache_ttl
                    )
            return entries

        def getattr(self, path: str, fh: int | None = None) -> dict[str, int]:
            # Answer root dir locally so sandboxd chdir/stat on /workspace during
            # checkpoint restore never blocks waiting for the relay to reconnect.
            if path == "/":
                return dict(_ROOT_SYNTHETIC_ST)
            if (dirty := self._active_dirty_handle(path)) is not None:
                now = int(time.time())
                assert dirty.buf is not None
                return {
                    "st_mode": stat_mod.S_IFREG | (dirty.mode & 0o7777),
                    "st_size": len(dirty.buf),
                    "st_nlink": 1,
                    "st_uid": 0,
                    "st_gid": 0,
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
            if flags & os.O_TRUNC:
                handle = _OpenFile(
                    path=path, buf=bytearray(), dirty=True, truncated=True
                )
            else:
                handle = _OpenFile(path=path)
            return self._alloc_handle(handle)

        def create(self, path: str, mode: int, fi: Any = None) -> int:
            # Buffer the newly created file in memory and upload once on flush/release
            # instead of writing an empty file + stat + read + rewrite per chunk.
            handle = _OpenFile(
                path=path, buf=bytearray(), dirty=True, truncated=True, mode=mode
            )
            return self._alloc_handle(handle)

        def read(self, path: str, size: int, offset: int, fh: int) -> bytes:
            handle = self._get_handle(fh, path)
            with handle.lock:
                buf = self._load_buf(handle)
                return bytes(buf[offset : offset + size])

        def write(self, path: str, data: bytes, offset: int, fh: int) -> int:
            handle = self._get_handle(fh, path)
            with handle.lock:
                buf = self._load_buf(handle)
                end = offset + len(data)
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
            if fh is not None:
                with self._cache_lock:
                    handle = self._handles.get(fh)
                if handle is not None:
                    with handle.lock:
                        buf = self._load_buf(handle)
                        if length < len(buf):
                            del buf[length:]
                        elif length > len(buf):
                            buf.extend(b"\x00" * (length - len(buf)))
                        handle.dirty = True
                        return 0
            if (dirty := self._active_dirty_handle(path)) is not None:
                with dirty.lock:
                    assert dirty.buf is not None
                    if length < len(dirty.buf):
                        del dirty.buf[length:]
                    elif length > len(dirty.buf):
                        dirty.buf.extend(b"\x00" * (length - len(dirty.buf)))
                    return 0
            self._rpc("truncate", path, size=length)
            self._invalidate(path)
            return 0

        def chmod(self, path: str, mode: int) -> int:
            if (dirty := self._active_dirty_handle(path)) is not None:
                with dirty.lock:
                    dirty.mode = mode & 0o7777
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
            with contextlib.suppress(FuseOSError):
                self._rpc("unlink", path)
            self._invalidate(path)
            return 0

        def rmdir(self, path: str) -> int:
            self._rpc("rmdir", path)
            self._invalidate(path)
            return 0

        def rename(self, old: str, new: str) -> int:
            # Flush any open dirty handle on `old` before renaming on the workspace VM
            # (e.g. OpenClaw @openclaw/fs-safe renames an open staged temp fd before close).
            if (dirty := self._active_dirty_handle(old)) is not None:
                self._flush_handle(dirty)
                dirty.path = new
            self._rpc("rename", old, dst=new.lstrip("/"))
            self._invalidate(old)
            self._invalidate(new)
            return 0

        def readlink(self, path: str) -> str:
            return str(self._rpc("readlink", path)["target"])

        def symlink(self, target: str, source: str) -> int:
            # fusepy passes (link_path, link_target) as (target, source).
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
        self, fs_client: WorkspaceFSClient, loop: Any, *, timeout: float = 120.0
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

        t0 = time.perf_counter()
        fut = asyncio.run_coroutine_threadsafe(
            self._fs.call(op, path, **kwargs), self._loop
        )
        try:
            return fut.result(timeout=self._timeout)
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
    """In-process `fusepy` mount owned by `HarnessSessionServer` inside the Harness VM.

    Talks directly to `ScopedPrimeBackend` on `HarnessSessionServer`'s event loop
    (Harness VM → Workspace `sandboxd` directly, 0 Evaluator Host hops).
    """

    def __init__(
        self,
        runtime: Runtime,
        *,
        remote_root: str = "/app",
        mountpoint: str | None = None,
        cache_ttl: float = _DEFAULT_CACHE_TTL,
    ) -> None:
        self.runtime = runtime
        self.remote_root = posixpath.normpath(remote_root or "/app")
        self.mountpoint = posixpath.normpath(mountpoint or self.remote_root)
        self.cache_ttl = cache_ttl
        self._ops: Any = None
        self._rpc: _AsyncLoopFSClient | None = None
        self._thread: threading.Thread | None = None
        self._ready = threading.Event()
        self._error: BaseException | None = None
        self._mounted = False

    def snapshot_stats(self) -> dict[str, Any]:
        return self._rpc.snapshot_stats() if self._rpc is not None else {}

    def invalidate_cache(self) -> None:
        if self._ops is not None:
            self._ops.invalidate_cache()

    async def mount(self) -> None:
        import asyncio
        import tempfile

        from fuse import FUSE

        if self._mounted:
            return
        with contextlib.suppress(OSError):
            cwd = os.getcwd()
            if cwd == self.mountpoint or cwd.startswith(self.mountpoint + "/"):
                os.chdir("/")
        os.makedirs(self.mountpoint, exist_ok=True)

        loop = asyncio.get_running_loop()
        rpc = self._rpc = _AsyncLoopFSClient(
            WorkspaceFSClient(self.runtime, self.remote_root), loop
        )
        tmp_dir = tempfile.mkdtemp(prefix="vf-fuse-inproc-")
        ready_path = f"{tmp_dir}/ready"
        pid_path = f"{tmp_dir}/pid"
        ops = _make_fuse_ops(
            rpc,  # type: ignore[arg-type]
            ready_path=ready_path,
            pid_path=pid_path,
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
                    direct_io=True,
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

        if not self._mounted:
            return
        self._mounted = False
        self.invalidate_cache()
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
    args = parser.parse_args()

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
        invalidate_file=args.invalidate or None,
    )
    FUSE(
        ops,
        mountpoint,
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
