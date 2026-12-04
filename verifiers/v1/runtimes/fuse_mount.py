"""Pure-Python Linux FUSE 7.x workspace mount backed by a `Runtime`.

Mounts the workspace VM's `workdir` (e.g. `/workspace` or `/app`) directly inside the
Harness VM at the same path using `/dev/fuse` and `libc.mount` (zero external binaries
or pip dependencies).

Harnesses that run inside the Harness VM can then execute their **own** native file,
search, patch, image, notebook, and PDF tools directly on POSIX paths while shell
commands continue to run in the Workspace VM.

Architecture:
- Uses a persistent workspace-side helper process (Python 3 when available, falling back
  to portable `sh` commands via `Runtime.run` for minimal images like
  `rockylinux:9-minimal`) for low-latency `stat`, `readdir`, `read`, `write`, `mkdir`,
  `unlink`, `rmdir`, `rename`, `symlink`, `readlink`, `chmod`, `truncate`.
- Maintains a short-lived metadata/dentry cache that is explicitly invalidated whenever
  a remote shell command runs (`invalidate_cache()`), keeping `Glob` / `Grep` fast
  while guaranteeing read-after-write consistency across `Bash` -> `Read`/`Edit`.
- Supports `pause()` / `resume()` for Prime memory snapshots and `unmount()` for clean
  teardown.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import ctypes
import errno
import json
import os
import posixpath
import shlex
import stat as stat_mod
import struct
import threading
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from verifiers.v1.utils.logging import get_logger

if TYPE_CHECKING:
    from verifiers.v1.runtimes.base import RuntimeProcess
    from verifiers.v1.runtimes.runtime import Runtime

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Linux FUSE 7.x wire protocol constants & struct layouts (x86_64 & aarch64)
# ---------------------------------------------------------------------------

FUSE_KERNEL_VERSION = 7
FUSE_KERNEL_MINOR_VERSION = 31

FUSE_LOOKUP, FUSE_FORGET, FUSE_GETATTR, FUSE_SETATTR = 1, 2, 3, 4
FUSE_READLINK, FUSE_SYMLINK, FUSE_MKDIR, FUSE_UNLINK = 5, 6, 9, 10
FUSE_RMDIR, FUSE_RENAME, FUSE_OPEN, FUSE_READ = 11, 12, 14, 15
FUSE_WRITE, FUSE_STATFS, FUSE_RELEASE, FUSE_FSYNC = 16, 17, 18, 20
FUSE_SETXATTR, FUSE_GETXATTR, FUSE_LISTXATTR, FUSE_REMOVEXATTR = 21, 22, 23, 24
FUSE_FLUSH, FUSE_INIT, FUSE_OPENDIR, FUSE_READDIR = 25, 26, 27, 28
FUSE_RELEASEDIR, FUSE_FSYNCDIR, FUSE_ACCESS, FUSE_CREATE = 29, 30, 34, 35
FUSE_INTERRUPT, FUSE_DESTROY, FUSE_BATCH_FORGET = 36, 38, 42
FUSE_READDIRPLUS, FUSE_RENAME2 = 44, 45

_INIT_CAP_MASK = (
    (1 << 0) | (1 << 5) | (1 << 13) | (1 << 14)
)  # ASYNC_READ|BIG_WRITES|READDIRPLUS*
FOPEN_DIRECT_IO = 1 << 0
FATTR_MODE, FATTR_SIZE, FATTR_ATIME, FATTR_MTIME = 1 << 0, 1 << 3, 1 << 4, 1 << 5
FUSE_ROOT_ID = 1

_NOOP_OPCODES = frozenset((FUSE_FLUSH, FUSE_FSYNC, FUSE_FSYNCDIR, FUSE_INTERRUPT))
_XATTR_OPCODES = frozenset(
    (FUSE_GETXATTR, FUSE_LISTXATTR, FUSE_SETXATTR, FUSE_REMOVEXATTR)
)

# Wire structs (little-endian on x86_64 & arm64 Linux)
_IN_HEADER = struct.Struct("<IIQQIIIHH")  # 40B
_OUT_HEADER = struct.Struct("<IiQ")  # 16B
_INIT_IN = struct.Struct("<IIII")  # first 16B of fuse_init_in
_INIT_OUT = struct.Struct("<IIIIHHIIHHII6I")  # 64B
_ATTR = struct.Struct("<QQQQQQIIIIIIIIII")  # 88B
_ENTRY_OUT = struct.Struct("<QQQQII")  # 40B (+ 88B attr = 128B)
_ATTR_OUT = struct.Struct("<QII")  # 16B (+ 88B attr = 104B)
_PAIR_U32 = struct.Struct("<II")  # 8B: open_in / mkdir_in / write_out
_OPEN_OUT = struct.Struct("<QIi")  # 16B
_IO_IN = struct.Struct("<QQIIQII")  # 40B: read_in / write_in
_CREATE_IN = struct.Struct("<IIII")  # 16B
_SETATTR_IN = struct.Struct("<IIQQQQQQIIIIIIII")  # 88B
_RENAME_IN = struct.Struct("<Q")  # 8B
_RENAME2_IN = struct.Struct("<QII")  # 16B
_DIRENT = struct.Struct("<QQII")  # 24B
_STATFS_OUT = struct.Struct("<QQQQQIIII6I")  # 80B
_RELEASE_IN = struct.Struct("<QIII")  # 20B

_MAX_WRITE = 128 * 1024
_BUF_SIZE = _MAX_WRITE + 4096
_MNT_DETACH = 2
_DEFAULT_CACHE_TTL = 2.0
_STAT_FMT = "%f %s %h %u %g %X %Y %Z"
_DEFAULT_STATFS = {
    "blocks": 1024 * 1024,
    "bfree": 512 * 1024,
    "bavail": 512 * 1024,
    "files": 1024 * 1024,
    "ffree": 512 * 1024,
    "bsize": 4096,
    "namelen": 255,
    "frsize": 4096,
}


def _decode_cstr(data: bytes) -> str:
    return data.split(b"\x00", 1)[0].decode("utf-8", errors="surrogateescape")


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


def _pack_attr(ino: int, st: dict[str, Any]) -> bytes:
    size = int(st.get("size", 0))
    mtime = int(st.get("mtime", 0))
    return _ATTR.pack(
        ino,
        size,
        (size + 511) // 512,
        int(st.get("atime", 0)),
        mtime,
        int(st.get("ctime", mtime)),
        0,
        0,
        0,
        int(st["mode"]),
        int(st.get("nlink", 1)),
        int(st.get("uid", 0)),
        int(st.get("gid", 0)),
        0,
        4096,
        0,
    )


def _pack_entry_out(
    ino: int, st: dict[str, Any], *, entry_ttl: int = 0, attr_ttl: int = 0
) -> bytes:
    return _ENTRY_OUT.pack(ino, 1, entry_ttl, attr_ttl, 0, 0) + _pack_attr(ino, st)


def _pack_attr_out(ino: int, st: dict[str, Any], *, attr_ttl: int = 0) -> bytes:
    return _ATTR_OUT.pack(attr_ttl, 0, 0) + _pack_attr(ino, st)


def _errno_from_exc(exc: Exception) -> int:
    return exc.errno if isinstance(exc, OSError) and exc.errno else errno.EIO


# ---------------------------------------------------------------------------
# Workspace FS RPC backend (fast persistent Python helper + portable sh fallback)
# ---------------------------------------------------------------------------

_PY_FS_HELPER = r"""
import base64, errno, json, os, sys

ROOT = os.path.realpath(sys.argv[1])

def _resolve(rel):
    rel = (rel or "").lstrip("/")
    full = os.path.normpath(os.path.join(ROOT, rel)) if rel else ROOT
    if full != ROOT and not full.startswith(ROOT + "/"):
        raise OSError(errno.EACCES, "path escapes workspace root")
    return full

def _sd(st):
    return {
        "mode": st.st_mode, "size": st.st_size, "nlink": st.st_nlink,
        "uid": st.st_uid, "gid": st.st_gid,
        "atime": int(st.st_atime), "mtime": int(st.st_mtime), "ctime": int(st.st_ctime),
    }

def handle(req):
    op, p = req["op"], _resolve(req.get("path", ""))
    if op == "stat":
        return {"st": _sd(os.lstat(p))}
    if op == "readdir":
        out = []
        with os.scandir(p) as it:
            for e in it:
                try:
                    out.append({"name": e.name, "st": _sd(e.stat(follow_symlinks=False))})
                except OSError:
                    pass
        return {"entries": out}
    if op == "read":
        fd = os.open(p, os.O_RDONLY)
        try:
            data = os.pread(fd, int(req.get("size", 131072)), int(req.get("offset", 0)))
        finally:
            os.close(fd)
        return {"data": base64.b64encode(data).decode("ascii")}
    if op == "write":
        fd = os.open(p, os.O_WRONLY | os.O_CREAT, int(req.get("mode", 0o644)))
        try:
            n = os.pwrite(fd, base64.b64decode(req["data"]), int(req.get("offset", 0)))
            st = _sd(os.fstat(fd))
        finally:
            os.close(fd)
        return {"written": n, "st": st}
    if op == "create":
        flags = os.O_WRONLY | os.O_CREAT | (os.O_TRUNC if req.get("trunc") else 0)
        fd = os.open(p, flags, int(req.get("mode", 0o644)) & 0o7777)
        try:
            st = _sd(os.fstat(fd))
        finally:
            os.close(fd)
        return {"st": st}
    if op == "truncate":
        os.truncate(p, int(req["size"]))
        return {"st": _sd(os.lstat(p))}
    if op == "chmod":
        os.chmod(p, int(req["mode"]) & 0o7777)
        return {"st": _sd(os.lstat(p))}
    if op == "utime":
        st0 = os.lstat(p)
        at = int(req["atime"]) if req.get("atime") is not None else int(st0.st_atime)
        mt = int(req["mtime"]) if req.get("mtime") is not None else int(st0.st_mtime)
        os.utime(p, (at, mt))
        return {"st": _sd(os.lstat(p))}
    if op == "mkdir":
        os.mkdir(p, int(req.get("mode", 0o755)) & 0o7777)
        return {"st": _sd(os.lstat(p))}
    if op == "unlink":
        os.unlink(p)
        return {}
    if op == "rmdir":
        os.rmdir(p)
        return {}
    if op == "rename":
        os.replace(p, _resolve(req["dst"]))
        return {}
    if op == "readlink":
        return {"target": os.readlink(p)}
    if op == "symlink":
        os.symlink(req["target"], p)
        return {"st": _sd(os.lstat(p))}
    if op == "statfs":
        v = os.statvfs(ROOT)
        return {
            "blocks": v.f_blocks, "bfree": v.f_bfree, "bavail": v.f_bavail,
            "files": v.f_files, "ffree": v.f_ffree,
            "bsize": v.f_bsize, "namelen": v.f_namemax, "frsize": v.f_frsize,
        }
    raise OSError(errno.ENOSYS, f"unknown op {op}")

sys.stdout.write(json.dumps({"ready": True}) + "\n")
sys.stdout.flush()
for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    req = json.loads(line)
    rid = req.get("id")
    try:
        resp = {"id": rid, "ok": True, **handle(req)}
    except OSError as e:
        resp = {"id": rid, "ok": False, "errno": e.errno or errno.EIO, "error": str(e)}
    except Exception as e:
        resp = {"id": rid, "ok": False, "errno": errno.EIO, "error": str(e)}
    sys.stdout.write(json.dumps(resp) + "\n")
    sys.stdout.flush()
"""


class WorkspaceFSClient:
    """Async RPC client performing POSIX operations on a workspace `Runtime`.

    Tries to start a single persistent Python 3 helper process in the workspace VM
    (giving ~1 RTT per op with zero fork overhead). On minimal images without Python 3
    (e.g. `rockylinux:9-minimal`), transparently falls back to POSIX `sh` commands via
    `runtime.run`, `runtime.read`, and `runtime.write`.
    """

    def __init__(self, runtime: Runtime, root: str) -> None:
        self.runtime = runtime
        self.root = posixpath.normpath(root or "/app")
        self._proc: RuntimeProcess | None = None
        self._lock = asyncio.Lock()
        self._buf = bytearray()
        self._next_id = 0
        self._use_shell_fallback = False
        self._started = False

    async def start(self) -> None:
        if self._started:
            return
        self._started = True
        try:
            proc = await self.runtime.exec(
                ["python3", "-u", "-c", _PY_FS_HELPER, self.root], {}
            )
            line = await asyncio.wait_for(self._read_line(proc), timeout=10.0)
            if json.loads(line).get("ready"):
                self._proc = proc
                return
            await proc.kill()
        except Exception as exc:  # noqa: BLE001 - fall back to shell on Python-less images
            logger.debug(
                "Workspace FS Python helper unavailable (%s); using shell fallback", exc
            )
        self._use_shell_fallback = True

    async def stop(self) -> None:
        proc, self._proc = self._proc, None
        self._started = False
        self._buf.clear()
        if proc is not None:
            with contextlib.suppress(Exception):
                await proc.kill()

    async def _read_line(self, proc: RuntimeProcess) -> bytes:
        while b"\n" not in self._buf:
            self._buf.extend(await anext(proc.stdout))
        at = self._buf.index(b"\n")
        line = bytes(self._buf[:at])
        del self._buf[: at + 1]
        return line

    async def call(self, op: str, path: str = "", **kwargs: Any) -> dict[str, Any]:
        if not self._started:
            await self.start()
        if self._use_shell_fallback:
            return await self._shell_op(op, path, **kwargs)
        async with self._lock:
            if self._proc is None:
                self._started = False
                await self.start()
                if self._use_shell_fallback:
                    return await self._shell_op(op, path, **kwargs)
            assert self._proc is not None
            self._next_id += 1
            payload = (
                json.dumps({"id": self._next_id, "op": op, "path": path, **kwargs})
                + "\n"
            ).encode()
            try:
                await self._proc.write(payload)
                raw = await self._read_line(self._proc)
            except Exception:  # noqa: BLE001 - worker died; respawn once and retry
                await self.stop()
                await self.start()
                if self._use_shell_fallback:
                    return await self._shell_op(op, path, **kwargs)
                assert self._proc is not None
                await self._proc.write(payload)
                raw = await self._read_line(self._proc)
            resp = json.loads(raw)
            if not resp.get("ok"):
                err = int(resp.get("errno") or errno.EIO)
                raise OSError(err, resp.get("error", os.strerror(err)))
            return resp

    def _abs_path(self, rel: str) -> str:
        rel = (rel or "").lstrip("/")
        full = posixpath.normpath(posixpath.join(self.root, rel)) if rel else self.root
        if full != self.root and not full.startswith(self.root + "/"):
            raise OSError(errno.EACCES, "path escapes workspace root")
        return full

    async def _shell_cmd(self, argv: list[str], err_no: int = errno.EIO) -> str:
        res = await self.runtime.run(argv, {})
        if res.exit_code != 0:
            raise OSError(err_no, res.stderr)
        return res.stdout

    async def _shell_op(self, op: str, path: str, **kwargs: Any) -> dict[str, Any]:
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
                "for e in * .*; do "
                '[ "$e" = "." ] || [ "$e" = ".." ] || [ ! -e "$e" -a ! -L "$e" ] && continue; '
                f"s=$(stat -c '{_STAT_FMT}' -- \"$e\" 2>/dev/null) || continue; "
                'printf "%s\\t%s\\n" "$s" "$e"; done'
            )
            res = await self.runtime.run(["sh", "-c", script], {})
            if res.exit_code == 2:
                raise OSError(errno.ENOENT, full)
            entries = [
                {"name": name, "st": _parse_stat_line(meta)}
                for line in res.stdout.splitlines()
                if "\t" in line
                for meta, name in (line.split("\t", 1),)
            ]
            return {"entries": entries}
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
            return {
                "written": len(chunk),
                "st": (await self._shell_op("stat", path))["st"],
            }
        if op == "create":
            await self.runtime.write(full, b"")
            return await self._shell_op("stat", path)
        if op == "utime":
            return await self._shell_op("stat", path)
        if op == "readlink":
            out = await self._shell_cmd(["readlink", "--", full], errno.EINVAL)
            return {"target": out.rstrip("\n")}
        if op == "statfs":
            return dict(_DEFAULT_STATFS)
        if op == "truncate":
            await self._shell_cmd(
                ["sh", "-c", f"truncate -s {int(kwargs['size'])} -- {q}"]
            )
            return await self._shell_op("stat", path)
        if op == "chmod":
            await self._shell_cmd(
                ["chmod", f"{int(kwargs['mode']) & 0o7777:o}", "--", full]
            )
            return await self._shell_op("stat", path)
        if op == "mkdir":
            await self._shell_cmd(["mkdir", "--", full], errno.EEXIST)
            return await self._shell_op("stat", path)
        if op == "symlink":
            await self._shell_cmd(["ln", "-s", "--", kwargs["target"], full])
            return await self._shell_op("stat", path)
        if op == "unlink":
            await self._shell_cmd(["rm", "-f", "--", full])
            return {}
        if op == "rmdir":
            await self._shell_cmd(["rmdir", "--", full], errno.ENOTEMPTY)
            return {}
        if op == "rename":
            await self._shell_cmd(
                ["mv", "-f", "--", full, self._abs_path(kwargs["dst"])]
            )
            return {}
        raise OSError(errno.ENOSYS, op)


# ---------------------------------------------------------------------------
# Pure-Python FUSE 7.x server
# ---------------------------------------------------------------------------


@dataclass
class _CacheEntry:
    value: Any
    expires_at: float


@dataclass
class _OpenHandle:
    ino: int
    rel_path: str
    is_dir: bool = False
    entries: list[tuple[int, str, dict[str, Any]]] = field(default_factory=list)


class WorkspaceFuseMount:
    """Mounts a workspace `Runtime` at `mountpoint` inside the current Linux host/VM.

    All blocking `/dev/fuse` reads run on a dedicated daemon thread and dispatch async
    RPCs onto the owning asyncio event loop via `asyncio.run_coroutine_threadsafe`.
    """

    def __init__(
        self,
        runtime: Runtime,
        *,
        remote_root: str,
        mountpoint: str,
        cache_ttl: float = _DEFAULT_CACHE_TTL,
    ) -> None:
        self.runtime = runtime
        self.remote_root = posixpath.normpath(remote_root or "/app")
        self.mountpoint = posixpath.normpath(mountpoint)
        self.cache_ttl = cache_ttl
        self.fs = WorkspaceFSClient(runtime, self.remote_root)

        self._loop: asyncio.AbstractEventLoop | None = None
        self._fd: int | None = None
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._mounted = False
        self._resumed = asyncio.Event()
        self._resumed.set()

        # Inode table: nodeid <-> relative path ("" for workspace root)
        self._ino_lock = threading.Lock()
        self._next_ino = FUSE_ROOT_ID + 1
        self._path_to_ino: dict[str, int] = {"": FUSE_ROOT_ID}
        self._ino_to_path: dict[int, str] = {FUSE_ROOT_ID: ""}

        # Open file/dir handle table
        self._next_fh = 1
        self._handles: dict[int, _OpenHandle] = {}

        # Short-lived metadata & directory caches (invalidated on writes & shell runs)
        self._stat_cache: dict[str, _CacheEntry] = {}
        self._dir_cache: dict[str, _CacheEntry] = {}

    @property
    def mounted(self) -> bool:
        return self._mounted

    def invalidate_cache(self, rel_path: str | None = None) -> None:
        """Clear cached metadata so subsequent FUSE reads see workspace mutations."""
        if rel_path is None:
            self._stat_cache.clear()
            self._dir_cache.clear()
            return
        rel = rel_path.lstrip("/")
        parent = posixpath.dirname(rel) if rel else ""
        for key in (rel, parent):
            self._stat_cache.pop(key, None)
            self._dir_cache.pop(key, None)

    def _get_or_alloc_ino(self, rel_path: str) -> int:
        rel = rel_path.lstrip("/")
        with self._ino_lock:
            existing = self._path_to_ino.get(rel)
            if existing is not None:
                return existing
            ino = self._next_ino
            self._next_ino += 1
            self._path_to_ino[rel] = ino
            self._ino_to_path[ino] = rel
            return ino

    def _path_for_ino(self, ino: int) -> str:
        with self._ino_lock:
            path = self._ino_to_path.get(ino)
        if path is None:
            raise OSError(errno.ENOENT, f"unknown inode {ino}")
        return path

    def _child_rel(self, nodeid: int, name: str) -> str:
        parent = self._path_for_ino(nodeid)
        return f"{parent}/{name}" if parent else name

    def _alloc_handle(
        self,
        ino: int,
        rel: str,
        *,
        is_dir: bool = False,
        entries: list[tuple[int, str, dict[str, Any]]] | None = None,
    ) -> int:
        fh = self._next_fh
        self._next_fh += 1
        self._handles[fh] = _OpenHandle(
            ino=ino, rel_path=rel, is_dir=is_dir, entries=entries or []
        )
        return fh

    def _rename_ino(self, old_rel: str, new_rel: str) -> None:
        old_rel, new_rel = old_rel.lstrip("/"), new_rel.lstrip("/")
        with self._ino_lock:
            if (old_dst := self._path_to_ino.pop(new_rel, None)) is not None:
                self._ino_to_path.pop(old_dst, None)
            prefix = old_rel + "/"
            updates = [
                (p, ino)
                for p, ino in list(self._path_to_ino.items())
                if p == old_rel or p.startswith(prefix)
            ]
            for p, ino in updates:
                self._path_to_ino.pop(p, None)
                np = new_rel + p[len(old_rel) :]
                self._path_to_ino[np] = ino
                self._ino_to_path[ino] = np

    def _remove_ino(self, rel_path: str) -> None:
        with self._ino_lock:
            if (ino := self._path_to_ino.pop(rel_path.lstrip("/"), None)) is not None:
                self._ino_to_path.pop(ino, None)

    async def _cached_stat(self, rel_path: str) -> dict[str, Any]:
        rel = rel_path.lstrip("/")
        now = time.monotonic()
        cached = self._stat_cache.get(rel)
        if cached is not None and cached.expires_at > now:
            if cached.value is None:
                raise OSError(errno.ENOENT, rel)
            return cached.value
        try:
            st = (await self._call_fs("stat", rel))["st"]
        except OSError as exc:
            if exc.errno == errno.ENOENT:
                self._stat_cache[rel] = _CacheEntry(None, now + self.cache_ttl)
            raise
        self._stat_cache[rel] = _CacheEntry(st, now + self.cache_ttl)
        return st

    async def _cached_readdir(self, rel_path: str) -> list[dict[str, Any]]:
        rel = rel_path.lstrip("/")
        now = time.monotonic()
        cached = self._dir_cache.get(rel)
        if cached is not None and cached.expires_at > now:
            return cached.value
        entries = (await self._call_fs("readdir", rel))["entries"]
        self._dir_cache[rel] = _CacheEntry(entries, now + self.cache_ttl)
        for item in entries:
            child = f"{rel}/{item['name']}" if rel else item["name"]
            self._stat_cache[child] = _CacheEntry(item["st"], now + self.cache_ttl)
        return entries

    async def mount(self) -> None:
        """Mount the workspace filesystem at `self.mountpoint`."""
        if self._mounted:
            return
        self._loop = asyncio.get_running_loop()
        await self.fs.start()
        # Keep our own cwd outside the mountpoint to avoid self-deadlock on FUSE_INIT.
        with contextlib.suppress(OSError):
            cwd = os.getcwd()
            if cwd == self.mountpoint or cwd.startswith(self.mountpoint + "/"):
                os.chdir("/")
        os.makedirs(self.mountpoint, exist_ok=True)
        fd = os.open("/dev/fuse", os.O_RDWR)
        libc = ctypes.CDLL("libc.so.6", use_errno=True)
        base_opts = (
            f"fd={fd},rootmode={stat_mod.S_IFDIR:o},"
            f"user_id={os.getuid()},group_id={os.getgid()}"
        )
        mp_bytes = self.mountpoint.encode()

        def _do_mount() -> tuple[int, int]:
            for suffix in (",allow_other", ""):
                rc = libc.mount(
                    b"vf-workspace", mp_bytes, b"fuse", 0, (base_opts + suffix).encode()
                )
                if rc == 0:
                    return 0, 0
                err = ctypes.get_errno()
                if err != errno.EINVAL:
                    return rc, err
            return rc, err

        rc, err = await asyncio.to_thread(_do_mount)
        if rc != 0:
            os.close(fd)
            raise OSError(err, f"mount(fuse) on {self.mountpoint} failed")
        # Start the FUSE serve thread strictly AFTER mount(2) succeeds: reading
        # /dev/fuse before attach returns ENODEV immediately.
        self._fd = fd
        self._mounted = True
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._serve_loop,
            name=f"vf-fuse-{os.path.basename(self.mountpoint)}",
            daemon=True,
        )
        self._thread.start()
        logger.debug(
            "Mounted workspace %s via FUSE at %s", self.remote_root, self.mountpoint
        )

    async def pause(self) -> None:
        """Pause FUSE workspace RPCs and stop the helper before a memory snapshot.

        The FUSE mount itself stays live, and any kernel upcall that arrives while
        paused waits on `_resumed` until `resume()` reconnects with fresh workspace
        auth — avoiding `EIO` from `sandboxd` chdir/stat during checkpoint restore.
        """
        self._resumed.clear()
        await self.fs.stop()
        self.invalidate_cache()

    async def resume(self) -> None:
        """Restart the workspace FS helper after a memory snapshot / restore."""
        self.invalidate_cache()
        await self.fs.start()
        self._resumed.set()

    async def _call_fs(self, op: str, path: str = "", **kwargs: Any) -> dict[str, Any]:
        await self._resumed.wait()
        return await self.fs.call(op, path, **kwargs)

    async def unmount(self) -> None:
        """Detach the FUSE mount and stop the background server thread."""
        self._stop.set()
        if self._mounted:
            ctypes.CDLL("libc.so.6", use_errno=True).umount2(
                self.mountpoint.encode(), _MNT_DETACH
            )
            self._mounted = False
        fd, self._fd = self._fd, None
        if fd is not None:
            with contextlib.suppress(OSError):
                os.close(fd)
        if self._thread is not None and self._thread.is_alive():
            await asyncio.to_thread(self._thread.join, 2.0)
        self._thread = None
        await self.fs.stop()

    def _write_reply(
        self, fd: int, unique: int, err: int, payload: bytes = b""
    ) -> None:
        header = _OUT_HEADER.pack(_OUT_HEADER.size + len(payload), -err, unique)
        try:
            os.write(fd, header + payload)
        except OSError as exc:
            if exc.errno not in (errno.ENOENT, errno.EBADF, errno.ENODEV):
                logger.debug("FUSE reply write failed: %s", exc)

    def _run_async(self, coro: Any) -> Any:
        assert self._loop is not None
        return asyncio.run_coroutine_threadsafe(coro, self._loop).result(timeout=120.0)

    def _serve_loop(self) -> None:
        assert self._fd is not None
        fd = self._fd
        while not self._stop.is_set():
            try:
                raw = os.read(fd, _BUF_SIZE)
            except OSError as exc:
                if exc.errno == errno.EINTR:
                    continue
                if exc.errno not in (errno.ENODEV, errno.EBADF, errno.ENOENT):
                    logger.debug("FUSE read error: %s", exc)
                break
            if len(raw) < _IN_HEADER.size:
                continue
            _, opcode, unique, nodeid, *_ = _IN_HEADER.unpack_from(raw, 0)
            body = raw[_IN_HEADER.size :]
            if opcode in (FUSE_FORGET, FUSE_BATCH_FORGET):
                continue
            if opcode == FUSE_DESTROY:
                self._write_reply(fd, unique, 0)
                break
            try:
                self._write_reply(fd, unique, 0, self._dispatch(opcode, nodeid, body))
            except OSError as exc:
                self._write_reply(fd, unique, _errno_from_exc(exc))
            except Exception as exc:  # noqa: BLE001 - never crash FUSE thread
                logger.debug("FUSE opcode %s failed: %s", opcode, exc)
                self._write_reply(fd, unique, errno.EIO)

    def _handle_rel(self, fh: int, nodeid: int) -> str:
        handle = self._handles.get(fh)
        return handle.rel_path if handle is not None else self._path_for_ino(nodeid)

    def _dispatch(self, opcode: int, nodeid: int, body: bytes) -> bytes:
        if opcode in _NOOP_OPCODES:
            return b""
        if opcode in _XATTR_OPCODES:
            raise OSError(errno.ENODATA, "xattrs unsupported")

        if opcode == FUSE_INIT:
            _major, minor, max_readahead, flags = _INIT_IN.unpack_from(body, 0)
            return _INIT_OUT.pack(
                FUSE_KERNEL_VERSION,
                min(minor, FUSE_KERNEL_MINOR_VERSION),
                min(max_readahead, _MAX_WRITE),
                flags & _INIT_CAP_MASK,
                16,
                12,
                _MAX_WRITE,
                1,
                *([0] * 10),
            )

        if opcode == FUSE_STATFS:
            s = self._run_async(self._call_fs("statfs"))
            return _STATFS_OUT.pack(
                *(
                    int(s[k])
                    for k in (
                        "blocks",
                        "bfree",
                        "bavail",
                        "files",
                        "ffree",
                        "bsize",
                        "namelen",
                        "frsize",
                    )
                ),
                *([0] * 7),
            )

        if opcode == FUSE_LOOKUP:
            rel = self._child_rel(nodeid, _decode_cstr(body))
            if not self._resumed.is_set():
                # Avoid blocking processes (e.g. control-socket helpers started with
                # cwd=/workspace) that probe cwd while the FUSE mount is paused for
                # a memory snapshot; report ENOENT transiently (entry_ttl=0).
                raise OSError(errno.ENOENT, "paused")
            st = self._run_async(self._cached_stat(rel))
            return _pack_entry_out(self._get_or_alloc_ino(rel), st)

        if opcode == FUSE_GETATTR:
            rel = self._path_for_ino(nodeid)
            if rel == "" and not self._resumed.is_set():
                return _pack_attr_out(
                    nodeid,
                    {"mode": stat_mod.S_IFDIR | 0o755, "size": 4096, "nlink": 2},
                    attr_ttl=0,
                )
            st = self._run_async(self._cached_stat(rel))
            return _pack_attr_out(nodeid, st)

        if opcode == FUSE_SETATTR:
            vals = _SETATTR_IN.unpack_from(body, 0)
            valid, size, atime, mtime, mode = (
                vals[0],
                vals[3],
                vals[5],
                vals[6],
                vals[11],
            )
            rel = self._path_for_ino(nodeid)
            st = None
            if valid & FATTR_SIZE:
                st = self._run_async(self._call_fs("truncate", rel, size=size))["st"]
            if valid & FATTR_MODE:
                st = self._run_async(self._call_fs("chmod", rel, mode=mode))["st"]
            if valid & (FATTR_ATIME | FATTR_MTIME):
                st = self._run_async(
                    self._call_fs(
                        "utime",
                        rel,
                        atime=atime if (valid & FATTR_ATIME) else None,
                        mtime=mtime if (valid & FATTR_MTIME) else None,
                    )
                )["st"]
            self.invalidate_cache(rel)
            return _pack_attr_out(
                nodeid,
                st if st is not None else self._run_async(self._cached_stat(rel)),
            )

        if opcode == FUSE_ACCESS:
            rel = self._path_for_ino(nodeid)
            if rel == "" and not self._resumed.is_set():
                return b""
            self._run_async(self._cached_stat(rel))
            return b""

        if opcode == FUSE_READLINK:
            target = self._run_async(
                self._call_fs("readlink", self._path_for_ino(nodeid))
            )["target"]
            return target.encode("utf-8", errors="surrogateescape")

        if opcode == FUSE_SYMLINK:
            name_b, target_b, *_ = body.split(b"\x00", 2)
            rel = self._child_rel(
                nodeid, name_b.decode("utf-8", errors="surrogateescape")
            )
            st = self._run_async(
                self._call_fs(
                    "symlink",
                    rel,
                    target=target_b.decode("utf-8", errors="surrogateescape"),
                )
            )["st"]
            self.invalidate_cache(rel)
            return _pack_entry_out(self._get_or_alloc_ino(rel), st)

        if opcode == FUSE_MKDIR:
            mode, _umask = _PAIR_U32.unpack_from(body, 0)
            rel = self._child_rel(nodeid, _decode_cstr(body[_PAIR_U32.size :]))
            st = self._run_async(self._call_fs("mkdir", rel, mode=mode))["st"]
            self.invalidate_cache(rel)
            return _pack_entry_out(self._get_or_alloc_ino(rel), st)

        if opcode in (FUSE_UNLINK, FUSE_RMDIR):
            rel = self._child_rel(nodeid, _decode_cstr(body))
            self._run_async(
                self._call_fs("unlink" if opcode == FUSE_UNLINK else "rmdir", rel)
            )
            self._remove_ino(rel)
            self.invalidate_cache(rel)
            return b""

        if opcode in (FUSE_RENAME, FUSE_RENAME2):
            hdr = _RENAME_IN if opcode == FUSE_RENAME else _RENAME2_IN
            newdir = hdr.unpack_from(body, 0)[0]
            old_b, new_b, *_ = body[hdr.size :].split(b"\x00", 2)
            old_rel = self._child_rel(
                nodeid, old_b.decode("utf-8", errors="surrogateescape")
            )
            new_rel = self._child_rel(
                newdir, new_b.decode("utf-8", errors="surrogateescape")
            )
            self._run_async(self._call_fs("rename", old_rel, dst=new_rel))
            self._rename_ino(old_rel, new_rel)
            self.invalidate_cache(old_rel)
            self.invalidate_cache(new_rel)
            return b""

        if opcode == FUSE_OPEN:
            flags, _ = _PAIR_U32.unpack_from(body, 0)
            rel = self._path_for_ino(nodeid)
            if flags & os.O_TRUNC:
                self._run_async(self._call_fs("truncate", rel, size=0))
                self.invalidate_cache(rel)
            fh = self._alloc_handle(nodeid, rel)
            return _OPEN_OUT.pack(fh, FOPEN_DIRECT_IO, 0)

        if opcode == FUSE_CREATE:
            flags, mode, _umask, _open_flags = _CREATE_IN.unpack_from(body, 0)
            rel = self._child_rel(nodeid, _decode_cstr(body[_CREATE_IN.size :]))
            st = self._run_async(
                self._call_fs("create", rel, mode=mode, trunc=bool(flags & os.O_TRUNC))
            )["st"]
            self.invalidate_cache(rel)
            ino = self._get_or_alloc_ino(rel)
            fh = self._alloc_handle(ino, rel)
            return _pack_entry_out(ino, st) + _OPEN_OUT.pack(fh, FOPEN_DIRECT_IO, 0)

        if opcode == FUSE_READ:
            fh, offset, size, *_ = _IO_IN.unpack_from(body, 0)
            resp = self._run_async(
                self._call_fs(
                    "read", self._handle_rel(fh, nodeid), offset=offset, size=size
                )
            )
            return base64.b64decode(resp["data"])

        if opcode == FUSE_WRITE:
            fh, offset, size, *_ = _IO_IN.unpack_from(body, 0)
            rel = self._handle_rel(fh, nodeid)
            data = body[_IO_IN.size : _IO_IN.size + size]
            resp = self._run_async(
                self._call_fs(
                    "write",
                    rel,
                    offset=offset,
                    data=base64.b64encode(data).decode("ascii"),
                )
            )
            self.invalidate_cache(rel)
            return _PAIR_U32.pack(int(resp["written"]), 0)

        if opcode in (FUSE_RELEASE, FUSE_RELEASEDIR):
            fh = _RELEASE_IN.unpack_from(body, 0)[0]
            self._handles.pop(fh, None)
            return b""

        if opcode == FUSE_OPENDIR:
            rel = self._path_for_ino(nodeid)
            raw_entries = self._run_async(self._cached_readdir(rel))
            dir_st = self._run_async(self._cached_stat(rel))
            entries: list[tuple[int, str, dict[str, Any]]] = [
                (nodeid, ".", dir_st),
                (nodeid, "..", dir_st),
                *(
                    (
                        self._get_or_alloc_ino(
                            f"{rel}/{item['name']}" if rel else item["name"]
                        ),
                        item["name"],
                        item["st"],
                    )
                    for item in raw_entries
                ),
            ]
            fh = self._alloc_handle(nodeid, rel, is_dir=True, entries=entries)
            return _OPEN_OUT.pack(fh, 0, 0)

        if opcode in (FUSE_READDIR, FUSE_READDIRPLUS):
            fh, offset, size, *_ = _IO_IN.unpack_from(body, 0)
            handle = self._handles.get(fh)
            if handle is None or not handle.is_dir:
                return b""
            out = bytearray()
            plus = opcode == FUSE_READDIRPLUS
            for idx in range(offset, len(handle.entries)):
                e_ino, e_name, e_st = handle.entries[idx]
                name_b = e_name.encode("utf-8", errors="surrogateescape")
                dirent = _DIRENT.pack(
                    e_ino, idx + 1, len(name_b), (int(e_st["mode"]) & 0o170000) >> 12
                )
                entry = (
                    (_pack_entry_out(e_ino, e_st) if plus else b"") + dirent + name_b
                )
                padded = entry + b"\x00" * (((len(entry) + 7) & ~7) - len(entry))
                if len(out) + len(padded) > size:
                    break
                out.extend(padded)
            return bytes(out)

        raise OSError(errno.ENOSYS, f"unsupported FUSE opcode {opcode}")
