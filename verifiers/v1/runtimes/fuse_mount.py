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

FUSE_LOOKUP = 1
FUSE_FORGET = 2
FUSE_GETATTR = 3
FUSE_SETATTR = 4
FUSE_READLINK = 5
FUSE_SYMLINK = 6
FUSE_MKNOD = 8
FUSE_MKDIR = 9
FUSE_UNLINK = 10
FUSE_RMDIR = 11
FUSE_RENAME = 12
FUSE_LINK = 13
FUSE_OPEN = 14
FUSE_READ = 15
FUSE_WRITE = 16
FUSE_STATFS = 17
FUSE_RELEASE = 18
FUSE_FSYNC = 20
FUSE_SETXATTR = 21
FUSE_GETXATTR = 22
FUSE_LISTXATTR = 23
FUSE_REMOVEXATTR = 24
FUSE_FLUSH = 25
FUSE_INIT = 26
FUSE_OPENDIR = 27
FUSE_READDIR = 28
FUSE_RELEASEDIR = 29
FUSE_FSYNCDIR = 30
FUSE_ACCESS = 34
FUSE_CREATE = 35
FUSE_INTERRUPT = 36
FUSE_DESTROY = 38
FUSE_BATCH_FORGET = 42
FUSE_READDIRPLUS = 44
FUSE_RENAME2 = 45
FUSE_LSEEK = 46

FUSE_ASYNC_READ = 1 << 0
FUSE_BIG_WRITES = 1 << 5
FUSE_DO_READDIRPLUS = 1 << 13
FUSE_READDIRPLUS_AUTO = 1 << 14

FOPEN_DIRECT_IO = 1 << 0
FOPEN_KEEP_CACHE = 1 << 1

FATTR_MODE = 1 << 0
FATTR_UID = 1 << 1
FATTR_GID = 1 << 2
FATTR_SIZE = 1 << 3
FATTR_ATIME = 1 << 4
FATTR_MTIME = 1 << 5

FUSE_ROOT_ID = 1

# Wire structs (little-endian on x86_64 & arm64 Linux)
_IN_HEADER = struct.Struct("<IIQQIIIHH")  # 40 bytes
_OUT_HEADER = struct.Struct("<IiQ")  # 16 bytes
_INIT_IN = struct.Struct("<IIII")  # first 16 bytes of fuse_init_in
_INIT_OUT = struct.Struct("<IIIIHHIIHHII6I")  # 64 bytes
_ATTR = struct.Struct("<QQQQQQIIIIIIIIII")  # 88 bytes
_ENTRY_OUT = struct.Struct("<QQQQII")  # 40 bytes (+ 88B attr = 128B)
_ATTR_OUT = struct.Struct("<QII")  # 16 bytes (+ 88B attr = 104B)
_OPEN_IN = struct.Struct("<II")  # 8 bytes
_OPEN_OUT = struct.Struct("<QIi")  # 16 bytes
_READ_IN = struct.Struct("<QQIIQII")  # 40 bytes
_WRITE_IN = struct.Struct("<QQIIQII")  # 40 bytes
_WRITE_OUT = struct.Struct("<II")  # 8 bytes
_CREATE_IN = struct.Struct("<IIII")  # 16 bytes
_MKDIR_IN = struct.Struct("<II")  # 8 bytes
_SETATTR_IN = struct.Struct("<IIQQQQQQIIIIIIII")  # 88 bytes
_RENAME_IN = struct.Struct("<Q")  # 8 bytes
_RENAME2_IN = struct.Struct("<QII")  # 16 bytes
_DIRENT = struct.Struct("<QQII")  # 24 bytes
_STATFS_OUT = struct.Struct("<QQQQQIIII6I")  # 80 bytes
_RELEASE_IN = struct.Struct("<QIII")  # 20 bytes
_ACCESS_IN = struct.Struct("<II")  # 8 bytes

_MAX_WRITE = 128 * 1024
_BUF_SIZE = _MAX_WRITE + 4096
_MNT_DETACH = 2

# Default metadata cache TTL inside the FUSE daemon (seconds). Kept small and
# invalidated eagerly on every remote shell command or FUSE mutation.
_DEFAULT_CACHE_TTL = 2.0


def _fuse_dirent_type(mode: int) -> int:
    return (mode & 0o170000) >> 12


def _pad8(n: int) -> int:
    return (n + 7) & ~7


def _pack_attr(ino: int, st: dict[str, Any]) -> bytes:
    mode = int(st["mode"])
    size = int(st.get("size", 0))
    blocks = (size + 511) // 512
    atime = int(st.get("atime", 0))
    mtime = int(st.get("mtime", 0))
    ctime = int(st.get("ctime", mtime))
    nlink = int(st.get("nlink", 1))
    uid = int(st.get("uid", 0))
    gid = int(st.get("gid", 0))
    return _ATTR.pack(
        ino,
        size,
        blocks,
        atime,
        mtime,
        ctime,
        0,
        0,
        0,
        mode,
        nlink,
        uid,
        gid,
        0,
        4096,
        0,
    )


def _pack_entry_out(
    ino: int, st: dict[str, Any], *, entry_ttl: int = 1, attr_ttl: int = 1
) -> bytes:
    return _ENTRY_OUT.pack(ino, 1, entry_ttl, attr_ttl, 0, 0) + _pack_attr(ino, st)


def _pack_attr_out(ino: int, st: dict[str, Any], *, attr_ttl: int = 1) -> bytes:
    return _ATTR_OUT.pack(attr_ttl, 0, 0) + _pack_attr(ino, st)


def _errno_from_exc(exc: Exception) -> int:
    if isinstance(exc, OSError) and exc.errno:
        return exc.errno
    return errno.EIO


# ---------------------------------------------------------------------------
# Workspace FS RPC backend (fast persistent Python helper + portable sh fallback)
# ---------------------------------------------------------------------------

_PY_FS_HELPER = r"""
import base64, errno, json, os, stat, sys

ROOT = os.path.realpath(sys.argv[1])

def _resolve(rel):
    rel = (rel or "").lstrip("/")
    full = os.path.normpath(os.path.join(ROOT, rel)) if rel else ROOT
    if full != ROOT and not full.startswith(ROOT + "/"):
        raise OSError(errno.EACCES, "path escapes workspace root")
    return full

def _stat_dict(st):
    return {
        "mode": st.st_mode,
        "size": st.st_size,
        "nlink": st.st_nlink,
        "uid": st.st_uid,
        "gid": st.st_gid,
        "atime": int(st.st_atime),
        "mtime": int(st.st_mtime),
        "ctime": int(st.st_ctime),
    }

def handle(req):
    op = req["op"]
    p = _resolve(req.get("path", ""))
    if op == "stat":
        return {"st": _stat_dict(os.lstat(p))}
    if op == "readdir":
        entries = []
        with os.scandir(p) as it:
            for e in it:
                try:
                    st = _stat_dict(e.stat(follow_symlinks=False))
                except OSError:
                    continue
                entries.append({"name": e.name, "st": st})
        return {"entries": entries}
    if op == "read":
        off = int(req.get("offset", 0))
        size = int(req.get("size", 131072))
        fd = os.open(p, os.O_RDONLY)
        try:
            data = os.pread(fd, size, off)
        finally:
            os.close(fd)
        return {"data": base64.b64encode(data).decode("ascii")}
    if op == "write":
        off = int(req.get("offset", 0))
        data = base64.b64decode(req["data"])
        fd = os.open(p, os.O_WRONLY | os.O_CREAT, int(req.get("mode", 0o644)))
        try:
            n = os.pwrite(fd, data, off)
            st = _stat_dict(os.fstat(fd))
        finally:
            os.close(fd)
        return {"written": n, "st": st}
    if op == "create":
        mode = int(req.get("mode", 0o644)) & 0o7777
        flags = os.O_WRONLY | os.O_CREAT
        if req.get("trunc"):
            flags |= os.O_TRUNC
        fd = os.open(p, flags, mode)
        try:
            st = _stat_dict(os.fstat(fd))
        finally:
            os.close(fd)
        return {"st": st}
    if op == "truncate":
        os.truncate(p, int(req["size"]))
        return {"st": _stat_dict(os.lstat(p))}
    if op == "chmod":
        os.chmod(p, int(req["mode"]) & 0o7777)
        return {"st": _stat_dict(os.lstat(p))}
    if op == "utime":
        st0 = os.lstat(p)
        at = int(req["atime"]) if req.get("atime") is not None else int(st0.st_atime)
        mt = int(req["mtime"]) if req.get("mtime") is not None else int(st0.st_mtime)
        os.utime(p, (at, mt))
        return {"st": _stat_dict(os.lstat(p))}
    if op == "mkdir":
        os.mkdir(p, int(req.get("mode", 0o755)) & 0o7777)
        return {"st": _stat_dict(os.lstat(p))}
    if op == "unlink":
        os.unlink(p)
        return {}
    if op == "rmdir":
        os.rmdir(p)
        return {}
    if op == "rename":
        dst = _resolve(req["dst"])
        os.replace(p, dst)
        return {}
    if op == "readlink":
        return {"target": os.readlink(p)}
    if op == "symlink":
        os.symlink(req["target"], p)
        return {"st": _stat_dict(os.lstat(p))}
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
        out = handle(req)
        resp = {"id": rid, "ok": True, **out}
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
            msg = json.loads(line)
            if msg.get("ready"):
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
            chunk = await anext(proc.stdout)
            self._buf.extend(chunk)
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
            rid = self._next_id
            payload = json.dumps({"id": rid, "op": op, "path": path, **kwargs}) + "\n"
            try:
                await self._proc.write(payload.encode())
                raw = await self._read_line(self._proc)
            except Exception:  # noqa: BLE001 - worker died; respawn once and retry
                await self.stop()
                await self.start()
                if self._use_shell_fallback:
                    return await self._shell_op(op, path, **kwargs)
                assert self._proc is not None
                await self._proc.write(payload.encode())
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

    async def _shell_op(self, op: str, path: str, **kwargs: Any) -> dict[str, Any]:
        full = self._abs_path(path)
        q = shlex.quote(full)
        if op == "stat":
            res = await self.runtime.run(
                [
                    "sh",
                    "-c",
                    f"stat -c '%f %s %h %u %g %X %Y %Z' -- {q} 2>/dev/null",
                ],
                {},
            )
            if res.exit_code != 0 or not res.stdout.strip():
                raise OSError(errno.ENOENT, full)
            f_hex, sz, nl, uid, gid, at, mt, ct = res.stdout.strip().split()[:8]
            return {
                "st": {
                    "mode": int(f_hex, 16),
                    "size": int(sz),
                    "nlink": int(nl),
                    "uid": int(uid),
                    "gid": int(gid),
                    "atime": int(at),
                    "mtime": int(mt),
                    "ctime": int(ct),
                }
            }
        if op == "readdir":
            script = (
                f"cd -- {q} 2>/dev/null || exit 2; "
                "for e in * .*; do "
                '[ "$e" = "." ] || [ "$e" = ".." ] || [ ! -e "$e" -a ! -L "$e" ] && continue; '
                "s=$(stat -c '%f %s %h %u %g %X %Y %Z' -- \"$e\" 2>/dev/null) || continue; "
                'printf "%s\\t%s\\n" "$s" "$e"; done'
            )
            res = await self.runtime.run(["sh", "-c", script], {})
            if res.exit_code == 2:
                raise OSError(errno.ENOENT, full)
            entries = []
            for line in res.stdout.splitlines():
                if "\t" not in line:
                    continue
                meta, name = line.split("\t", 1)
                f_hex, sz, nl, uid, gid, at, mt, ct = meta.split()[:8]
                entries.append(
                    {
                        "name": name,
                        "st": {
                            "mode": int(f_hex, 16),
                            "size": int(sz),
                            "nlink": int(nl),
                            "uid": int(uid),
                            "gid": int(gid),
                            "atime": int(at),
                            "mtime": int(mt),
                            "ctime": int(ct),
                        },
                    }
                )
            return {"entries": entries}
        if op == "read":
            data = await self.runtime.read(full)
            off = int(kwargs.get("offset", 0))
            size = int(kwargs.get("size", 131072))
            chunk = data[off : off + size]
            return {"data": base64.b64encode(chunk).decode("ascii")}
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
            st = (await self._shell_op("stat", path))["st"]
            return {"written": len(chunk), "st": st}
        if op == "create":
            await self.runtime.write(full, b"")
            st = (await self._shell_op("stat", path))["st"]
            return {"st": st}
        if op == "truncate":
            size = int(kwargs["size"])
            res = await self.runtime.run(["sh", "-c", f"truncate -s {size} -- {q}"], {})
            if res.exit_code != 0:
                raise OSError(errno.EIO, res.stderr)
            return await self._shell_op("stat", path)
        if op == "chmod":
            mode = int(kwargs["mode"]) & 0o7777
            await self.runtime.run(["chmod", f"{mode:o}", "--", full], {})
            return await self._shell_op("stat", path)
        if op == "utime":
            return await self._shell_op("stat", path)
        if op == "mkdir":
            res = await self.runtime.run(["mkdir", "--", full], {})
            if res.exit_code != 0:
                raise OSError(errno.EEXIST, res.stderr)
            return await self._shell_op("stat", path)
        if op == "unlink":
            res = await self.runtime.run(["rm", "-f", "--", full], {})
            if res.exit_code != 0:
                raise OSError(errno.EIO, res.stderr)
            return {}
        if op == "rmdir":
            res = await self.runtime.run(["rmdir", "--", full], {})
            if res.exit_code != 0:
                raise OSError(errno.ENOTEMPTY, res.stderr)
            return {}
        if op == "rename":
            dst = self._abs_path(kwargs["dst"])
            res = await self.runtime.run(["mv", "-f", "--", full, dst], {})
            if res.exit_code != 0:
                raise OSError(errno.EIO, res.stderr)
            return {}
        if op == "readlink":
            res = await self.runtime.run(["readlink", "--", full], {})
            if res.exit_code != 0:
                raise OSError(errno.EINVAL, res.stderr)
            return {"target": res.stdout.rstrip("\n")}
        if op == "symlink":
            res = await self.runtime.run(["ln", "-s", "--", kwargs["target"], full], {})
            if res.exit_code != 0:
                raise OSError(errno.EIO, res.stderr)
            return await self._shell_op("stat", path)
        if op == "statfs":
            return {
                "blocks": 1024 * 1024,
                "bfree": 512 * 1024,
                "bavail": 512 * 1024,
                "files": 1024 * 1024,
                "ffree": 512 * 1024,
                "bsize": 4096,
                "namelen": 255,
                "frsize": 4096,
            }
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
        self._stat_cache.pop(rel, None)
        self._dir_cache.pop(rel, None)
        parent = posixpath.dirname(rel) if rel else ""
        self._stat_cache.pop(parent, None)
        self._dir_cache.pop(parent, None)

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

    def _rename_ino(self, old_rel: str, new_rel: str) -> None:
        old_rel = old_rel.lstrip("/")
        new_rel = new_rel.lstrip("/")
        with self._ino_lock:
            # Remove any overwritten destination mapping
            old_dst = self._path_to_ino.pop(new_rel, None)
            if old_dst is not None:
                self._ino_to_path.pop(old_dst, None)
            prefix = old_rel + "/"
            updates = [
                (p, ino)
                for p, ino in list(self._path_to_ino.items())
                if p == old_rel or p.startswith(prefix)
            ]
            for p, ino in updates:
                self._path_to_ino.pop(p, None)
                suffix = p[len(old_rel) :]
                np = new_rel + suffix
                self._path_to_ino[np] = ino
                self._ino_to_path[ino] = np

    def _remove_ino(self, rel_path: str) -> None:
        rel = rel_path.lstrip("/")
        with self._ino_lock:
            ino = self._path_to_ino.pop(rel, None)
            if ino is not None:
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
            st = (await self.fs.call("stat", rel))["st"]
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
        entries = (await self.fs.call("readdir", rel))["entries"]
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
        # Ensure our own process cwd is NOT inside the mountpoint (otherwise
        # mounting over our cwd or relative lookups inside the FUSE daemon can
        # self-deadlock on FUSE_INIT / getattr).
        try:
            cwd = os.getcwd()
            if cwd == self.mountpoint or cwd.startswith(self.mountpoint + "/"):
                os.chdir("/")
        except OSError:
            pass
        os.makedirs(self.mountpoint, exist_ok=True)
        fd = os.open("/dev/fuse", os.O_RDWR)
        libc = ctypes.CDLL("libc.so.6", use_errno=True)
        opts = (
            f"fd={fd},rootmode={stat_mod.S_IFDIR:o},"
            f"user_id={os.getuid()},group_id={os.getgid()},allow_other"
        ).encode()

        def _do_mount() -> tuple[int, int]:
            rc = libc.mount(b"vf-workspace", self.mountpoint.encode(), b"fuse", 0, opts)
            if rc != 0:
                err = ctypes.get_errno()
                if err == errno.EINVAL:
                    opts2 = (
                        f"fd={fd},rootmode={stat_mod.S_IFDIR:o},"
                        f"user_id={os.getuid()},group_id={os.getgid()}"
                    ).encode()
                    rc = libc.mount(
                        b"vf-workspace", self.mountpoint.encode(), b"fuse", 0, opts2
                    )
                    err = ctypes.get_errno()
                return rc, err
            return 0, 0

        rc, err = await asyncio.to_thread(_do_mount)
        if rc != 0:
            os.close(fd)
            raise OSError(err, f"mount(fuse) on {self.mountpoint} failed")
        # Start the FUSE serve thread strictly AFTER mount(2) succeeds!
        # Reading `/dev/fuse` before mount(2) attaches the superblock returns ENODEV
        # immediately, which would exit the serve thread before any upcalls arrive.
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
        """Stop the workspace FS helper before a memory snapshot."""
        await self.fs.stop()
        self.invalidate_cache()

    async def resume(self) -> None:
        """Restart the workspace FS helper after a memory snapshot / restore."""
        self.invalidate_cache()
        await self.fs.start()

    async def unmount(self) -> None:
        """Detach the FUSE mount and stop the background server thread."""
        self._stop.set()
        if self._mounted:
            libc = ctypes.CDLL("libc.so.6", use_errno=True)
            libc.umount2(self.mountpoint.encode(), _MNT_DETACH)
            self._mounted = False
        fd, self._fd = self._fd, None
        if fd is not None:
            try:
                os.close(fd)
            except OSError:
                pass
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
                if exc.errno in (errno.ENODEV, errno.EBADF, errno.ENOENT):
                    break
                logger.debug("FUSE read error: %s", exc)
                break
            if len(raw) < _IN_HEADER.size:
                continue
            _, opcode, unique, nodeid, _uid, _gid, _pid, _ext, _pad = (
                _IN_HEADER.unpack_from(raw, 0)
            )
            body = raw[_IN_HEADER.size :]
            if opcode in (FUSE_FORGET, FUSE_BATCH_FORGET):
                continue
            if opcode == FUSE_DESTROY:
                self._write_reply(fd, unique, 0)
                break
            try:
                reply = self._dispatch(opcode, nodeid, body)
                self._write_reply(fd, unique, 0, reply)
            except OSError as exc:
                self._write_reply(fd, unique, _errno_from_exc(exc))
            except Exception as exc:  # noqa: BLE001 - never crash FUSE thread
                logger.debug("FUSE opcode %s failed: %s", opcode, exc)
                self._write_reply(fd, unique, errno.EIO)

    def _dispatch(self, opcode: int, nodeid: int, body: bytes) -> bytes:
        if opcode == FUSE_INIT:
            _major, minor, max_readahead, flags = _INIT_IN.unpack_from(body, 0)
            wanted = flags & (
                FUSE_ASYNC_READ
                | FUSE_BIG_WRITES
                | FUSE_DO_READDIRPLUS
                | FUSE_READDIRPLUS_AUTO
            )
            return _INIT_OUT.pack(
                FUSE_KERNEL_VERSION,
                min(minor, FUSE_KERNEL_MINOR_VERSION),
                min(max_readahead, _MAX_WRITE),
                wanted,
                16,  # max_background
                12,  # congestion_threshold
                _MAX_WRITE,
                1,  # time_gran
                0,  # max_pages
                0,  # map_alignment
                0,  # flags2
                0,  # max_stack_depth
                0,
                0,
                0,
                0,
                0,
                0,
            )

        if opcode == FUSE_STATFS:
            s = self._run_async(self.fs.call("statfs"))
            return _STATFS_OUT.pack(
                int(s["blocks"]),
                int(s["bfree"]),
                int(s["bavail"]),
                int(s["files"]),
                int(s["ffree"]),
                int(s["bsize"]),
                int(s["namelen"]),
                int(s["frsize"]),
                0,
                0,
                0,
                0,
                0,
                0,
                0,
            )

        if opcode == FUSE_LOOKUP:
            name = body.split(b"\x00", 1)[0].decode("utf-8", errors="surrogateescape")
            parent = self._path_for_ino(nodeid)
            rel = f"{parent}/{name}" if parent else name
            st = self._run_async(self._cached_stat(rel))
            ino = self._get_or_alloc_ino(rel)
            return _pack_entry_out(ino, st)

        if opcode == FUSE_GETATTR:
            rel = self._path_for_ino(nodeid)
            st = self._run_async(self._cached_stat(rel))
            return _pack_attr_out(nodeid, st)

        if opcode == FUSE_SETATTR:
            (
                valid,
                _pad,
                _fh,
                size,
                _lock_owner,
                atime,
                mtime,
                _ctime,
                _atns,
                _mtns,
                _ctns,
                mode,
                _u4,
                _uid,
                _gid,
                _u5,
            ) = _SETATTR_IN.unpack_from(body, 0)
            rel = self._path_for_ino(nodeid)
            st = None
            if valid & FATTR_SIZE:
                st = self._run_async(self.fs.call("truncate", rel, size=size))["st"]
            if valid & FATTR_MODE:
                st = self._run_async(self.fs.call("chmod", rel, mode=mode))["st"]
            if valid & (FATTR_ATIME | FATTR_MTIME):
                st = self._run_async(
                    self.fs.call(
                        "utime",
                        rel,
                        atime=atime if (valid & FATTR_ATIME) else None,
                        mtime=mtime if (valid & FATTR_MTIME) else None,
                    )
                )["st"]
            self.invalidate_cache(rel)
            if st is None:
                st = self._run_async(self._cached_stat(rel))
            return _pack_attr_out(nodeid, st)

        if opcode == FUSE_ACCESS:
            rel = self._path_for_ino(nodeid)
            self._run_async(self._cached_stat(rel))
            return b""

        if opcode == FUSE_READLINK:
            rel = self._path_for_ino(nodeid)
            target = self._run_async(self.fs.call("readlink", rel))["target"]
            return target.encode("utf-8", errors="surrogateescape")

        if opcode == FUSE_SYMLINK:
            parts = body.split(b"\x00", 2)
            name = parts[0].decode("utf-8", errors="surrogateescape")
            target = parts[1].decode("utf-8", errors="surrogateescape")
            parent = self._path_for_ino(nodeid)
            rel = f"{parent}/{name}" if parent else name
            st = self._run_async(self.fs.call("symlink", rel, target=target))["st"]
            self.invalidate_cache(rel)
            ino = self._get_or_alloc_ino(rel)
            return _pack_entry_out(ino, st)

        if opcode == FUSE_MKDIR:
            mode, _umask = _MKDIR_IN.unpack_from(body, 0)
            name = (
                body[_MKDIR_IN.size :]
                .split(b"\x00", 1)[0]
                .decode("utf-8", errors="surrogateescape")
            )
            parent = self._path_for_ino(nodeid)
            rel = f"{parent}/{name}" if parent else name
            st = self._run_async(self.fs.call("mkdir", rel, mode=mode))["st"]
            self.invalidate_cache(rel)
            ino = self._get_or_alloc_ino(rel)
            return _pack_entry_out(ino, st)

        if opcode == FUSE_UNLINK:
            name = body.split(b"\x00", 1)[0].decode("utf-8", errors="surrogateescape")
            parent = self._path_for_ino(nodeid)
            rel = f"{parent}/{name}" if parent else name
            self._run_async(self.fs.call("unlink", rel))
            self._remove_ino(rel)
            self.invalidate_cache(rel)
            return b""

        if opcode == FUSE_RMDIR:
            name = body.split(b"\x00", 1)[0].decode("utf-8", errors="surrogateescape")
            parent = self._path_for_ino(nodeid)
            rel = f"{parent}/{name}" if parent else name
            self._run_async(self.fs.call("rmdir", rel))
            self._remove_ino(rel)
            self.invalidate_cache(rel)
            return b""

        if opcode in (FUSE_RENAME, FUSE_RENAME2):
            if opcode == FUSE_RENAME:
                (newdir,) = _RENAME_IN.unpack_from(body, 0)
                rest = body[_RENAME_IN.size :]
            else:
                newdir, _flags, _pad = _RENAME2_IN.unpack_from(body, 0)
                rest = body[_RENAME2_IN.size :]
            parts = rest.split(b"\x00", 2)
            old_name = parts[0].decode("utf-8", errors="surrogateescape")
            new_name = parts[1].decode("utf-8", errors="surrogateescape")
            old_parent = self._path_for_ino(nodeid)
            new_parent = self._path_for_ino(newdir)
            old_rel = f"{old_parent}/{old_name}" if old_parent else old_name
            new_rel = f"{new_parent}/{new_name}" if new_parent else new_name
            self._run_async(self.fs.call("rename", old_rel, dst=new_rel))
            self._rename_ino(old_rel, new_rel)
            self.invalidate_cache(old_rel)
            self.invalidate_cache(new_rel)
            return b""

        if opcode == FUSE_OPEN:
            flags, _open_flags = _OPEN_IN.unpack_from(body, 0)
            rel = self._path_for_ino(nodeid)
            if flags & os.O_TRUNC:
                self._run_async(self.fs.call("truncate", rel, size=0))
                self.invalidate_cache(rel)
            fh = self._next_fh
            self._next_fh += 1
            self._handles[fh] = _OpenHandle(ino=nodeid, rel_path=rel)
            return _OPEN_OUT.pack(fh, FOPEN_DIRECT_IO, 0)

        if opcode == FUSE_CREATE:
            flags, mode, _umask, _open_flags = _CREATE_IN.unpack_from(body, 0)
            name = (
                body[_CREATE_IN.size :]
                .split(b"\x00", 1)[0]
                .decode("utf-8", errors="surrogateescape")
            )
            parent = self._path_for_ino(nodeid)
            rel = f"{parent}/{name}" if parent else name
            st = self._run_async(
                self.fs.call("create", rel, mode=mode, trunc=bool(flags & os.O_TRUNC))
            )["st"]
            self.invalidate_cache(rel)
            ino = self._get_or_alloc_ino(rel)
            fh = self._next_fh
            self._next_fh += 1
            self._handles[fh] = _OpenHandle(ino=ino, rel_path=rel)
            return _pack_entry_out(ino, st) + _OPEN_OUT.pack(fh, FOPEN_DIRECT_IO, 0)

        if opcode == FUSE_READ:
            fh, offset, size, _rf, _lo, _fl, _pad = _READ_IN.unpack_from(body, 0)
            handle = self._handles.get(fh)
            rel = handle.rel_path if handle is not None else self._path_for_ino(nodeid)
            resp = self._run_async(self.fs.call("read", rel, offset=offset, size=size))
            return base64.b64decode(resp["data"])

        if opcode == FUSE_WRITE:
            fh, offset, size, _wf, _lo, _fl, _pad = _WRITE_IN.unpack_from(body, 0)
            data = body[_WRITE_IN.size : _WRITE_IN.size + size]
            handle = self._handles.get(fh)
            rel = handle.rel_path if handle is not None else self._path_for_ino(nodeid)
            resp = self._run_async(
                self.fs.call(
                    "write",
                    rel,
                    offset=offset,
                    data=base64.b64encode(data).decode("ascii"),
                )
            )
            self.invalidate_cache(rel)
            return _WRITE_OUT.pack(int(resp["written"]), 0)

        if opcode in (FUSE_FLUSH, FUSE_FSYNC, FUSE_FSYNCDIR):
            return b""

        if opcode == FUSE_RELEASE:
            fh, _fl, _rfl, _lo = _RELEASE_IN.unpack_from(body, 0)
            self._handles.pop(fh, None)
            return b""

        if opcode == FUSE_OPENDIR:
            rel = self._path_for_ino(nodeid)
            raw_entries = self._run_async(self._cached_readdir(rel))
            dir_st = self._run_async(self._cached_stat(rel))
            entries: list[tuple[int, str, dict[str, Any]]] = [
                (nodeid, ".", dir_st),
                (nodeid, "..", dir_st),
            ]
            for item in raw_entries:
                child = f"{rel}/{item['name']}" if rel else item["name"]
                c_ino = self._get_or_alloc_ino(child)
                entries.append((c_ino, item["name"], item["st"]))
            fh = self._next_fh
            self._next_fh += 1
            self._handles[fh] = _OpenHandle(
                ino=nodeid, rel_path=rel, is_dir=True, entries=entries
            )
            return _OPEN_OUT.pack(fh, 0, 0)

        if opcode in (FUSE_READDIR, FUSE_READDIRPLUS):
            fh, offset, size, _rf, _lo, _fl, _pad = _READ_IN.unpack_from(body, 0)
            handle = self._handles.get(fh)
            if handle is None or not handle.is_dir:
                return b""
            out = bytearray()
            plus = opcode == FUSE_READDIRPLUS
            for idx in range(offset, len(handle.entries)):
                e_ino, e_name, e_st = handle.entries[idx]
                name_b = e_name.encode("utf-8", errors="surrogateescape")
                dirent = _DIRENT.pack(
                    e_ino, idx + 1, len(name_b), _fuse_dirent_type(int(e_st["mode"]))
                )
                if plus:
                    entry = _pack_entry_out(e_ino, e_st) + dirent + name_b
                else:
                    entry = dirent + name_b
                padded = entry + b"\x00" * (_pad8(len(entry)) - len(entry))
                if len(out) + len(padded) > size:
                    break
                out.extend(padded)
            return bytes(out)

        if opcode == FUSE_RELEASEDIR:
            fh, _fl, _rfl, _lo = _RELEASE_IN.unpack_from(body, 0)
            self._handles.pop(fh, None)
            return b""

        if opcode in (FUSE_GETXATTR, FUSE_LISTXATTR, FUSE_SETXATTR, FUSE_REMOVEXATTR):
            raise OSError(errno.ENODATA, "xattrs unsupported")

        if opcode == FUSE_INTERRUPT:
            return b""

        raise OSError(errno.ENOSYS, f"unsupported FUSE opcode {opcode}")
