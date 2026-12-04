"""Pure-Python Linux FUSE 7.x workspace mount backed by portable POSIX `sh`.

Mounts the workspace VM's `workdir` (e.g. `/workspace` or `/app`) directly inside the
Harness VM at the same path using `/dev/fuse` and `libc.mount` (zero external binaries
or pip dependencies). Harnesses then run their own native file, search, patch, image,
notebook, and PDF tools directly on POSIX paths while shell commands run in the
Workspace VM.

This file is both:
1. A host-side module (`WorkspaceFSClient` executes sh-only POSIX ops on a `Runtime`,
   and `WorkspaceFuseHandle` launches/stops the mount inside a remote Harness VM).
2. A self-contained stdlib-only Python script uploaded into the Harness VM and run as
   `python3 fuse_mount.py --mountpoint /workspace --url http://127.0.0.1:<relay>/workspace-fs ...`,
   forwarding FUSE ops through the harness's loopback `Relay` to `/workspace-fs`.
"""

from __future__ import annotations

import argparse
import base64
import contextlib
import ctypes
import errno
import http.client
import json
import os
import posixpath
import shlex
import signal
import stat as stat_mod
import struct
import threading
import time
import urllib.parse
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from verifiers.v1.runtimes.runtime import Runtime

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
_ROOT_SYNTHETIC_ST = {"mode": stat_mod.S_IFDIR | 0o755, "size": 4096, "nlink": 2}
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

FUSE_ROOT = "/tmp/vf-fuse"
FUSE_START_SECONDS = 30
FUSE_INVALIDATE_HEADER = "x-vf-fs-invalidate"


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
                "st": (await self.call("stat", path))["st"],
            }
        if op == "create":
            await self.runtime.write(full, b"")
            return await self.call("stat", path)
        if op == "utime":
            return await self.call("stat", path)
        if op == "readlink":
            out = await self._sh(["readlink", "--", full], errno.EINVAL)
            return {"target": out.rstrip("\n")}
        if op == "statfs":
            return dict(_DEFAULT_STATFS)
        if op == "truncate":
            await self._sh(["sh", "-c", f"truncate -s {int(kwargs['size'])} -- {q}"])
            return await self.call("stat", path)
        if op == "chmod":
            await self._sh(["chmod", f"{int(kwargs['mode']) & 0o7777:o}", "--", full])
            return await self.call("stat", path)
        if op == "mkdir":
            await self._sh(["mkdir", "--", full], errno.EEXIST)
            return await self.call("stat", path)
        if op == "symlink":
            await self._sh(["ln", "-s", "--", kwargs["target"], full])
            return await self.call("stat", path)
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
# Standalone Harness-VM FUSE 7.x daemon (talks to loopback Relay /workspace-fs)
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


class _RelayFSClient:
    """Keep-alive HTTP client posting FUSE ops to loopback `Relay` `/workspace-fs`."""

    def __init__(self, url: str, secret: str) -> None:
        parts = urllib.parse.urlsplit(url)
        self._host = parts.hostname or "127.0.0.1"
        self._port = parts.port or (443 if parts.scheme == "https" else 80)
        self._path = parts.path or "/workspace-fs"
        self._headers = {
            "Authorization": f"Bearer {secret}",
            "Content-Type": "application/json",
        }
        self._conn: http.client.HTTPConnection | None = None

    def call(self, op: str, path: str = "", **kwargs: Any) -> dict[str, Any]:
        body = json.dumps({"op": op, "path": path, **kwargs}).encode()
        last_err: Exception | None = None
        for _ in range(2):
            try:
                if self._conn is None:
                    self._conn = http.client.HTTPConnection(
                        self._host, self._port, timeout=120
                    )
                self._conn.request("POST", self._path, body=body, headers=self._headers)
                resp = self._conn.getresponse()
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
        conn, self._conn = self._conn, None
        if conn is not None:
            with contextlib.suppress(Exception):
                conn.close()


class _FuseServer:
    """Synchronous FUSE 7.x loop running inside the Harness VM."""

    def __init__(
        self,
        mountpoint: str,
        rpc: _RelayFSClient,
        *,
        invalidate_file: str | None = None,
        cache_ttl: float = _DEFAULT_CACHE_TTL,
    ) -> None:
        self.mountpoint = posixpath.normpath(mountpoint)
        self.rpc = rpc
        self.invalidate_file = invalidate_file
        self.cache_ttl = cache_ttl
        self._seen_invalidate_ns = 0

        self._fd: int | None = None
        self._stop = threading.Event()
        self._next_ino = FUSE_ROOT_ID + 1
        self._path_to_ino: dict[str, int] = {"": FUSE_ROOT_ID}
        self._ino_to_path: dict[int, str] = {FUSE_ROOT_ID: ""}
        self._next_fh = 1
        self._handles: dict[int, _OpenHandle] = {}
        self._stat_cache: dict[str, _CacheEntry] = {}
        self._dir_cache: dict[str, _CacheEntry] = {}

    def _check_invalidation(self) -> None:
        if not self.invalidate_file:
            return
        try:
            mtime = os.stat(self.invalidate_file).st_mtime_ns
        except OSError:
            return
        if mtime != self._seen_invalidate_ns:
            self._seen_invalidate_ns = mtime
            self._stat_cache.clear()
            self._dir_cache.clear()

    def _invalidate(self, rel_path: str | None = None) -> None:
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
        if (existing := self._path_to_ino.get(rel)) is not None:
            return existing
        ino = self._next_ino
        self._next_ino += 1
        self._path_to_ino[rel] = ino
        self._ino_to_path[ino] = rel
        return ino

    def _path_for_ino(self, ino: int) -> str:
        if (path := self._ino_to_path.get(ino)) is None:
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
        if (old_dst := self._path_to_ino.pop(new_rel, None)) is not None:
            self._ino_to_path.pop(old_dst, None)
        prefix = old_rel + "/"
        for p, ino in [
            (p, i)
            for p, i in list(self._path_to_ino.items())
            if p == old_rel or p.startswith(prefix)
        ]:
            self._path_to_ino.pop(p, None)
            np = new_rel + p[len(old_rel) :]
            self._path_to_ino[np] = ino
            self._ino_to_path[ino] = np

    def _remove_ino(self, rel_path: str) -> None:
        if (ino := self._path_to_ino.pop(rel_path.lstrip("/"), None)) is not None:
            self._ino_to_path.pop(ino, None)

    def _cached_stat(self, rel_path: str) -> dict[str, Any]:
        self._check_invalidation()
        rel = rel_path.lstrip("/")
        now = time.monotonic()
        cached = self._stat_cache.get(rel)
        if cached is not None and cached.expires_at > now:
            if cached.value is None:
                raise OSError(errno.ENOENT, rel)
            return cached.value
        try:
            st = self.rpc.call("stat", rel)["st"]
        except OSError as exc:
            if exc.errno == errno.ENOENT:
                self._stat_cache[rel] = _CacheEntry(None, now + self.cache_ttl)
            raise
        self._stat_cache[rel] = _CacheEntry(st, now + self.cache_ttl)
        return st

    def _cached_readdir(self, rel_path: str) -> list[dict[str, Any]]:
        self._check_invalidation()
        rel = rel_path.lstrip("/")
        now = time.monotonic()
        cached = self._dir_cache.get(rel)
        if cached is not None and cached.expires_at > now:
            return cached.value
        entries = self.rpc.call("readdir", rel)["entries"]
        self._dir_cache[rel] = _CacheEntry(entries, now + self.cache_ttl)
        for item in entries:
            child = f"{rel}/{item['name']}" if rel else item["name"]
            self._stat_cache[child] = _CacheEntry(item["st"], now + self.cache_ttl)
        return entries

    def mount(self) -> None:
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
        rc, err = -1, errno.EINVAL
        for suffix in (",allow_other", ""):
            rc = libc.mount(
                b"vf-workspace", mp_bytes, b"fuse", 0, (base_opts + suffix).encode()
            )
            if rc == 0:
                break
            err = ctypes.get_errno()
            if err != errno.EINVAL:
                break
        if rc != 0:
            os.close(fd)
            raise OSError(err, f"mount(fuse) on {self.mountpoint} failed")
        self._fd = fd

    def unmount(self) -> None:
        self._stop.set()
        with contextlib.suppress(OSError):
            ctypes.CDLL("libc.so.6", use_errno=True).umount2(
                self.mountpoint.encode(), _MNT_DETACH
            )
        fd, self._fd = self._fd, None
        if fd is not None:
            with contextlib.suppress(OSError):
                os.close(fd)

    def _write_reply(
        self, fd: int, unique: int, err: int, payload: bytes = b""
    ) -> None:
        header = _OUT_HEADER.pack(_OUT_HEADER.size + len(payload), -err, unique)
        with contextlib.suppress(OSError):
            os.write(fd, header + payload)

    def serve(self) -> None:
        assert self._fd is not None
        fd = self._fd
        while not self._stop.is_set():
            try:
                raw = os.read(fd, _BUF_SIZE)
            except OSError as exc:
                if exc.errno == errno.EINTR:
                    continue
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
            except Exception:  # noqa: BLE001 - never crash FUSE daemon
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
            s = _DEFAULT_STATFS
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
            st = self._cached_stat(rel)
            return _pack_entry_out(self._get_or_alloc_ino(rel), st)

        if opcode == FUSE_GETATTR:
            rel = self._path_for_ino(nodeid)
            # Answer root dir locally so sandboxd chdir/stat on /workspace during
            # checkpoint restore never blocks waiting for the relay to reconnect.
            if rel == "":
                return _pack_attr_out(nodeid, _ROOT_SYNTHETIC_ST)
            return _pack_attr_out(nodeid, self._cached_stat(rel))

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
                st = self.rpc.call("truncate", rel, size=size)["st"]
            if valid & FATTR_MODE:
                st = self.rpc.call("chmod", rel, mode=mode)["st"]
            if valid & (FATTR_ATIME | FATTR_MTIME):
                st = self.rpc.call(
                    "utime",
                    rel,
                    atime=atime if (valid & FATTR_ATIME) else None,
                    mtime=mtime if (valid & FATTR_MTIME) else None,
                )["st"]
            self._invalidate(rel)
            return _pack_attr_out(
                nodeid, st if st is not None else self._cached_stat(rel)
            )

        if opcode == FUSE_ACCESS:
            rel = self._path_for_ino(nodeid)
            if rel == "":
                return b""
            self._cached_stat(rel)
            return b""

        if opcode == FUSE_READLINK:
            target = self.rpc.call("readlink", self._path_for_ino(nodeid))["target"]
            return target.encode("utf-8", errors="surrogateescape")

        if opcode == FUSE_MKDIR:
            mode = _PAIR_U32.unpack_from(body, 0)[0]
            rel = self._child_rel(nodeid, _decode_cstr(body[_PAIR_U32.size :]))
            st = self.rpc.call("mkdir", rel, mode=mode)["st"]
            self._invalidate(rel)
            return _pack_entry_out(self._get_or_alloc_ino(rel), st)

        if opcode == FUSE_SYMLINK:
            name_b, target_b, *_ = body.split(b"\x00", 2)
            rel = self._child_rel(
                nodeid, name_b.decode("utf-8", errors="surrogateescape")
            )
            st = self.rpc.call(
                "symlink",
                rel,
                target=target_b.decode("utf-8", errors="surrogateescape"),
            )["st"]
            self._invalidate(rel)
            return _pack_entry_out(self._get_or_alloc_ino(rel), st)

        if opcode in (FUSE_UNLINK, FUSE_RMDIR):
            rel = self._child_rel(nodeid, _decode_cstr(body))
            self.rpc.call("unlink" if opcode == FUSE_UNLINK else "rmdir", rel)
            self._remove_ino(rel)
            self._invalidate(rel)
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
            self.rpc.call("rename", old_rel, dst=new_rel)
            self._rename_ino(old_rel, new_rel)
            self._invalidate(old_rel)
            self._invalidate(new_rel)
            return b""

        if opcode == FUSE_OPEN:
            flags, _ = _PAIR_U32.unpack_from(body, 0)
            rel = self._path_for_ino(nodeid)
            if flags & os.O_TRUNC:
                self.rpc.call("truncate", rel, size=0)
                self._invalidate(rel)
            fh = self._alloc_handle(nodeid, rel)
            return _OPEN_OUT.pack(fh, FOPEN_DIRECT_IO, 0)

        if opcode == FUSE_CREATE:
            flags, mode, _umask, _open_flags = _CREATE_IN.unpack_from(body, 0)
            rel = self._child_rel(nodeid, _decode_cstr(body[_CREATE_IN.size :]))
            st = self.rpc.call(
                "create", rel, mode=mode, trunc=bool(flags & os.O_TRUNC)
            )["st"]
            self._invalidate(rel)
            ino = self._get_or_alloc_ino(rel)
            fh = self._alloc_handle(ino, rel)
            return _pack_entry_out(ino, st) + _OPEN_OUT.pack(fh, FOPEN_DIRECT_IO, 0)

        if opcode == FUSE_READ:
            fh, offset, size, *_ = _IO_IN.unpack_from(body, 0)
            resp = self.rpc.call(
                "read", self._handle_rel(fh, nodeid), offset=offset, size=size
            )
            return base64.b64decode(resp["data"])

        if opcode == FUSE_WRITE:
            fh, offset, size, *_ = _IO_IN.unpack_from(body, 0)
            rel = self._handle_rel(fh, nodeid)
            data = body[_IO_IN.size : _IO_IN.size + size]
            resp = self.rpc.call(
                "write",
                rel,
                offset=offset,
                data=base64.b64encode(data).decode("ascii"),
            )
            self._invalidate(rel)
            return _PAIR_U32.pack(int(resp["written"]), 0)

        if opcode in (FUSE_RELEASE, FUSE_RELEASEDIR):
            fh = _RELEASE_IN.unpack_from(body, 0)[0]
            self._handles.pop(fh, None)
            return b""

        if opcode == FUSE_OPENDIR:
            rel = self._path_for_ino(nodeid)
            raw_entries = self._cached_readdir(rel)
            dir_st = _ROOT_SYNTHETIC_ST if rel == "" else self._cached_stat(rel)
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
    parser = argparse.ArgumentParser()
    parser.add_argument("--mountpoint", required=True)
    parser.add_argument("--url", required=True)
    parser.add_argument("--invalidate", default="")
    parser.add_argument("--ready", required=True)
    parser.add_argument("--pid", required=True)
    args = parser.parse_args()

    secret = os.environ.pop("VF_FUSE_SECRET", "")
    rpc = _RelayFSClient(args.url, secret)
    server = _FuseServer(args.mountpoint, rpc, invalidate_file=args.invalidate or None)
    server.mount()
    Path(args.pid).write_text(str(os.getpid()))
    ready_tmp = f"{args.ready}.tmp"
    Path(ready_tmp).write_text("OK\n")
    os.replace(ready_tmp, args.ready)

    def _stop(_signum: int, _frame: Any) -> None:
        server.unmount()

    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)
    try:
        server.serve()
    finally:
        server.unmount()


if __name__ == "__main__":
    _main()
