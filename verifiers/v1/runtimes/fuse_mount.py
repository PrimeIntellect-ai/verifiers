"""Mount the workspace working directory at the same path in the Prime harness.

The isolated fusepy process uses private Unix sockets to the session daemon.
The daemon batches requests over one persistent LAN worker in the workspace.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import ctypes
import errno
import itertools
import json
import os
import posixpath
import queue
import select
import shutil
import socket
import stat as stat_mod
import sys
import tempfile
import threading
import time
import uuid
from collections import Counter, OrderedDict
from collections.abc import AsyncIterator, Iterable
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from verifiers.v1.runtimes.execution import ExecutionConnection
    from verifiers.v1.session import RolloutSession

_CACHE_TTL = 15.0
_MAX_STAT_CACHE_ENTRIES = 8192
_MAX_DIR_CACHE_ENTRIES = 512
_MAX_FS_REPLY_BYTES = 16 * 1024 * 1024
_FS_CONCURRENCY = 16
_MAX_CACHED_CHILDREN = 65536
_FUSE_SUBPROCESS_MEMORY_BYTES = 512 * 1024 * 1024
FUSE_OP_TIMEOUT = 5.0
_RETRYABLE_READS = {"stat", "fstat", "statfs", "readdir", "readlink", "read"}
_READ_HELD = b"paused\n"
_READ_HOLD_SECONDS = 120
_CIRCUIT_BREAKER_THRESHOLD = 3
_CIRCUIT_BREAKER_COOLDOWN = 5.0
# libfuse marks UTIME_NOW and UTIME_OMIT with tv_sec 0 and these tv_nsec
# values. fusepy turns each timespec into tv_sec + tv_nsec / 1e9.
_UTIME_NOW = ((1 << 30) - 1) / 1e9
_UTIME_OMIT = ((1 << 30) - 2) / 1e9
FUSE_START_SECONDS = 30


def _time_left(expires: float | None) -> float:
    """Share a single request budget across local retries and worker dispatch."""
    if expires is None:
        return FUSE_OP_TIMEOUT
    return min(FUSE_OP_TIMEOUT, expires - time.time())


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


def _to_fuse_stat(values: list[int]) -> dict[str, int]:
    mode, size, nlink, uid, gid, atime, mtime, ctime = values
    # Linux opens a FIFO inside the harness without ever calling FUSE.open.
    # Keep the name visible but route opens through the workspace's regular-file
    # check, which rejects the pipe instead of waiting for a local writer.
    if stat_mod.S_ISFIFO(mode):
        mode = stat_mod.S_IFREG
    return {
        "st_mode": mode,
        "st_size": size,
        "st_blocks": (size + 511) // 512,
        "st_nlink": nlink,
        "st_uid": uid,
        "st_gid": gid,
        "st_atime": atime,
        "st_mtime": mtime,
        "st_ctime": ctime,
    }


# ---------------------------------------------------------------------------
# Workspace POSIX filesystem worker
# ---------------------------------------------------------------------------

_FS_WORKER_SCRIPT = r"""
import base64, errno, itertools, json, os, posixpath, socket, stat, struct, sys, time

ROOT = os.path.realpath(sys.argv[1])
handles = {}
last_dir, looked_up = None, set()
MAX_CHILDREN, MAX_REPLY = map(int, sys.argv[2:])

def _metadata(s):
    return (s.st_mode, s.st_size, s.st_nlink, s.st_uid, s.st_gid,
            int(s.st_atime), int(s.st_mtime), int(s.st_ctime))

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

def _listing(directory, prefetch=False):
    fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        if prefetch:
            limit = min(8192, MAX_CHILDREN)
            with os.scandir(fd) as it:
                names = [e.name for e in itertools.islice(it, limit + 1)]
            if len(names) > limit:
                return {}
        else:
            names = os.listdir(fd)
        if len(names) > MAX_CHILDREN:
            return {"names": names}
        entries = {}
        for name in names:
            try:
                entries[name] = _metadata(os.lstat(name, dir_fd=fd))
            except OSError:
                continue
        return {"peers" if prefetch else "entries": entries}
    finally:
        os.close(fd)

def _handle(req):
    op = req["op"]
    # Input accepted by sandboxd can still be queued behind a stopped worker.
    # Drop expired work before executing it, but always close descriptors.
    if op == "release":
        for fh in req["handles"]:
            if fh in handles:
                os.close(handles.pop(fh))
        return None
    if time.time() >= req["expires"]:
        raise OSError(errno.ETIMEDOUT, "expired workspace-fs request")
    if op in ("read", "write", "fstat", "ftruncate", "fsync", "handoff"):
        fh = req["fh"]
        if fh not in handles:
            raise OSError(errno.EBADF, "unknown workspace file handle")
        fd = handles[fh]
        if op == "handoff":
            # Both workers run in the workspace VM. Never block filesystem
            # traffic on a launch that has disappeared or stopped reading.
            token = bytes.fromhex(req["token"])
            with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as sock:
                sock.setblocking(False)
                sock.sendmsg([token[16:]], [(socket.SOL_SOCKET, socket.SCM_RIGHTS,
                             struct.pack("i", fd))], 0, b"\0vf-" + token[:16].hex().encode())
            return {}
        if op == "read":
            data = os.pread(fd, int(req["size"]), int(req["offset"]))
            return {"data": base64.b64encode(data).decode("ascii")}
        if op == "write":
            data = base64.b64decode(req["data"])
            # Linux honors O_APPEND on pwrite, including concurrent workspace appends.
            return {"written": os.pwrite(fd, data, int(req["offset"]))}
        if op == "fstat":
            return {"st": _metadata(os.fstat(fd))}
        if op == "ftruncate":
            os.ftruncate(fd, int(req["size"]))
        elif op == "fsync":
            (os.fdatasync if req["datasync"] else os.fsync)(fd)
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
        fh = req["fh"]
        handles[fh] = fd
        return {"fh": fh}
    if op == "statfs":
        stats = os.statvfs(ROOT)
        keys = "f_bsize f_frsize f_blocks f_bfree f_bavail f_files f_ffree f_favail f_namemax"
        return {"stats": {key: getattr(stats, key) for key in keys.split()}}
    if op == "stat":
        global last_dir
        if full == ROOT:
            return {"st": _metadata(os.stat(ROOT))}
        path = _guard_parent(full)
        result = {"st": _metadata(os.lstat(path))}
        # Only read ahead on a run of distinct, successful sibling lookups.
        parent, name = posixpath.split(path)
        if parent != last_dir:
            last_dir = parent
            looked_up.clear()
        if len(looked_up) < 4:
            looked_up.add(name)
            if len(looked_up) == 4:
                try:
                    result.update(_listing(parent, prefetch=True))
                except OSError:
                    pass  # A single lookup need not have permission to list.
        return result
    if op == "readdir":
        return _listing(_guard_resolved(full, must_exist=True))
    if op == "readlink":
        return {"target": os.readlink(_guard_parent(full))}
    if op == "truncate":
        os.truncate(_guard_resolved(full, must_exist=True, require_regular=True), int(req["size"]))
        return {}
    if op == "chmod":
        os.chmod(_guard_resolved(full, must_exist=True), int(req["mode"]) & 0o7777)
        return {}
    if op in ("chown", "utimens"):
        path = ROOT if full == ROOT else _guard_parent(full)
        if op == "chown":
            os.lchown(path, int(req["uid"]), int(req["gid"]))
        else:
            times = req["times"]
            if times and None in times:
                # os.utime has no UTIME_OMIT. Rewrite the omitted time unchanged.
                st = os.lstat(path)
                old = (st.st_atime_ns, st.st_mtime_ns)
                ns = tuple(o if t is None else round(t * 1e9) for t, o in zip(times, old))
                os.utime(path, ns=ns, follow_symlinks=False)
            else:
                os.utime(path, tuple(times) if times else None, follow_symlinks=False)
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

def _encode(resp):
    data = json.dumps(resp, ensure_ascii=False, separators=(",", ":")).encode("utf-8", "backslashreplace")
    if len(data) <= MAX_REPLY:
        return data
    if "peers" in resp:
        del resp["peers"]
        return _encode(resp)
    if "entries" in resp:
        # Long names can hit the byte budget before the entry count.
        return _encode({"ok": True, "names": list(resp["entries"])})
    return json.dumps({"ok": False, "errno": errno.EOVERFLOW}).encode()

def _serve(raw):
    key, _, body = raw.partition(b" ")
    try:
        result = _handle(json.loads(body))
        if result is None:  # release is complete at the transport acknowledgement
            return
        resp = {"ok": True, **result}
    except OSError as exc:
        resp = {"ok": False, "errno": exc.errno or errno.EIO, "error": str(exc)}
    except Exception as exc:
        resp = {"ok": False, "errno": errno.EIO, "error": str(exc)}
    out.write(key + b" " + _encode(resp) + b"\n")

out = sys.stdout.buffer
out.write(b"1")  # Ready. No request has been submitted yet.
for raw in sys.stdin.buffer:
    _serve(raw)
"""


def _fs_error(code: int, message: str) -> bytes:
    return json.dumps({"ok": False, "errno": code, "error": message}).encode()


class WorkspaceFSClient:
    """Multiplex FUSE operations over one persistent workspace process."""

    def __init__(
        self, bridge: ExecutionConnection, root: str, *, python: str = "python3"
    ) -> None:
        self.bridge = bridge
        self.root = root
        self.python = python
        self._worker_init_lock = asyncio.Lock()
        self._opening: asyncio.Task[dict] | None = None
        self._pending: dict[bytes, asyncio.Future[bytes]] = {}
        self._reader_task: asyncio.Task[None] | None = None
        self._slots = asyncio.Semaphore(_FS_CONCURRENCY)
        self._sending = asyncio.Lock()
        self._batch: dict[bytes, bytes] = {}
        self._worker_id = uuid.uuid4().hex
        self._ready = False
        self._next_fh = itertools.count(1)
        self._releases: set[int] = set()

    async def close_reader(self) -> None:
        task, self._reader_task = self._reader_task, None
        if task is not None and not task.done():
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await task

    async def start_worker(self) -> None:
        """Start once and reattach the reader after a checkpoint."""
        if self._reader_task is not None:
            if self._reader_task.done():
                raise OSError(errno.EIO, "workspace filesystem worker exited")
            return
        async with self._worker_init_lock:
            if self._reader_task is not None:
                return
            if self._opening is None:
                self.bridge.register(
                    self._worker_id,
                    [
                        self.python,
                        "-I",
                        "-S",
                        "-u",
                        "-c",
                        _FS_WORKER_SCRIPT,
                        self.root,
                        str(_MAX_CACHED_CHILDREN),
                        str(_MAX_FS_REPLY_BYTES - 33),  # UUID and separator
                    ],
                    {},
                )
                self._opening = self.bridge.open_worker(
                    self._worker_id, self._worker_id
                )
            await asyncio.shield(self._opening)
            # This reader lives in the same VM as the session. Read directly,
            # without the replay window used by remote HTTP clients.
            stream = self.bridge.workers[self._worker_id].process.stdout
            if not self._ready:
                if await anext(stream, b"") != b"1":
                    raise OSError(
                        errno.EIO, "workspace filesystem worker failed to start"
                    )
                self._ready = True
            self._reader_task = asyncio.create_task(self._pump_worker_stdout(stream))

    def _deliver(self, frame: bytearray, *, oversized: bool = False) -> None:
        # The prefix is the 32-byte request UUID and a space. Leave the JSON
        # (possibly a large directory) to the isolated FUSE process.
        if frame[32:33] != b" ":
            return
        key = bytes(frame[:32])
        future = self._pending.get(key)
        if future is None or future.done():
            return  # The caller still has to clean up an expired open.
        del self._pending[key]
        if oversized:
            future.set_result(
                _fs_error(errno.EOVERFLOW, "workspace-fs reply too large")
            )
        else:
            future.set_result(bytes(memoryview(frame)[33:]))

    def _fail_pending(self, keys: Iterable[bytes], reason: str) -> None:
        for key in keys:
            future = self._pending.get(key)
            if future is not None and not future.done():
                future.set_result(_fs_error(errno.EIO, reason))

    async def _pump_worker_stdout(self, stream: AsyncIterator[bytes]) -> None:
        frame: bytearray | None = bytearray()
        reason = "workspace fs worker stream closed"
        try:
            async for chunk in stream:
                # Scan each chunk once. Discard an oversized frame up to its
                # newline so it cannot consume the harness heap or break later I/O.
                for index, part in enumerate(chunk.split(b"\n")):
                    if index:
                        if frame is not None:
                            self._deliver(frame)
                        frame = bytearray()
                    if frame is not None:
                        frame.extend(part)
                        if len(frame) > _MAX_FS_REPLY_BYTES:
                            self._deliver(frame, oversized=True)
                            frame = None
        except Exception as exc:  # noqa: BLE001 - fail outstanding filesystem requests
            reason = f"workspace fs worker stream failed: {type(exc).__name__}"
        finally:
            self._fail_pending(self._pending, reason)
            self._pending.clear()

    async def _send(self, payload: bytes) -> None:
        # Keep idempotent closes until accepted. The next request also
        # collects abandoned opens even if their reply was lost.
        releasing = list(self._releases)
        if releasing:
            close = json.dumps({"op": "release", "handles": releasing}).encode()
            payload = b"- " + close + b"\n" + payload
        # FUSE already serializes writes and holds the session until the reply.
        await self.bridge.workers[self._worker_id].process.write(payload)
        self._releases.difference_update(releasing)

    async def _call_worker(
        self, op: str, path: str, fut: asyncio.Future[bytes], **kwargs: Any
    ) -> bytes:
        if op == "release":
            # Let another request carry the close without delaying that request.
            await asyncio.sleep(0.001)
            async with self._sending:
                if self._releases:
                    await self._send(b"")
            return b'{"ok":true}'
        key = uuid.uuid4().hex.encode()
        # Share a send for adjacent reads queued behind an RPC.
        # Never batch a filesystem mutation or retry an open with a lost reply.
        if op in _RETRYABLE_READS or (
            op == "open"
            and not kwargs["flags"] & (os.O_ACCMODE | os.O_TRUNC | os.O_CREAT)
        ):
            batch = self._batch
        else:
            batch, self._batch = {}, {}
        batch[key] = (
            key + b" " + json.dumps({"op": op, "path": path, **kwargs}).encode() + b"\n"
        )
        self._pending[key] = fut
        try:
            async with self._sending:
                if batch and not fut.done():
                    if batch is self._batch:
                        self._batch = {}
                    try:
                        await self._send(b"".join(batch.values()))
                    except BaseException:
                        batch.pop(key, None)
                        self._fail_pending(batch, "workspace fs input interrupted")
                        raise
                    finally:
                        batch.clear()
            return await fut
        finally:
            batch.pop(key, None)
            # _deliver removes the key only when an actual reply arrives.
            # A timed-out or interrupted send can still have opened a file.
            if self._pending.pop(key, None) is not None and op == "open":
                self._releases.add(kwargs["fh"])

    def defer_release(self, fh: int) -> None:
        """Remember a kernel close even when a checkpoint has detached the worker."""
        self._releases.add(fh)

    async def request(self, op: str, path: str = "", **kwargs: Any) -> bytes:
        """Leave decoding large directory listings to the isolated FUSE process."""
        reply = asyncio.get_running_loop().create_future()
        if op == "open":
            kwargs["fh"] = next(self._next_fh)
        elif op == "release":
            self.defer_release(kwargs["fh"])
        try:
            timeout = _time_left(kwargs.pop("expires", None))
            if timeout <= 0:
                raise TimeoutError
            # The two VMs have different monotonic clock origins.
            expires = time.time() + timeout
            async with asyncio.timeout(timeout), self._slots:
                await self.start_worker()
                return await self._call_worker(
                    op, path, reply, expires=expires, **kwargs
                )
        except asyncio.CancelledError:
            # A cancelled caller cannot use even an already delivered handle.
            if op == "open":
                self.defer_release(kwargs["fh"])
            raise
        except Exception as exc:
            # A worker reply can beat a lost or timed-out stdin acknowledgement.
            # Discarding it would, for example, leak a successful open.
            if reply.done() and not reply.cancelled():
                return reply.result()
            if isinstance(exc, TimeoutError):
                raise OSError(errno.ETIMEDOUT, f"workspace-fs {op} timed out") from exc
            raise


def _fs_result(op: str, data: dict[str, Any]) -> dict[str, Any]:
    if not data.pop("ok", False):
        raise OSError(int(data.get("errno") or errno.EIO), str(data.get("error") or op))
    return data


@dataclass
class _CacheEntry:
    value: Any
    expires_at: float


class _FuseClient:
    """Reuse private streams across the short-lived threads created by libfuse."""

    def __init__(self, path: str | Path) -> None:
        self.path = str(path)
        self._idle: queue.LifoQueue[socket.socket] = queue.LifoQueue(_FS_CONCURRENCY)

    def close(self) -> None:
        while not self._idle.empty():
            self._idle.get_nowait().close()

    def _connect(self) -> socket.socket:
        try:
            conn = self._idle.get_nowait()
        except queue.Empty:
            pass
        else:
            # No pending replies. Readability means the peer already closed.
            if not select.select([conn], [], [], 0)[0]:
                return conn
            conn.close()
        conn = socket.socket(socket.AF_UNIX)
        conn.settimeout(FUSE_OP_TIMEOUT + 1)
        try:
            conn.connect(self.path)
        except OSError:
            conn.close()
            raise
        return conn

    def call(self, op: str, path: str = "", **kwargs: Any) -> dict[str, Any]:
        # ensure_ascii carries arbitrary filesystem bytes as escaped surrogates.
        packet = (
            json.dumps(
                {
                    "op": op,
                    "path": path,
                    "expires": time.time() + FUSE_OP_TIMEOUT,
                    **kwargs,
                }
            ).encode()
            + b"\n"
        )
        for attempt in range(2):
            stream = self._connect()
            try:
                stream.sendall(packet)
                with stream.makefile("rb") as reply:
                    raw = reply.readline(_MAX_FS_REPLY_BYTES + 1)
                    if raw == _READ_HELD and op in _RETRYABLE_READS:
                        # Only a confirmed checkpoint hold extends the socket wait.
                        stream.settimeout(_READ_HOLD_SECONDS + FUSE_OP_TIMEOUT + 1)
                        raw = reply.readline(_MAX_FS_REPLY_BYTES + 1)
                        stream.settimeout(FUSE_OP_TIMEOUT + 1)
                if not raw.endswith(b"\n"):
                    raise OSError(errno.EIO, "incomplete filesystem reply")
                data = json.loads(raw)
                if not isinstance(data, dict):
                    raise OSError(errno.EIO, "invalid filesystem reply")
            except (OSError, ValueError) as exc:
                stream.close()
                if isinstance(exc, TimeoutError):
                    raise OSError(errno.ETIMEDOUT, "workspace-fs timeout") from exc
                # A mutation, including a truncating open, may already have run.
                if attempt or op not in _RETRYABLE_READS:
                    raise OSError(errno.EIO, str(exc)) from exc
            else:
                try:
                    self._idle.put_nowait(stream)
                except queue.Full:
                    stream.close()
                break
        return _fs_result(op, data)


def _lru_put(cache: OrderedDict[Any, Any], key: Any, value: Any, cap: int) -> None:
    cache[key] = value
    cache.move_to_end(key)
    while len(cache) > cap:
        cache.popitem(last=False)


def _make_fuse_ops(
    rpc: Any,
    *,
    mountpoint: str = "/workspace",
    invalidate_file: str | None = None,
) -> Any:
    """Build a `fuse.Operations` instance lazily so host imports do not require libfuse."""
    from fuse import FuseOSError, Operations

    mount_root = posixpath.normpath(mountpoint or "/workspace")

    class _WorkspaceFuseOps(Operations):
        # Without this, libfuse2 drops a utimens that sets only one time.
        flag_utime_omit_ok = True

        def __init__(self) -> None:
            self._seen_invalidate_ns = 0
            self._cache_epoch = 0
            self._cache_lock = threading.Lock()
            self._stat_cache: OrderedDict[str, _CacheEntry] = OrderedDict()
            self._dir_cache: OrderedDict[str, _CacheEntry] = OrderedDict()
            # Keep one short-lived batch of positive hints, never a directory listing.
            self._peers: dict[tuple[int, str], _CacheEntry] = {}
            self._consecutive_failures = 0
            self._circuit_open_until = 0.0

        def init(self, path: str) -> None:
            os.write(1, b"1")  # The parent waits for the kernel's init callback.

        def _check_invalidation(self) -> None:
            if not invalidate_file:
                return
            try:
                mtime = os.stat(invalidate_file).st_mtime_ns
            except OSError:
                return
            with self._cache_lock:
                if mtime != self._seen_invalidate_ns:
                    self._seen_invalidate_ns = mtime
                    self._clear_cache()
                    self._consecutive_failures = 0
                    self._circuit_open_until = 0.0

        def _clear_cache(self) -> None:
            # Caller holds _cache_lock. Discard replies already in flight too.
            self._cache_epoch += 1
            self._stat_cache.clear()
            self._dir_cache.clear()
            self._peers.clear()

        def _rpc(self, op: str, path: str = "", **kwargs: Any) -> dict[str, Any]:
            # Retrying an open descriptor can bypass path lookups after a
            # workspace command signals recovery.
            if self._circuit_open_until and op != "release":
                self._check_invalidation()
            with self._cache_lock:
                probe = op != "release" and self._circuit_open_until != 0
                if probe:
                    if time.monotonic() < self._circuit_open_until:
                        raise FuseOSError(errno.EIO)
                    # Allow just one probe after cooldown, even under parallel I/O.
                    self._circuit_open_until = float("inf")
            code = 0
            try:
                return rpc.call(op, path.lstrip("/"), **kwargs)
            except Exception as exc:
                code = (
                    exc.errno if isinstance(exc, OSError) and exc.errno else errno.EIO
                )
                raise FuseOSError(code) from exc
            finally:
                with self._cache_lock:
                    if code in (errno.EIO, errno.ETIMEDOUT):
                        # A lost reply can hide a successful edit.
                        self._clear_cache()
                        self._consecutive_failures += 1
                        if (
                            probe
                            or code == errno.ETIMEDOUT
                            or self._consecutive_failures >= _CIRCUIT_BREAKER_THRESHOLD
                        ):
                            self._circuit_open_until = (
                                time.monotonic() + _CIRCUIT_BREAKER_COOLDOWN
                            )
                    else:
                        self._consecutive_failures = 0
                        if probe:
                            self._circuit_open_until = 0.0
                        # A descriptor may outlive a rename or have multiple hard
                        # links. A mutation invalidates more than its supplied path.
                        if op == "open":
                            if code or kwargs["flags"] & (os.O_CREAT | os.O_TRUNC):
                                self._clear_cache()
                        elif op not in _RETRYABLE_READS and op not in (
                            "fsync",
                            "release",
                        ):
                            self._clear_cache()

        def _cached_stat(self, path: str) -> dict[str, int]:
            self._check_invalidation()
            rel = path.lstrip("/")
            parent, _, name = rel.rpartition("/")
            now = time.monotonic()
            with self._cache_lock:
                listing = self._dir_cache.get(parent)
                cached = self._stat_cache.get(rel)
                epoch = self._cache_epoch
                peers = self._peers.get((epoch, parent))
            for group in (listing, peers):
                if group and group.expires_at > now and name in group.value:
                    return _to_fuse_stat(group.value[name])
            if cached and cached.expires_at > now:
                return cached.value
            # Background jobs create files between tool calls. Never cache an absence.
            reply = self._rpc("stat", rel)
            st = _to_fuse_stat(reply["st"])
            self._check_invalidation()
            with self._cache_lock:
                if self._cache_epoch == epoch:
                    if listing and name not in listing.value:
                        # A background job created a file after readdir.
                        self._dir_cache.pop(parent, None)
                    if "peers" in reply:
                        self._peers = {
                            (epoch, parent): _CacheEntry(reply["peers"], now + 0.5)
                        }
                    _lru_put(
                        self._stat_cache,
                        rel,
                        _CacheEntry(st, now + _CACHE_TTL),
                        _MAX_STAT_CACHE_ENTRIES,
                    )
            return st

        def _cached_readdir(self, path: str) -> Iterable[str]:
            self._check_invalidation()
            rel = path.lstrip("/")
            now = time.monotonic()
            with self._cache_lock:
                cached = self._dir_cache.get(rel)
                epoch = self._cache_epoch
            if cached and cached.expires_at > now:
                return cached.value
            reply = self._rpc("readdir", rel)
            if "names" in reply:
                return reply["names"]
            entries = reply["entries"]
            self._check_invalidation()
            with self._cache_lock:
                if self._cache_epoch == epoch and len(entries) <= _MAX_CACHED_CHILDREN:
                    _lru_put(
                        self._dir_cache,
                        rel,
                        _CacheEntry(entries, now + _CACHE_TTL),
                        _MAX_DIR_CACHE_ENTRIES,
                    )
                    # Bound the number of stat records, not just directory names.
                    count = sum(len(e.value) for e in self._dir_cache.values())
                    while count > _MAX_CACHED_CHILDREN:
                        _, evicted = self._dir_cache.popitem(last=False)
                        count -= len(evicted.value)
            return entries

        def getattr(self, path: str, fi: Any = None) -> dict[str, int]:
            if fi and fi.fh:
                return _to_fuse_stat(self._rpc("fstat", fh=fi.fh)["st"])
            return self._cached_stat(path)

        def access(self, path: str, amode: int) -> int:
            if path != "/":
                self._cached_stat(path)
            return 0

        def readdir(self, path: str, fh: int) -> list[str]:
            return [".", "..", *self._cached_readdir(path)]

        def open(self, path: str, fi: Any) -> int:
            fi.fh = self._rpc("open", path, flags=fi.flags, mode=0o666)["fh"]
            return 0

        def create(self, path: str, mode: int, fi: Any) -> int:
            # Reserve the name in the workspace before returning success to the kernel.
            fi.fh = self._rpc("open", path, flags=fi.flags | os.O_CREAT, mode=mode)[
                "fh"
            ]
            return 0

        def read(self, path: str, size: int, offset: int, fi: Any) -> bytes:
            res = self._rpc("read", fh=fi.fh, offset=offset, size=size)
            return base64.b64decode(res["data"])

        def write(self, path: str, data: bytes, offset: int, fi: Any) -> int:
            res = self._rpc("write", fh=fi.fh, offset=offset, data=_b64e(data))
            return res["written"]

        def ioctl(self, path, cmd, arg, fi, flags, data):
            # _IOW('V', 1, char[36]): the kernel pins the original open file
            # for this call. The proxy supplies a rendezvous, never a handle ID.
            if cmd != 0x40245601 or not data or flags:
                raise FuseOSError(errno.ENOTTY)
            self._rpc("handoff", fh=fi.fh, token=ctypes.string_at(data, 36).hex())
            return 0

        def release(self, path: str, fi: Any) -> int:
            self._rpc("release", fh=fi.fh)
            return 0

        def truncate(self, path: str, length: int, fi: Any = None) -> int:
            if fi is None:
                self._rpc("truncate", path, size=length)
            else:
                self._rpc("ftruncate", fh=fi.fh, size=length)
            return 0

        def chmod(self, path: str, mode: int) -> int:
            self._rpc("chmod", path, mode=mode)
            return 0

        def fsync(self, path: str, datasync: int, fi: Any) -> int:
            self._rpc("fsync", fh=fi.fh, datasync=datasync)
            return 0

        def chown(self, path: str, uid: int, gid: int) -> int:
            self._rpc("chown", path, uid=uid, gid=gid)
            return 0

        def mkdir(self, path: str, mode: int) -> int:
            self._rpc("mkdir", path, mode=mode)
            return 0

        def unlink(self, path: str) -> int:
            self._rpc("unlink", path)
            return 0

        def rmdir(self, path: str) -> int:
            self._rpc("rmdir", path)
            return 0

        def rename(self, old: str, new: str) -> int:
            self._rpc("rename", old, dst=new.lstrip("/"))
            return 0

        def _confine_symlink_target(self, link_path: str, raw_target: str) -> str:
            """Confine both relative and absolute symlinks to the mounted workspace."""
            if not raw_target:
                raise FuseOSError(errno.EINVAL)
            # Only leading ".." components have a known starting depth. The
            # kernel follows a preceding symlink before processing its "..".
            target = PurePosixPath(raw_target)
            parents = target.parts.count("..")
            if (
                target.parts[:parents] != ("..",) * parents
                or parents > link_path.lstrip("/").count("/")
                or (target.is_absolute() and not target.is_relative_to(mount_root))
            ):
                raise FuseOSError(errno.EACCES)
            return raw_target

        def readlink(self, path: str) -> str:
            return self._confine_symlink_target(
                path, str(self._rpc("readlink", path)["target"])
            )

        def symlink(self, target: str, source: str) -> int:
            self._confine_symlink_target(target, source)
            self._rpc("symlink", target, target=source)
            return 0

        def utimens(self, path: str, times: Any = None) -> int:
            if times is not None:
                now = time.time()
                times = [
                    now if t == _UTIME_NOW else None if t == _UTIME_OMIT else t
                    for t in times
                ]
            self._rpc("utimens", path, times=times)
            return 0

        def getxattr(self, path: str, name: str, position: int = 0) -> bytes:
            raise FuseOSError(errno.ENODATA)

        def listxattr(self, path: str) -> list[str]:
            return []

        def statfs(self, path: str) -> dict[str, int]:
            return self._rpc("statfs")["stats"]

    return _WorkspaceFuseOps()


class WorkspaceFuseMount:
    """The FUSE subprocess and its private connection to the workspace worker."""

    def __init__(
        self, session: RolloutSession, fs: WorkspaceFSClient, *, mountpoint: str
    ) -> None:
        self.session = session
        self.fs = fs
        self.mountpoint = posixpath.normpath(mountpoint)
        self._server: asyncio.Server | None = None
        self._proc: asyncio.subprocess.Process | None = None
        self._tmp_dir: Path | None = None
        self._mounted = False
        self._total_s = 0.0
        self._ops_count: Counter[str] = Counter()

    async def _request(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
        op: str,
        **kwargs: Any,
    ) -> bytes:
        started = time.perf_counter()
        try:
            if not self.session.flowing.is_set():
                # Linux sends release only once, including while a snapshot holds I/O.
                if op == "release":
                    self.fs.defer_release(kwargs["fh"])
                    return b'{"ok":true}'
                timeout = _time_left(kwargs.get("expires"))
                if op in _RETRYABLE_READS:
                    # A stat during a network pause can outlast the normal I/O
                    # deadline. Start its worker budget on resume. A delayed
                    # mutation must still expire even if its caller disappeared.
                    writer.write(_READ_HELD)
                    await writer.drain()
                    timeout = _READ_HOLD_SECONDS
                    kwargs.pop("expires", None)
                async with asyncio.timeout(timeout):
                    await self.session.flowing.wait()
            if op != "release" and reader.at_eof():
                raise ConnectionResetError
            # A snapshot must drain replies before detaching the workspace reader.
            with self.session.committing():
                return await self.fs.request(op, **kwargs)
        except TimeoutError:
            return _fs_error(errno.ETIMEDOUT, "workspace-fs held for snapshot")
        except Exception as exc:  # noqa: BLE001 - return a POSIX error to the kernel
            return _fs_error(getattr(exc, "errno", None) or errno.EIO, str(exc))
        finally:
            self._total_s += time.perf_counter() - started
            self._ops_count[op] += 1

    async def _serve(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        self.session.adopt(asyncio.current_task())
        try:
            while raw := await reader.readline():
                reply = await self._request(reader, writer, **json.loads(raw))
                writer.writelines((reply, b"\n"))
                await writer.drain()
        except (ConnectionError, ValueError, TypeError):
            pass  # The client disconnected or sent an invalid frame.
        finally:
            writer.close()

    async def listen(self) -> Path:
        self._tmp_dir = Path(tempfile.mkdtemp(prefix="vf-fuse-"))
        path = self._tmp_dir / "fs.sock"
        self._server = await asyncio.start_unix_server(
            self._serve, path, limit=_MAX_FS_REPLY_BYTES
        )
        return path

    def snapshot_stats(self) -> dict[str, Any]:
        return {
            "calls": sum(self._ops_count.values()),
            "total_s": round(self._total_s, 3),
            "ops": dict(self._ops_count),
        }

    def invalidate_cache(self) -> None:
        if self._tmp_dir:
            with contextlib.suppress(OSError):
                os.utime(self._tmp_dir / "fs.sock")

    async def mount(self) -> None:
        if self._mounted:
            return
        _prepare_mountpoint(self.mountpoint)
        path = await self.listen()
        tmp_dir = path.parent
        with (tmp_dir / "fuse.log").open("wb") as log:
            self._proc = await asyncio.create_subprocess_exec(
                # fusepy belongs to the harness image, independent of the task venv.
                "python3",
                "-I",
                str(Path(__file__).resolve()),
                self.mountpoint,
                str(path),
                stdout=asyncio.subprocess.PIPE,
                stderr=log,
                cwd="/",
                start_new_session=True,
            )

        assert self._proc.stdout is not None
        with contextlib.suppress(TimeoutError):
            async with asyncio.timeout(FUSE_START_SECONDS):
                if await self._proc.stdout.read(1) == b"1":
                    self._mounted = True
                    return
        log_tail = ""
        with contextlib.suppress(OSError):
            log_tail = (tmp_dir / "fuse.log").read_text(errors="replace")[-800:]
        await self.unmount()
        raise RuntimeError(
            f"subprocess workspace FUSE mount at {self.mountpoint} failed: {log_tail.strip() or 'timeout'}"
        )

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
        if self._server is not None:
            self._server.close()
            self._server = None
        await self.fs.close_reader()
        if self._tmp_dir:
            shutil.rmtree(self._tmp_dir, ignore_errors=True)
            self._tmp_dir = None


def _main() -> None:
    import codecs

    from fuse import FUSE

    # fusepy accepts a codec name but no error policy. Use the same lossless
    # filename conversion as os.listdir, only inside this isolated process.
    paths = codecs.CodecInfo(
        name="vf_fs",
        encode=lambda s, *_: (os.fsencode(s), len(s)),
        decode=lambda b, *_: (os.fsdecode(bytes(b)), len(b)),
    )
    codecs.register(lambda name: paths if name == paths.name else None)

    mountpoint, path = sys.argv[1:]
    with contextlib.suppress(OSError):
        # Must stay self-contained: `_main()` runs via `python3 -I <file>`,
        # without `verifiers` on `sys.path`.
        Path("/proc/self/oom_score_adj").write_text("-500\n")
    with contextlib.suppress(OSError, ValueError):
        import resource

        # The default 8 MiB per libfuse thread could exhaust the data limit
        # with fewer than 64 blocked reads even on an otherwise empty mount.
        os.environ["FUSE_THREAD_STACK"] = str(2 * 1024 * 1024)
        _, hard = resource.getrlimit(resource.RLIMIT_DATA)
        cap = _FUSE_SUBPROCESS_MEMORY_BYTES
        if hard != resource.RLIM_INFINITY:
            cap = min(cap, hard)
        resource.setrlimit(resource.RLIMIT_DATA, (cap, hard))

    with contextlib.closing(_FuseClient(path)) as client:
        ops = _make_fuse_ops(client, mountpoint=mountpoint, invalidate_file=path)
        FUSE(
            ops,
            mountpoint,
            encoding=paths.name,
            raw_fi=True,
            foreground=True,
            nothreads=False,
            allow_other=True,
            direct_io=True,
            entry_timeout=0,
            attr_timeout=0,
            negative_timeout=0,
        )


if __name__ == "__main__":
    _main()
