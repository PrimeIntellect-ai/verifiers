"""FUSE workspace mount backed by `WorkspaceFSClient` and `fusepy`.

Mounts the workspace VM's `workdir` (e.g. `/workspace` or `/app`) inside the Harness VM
at the same path using `fusepy` (`libfuse2` + `/dev/fuse`):
1. `WorkspaceFSClient` executes POSIX workspace FS ops on a `Runtime` via a persistent
   `vf_workspace_fs` stdio worker over `ExecutionConnection`, falling back to POSIX `sh`.
2. `WorkspaceFuseMount` runs `fuse_mount.py` in an isolated child process (`RLIMIT_DATA`),
   forwarding FUSE ops over loopback HTTP to `HarnessSessionServer` `/workspace-fs`.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import errno
import http.client
import itertools
import json
import os
import posixpath
import select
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
from collections.abc import AsyncIterator, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from verifiers.v1.runtimes.execution import ExecutionConnection
    from verifiers.v1.runtimes.runtime import Runtime

_CACHE_TTL = 15.0
_MAX_STAT_CACHE_ENTRIES = 8192
_MAX_DIR_CACHE_ENTRIES = 512
_MAX_FS_REPLY_BYTES = 16 * 1024 * 1024
_MAX_CACHED_CHILDREN = 65536
_FUSE_SUBPROCESS_MEMORY_BYTES = 512 * 1024 * 1024
FUSE_OP_TIMEOUT = 5.0
_RETRYABLE_READS = {"stat", "fstat", "readdir", "readlink", "read"}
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


def fs_time_left(expires: float | None) -> float:
    """Share a single request budget across loopback retries and snapshot holds."""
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


def _parse_stat_line(line: str) -> list[int]:
    mode, *fields = line.split()
    return [int(mode, 16), *map(int, fields)]


def _to_fuse_stat(values: list[int]) -> dict[str, int]:
    # Both executors send one compact record per file in _STAT_FMT order.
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
# Workspace POSIX FS executor (`vf_workspace_fs` worker + POSIX `sh` fallback)
# ---------------------------------------------------------------------------

_FS_WORKER_NAME = "vf_workspace_fs"
_FS_WORKER_PID = "vf-workspace-fs-0"
_FS_WORKER_SCRIPT = r"""
import base64, errno, itertools, json, os, posixpath, stat, sys, time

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
    if op in ("read", "write", "fstat", "ftruncate", "fsync"):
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
    if op == "stat":
        global last_dir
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


def _fs_error(code: int, message: str) -> bytes:
    return json.dumps({"ok": False, "errno": code, "error": message}).encode()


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
        bridge: ExecutionConnection | None = None,
    ) -> None:
        self.runtime = runtime
        self.root = posixpath.normpath(root or "/app")
        self.bridge = bridge
        self._worker_state: str = "unprobed" if bridge is not None else "disabled"
        self._worker_init_lock = asyncio.Lock()
        self._opening: asyncio.Task[dict] | None = None
        self._pending: dict[bytes, asyncio.Future[bytes]] = {}
        self._reader_task: asyncio.Task[None] | None = None
        self._slots = asyncio.Semaphore(16)
        self._sending = asyncio.Lock()
        self._batch: dict[bytes, bytes] = {}
        self._stream_seq: int = 0
        self._shell_files: dict[int, _ShellFile] = {}
        # Unique across worker and fallback, even if a reply gets lost.
        self._next_fh = itertools.count(1)
        self._releases: set[int] = set()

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
        # readlink -f handles a missing final component on both GNU and BusyBox.
        # Mark the end so shell substitution preserves trailing newlines.
        script = (
            f"r=$(readlink -fn -- {q} 2>/dev/null && printf .) || exit 2; "
            "r=${r%.}; "
            f'case "$r" in {root_q}|{root_q}/*) ;; *) exit 3;; esac; '
        )
        if must_exist:
            script += '[ -e "$r" ] || exit 2; '
        if require_regular:
            script += '[ ! -e "$r" ] || [ -f "$r" ] || exit 4; '
        res = await self.runtime.run(["sh", "-c", script + 'printf %s "$r"'], {})
        if res.exit_code == 2:
            raise OSError(errno.ENOENT, full)
        if res.exit_code == 3:
            raise OSError(errno.EACCES, f"resolved path escapes workspace root: {full}")
        if res.exit_code == 4:
            raise OSError(errno.EINVAL, f"not a regular file: {full}")
        if res.exit_code != 0:
            raise OSError(errno.EIO, res.stderr)
        return res.stdout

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

    async def _transfer(
        self, file: _ShellFile, offset: int, *, size: int = 0, data: str | None = None
    ) -> dict[str, Any]:
        from verifiers.v1.runtimes.base import collect_process

        stdin = b""
        script = file.pin(write=data is not None)
        if data is None:
            if size <= 0:
                return {"data": ""}
            script += (
                "dd if=/proc/self/fd/3 bs=65536 iflag=skip_bytes,count_bytes "
                f"skip={offset} count={size} status=none || "
                f"tail -c +{offset + 1} -- /proc/self/fd/3 | head -c {size}"
            )
        else:
            stdin = base64.b64decode(data)
            if not stdin:
                return {"written": 0}
            # Live sessions have no stdin EOF. Probe the dd flags before
            # consuming input, then read exactly one block without a temp file.
            target = (
                ">&3"
                if file.flags & os.O_APPEND
                else f"of=/proc/self/fd/3 seek={offset} conv=notrunc"
            )
            # Drain rejected input too, so a broken pipe cannot hide ESTALE.
            script = f"trap 'head -c {len(stdin)} >/dev/null' EXIT; " + script
            script += (
                "trap - EXIT; "
                "if dd if=/dev/null iflag=fullblock oflag=seek_bytes; then "
                f"set -- bs={len(stdin)} count=1 iflag=fullblock oflag=seek_bytes; "
                f"else set -- bs=1 count={len(stdin)}; fi; "
                f'dd "$@" {target}'
            )

        async def encode(stream: AsyncIterator[bytes]) -> bytes:
            buf = bytearray()
            async for chunk in stream:
                if len(buf) + len(chunk) > size:
                    raise OSError(errno.EOVERFLOW, file.path)
                buf.extend(chunk)
            return base64.b64encode(buf)

        proc = await self.runtime.exec(["sh", "-c", "exec 2>/dev/null; " + script], {})
        res = await collect_process(proc, collect=encode, stdin=stdin)
        if res.exit_code:
            raise OSError(
                errno.ESTALE if res.exit_code == errno.ESTALE else errno.EIO, file.path
            )
        return {"written": len(stdin)} if data is not None else {"data": res.stdout}

    async def close_reader(self) -> None:
        task, self._reader_task = self._reader_task, None
        if task is not None and not task.done():
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await task

    async def _ensure_worker(self) -> bool:
        if self._worker_state == "disabled" or self.bridge is None:
            return False
        if self._worker_state == "unprobed":
            async with self._worker_init_lock:
                if self._worker_state == "unprobed":
                    await self._open_worker(self.bridge)
            if self._worker_state == "disabled":
                return False
        if self._reader_task is None or self._reader_task.done():
            self._reader_task = asyncio.create_task(self._pump_worker_stdout())
        return True

    def start_worker(self) -> None:
        if self.bridge is None or self._opening is not None:
            return
        # Resolve the interpreter and start the worker in one workspace exec.
        self.bridge.register(
            _FS_WORKER_NAME,
            [
                "sh",
                "-c",
                (
                    # Keep sitecustomize out of the protocol and diagnostics
                    # out of the SDK's unconsumed stderr queue.
                    "exec 2>/dev/null; "
                    "py=$(command -v python3 || command -v /usr/bin/python3 || "
                    "command -v /usr/local/bin/python3) || exit 1; "
                    'exec "$py" -I -S -u -c "$@"'
                ),
                _FS_WORKER_NAME,
                _FS_WORKER_SCRIPT,
                self.root,
                str(_MAX_CACHED_CHILDREN),
                str(_MAX_FS_REPLY_BYTES - 33),  # Request UUID and separator.
            ],
            {},
        )
        self._opening = self.bridge.open_worker(_FS_WORKER_PID, _FS_WORKER_NAME)
        # A harness may never touch the mount. Observe even an unused start.
        self._opening.add_done_callback(
            lambda task: task.exception() if not task.cancelled() else None
        )

    async def _open_worker(self, bridge: ExecutionConnection) -> None:
        self.start_worker()
        assert self._opening is not None
        try:
            await asyncio.shield(self._opening)
            # A single byte distinguishes a live worker from a shell without
            # Python before we send anything that could modify the workspace.
            stream = bridge.iter_stream(_FS_WORKER_PID, "stdout", replay=False)
            async with contextlib.aclosing(stream):
                self._stream_seq, ready = await anext(stream, (0, b""))
            self._worker_state = "ready" if ready == b"1" else "disabled"
        except Exception:  # noqa: BLE001 - minimal images use the POSIX fallback
            self._worker_state = "disabled"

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

    async def _pump_worker_stdout(self) -> None:
        assert self.bridge is not None
        frame: bytearray | None = bytearray()
        reason = "workspace fs worker stream closed"
        try:
            async for seq, chunk in self.bridge.iter_stream(
                _FS_WORKER_PID, "stdout", after_seq=self._stream_seq, replay=False
            ):
                self._stream_seq = seq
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
        except Exception as exc:  # noqa: BLE001 - only future calls may use the fallback
            reason = f"workspace fs worker stream failed: {type(exc).__name__}"
        finally:
            self._fail_pending(self._pending, reason)
            self._pending.clear()
        # A checkpoint cancels just the reader and leaves the worker live.
        self._worker_state = "disabled"

    async def _send(self, payload: bytes, req_id: str) -> None:
        assert self.bridge is not None
        # Keep idempotent closes until accepted. The next request also
        # collects abandoned opens even if their reply was lost.
        releasing = list(self._releases)
        if releasing:
            close = json.dumps({"op": "release", "handles": releasing}).encode()
            payload = b"- " + close + b"\n" + payload
        await self.bridge.write_worker(_FS_WORKER_PID, payload, req_id)
        self._releases.difference_update(releasing)

    async def _call_worker(
        self, op: str, path: str, fut: asyncio.Future[bytes], **kwargs: Any
    ) -> bytes:
        if op == "release":
            # Let another request carry the close without delaying that request.
            await asyncio.sleep(0.001)
            async with self._sending:
                if self._releases:
                    await self._send(b"", uuid.uuid4().hex)
            return b'{"ok":true}'
        req_id = uuid.uuid4().hex
        key = req_id.encode()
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
                        await self._send(b"".join(batch.values()), req_id)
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
        if self._worker_state == "ready":
            self._releases.add(fh)
        else:
            self._shell_files.pop(fh, None)

    async def request(self, op: str, path: str = "", **kwargs: Any) -> bytes:
        """Return the JSON reply ready for the loopback HTTP response."""
        reply = asyncio.get_running_loop().create_future()
        if op == "open":
            kwargs["fh"] = next(self._next_fh)
        elif op == "release":
            self.defer_release(kwargs["fh"])
            if self._worker_state != "ready":
                return b'{"ok":true}'
        try:
            timeout = fs_time_left(kwargs.pop("expires", None))
            if timeout <= 0:
                raise TimeoutError
            # The two VMs have different monotonic clock origins.
            expires = time.time() + timeout
            async with asyncio.timeout(timeout), self._slots:
                if await self._ensure_worker():
                    return await self._call_worker(
                        op, path, reply, expires=expires, **kwargs
                    )
                result = await self._call_inner(op, path, **kwargs)
                return json.dumps({"ok": True, **result}).encode()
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

    async def call(self, op: str, path: str = "", **kwargs: Any) -> dict[str, Any]:
        """Decode a reply for in-process users."""
        result = json.loads(await self.request(op, path, **kwargs))
        if not result.pop("ok"):
            raise OSError(
                int(result.get("errno") or errno.EIO), str(result.get("error") or op)
            )
        return result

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
            if flags & os.O_ACCMODE != os.O_WRONLY:
                script += f"[ -r {q} ] || exit 1; "
            if flags & os.O_ACCMODE != os.O_RDONLY:
                script += f"[ -w {q} ] || exit 1; "
            if flags & os.O_TRUNC:
                script += f"truncate -c -s 0 -- {q} || exit 1; "
            res = await self.runtime.run(
                ["sh", "-c", script + f"stat -Lc '%d:%i' -- {q}"], {}
            )
            if res.exit_code in (errno.EEXIST, errno.ENOENT):
                raise OSError(res.exit_code, full)
            if res.exit_code:
                raise OSError(errno.EACCES, full)
            fh = kwargs["fh"]
            self._shell_files[fh] = _ShellFile(safe, res.stdout.strip(), flags)
            return {"fh": fh}
        if op in ("read", "write", "fstat", "ftruncate", "fsync"):
            fh = kwargs["fh"]
            file = self._shell_files.get(fh)
            if file is None:
                raise OSError(errno.EBADF, "unknown workspace file handle")
            access = file.flags & os.O_ACCMODE
            if op == "read":
                if access == os.O_WRONLY:
                    raise OSError(errno.EBADF, file.path)
                return await self._transfer(
                    file, int(kwargs["offset"]), size=int(kwargs["size"])
                )
            if op in ("write", "ftruncate") and access == os.O_RDONLY:
                raise OSError(errno.EBADF, file.path)
            if op == "write":
                return await self._transfer(
                    file, int(kwargs["offset"]), data=kwargs["data"]
                )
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
            from verifiers.v1.runtimes.base import OUTPUT_TAIL_BYTES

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
            if res.exit_code:
                raise OSError(errno.EIO, res.stderr)
            # Prime keeps the tail of run() output. A partial listing could
            # silently hide files. Retry without metadata before failing closed.
            if len(res.stdout.encode()) >= OUTPUT_TAIL_BYTES:
                names = await self._sh(
                    [
                        "sh",
                        "-c",
                        f"cd -- {rq} && find . -maxdepth 1 -mindepth 1 -print0",
                    ]
                )
                if len(names.encode()) >= OUTPUT_TAIL_BYTES:
                    raise OSError(errno.EOVERFLOW, full)
                return {"names": [n.removeprefix("./") for n in names.split("\0") if n]}
            records = res.stdout.split("\0")
            pairs = (r.split("\t", 1) for r in records if "\t" in r)
            if len(records) > _MAX_CACHED_CHILDREN + 1:
                return {"names": [n.removeprefix("./") for _, n in pairs]}
            return {
                "entries": {
                    name.removeprefix("./"): _parse_stat_line(meta)
                    for meta, name in pairs
                }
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
            return {"target": out.removesuffix("\n")}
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
            try:
                await self._sh(["unlink", "--", safe], errno.EACCES)
            except PermissionError:
                # Check only on failure. stat without -L includes dangling symlinks.
                await self._sh(["stat", "--", safe], errno.ENOENT)
                raise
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

    def __init__(self, url: str, secret: str) -> None:
        parts = urllib.parse.urlsplit(url)
        self._host = parts.hostname or "127.0.0.1"
        self._port = parts.port or 80
        self._path = parts.path or "/workspace-fs"
        self._headers = {
            "Authorization": f"Bearer {secret}",
            "Content-Type": "application/json",
        }
        # libfuse threads enter Python via ctypes. Thread-local values can
        # disappear at every callback, opening a new socket for each syscall.
        self._idle: list[http.client.HTTPConnection] = []
        self._lock = threading.Lock()

    def call(self, op: str, path: str = "", **kwargs: Any) -> dict[str, Any]:
        body = json.dumps(
            {"op": op, "path": path, "expires": time.time() + FUSE_OP_TIMEOUT, **kwargs}
        ).encode()
        with self._lock:
            conn = self._idle.pop() if self._idle else None
        if conn is None:
            conn = http.client.HTTPConnection(
                self._host, self._port, timeout=FUSE_OP_TIMEOUT + 5
            )
        elif conn.sock is not None and select.select([conn.sock], [], [], 0)[0]:
            # No reply is pending. Readability means the peer closed it.
            conn.close()
        for attempt in range(2):
            try:
                conn.request("POST", self._path, body=body, headers=self._headers)
                resp = conn.getresponse()
                data = json.loads(resp.read())
                with self._lock:
                    if len(self._idle) < 16:
                        self._idle.append(conn)
                    else:
                        conn.close()
                break
            except (OSError, http.client.HTTPException, ValueError) as exc:
                # close() resets HTTPConnection. The next request reconnects.
                with contextlib.suppress(OSError):
                    conn.close()
                if isinstance(exc, TimeoutError):
                    raise OSError(
                        errno.ETIMEDOUT, str(exc) or "workspace-fs timeout"
                    ) from exc
                # A lost reply can mean a mutation already ran. Even open can truncate.
                if attempt or op not in _RETRYABLE_READS:
                    raise OSError(errno.EIO, str(exc)) from exc
        if resp.status >= 400 or not data.get("ok"):
            raise OSError(
                int(data.get("errno") or errno.EIO),
                str(data.get("error") or f"HTTP {resp.status}"),
            )
        return data


def _lru_put(cache: OrderedDict[Any, Any], key: Any, value: Any, cap: int) -> None:
    cache[key] = value
    cache.move_to_end(key)
    while len(cache) > cap:
        cache.popitem(last=False)


def _make_fuse_ops(
    rpc: Any,
    *,
    ready_path: str = "",
    mountpoint: str = "/workspace",
    invalidate_file: str | None = None,
) -> Any:
    """Build a `fuse.Operations` instance lazily so host imports do not require libfuse."""
    from fuse import FuseOSError, Operations

    mount_root = posixpath.normpath(mountpoint or "/workspace")

    class _WorkspaceFuseOps(Operations):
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
            if ready_path:
                Path(ready_path).touch()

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

        def _invalidate(self, rel_path: str, *, subtree: bool = False) -> None:
            with self._cache_lock:
                self._cache_epoch += 1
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
                if code == errno.ENOENT and op == "open":
                    self._invalidate(path)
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
            return [".", "..", *self._cached_readdir(path)]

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
            """Confine both relative and absolute symlinks to the mounted workspace."""
            if not raw_target:
                raise FuseOSError(errno.EINVAL)
            rel_dir = posixpath.dirname(link_path.lstrip("/"))
            resolved = posixpath.normpath(
                posixpath.join(mount_root, rel_dir, raw_target)
            )
            if not _within_root(resolved, mount_root):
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

    def __init__(self, *, mountpoint: str, url: str, secret: str) -> None:
        self.mountpoint = posixpath.normpath(mountpoint)
        self.url = url
        self.secret = secret
        self._proc: asyncio.subprocess.Process | None = None
        self._tmp_dir: Path | None = None
        self._mounted = False
        self._calls: int = 0
        self._total_s: float = 0.0
        self._ops_count: dict[str, int] = {}

    def record_op(self, op: str, dt: float) -> None:
        # Only the session server event loop updates these counters.
        self._calls += 1
        self._total_s += dt
        self._ops_count[op] = self._ops_count.get(op, 0) + 1

    def snapshot_stats(self) -> dict[str, Any]:
        return {
            "calls": self._calls,
            "total_s": round(self._total_s, 3),
            "ops": dict(self._ops_count),
        }

    def invalidate_cache(self) -> None:
        if self._tmp_dir:
            with contextlib.suppress(OSError):
                (self._tmp_dir / "invalidate").touch()

    async def mount(self) -> None:
        if self._mounted:
            return
        if not self.url:
            raise ValueError("WorkspaceFuseMount requires a loopback /workspace-fs url")
        _prepare_mountpoint(self.mountpoint)

        tmp_dir = self._tmp_dir = Path(tempfile.mkdtemp(prefix="vf-fuse-subproc-"))
        ready_path = tmp_dir / "ready"
        with (tmp_dir / "fuse.log").open("wb") as log:
            self._proc = await asyncio.create_subprocess_exec(
                sys.executable,
                "-I",
                str(Path(__file__).resolve()),
                self.mountpoint,
                self.url,
                str(tmp_dir),
                stdout=log,
                stderr=log,
                env={**os.environ, "VF_FUSE_SECRET": self.secret},
                cwd="/",
                start_new_session=True,
            )

        deadline = time.monotonic() + FUSE_START_SECONDS
        while True:
            if ready_path.exists():
                self._mounted = True
                return
            if self._proc.returncode is not None or time.monotonic() > deadline:
                break
            await asyncio.sleep(0.05)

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

    mountpoint, url, tmp_dir = sys.argv[1:]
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

    _prepare_mountpoint(mountpoint)
    ops = _make_fuse_ops(
        _HttpFSClient(url, os.environ.pop("VF_FUSE_SECRET")),
        ready_path=f"{tmp_dir}/ready",
        mountpoint=mountpoint,
        invalidate_file=f"{tmp_dir}/invalidate",
    )
    FUSE(
        ops,
        mountpoint,
        encoding=paths.name,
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
