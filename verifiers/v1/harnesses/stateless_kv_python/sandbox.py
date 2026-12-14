"""OS-enforced stateless per-cell Python execution for KV-cache programming.

Each `ipython` tool call runs in a brand-new ephemeral Linux child process forked
from a clean, single-threaded, secret-free zygote process:

  1. Zero cross-turn RAM persistence: child calls `os._exit(0)` immediately after
     the cell finishes, so globals, `sys.modules`, class attributes, closures, and
     threads are irreversibly destroyed by the OS kernel.
  2. Zero disk reads/writes outside Python stdlib + `kv` SDK: Linux Landlock LSM
     (ABI v1-v4) grants strictly READ-ONLY access to Python runtime paths and
     `/dev/null`, `/dev/urandom`, with ZERO write access anywhere (no `/tmp`,
     `/dev/shm`, `/workspace`, `$HOME`, or `cwd`). Reinforced with `RLIMIT_FSIZE=0`.
  3. Zero networking, subprocesses, threads, or shared memory: x86_64 `seccomp-bpf`
     returns `EPERM` on `socket`/`connect`/`bind`/`listen`/`accept`/`sendto`/`recvfrom`,
     `fork`/`vfork`/`clone`/`clone3`/`execve`/`execveat`, `memfd_create`/`shm*`,
     `ptrace`/`process_vm_*`, and `kill`/`tkill`/`tgkill`.
  4. Zero credential exposure: `KV_API_TOKEN` and `KV_API_URL` never enter the zygote
     or child process. Instead, each cell inherits a single pre-opened Unix
     `socketpair` FD over which `kv.*` sends length-prefixed JSON RPC frames to a
     tiny parent-side HTTP proxy holding the rollout token.
"""

from __future__ import annotations

import ast
import asyncio
import contextlib
import ctypes
import errno
import io
import json
import os
import platform
import resource
import select
import signal
import socket
import struct
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import httpx

# ---------------------------------------------------------------------------
# Length-prefixed JSON framing over raw OS file descriptors (`read`/`write`)
# ---------------------------------------------------------------------------
_MAX_FRAME_BYTES = 32 * 1024 * 1024


def fd_write_exact(fd: int, data: bytes) -> None:
    view = memoryview(data)
    total = 0
    n = len(view)
    while total < n:
        written = os.write(fd, view[total:])
        if written <= 0:
            raise EOFError("pipe/socket closed during write")
        total += written


def fd_read_exact(fd: int, size: int) -> bytes:
    buf = bytearray()
    while len(buf) < size:
        chunk = os.read(fd, size - len(buf))
        if not chunk:
            raise EOFError("pipe/socket closed during read")
        buf.extend(chunk)
    return bytes(buf)


def fd_send_json(fd: int, obj: Any) -> None:
    raw = json.dumps(obj).encode("utf-8")
    if len(raw) > _MAX_FRAME_BYTES:
        raise ValueError(f"Frame too large: {len(raw)} bytes")
    fd_write_exact(fd, struct.pack("!I", len(raw)) + raw)


def fd_recv_json(fd: int) -> Any:
    hdr = fd_read_exact(fd, 4)
    (size,) = struct.unpack("!I", hdr)
    if size > _MAX_FRAME_BYTES:
        raise ValueError(f"Frame too large: {size} bytes")
    return json.loads(fd_read_exact(fd, size).decode("utf-8"))


# ---------------------------------------------------------------------------
# Linux Landlock LSM (ABI v1-v4, unprivileged, pure ctypes)
# ---------------------------------------------------------------------------
_SYS_LANDLOCK_CREATE_RULESET = 444
_SYS_LANDLOCK_ADD_RULE = 445
_SYS_LANDLOCK_RESTRICT_SELF = 446

_LANDLOCK_CREATE_RULESET_VERSION = 1 << 0
_LANDLOCK_RULE_PATH_BENEATH = 1

_LANDLOCK_ACCESS_FS_EXECUTE = 1 << 0
_LANDLOCK_ACCESS_FS_WRITE_FILE = 1 << 1
_LANDLOCK_ACCESS_FS_READ_FILE = 1 << 2
_LANDLOCK_ACCESS_FS_READ_DIR = 1 << 3
_LANDLOCK_ACCESS_FS_REMOVE_DIR = 1 << 4
_LANDLOCK_ACCESS_FS_REMOVE_FILE = 1 << 5
_LANDLOCK_ACCESS_FS_MAKE_CHAR = 1 << 6
_LANDLOCK_ACCESS_FS_MAKE_DIR = 1 << 7
_LANDLOCK_ACCESS_FS_MAKE_REG = 1 << 8
_LANDLOCK_ACCESS_FS_MAKE_SOCK = 1 << 9
_LANDLOCK_ACCESS_FS_MAKE_FIFO = 1 << 10
_LANDLOCK_ACCESS_FS_MAKE_BLOCK = 1 << 11
_LANDLOCK_ACCESS_FS_MAKE_SYM = 1 << 12
_LANDLOCK_ACCESS_FS_REFER = 1 << 13
_LANDLOCK_ACCESS_FS_TRUNCATE = 1 << 14

_PR_SET_NO_NEW_PRIVS = 38
_PR_SET_SECCOMP = 22
_SECCOMP_MODE_FILTER = 2


def _get_libc() -> ctypes.CDLL:
    return ctypes.CDLL("libc.so.6", use_errno=True)


def set_no_new_privs() -> None:
    libc = _get_libc()
    rc = libc.prctl(_PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0)
    if rc != 0:
        err = ctypes.get_errno()
        raise OSError(err, f"prctl(PR_SET_NO_NEW_PRIVS) failed: {os.strerror(err)}")


def _collect_readonly_runtime_paths(kv_src_dir: str) -> tuple[list[str], list[str]]:
    """Return (read_only_dirs, read_only_files) needed strictly by Python stdlib & `kv`."""
    dirs: set[str] = set()
    candidates = [
        sys.prefix,
        sys.base_prefix,
        sys.exec_prefix,
        sys.base_exec_prefix,
        os.path.dirname(os.__file__),
        kv_src_dir,
        "/usr/lib",
        "/usr/lib64",
        "/lib",
        "/lib64",
        "/usr/share/zoneinfo",
    ]
    for p in candidates:
        if not p:
            continue
        rp = os.path.realpath(p)
        if os.path.isdir(rp):
            dirs.add(rp)
    files = [p for p in ("/dev/null", "/dev/urandom", "/dev/zero") if os.path.exists(p)]
    return sorted(dirs), files


def apply_landlock(kv_src_dir: str) -> int:
    """Restrict filesystem to strictly read-only Python runtime + `kv` paths.

    Returns the active Landlock ABI version (0 if unsupported on non-Linux kernels).
    """
    if sys.platform != "linux":
        return 0
    libc = _get_libc()
    libc.syscall.restype = ctypes.c_long
    abi = int(libc.syscall(_SYS_LANDLOCK_CREATE_RULESET, 0, 0, _LANDLOCK_CREATE_RULESET_VERSION))
    if abi <= 0:
        return 0

    handled_fs = (
        _LANDLOCK_ACCESS_FS_EXECUTE
        | _LANDLOCK_ACCESS_FS_WRITE_FILE
        | _LANDLOCK_ACCESS_FS_READ_FILE
        | _LANDLOCK_ACCESS_FS_READ_DIR
        | _LANDLOCK_ACCESS_FS_REMOVE_DIR
        | _LANDLOCK_ACCESS_FS_REMOVE_FILE
        | _LANDLOCK_ACCESS_FS_MAKE_CHAR
        | _LANDLOCK_ACCESS_FS_MAKE_DIR
        | _LANDLOCK_ACCESS_FS_MAKE_REG
        | _LANDLOCK_ACCESS_FS_MAKE_SOCK
        | _LANDLOCK_ACCESS_FS_MAKE_FIFO
        | _LANDLOCK_ACCESS_FS_MAKE_BLOCK
        | _LANDLOCK_ACCESS_FS_MAKE_SYM
    )
    if abi >= 2:
        handled_fs |= _LANDLOCK_ACCESS_FS_REFER
    if abi >= 3:
        handled_fs |= _LANDLOCK_ACCESS_FS_TRUNCATE

    # Ruleset attr: struct landlock_ruleset_attr { __u64 handled_access_fs; }
    ruleset_attr = ctypes.create_string_buffer(struct.pack("<Q", handled_fs))
    ruleset_fd = int(
        libc.syscall(
            _SYS_LANDLOCK_CREATE_RULESET,
            ctypes.byref(ruleset_attr),
            ctypes.c_size_t(8),
            0,
        )
    )
    if ruleset_fd < 0:
        err = ctypes.get_errno()
        raise OSError(err, f"landlock_create_ruleset failed: {os.strerror(err)}")

    try:
        ro_dirs, ro_files = _collect_readonly_runtime_paths(kv_src_dir)
        o_path = getattr(os, "O_PATH", 0o10000000) | os.O_CLOEXEC

        for d in ro_dirs:
            try:
                dfd = os.open(d, o_path)
            except OSError:
                continue
            try:
                # struct landlock_path_beneath_attr is packed: <Qi (12 bytes)
                rule = ctypes.create_string_buffer(
                    struct.pack("<Qi", _LANDLOCK_ACCESS_FS_READ_FILE | _LANDLOCK_ACCESS_FS_READ_DIR, dfd)
                )
                rc = int(
                    libc.syscall(
                        _SYS_LANDLOCK_ADD_RULE,
                        ruleset_fd,
                        _LANDLOCK_RULE_PATH_BENEATH,
                        ctypes.byref(rule),
                        0,
                    )
                )
                if rc < 0:
                    err = ctypes.get_errno()
                    raise OSError(err, f"landlock_add_rule({d!r}) failed: {os.strerror(err)}")
            finally:
                os.close(dfd)

        for f in ro_files:
            try:
                ffd = os.open(f, o_path)
            except OSError:
                continue
            try:
                rule = ctypes.create_string_buffer(
                    struct.pack("<Qi", _LANDLOCK_ACCESS_FS_READ_FILE, ffd)
                )
                rc = int(
                    libc.syscall(
                        _SYS_LANDLOCK_ADD_RULE,
                        ruleset_fd,
                        _LANDLOCK_RULE_PATH_BENEATH,
                        ctypes.byref(rule),
                        0,
                    )
                )
                if rc < 0:
                    err = ctypes.get_errno()
                    raise OSError(err, f"landlock_add_rule({f!r}) failed: {os.strerror(err)}")
            finally:
                os.close(ffd)

        rc = int(libc.syscall(_SYS_LANDLOCK_RESTRICT_SELF, ruleset_fd, 0))
        if rc < 0:
            err = ctypes.get_errno()
            raise OSError(err, f"landlock_restrict_self failed: {os.strerror(err)}")
    finally:
        os.close(ruleset_fd)
    return abi


# ---------------------------------------------------------------------------
# Linux x86_64 seccomp-bpf filter (returns EPERM on blocked syscalls)
# ---------------------------------------------------------------------------
_AUDIT_ARCH_X86_64 = 0xC000003E
_BPF_LD_W_ABS = 0x20
_BPF_JMP_JEQ_K = 0x15
_BPF_RET_K = 0x06
_SECCOMP_RET_ALLOW = 0x7FFF0000
_SECCOMP_RET_ERRNO_EPERM = 0x00050000 | errno.EPERM

# Blocked x86_64 syscall numbers: networking, spawning, shared memory, IPC, ptrace, signals
_BLOCKED_X86_64_SYSCALLS: tuple[int, ...] = (
    # Sockets / networking (existing inherited FD uses read/write only)
    41,   # socket
    42,   # connect
    43,   # accept
    44,   # sendto
    45,   # recvfrom
    46,   # sendmsg
    47,   # recvmsg
    49,   # bind
    50,   # listen
    53,   # socketpair
    288,  # accept4
    # Process / thread creation & execution
    56,   # clone
    57,   # fork
    58,   # vfork
    59,   # execve
    322,  # execveat
    435,  # clone3
    # Shared memory & POSIX/SysV IPC
    29,   # shmget
    30,   # shmat
    31,   # shmctl
    64,   # semget
    68,   # msgget
    240,  # mq_open
    319,  # memfd_create
    # Cross-process inspection & signaling
    62,   # kill
    101,  # ptrace
    200,  # tkill
    234,  # tgkill
    310,  # process_vm_readv
    311,  # process_vm_writev
)


class _SockFprog(ctypes.Structure):
    _fields_ = [
        ("len", ctypes.c_ushort),
        ("filter", ctypes.c_void_p),
    ]


def apply_seccomp() -> bool:
    """Install x86_64 seccomp-bpf filter returning EPERM on network/fork/shm/exec syscalls."""
    if sys.platform != "linux" or platform.machine() != "x86_64":
        return False

    insns: list[bytes] = []

    def _stmt(code: int, jt: int, jf: int, k: int) -> None:
        insns.append(struct.pack("HBBI", code, jt, jf, k))

    # Load arch (offset 4 in struct seccomp_data); if != x86_64 -> EPERM
    _stmt(_BPF_LD_W_ABS, 0, 0, 4)
    _stmt(_BPF_JMP_JEQ_K, 1, 0, _AUDIT_ARCH_X86_64)
    _stmt(_BPF_RET_K, 0, 0, _SECCOMP_RET_ERRNO_EPERM)

    # Load syscall nr (offset 0)
    _stmt(_BPF_LD_W_ABS, 0, 0, 0)
    n = len(_BLOCKED_X86_64_SYSCALLS)
    for i, nr in enumerate(_BLOCKED_X86_64_SYSCALLS):
        # Jump to EPERM return (which sits right after the allow return) if matched.
        # Remaining checks after i: (n - 1 - i); then ALLOW is +0, EPERM is +1.
        jump_to_deny = (n - 1 - i) + 1
        _stmt(_BPF_JMP_JEQ_K, jump_to_deny, 0, nr)

    _stmt(_BPF_RET_K, 0, 0, _SECCOMP_RET_ALLOW)
    _stmt(_BPF_RET_K, 0, 0, _SECCOMP_RET_ERRNO_EPERM)

    buf = ctypes.create_string_buffer(b"".join(insns))
    prog = _SockFprog(len=len(insns), filter=ctypes.addressof(buf))
    libc = _get_libc()
    rc = libc.prctl(_PR_SET_SECCOMP, _SECCOMP_MODE_FILTER, ctypes.byref(prog), 0, 0)
    if rc != 0:
        err = ctypes.get_errno()
        raise OSError(err, f"prctl(PR_SET_SECCOMP) failed: {os.strerror(err)}")
    return True


def apply_child_sandbox(
    *,
    kv_src_dir: str,
    cpu_timeout_s: int,
    enable_landlock: bool = True,
    enable_seccomp: bool = True,
) -> dict[str, Any]:
    """Harden an ephemeral cell child process before executing user code."""
    # Move out of any task/workspace cwd and scrub all inherited env secrets.
    with contextlib.suppress(OSError):
        os.chdir("/")
    os.environ.clear()
    os.environ["NO_COLOR"] = "1"

    # Resource limits: 0-byte max file write + hard CPU timeout.
    resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))
    cpu_lim = max(1, int(cpu_timeout_s))
    resource.setrlimit(resource.RLIMIT_CPU, (cpu_lim, cpu_lim + 1))

    set_no_new_privs()
    landlock_abi = apply_landlock(kv_src_dir) if enable_landlock else 0
    seccomp_on = apply_seccomp() if enable_seccomp else False
    return {"landlock_abi": landlock_abi, "seccomp": seccomp_on}


# ---------------------------------------------------------------------------
# Socketpair-backed `kv.KVClient` (zero credentials / zero network in child)
# ---------------------------------------------------------------------------
def make_socketpair_kv_client(kv_fd: int) -> Any:
    """Return a `kv.KVClient` subclass talking strictly via raw `read`/`write` on `kv_fd`."""
    import kv
    from kv.client import KVApiError, KVClient

    class _SocketPairKVClient(KVClient):
        def __init__(self, fd: int) -> None:
            super().__init__(base_url="fd://kv", token="", caller_id="root")
            self._fd = int(fd)

        def _call(self, op: str, payload: dict[str, Any] | None = None) -> Any:
            body: dict[str, Any] = dict(payload or {})
            body.setdefault("_caller_id", "root")
            if self._target_id is not None:
                body.setdefault("_target_id", self._target_id)
            try:
                fd_send_json(self._fd, {"op": str(op), "payload": body})
                resp = fd_recv_json(self._fd)
            except Exception as exc:
                raise KVApiError(f"KV RPC transport error on {op!r}: {exc}") from exc
            if not isinstance(resp, dict) or not resp.get("ok"):
                raise KVApiError(str((resp or {}).get("error") or f"KV API error on {op!r}"))
            return resp.get("result")

        def snapshot(self) -> Any:
            raise PermissionError("kv.snapshot() is disabled in stateless KV-only mode")

        async def spawn(self, *args: Any, **kwargs: Any) -> Any:
            raise PermissionError("kv.spawn() is disabled in stateless KV-only mode")

    client = _SocketPairKVClient(kv_fd)
    kv.client._default_client = client  # type: ignore[attr-defined]
    return client


# ---------------------------------------------------------------------------
# Single-cell Python evaluator (IPython-style last expr + top-level await)
# ---------------------------------------------------------------------------
def _has_top_level_await(tree: ast.Module) -> bool:
    for node in ast.walk(tree):
        if isinstance(node, (ast.Await, ast.AsyncFor, ast.AsyncWith)):
            return True
    return False


def execute_cell_in_child(
    code: str,
    *,
    kv_fd: int,
    kv_src_dir: str,
    timeout_s: int,
    max_output_bytes: int,
    enable_landlock: bool = True,
    enable_seccomp: bool = True,
) -> tuple[str, bool]:
    """Run one Python cell inside a fresh forked child process (called by zygote)."""
    import collections
    import decimal
    import fractions
    import itertools
    import math
    import re
    import statistics

    import kv

    # Parse AST *before* seccomp so we know if an asyncio event loop is needed
    # (creating an event loop calls socketpair(), which seccomp blocks afterwards).
    syntax_err: str | None = None
    tree: ast.Module | None = None
    needs_async = False
    try:
        tree = ast.parse(code, filename="<ipython>", mode="exec")
        needs_async = _has_top_level_await(tree)
    except SyntaxError:
        syntax_err = traceback.format_exc()

    loop: asyncio.AbstractEventLoop | None = None
    if needs_async:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)

    make_socketpair_kv_client(kv_fd)

    # Apply kernel sandbox (Landlock + RLIMIT_FSIZE=0 + RLIMIT_CPU + seccomp-bpf)
    # Keep CPU time tightly bounded (<=15s) even when wall-clock timeout is longer
    # to accommodate queued GPU `kv.commit()` calls under high RL concurrency.
    apply_child_sandbox(
        kv_src_dir=kv_src_dir,
        cpu_timeout_s=min(int(timeout_s), 15),
        enable_landlock=enable_landlock,
        enable_seccomp=enable_seccomp,
    )

    if syntax_err is not None or tree is None:
        return _truncate_output(syntax_err or "SyntaxError", max_output_bytes), False

    stdout_buf = io.StringIO()
    stderr_buf = io.StringIO()

    # IPython-style auto-display of final bare expression if non-None.
    last_expr_result_key = "__kv_last_expr__"
    if tree.body and isinstance(tree.body[-1], ast.Expr):
        last_expr = tree.body.pop()
        tree.body.append(
            ast.Assign(
                targets=[ast.Name(id=last_expr_result_key, ctx=ast.Store())],
                value=last_expr.value,
            )
        )
        ast.fix_missing_locations(tree)

    ns: dict[str, Any] = {
        "__name__": "__main__",
        "__builtins__": __builtins__,
        "kv": kv,
        "json": json,
        "math": math,
        "re": re,
        "collections": collections,
        "itertools": itertools,
        "statistics": statistics,
        "fractions": fractions,
        "decimal": decimal,
    }

    ok = True
    try:
        with contextlib.redirect_stdout(stdout_buf), contextlib.redirect_stderr(stderr_buf):
            if needs_async and loop is not None:
                compiled = compile(
                    tree,
                    filename="<ipython>",
                    mode="exec",
                    flags=ast.PyCF_ALLOW_TOP_LEVEL_AWAIT,
                )
                coro = eval(compiled, ns, ns)  # noqa: S307
                if asyncio.iscoroutine(coro):
                    loop.run_until_complete(coro)
            else:
                compiled = compile(tree, filename="<ipython>", mode="exec")
                exec(compiled, ns, ns)  # noqa: S102
    except BaseException:
        ok = False
        stderr_buf.write(traceback.format_exc())
    finally:
        if loop is not None:
            with contextlib.suppress(Exception):
                loop.close()

    parts: list[str] = []
    out_s = stdout_buf.getvalue()
    if out_s:
        parts.append(out_s)
    if ok and last_expr_result_key in ns and ns[last_expr_result_key] is not None:
        val_repr = repr(ns[last_expr_result_key])
        if out_s and not out_s.endswith("\n"):
            parts.append("\n")
        parts.append(val_repr + "\n")
    err_s = stderr_buf.getvalue()
    if err_s:
        if parts and not parts[-1].endswith("\n"):
            parts.append("\n")
        parts.append(err_s)

    combined = "".join(parts)
    return _truncate_output(combined, max_output_bytes), ok


def _truncate_output(text: str, max_bytes: int) -> str:
    raw = text.encode("utf-8", errors="replace")
    if len(raw) <= max_bytes:
        return text
    marker = f"\n[... output truncated; {len(raw)} bytes total ...]\n"
    keep = max(64, (max_bytes - len(marker.encode("utf-8"))) // 2)
    head = raw[:keep].decode("utf-8", errors="ignore")
    tail = raw[-keep:].decode("utf-8", errors="ignore")
    return head + marker + tail


# ---------------------------------------------------------------------------
# Parent-side KV HTTP proxy thread + single-threaded Zygote manager
# ---------------------------------------------------------------------------
class _KVSocketProxy:
    """Forwards length-prefixed JSON RPC frames from `parent_sock` to `KV_API_URL`."""

    def __init__(
        self,
        parent_sock: socket.socket,
        *,
        kv_api_url: str,
        kv_api_token: str,
        http_client: httpx.Client,
        disabled_ops: set[str] | None = None,
    ) -> None:
        self._sock: socket.socket | None = parent_sock
        self._sock_lock = threading.Lock()
        self._base_url = kv_api_url.rstrip("/")
        self._headers = {"Content-Type": "application/json"}
        if kv_api_token:
            self._headers["Authorization"] = f"Bearer {kv_api_token}"
        self._http = http_client
        self._disabled_ops: set[str] = {str(o).strip().lower() for o in (disabled_ops or ())}
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._serve, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def _close_sock(self) -> None:
        with self._sock_lock:
            sock = self._sock
            self._sock = None
            if sock is not None:
                with contextlib.suppress(OSError):
                    sock.shutdown(socket.SHUT_RDWR)
                with contextlib.suppress(OSError):
                    sock.close()

    def _send_json_safe(self, obj: Any) -> bool:
        data = json.dumps(obj, separators=(",", ":")).encode("utf-8")
        if len(data) > _MAX_FRAME_BYTES:
            raise ValueError(f"Frame too large: {len(data)} bytes")
        frame = struct.pack("!I", len(data)) + data
        with self._sock_lock:
            if self._stop.is_set() or self._sock is None:
                return False
            try:
                self._sock.sendall(frame)
                return True
            except OSError:
                return False

    def _recv_json_safe(self) -> Any:
        def _recv_exact(n: int) -> bytes:
            buf = bytearray()
            while len(buf) < n:
                with self._sock_lock:
                    sock = self._sock
                    if self._stop.is_set() or sock is None:
                        raise EOFError("KV proxy stopped")
                chunk = sock.recv(n - len(buf))
                if not chunk:
                    raise EOFError("Unexpected EOF on KV proxy socket")
                buf.extend(chunk)
            return bytes(buf)

        (size,) = struct.unpack("!I", _recv_exact(4))
        if size > _MAX_FRAME_BYTES:
            raise ValueError(f"Frame too large: {size} bytes")
        return json.loads(_recv_exact(size).decode("utf-8"))

    def stop(self) -> None:
        self._stop.set()
        with self._sock_lock:
            if self._sock is not None:
                with contextlib.suppress(OSError):
                    self._sock.shutdown(socket.SHUT_RDWR)
        self._thread.join(timeout=2.0)
        # Only close the socket FD once `_serve` has exited; if `_serve` is still
        # blocked in an in-flight HTTP call (e.g. a slow GPU `kv.commit()` after a
        # cell timeout), its `finally:` block will close the socket so the OS can
        # never reuse the FD while `_serve` holds it.
        if not self._thread.is_alive():
            self._close_sock()

    def _serve(self) -> None:
        try:
            while not self._stop.is_set():
                with self._sock_lock:
                    sock = self._sock
                    if self._stop.is_set() or sock is None:
                        return
                    try:
                        fd = sock.fileno()
                    except OSError:
                        return
                    if fd < 0:
                        return
                try:
                    rlist, _, _ = select.select([fd], [], [], 0.1)
                except (OSError, ValueError):
                    return
                if not rlist:
                    continue
                try:
                    req = self._recv_json_safe()
                except (EOFError, OSError, ValueError):
                    return
                op = str(req.get("op", "")).lstrip("/")
                payload = req.get("payload") or {}
                try:
                    if not op or "/" in op or ".." in op:
                        raise ValueError(f"Invalid KV op name: {op!r}")
                    staged_kind = (
                        str(payload.get("kind", "")).strip().lower()
                        if op == "stage" and isinstance(payload, dict)
                        else ""
                    )
                    if op.lower() in self._disabled_ops or (
                        staged_kind and staged_kind in self._disabled_ops
                    ):
                        blocked = staged_kind or op
                        if not self._send_json_safe(
                            {"ok": False, "error": f"KV op {blocked!r} is disabled in this configuration."}
                        ):
                            return
                        continue
                    resp = self._http.post(
                        f"{self._base_url}/{op}",
                        json=payload,
                        headers=self._headers,
                    )
                    if self._stop.is_set():
                        return
                    data = resp.json()
                    if resp.status_code >= 400 or not data.get("ok", True):
                        err = data.get("error") or f"HTTP {resp.status_code}"
                        if not self._send_json_safe({"ok": False, "error": str(err)}):
                            return
                    else:
                        if not self._send_json_safe({"ok": True, "result": data.get("result")}):
                            return
                except Exception as exc:
                    if not self._send_json_safe({"ok": False, "error": f"{type(exc).__name__}: {exc}"}):
                        return
        finally:
            self._close_sock()


class StatelessKVPythonExecutor:
    """Manages one clean single-threaded zygote process that forks a fresh child per cell."""

    def __init__(
        self,
        *,
        kv_api_url: str,
        kv_api_token: str,
        kv_src_dir: str | None = None,
        enable_landlock: bool = True,
        enable_seccomp: bool = True,
        default_timeout_s: int = 15,
        max_output_bytes: int = 8192,
        disabled_ops: list[str] | set[str] | None = None,
    ) -> None:
        self.kv_api_url = kv_api_url.rstrip("/")
        self.kv_api_token = kv_api_token
        if kv_src_dir is None:
            from verifiers.v1.kv import KV_SKILL_DIR

            kv_src_dir = str(Path(KV_SKILL_DIR) / "src")
        self.kv_src_dir = str(Path(kv_src_dir).resolve())
        self.enable_landlock = bool(enable_landlock)
        self.enable_seccomp = bool(enable_seccomp)
        self.default_timeout_s = max(1, int(default_timeout_s))
        self.max_output_bytes = max(256, int(max_output_bytes))
        self.disabled_ops: set[str] = {str(o).strip().lower() for o in (disabled_ops or ())}

        import httpx

        self._proc: subprocess.Popen[bytes] | None = None
        self._ctrl_sock: socket.socket | None = None
        self._lock = threading.Lock()
        self._http = httpx.Client(
            timeout=httpx.Timeout(120.0, connect=10.0),
            trust_env=False,
        )

    def start(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            return
        parent_ctrl, child_ctrl = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
        os.set_inheritable(child_ctrl.fileno(), True)

        # Build a secret-free minimal env for the zygote subprocess.
        # Launch `_zygote.py` directly by script path so it NEVER imports `verifiers`
        # (which pulls in torch/pydantic/openai/httpx and takes >5s per process under load).
        pkg_dir = str(Path(__file__).resolve().parent)
        zygote_script = str(Path(__file__).resolve().with_name("_zygote.py"))
        py_paths = [pkg_dir, self.kv_src_dir]
        zygote_env = {
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "PYTHONPATH": os.pathsep.join(py_paths),
            "PYTHONNOUSERSITE": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
            "NO_COLOR": "1",
            "KV_ZYGOTE_CTRL_FD": str(child_ctrl.fileno()),
            "KV_ZYGOTE_SRC_DIR": self.kv_src_dir,
        }
        try:
            self._proc = subprocess.Popen(
                [sys.executable, "-S", zygote_script],
                env=zygote_env,
                pass_fds=(child_ctrl.fileno(),),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                cwd="/",
                close_fds=True,
                start_new_session=True,
            )
        finally:
            child_ctrl.close()

        self._ctrl_sock = parent_ctrl
        # Wait for zygote ready handshake
        ready = self._recv_ctrl_json(timeout_s=60.0)
        if not isinstance(ready, dict) or not ready.get("ready"):
            self.close()
            raise RuntimeError(f"Stateless KV zygote failed to start: {ready!r}")

    def _recv_ctrl_json(self, timeout_s: float) -> Any:
        assert self._ctrl_sock is not None
        fd = self._ctrl_sock.fileno()
        deadline = time.monotonic() + float(timeout_s)

        def _read_with_deadline(n: int) -> bytes:
            buf = bytearray()
            while len(buf) < n:
                rem = deadline - time.monotonic()
                if rem <= 0:
                    raise TimeoutError(f"Timed out waiting for zygote after {timeout_s}s")
                rlist, _, _ = select.select([fd], [], [], min(0.25, rem))
                if not rlist:
                    if self._proc is not None and self._proc.poll() is not None:
                        err = b""
                        if self._proc.stderr is not None:
                            with contextlib.suppress(Exception):
                                err = self._proc.stderr.read()
                        raise EOFError(
                            f"Zygote exited prematurely (rc={self._proc.returncode}): "
                            f"{err.decode('utf-8', errors='replace')[:500]}"
                        )
                    continue
                chunk = os.read(fd, n - len(buf))
                if not chunk:
                    raise EOFError("Zygote control socket closed")
                buf.extend(chunk)
            return bytes(buf)

        (size,) = struct.unpack("!I", _read_with_deadline(4))
        if size > _MAX_FRAME_BYTES:
            raise ValueError(f"Frame too large: {size} bytes")
        return json.loads(_read_with_deadline(size).decode("utf-8"))

    def execute_sync(
        self,
        code: str,
        *,
        timeout_s: int | None = None,
        max_output_bytes: int | None = None,
    ) -> str:
        """Execute one stateless Python cell synchronously (safe to call via `asyncio.to_thread`)."""
        eff_timeout = max(1, min(int(timeout_s or self.default_timeout_s), 60))
        eff_max_out = max(256, int(max_output_bytes or self.max_output_bytes))

        with self._lock:
            proxy: _KVSocketProxy | None = None
            child_kv: socket.socket | None = None
            try:
                self.start()
                assert self._ctrl_sock is not None

                parent_kv, child_kv = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
                proxy = _KVSocketProxy(
                    parent_kv,
                    kv_api_url=self.kv_api_url,
                    kv_api_token=self.kv_api_token,
                    http_client=self._http,
                    disabled_ops=self.disabled_ops,
                )
                proxy.start()
                req = {
                    "code": code,
                    "timeout_s": eff_timeout,
                    "max_output_bytes": eff_max_out,
                    "enable_landlock": self.enable_landlock,
                    "enable_seccomp": self.enable_seccomp,
                }
                req_bytes = json.dumps(req).encode("utf-8")
                hdr = struct.pack("!I", len(req_bytes))
                # Pass `child_kv` FD to zygote via SCM_RIGHTS alongside the 4-byte length header
                socket.send_fds(self._ctrl_sock, [hdr], [child_kv.fileno()])
                fd_write_exact(self._ctrl_sock.fileno(), req_bytes)
                # Parent no longer needs child end once passed over SCM_RIGHTS
                child_kv.close()

                reply = self._recv_ctrl_json(timeout_s=float(eff_timeout) + 10.0)
                output = str(reply.get("output") or "")
            except Exception as exc:
                self._restart_locked()
                output = f"[sandbox execution error: {type(exc).__name__}: {exc}]"
            finally:
                if child_kv is not None:
                    with contextlib.suppress(OSError):
                        child_kv.close()
                if proxy is not None:
                    proxy.stop()

        # Append live KV pressure warning (post-cell hook, parent-side)
        warn = self._fetch_pressure_warning()
        if warn:
            if output and not output.endswith("\n"):
                output += "\n"
            output += f"\n{warn}"
        return output

    async def execute(
        self,
        code: str,
        *,
        timeout_s: int | None = None,
        max_output_bytes: int | None = None,
    ) -> str:
        return await asyncio.to_thread(
            self.execute_sync,
            code,
            timeout_s=timeout_s,
            max_output_bytes=max_output_bytes,
        )

    def _fetch_pressure_warning(self) -> str | None:
        if not self.kv_api_url:
            return None
        headers = {"Content-Type": "application/json"}
        if self.kv_api_token:
            headers["Authorization"] = f"Bearer {self.kv_api_token}"
        try:
            resp = self._http.post(
                f"{self.kv_api_url}/info",
                json={"verbose": False, "_caller_id": "root"},
                headers=headers,
                timeout=5.0,
            )
            if resp.status_code == 200:
                data = resp.json()
                res = data.get("result") if isinstance(data, dict) else None
                if isinstance(res, dict):
                    warn = res.get("pressure_warning")
                    if isinstance(warn, str) and warn.strip():
                        return warn.strip()
        except Exception:
            pass
        return None

    def _restart_locked(self) -> None:
        self._close_zygote_locked()

    def _close_zygote_locked(self) -> None:
        if self._ctrl_sock is not None:
            with contextlib.suppress(OSError):
                self._ctrl_sock.close()
            self._ctrl_sock = None
        if self._proc is not None:
            with contextlib.suppress(OSError):
                os.killpg(os.getpgid(self._proc.pid), signal.SIGKILL)
            with contextlib.suppress(Exception):
                self._proc.wait(timeout=3.0)
            self._proc = None

    def close(self) -> None:
        with self._lock:
            self._close_zygote_locked()
        with contextlib.suppress(Exception):
            self._http.close()
