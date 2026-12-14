"""Clean, single-threaded, secret-free zygote process for stateless KV Python cells.

Spawned by `StatelessKVPythonExecutor`. Pre-imports stdlib modules and the `kv` SDK
once, then loops receiving `(request_json, kv_fd)` over an `AF_UNIX` control socket
via `SCM_RIGHTS`. For every cell it calls `os.fork()`, lets the grandchild harden
itself with Landlock + seccomp-bpf + `RLIMIT_FSIZE=0`, executes the cell, and reaps
the grandchild (with a hard wall-clock `SIGKILL` timeout).
"""

from __future__ import annotations

import collections  # noqa: F401 - pre-warm in zygote before fork
import contextlib
import decimal  # noqa: F401
import fractions  # noqa: F401
import itertools  # noqa: F401
import json
import math  # noqa: F401
import os
import re  # noqa: F401
import select
import signal
import socket
import statistics  # noqa: F401
import struct
import sys
import time
from typing import Any

import kv  # noqa: F401 - pre-warm in zygote before fork

try:
    from sandbox import (
        execute_cell_in_child,
        fd_read_exact,
        fd_recv_json,
        fd_send_json,
    )
except ImportError:
    from verifiers.v1.harnesses.stateless_kv_python.sandbox import (
        execute_cell_in_child,
        fd_read_exact,
        fd_recv_json,
        fd_send_json,
    )


def _run_one_cell(
    req: dict[str, Any],
    *,
    kv_fd: int,
    kv_src_dir: str,
) -> dict[str, Any]:
    code = str(req.get("code", ""))
    timeout_s = max(1, int(req.get("timeout_s", 15)))
    max_output_bytes = max(256, int(req.get("max_output_bytes", 8192)))
    enable_landlock = bool(req.get("enable_landlock", True))
    enable_seccomp = bool(req.get("enable_seccomp", True))

    r_fd, w_fd = os.pipe()
    os.set_inheritable(r_fd, False)
    os.set_inheritable(w_fd, True)

    pid = os.fork()
    if pid == 0:
        # ---- Grandchild: ephemeral sandboxed cell ----
        os.close(r_fd)
        try:
            output, ok = execute_cell_in_child(
                code,
                kv_fd=kv_fd,
                kv_src_dir=kv_src_dir,
                timeout_s=timeout_s,
                max_output_bytes=max_output_bytes,
                enable_landlock=enable_landlock,
                enable_seccomp=enable_seccomp,
            )
            fd_send_json(w_fd, {"ok": ok, "output": output})
        except BaseException as exc:
            with contextlib.suppress(Exception):
                fd_send_json(w_fd, {"ok": False, "output": f"SandboxError: {type(exc).__name__}: {exc}"})
        finally:
            with contextlib.suppress(OSError):
                os.close(kv_fd)
            with contextlib.suppress(OSError):
                os.close(w_fd)
            os._exit(0)

    # ---- Zygote parent: enforce wall-clock timeout and reap ----
    os.close(w_fd)
    os.close(kv_fd)
    deadline = time.monotonic() + float(timeout_s)
    result: dict[str, Any] | None = None
    timed_out = False

    try:
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                timed_out = True
                break
            rlist, _, _ = select.select([r_fd], [], [], min(0.1, remaining))
            if rlist:
                try:
                    result = fd_recv_json(r_fd)
                except EOFError:
                    result = None
                break
            # Check if child exited early (e.g., killed by signal)
            wpid, status = os.waitpid(pid, os.WNOHANG)
            if wpid == pid:
                # Drain pipe if child wrote just before exiting
                rlist2, _, _ = select.select([r_fd], [], [], 0.05)
                if rlist2:
                    with contextlib.suppress(Exception):
                        result = fd_recv_json(r_fd)
                if result is None:
                    sig = os.WTERMSIG(status) if os.WIFSIGNALED(status) else 0
                    result = {
                        "ok": False,
                        "output": f"[cell terminated abnormally (signal={sig})]",
                    }
                pid = -1
                break
    finally:
        os.close(r_fd)
        if pid > 0:
            if timed_out:
                with contextlib.suppress(ProcessLookupError):
                    os.kill(pid, signal.SIGKILL)
            # Wait briefly for normal exit, then force-kill
            wait_deadline = time.monotonic() + 1.0
            while True:
                wpid, _ = os.waitpid(pid, os.WNOHANG)
                if wpid == pid:
                    break
                if time.monotonic() >= wait_deadline:
                    with contextlib.suppress(ProcessLookupError):
                        os.kill(pid, signal.SIGKILL)
                    os.waitpid(pid, 0)
                    break
                time.sleep(0.01)

    if timed_out:
        return {"ok": False, "output": f"[execution timed out after {timeout_s}s]"}
    return result or {"ok": False, "output": "[empty cell response]"}


def main() -> None:
    ctrl_fd = int(os.environ.pop("KV_ZYGOTE_CTRL_FD"))
    kv_src_dir = os.environ.pop("KV_ZYGOTE_SRC_DIR")
    ctrl_sock = socket.socket(fileno=ctrl_fd)

    # Clear remaining environment inside zygote
    os.environ.clear()
    os.environ["NO_COLOR"] = "1"

    fd_send_json(ctrl_sock.fileno(), {"ready": True, "pid": os.getpid()})

    while True:
        try:
            hdr, fds, _flags, _addr = socket.recv_fds(ctrl_sock, 4, 1)
        except OSError:
            break
        if not hdr or len(hdr) < 4:
            for fd in fds:
                with contextlib.suppress(OSError):
                    os.close(fd)
            break
        if not fds:
            break
        kv_fd = fds[0]
        for extra in fds[1:]:
            with contextlib.suppress(OSError):
                os.close(extra)

        (req_len,) = struct.unpack("!I", hdr)
        try:
            req_raw = fd_read_exact(ctrl_sock.fileno(), req_len)
            req = json.loads(req_raw.decode("utf-8"))
        except Exception:
            with contextlib.suppress(OSError):
                os.close(kv_fd)
            break

        reply = _run_one_cell(req, kv_fd=kv_fd, kv_src_dir=kv_src_dir)
        try:
            fd_send_json(ctrl_sock.fileno(), reply)
        except OSError:
            break

    with contextlib.suppress(OSError):
        ctrl_sock.close()


if __name__ == "__main__":
    main()
