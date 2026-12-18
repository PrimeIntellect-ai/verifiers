"""One Linux workspace launch. Sent verbatim to python -I -S -u -c (3.9+)."""

import base64
import errno
import fcntl
import json
import os
import select
import shutil
import signal
import socket
import stat
import struct
import subprocess
import sys
import termios
from contextlib import suppress

_LIMIT = 16 * 1024 * 1024
_CHUNK = 65536


def _event(**fields):
    return (
        json.dumps(fields, default=lambda b: base64.b64encode(b).decode()).encode()
        + b"\n"
    )


def _regular(path, directory=None):
    # Check both sides of open: don't wake FIFO writers or follow a replacement.
    if not stat.S_ISREG(os.lstat(path, dir_fd=directory).st_mode):
        raise ValueError(f"not a regular file: {path}")
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
    if not stat.S_ISREG(os.fstat(fd).st_mode):
        os.close(fd)
        raise ValueError(f"not a regular file: {path}")
    return fd


def _files(files, requests):
    # Reserve the requested numbers before allocating any pipes or PTY fds.
    inherited = set()
    for item in files:
        target = item["fd"]
        if target < 3 or target in inherited:
            raise ValueError(f"invalid file descriptor: {target}")
        # Binary snapshots follow the launch line in descriptor order. Keep any
        # coalesced bytes for the next file or the first control message.
        with os.fdopen(os.memfd_create("workspace-input"), "wb") as out:
            remaining = item["size"]
            while remaining:
                if not requests:
                    requests.extend(os.read(0, _CHUNK))
                    if not requests:
                        raise ValueError("incomplete workspace file")
                n = out.write(requests[:remaining])
                del requests[:n]
                remaining -= n
            out.flush()
            fd = os.open(f"/proc/self/fd/{out.fileno()}", os.O_RDONLY)
        os.lseek(fd, item["offset"], os.SEEK_SET)
        if fd != target:
            os.dup2(fd, target, inheritable=False)
            os.close(fd)
        inherited.add(target)
    return inherited


def _handles(items, token):
    # Reserve exact child slots before recvmsg allocates descriptors, including
    # the socket itself. Leave our own control streams on 0, 1 and 2 intact.
    for item in items:
        if item["fd"] >= 3:
            os.dup2(0, item["fd"], inheritable=False)
    handles = {}
    with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as sock:
        sock.bind(b"\0vf-" + token[:16].hex().encode())
        sock.settimeout(10)
        sys.stdout.buffer.write(_event(handoff=True))
        for item in items:
            target = item["fd"]
            data, fds, flags, _ = socket.recv_fds(sock, 20, 1)
            if flags or data != token[16:] + struct.pack("!I", target) or len(fds) != 1:
                raise ValueError("invalid workspace descriptor handoff")
            fd = fds[0]
            mode = fcntl.fcntl(fd, fcntl.F_GETFL)
            if not stat.S_ISREG(os.fstat(fd).st_mode) or (
                (mode ^ item["flags"]) & os.O_ACCMODE
            ):
                raise ValueError("workspace descriptor access mismatch")
            # The filesystem worker uses positional I/O and opens nonblocking
            # to avoid hanging on a replaced FIFO. Restore the caller's state.
            fcntl.fcntl(
                fd, fcntl.F_SETFL, item["flags"] & (os.O_APPEND | os.O_NONBLOCK)
            )
            os.lseek(fd, item["offset"], os.SEEK_SET)
            if target >= 3:
                os.dup2(fd, target, inheritable=False)
                os.close(fd)
                fd = target
            handles[target] = fd
    return handles


def read_outputs(directory, remaining=_LIMIT):
    with os.scandir(directory) as entries:
        for index, entry in enumerate(entries):
            if index >= 128:
                raise ValueError("too many workspace output files")
            try:
                with os.fdopen(_regular(entry.name, directory), "rb") as file:
                    data = file.read(remaining + 1)
            except ValueError:
                continue
            remaining -= len(data)
            if remaining < 0:
                raise ValueError("workspace output files exceeded limit")
            yield entry.name, data


def _resize(fd, size):
    fcntl.ioctl(fd, termios.TIOCSWINSZ, struct.pack("HHHH", *size, 0, 0))


def _signal(proc, sig):
    with suppress(ProcessLookupError):
        os.killpg(proc.pid, sig)


def _read(fd, limit=_CHUNK):
    try:
        return os.read(fd, min(limit, _CHUNK))
    except OSError as exc:
        if exc.errno != errno.EIO:  # Linux PTY with the last slave closed.
            raise
        return b""


def _relay(proc, master, requests):
    if master is None:
        writer = proc.stdin.fileno() if proc.stdin else None
        streams = {
            stream.fileno(): name
            for name, stream in (("stdout", proc.stdout), ("stderr", proc.stderr))
            if stream
        }
    else:
        writer = master
        streams = {master: "stdout"}
    for fd in (writer, *streams, 1):
        if fd is not None:
            os.set_blocking(fd, False)

    stdin = bytearray()
    events = bytearray()
    eof = False
    while proc.poll() is None:
        while (end := requests.find(b"\n")) >= 0:
            msg = json.loads(requests[:end])
            del requests[: end + 1]
            if "stdin" in msg and not eof and writer is not None:
                stdin.extend(base64.b64decode(msg["stdin"], validate=True))
            elif msg.get("eof") and not eof:
                eof = True
                if master is not None:
                    stdin.extend(b"\x04\x04")  # Flush a partial line, then EOF.
            elif "resize" in msg and master is not None:
                _resize(master, msg["resize"])
            elif msg.get("signal") in (signal.SIGTERM, signal.SIGKILL):
                _signal(proc, msg["signal"])
        if eof and not stdin and proc.stdin:
            proc.stdin.close()

        # Keep servicing control messages even if either output pipe fills.
        poll = select.poll()
        poll.register(0, select.POLLIN if len(stdin) < _LIMIT else 0)
        poll.register(1, select.POLLOUT if events else 0)
        if not events:
            for fd in streams:
                poll.register(fd, select.POLLIN)
        if stdin and writer is not None:
            read = select.POLLIN if writer in streams and not events else 0
            poll.register(writer, select.POLLOUT | read)
        ready = dict(poll.poll(50))
        if 0 in ready:
            data = os.read(0, _CHUNK)
            if not data:
                raise SystemExit(0)  # Transport disconnect, not command EOF.
            requests.extend(data)
        if 1 in ready:
            if ready[1] & (select.POLLERR | select.POLLHUP):
                raise SystemExit(0)
            del events[: os.write(1, events)]
        if stdin and writer is not None and ready.get(writer, 0) & ~select.POLLIN:
            try:
                del stdin[: os.write(writer, stdin)]
            except OSError as exc:
                if exc.errno not in (errno.EPIPE, errno.EIO):
                    raise
                stdin.clear()
                eof = True
        for fd in streams.keys() & ready.keys():
            if ready[fd] & ~select.POLLOUT:
                if chunk := _read(fd):
                    events.extend(_event(**{streams[fd]: chunk}))
                else:
                    del streams[fd]

    # A detached service can retain (and keep writing) the command's pipes.
    # Drain at most the bytes already buffered, without waiting for pipe EOF.
    os.set_blocking(1, True)
    sys.stdout.buffer.write(events)
    for fd, stream in streams.items():
        with suppress(BlockingIOError):
            remaining = _CHUNK  # PTY queues can require several short reads.
            if master is None:
                size = fcntl.ioctl(fd, termios.FIONREAD, bytes(4))
                remaining = struct.unpack("I", size)[0]
            while remaining and (chunk := _read(fd, remaining)):
                sys.stdout.buffer.write(_event(**{stream: chunk}))
                remaining -= len(chunk)


def _main():
    requests = bytearray()
    while b"\n" not in requests:
        data = os.read(0, _CHUNK)
        if not data:
            return
        requests.extend(data)
    line, _, requests = requests.partition(b"\n")
    launch = json.loads(line)
    if launch.get("handles"):
        handles = _handles(launch["handles"], bytes.fromhex(launch["token"]))
    else:
        handles = {fd: fd for fd in _files(launch.get("files", []), requests)}
    scratch = launch.get("output_dir")
    if scratch is None:
        status = _run(launch, handles, requests)
    else:
        os.mkdir(scratch, mode=0o700)
        try:
            directory = os.open(scratch, os.O_DIRECTORY | os.O_NOFOLLOW)
            status = _run(launch, handles, requests)
            if status == 0:
                limit = min(_LIMIT, launch.get("output_limit", _LIMIT))
                for name, data in read_outputs(directory, limit):
                    sys.stdout.buffer.write(_event(path=name, data=data))
        finally:
            shutil.rmtree(scratch, ignore_errors=True)
    if launch.get("handles"):
        offsets = [os.lseek(fd, 0, os.SEEK_CUR) for fd in handles.values()]
        sys.stdout.buffer.write(_event(offsets=offsets))
    sys.stdout.buffer.write(_event(exit=status))


def _run(launch, handles, requests):
    master = None
    io = subprocess.PIPE
    env = None
    if launch.get("pty"):
        master, io = os.openpty()
        _resize(master, launch["pty"])
        env = {**os.environ, **launch.get("terminal_settings", {})}
    proc = subprocess.Popen(
        launch["argv"],
        executable=launch.get("executable"),
        cwd=launch["cwd"],
        env=env,
        stdin=handles.get(0, io),
        stdout=handles.get(1, io),
        stderr=handles.get(2, io),
        start_new_session=True,
        pass_fds=tuple(fd for fd in handles if fd >= 3),
        preexec_fn=(  # noqa: PLW1509 - standalone, single-threaded worker
            (lambda: fcntl.ioctl(0, termios.TIOCSCTTY, 0))
            if master is not None
            else None
        ),
    )
    try:
        if master is not None:
            os.close(io)
        _relay(proc, master, requests)
    finally:
        if proc.returncode is None:
            _signal(proc, signal.SIGKILL)
            proc.wait()
    return proc.returncode


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(1))
    signal.signal(signal.SIGHUP, lambda *_: sys.exit(1))
    try:
        _main()
    except BrokenPipeError:
        sys.exit(1)
    except Exception as exc:  # noqa: BLE001 - report any launch failure over the protocol
        sys.stdout.buffer.write(_event(error=str(exc)))
        sys.exit(1)
