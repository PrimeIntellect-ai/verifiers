"""One native tool subprocess, relayed over the registered execution worker."""

import asyncio
import base64
import contextlib
import errno
import fcntl
import json
import os
import re
import signal
import stat
import struct
import sys
import tempfile
import termios
import tty
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from pathlib import Path

import httpx

from verifiers.v1.harnesses.utils.execution_bridge import Bridge
from verifiers.v1.runtimes.session_client import SessionClient

_STDIN_WINDOW = 16 * 1024 * 1024


def _read_outputs(directory: int) -> dict[str, bytes]:
    remaining = 16 * 1024 * 1024
    outputs = {}
    with os.scandir(directory) as entries:
        for index, entry in enumerate(entries):
            if index >= 128:
                raise ValueError("too many workspace output files")
            if not entry.is_file(follow_symlinks=False):
                continue
            flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
            fd = os.open(entry.name, flags, dir_fd=directory)
            with os.fdopen(fd, "rb") as file:
                if not stat.S_ISREG(os.fstat(fd).st_mode):
                    continue
                data = file.read(remaining + 1)
            remaining -= len(data)
            if remaining < 0:
                raise ValueError("workspace output files exceeded limit")
            outputs[entry.name] = data
    return outputs


def workspace_file(fd: int, root: Path) -> dict:
    """Non-FUSE fallback for stdin and explicitly referenced read-only inputs."""
    path = Path(os.readlink(f"/proc/self/fd/{fd}"))
    info = os.fstat(fd)
    flags = fcntl.fcntl(fd, fcntl.F_GETFL)
    access = flags & os.O_ACCMODE
    if (
        not path.is_relative_to(root)
        or not stat.S_ISREG(info.st_mode)
        or flags & os.O_PATH
        # A readable temporary file can supply stdin. Its snapshot is still
        # read-only; don't silently downgrade writable descriptors in argv.
        or (access != os.O_RDONLY and not (fd == 0 and access == os.O_RDWR))
    ):
        raise ValueError("expected a read-only workspace file")
    return {"fd": fd, "size": info.st_size, "offset": os.lseek(fd, 0, os.SEEK_CUR)}


def _workspace_files(root: Path, argv: list[str], *, stdin_file: bool = False) -> dict:
    referenced = {
        int(match[1])
        for arg in argv
        if (match := re.fullmatch(r"/(?:proc/self|dev)/fd/(\d+)", arg))
        and int(match[1]) >= 3
    }
    # Docker shares a volume, without a workspace filesystem worker. Never
    # retry a failed FUSE handoff by copying or reopening the file.
    mountpoint = re.sub(rb"[ \t\n\\]", lambda m: b"\\%03o" % m[0][0], os.fsencode(root))
    device = next(
        (
            os.makedev(*map(int, line.split()[2].split(b":")))
            for line in Path("/proc/self/mountinfo").read_bytes().splitlines()
            if b" - fuse" in line and line.split()[4] == mountpoint
        ),
        None,
    )
    if device is None:
        # Inherited control input and private harness files must stay local.
        if stdin_file and Path(os.readlink("/proc/self/fd/0")).is_relative_to(root):
            referenced.add(0)
        return {"files": [workspace_file(fd, root) for fd in referenced]}
    # Only examine files inherited across exec. The relay's own descriptors
    # (session, zipapp, event loop) are close-on-exec.
    handles = []
    for fd in map(int, os.listdir("/proc/self/fd")):
        try:
            if (fd == 0 and not stdin_file) or not os.get_inheritable(fd):
                continue
        except OSError:  # listdir's own descriptor has already closed.
            continue
        info = os.fstat(fd)
        if info.st_dev != device or not stat.S_ISREG(info.st_mode):
            continue
        flags = fcntl.fcntl(fd, fcntl.F_GETFL)
        if flags & os.O_PATH:
            raise ValueError("cannot pass a path-only descriptor")
        handles.append(
            {"fd": fd, "offset": os.lseek(fd, 0, os.SEEK_CUR), "flags": flags}
        )
        referenced.discard(fd)
    if referenced:
        raise ValueError("expected an inherited workspace descriptor")
    return {"handles": handles, "token": os.urandom(32).hex()} if handles else {}


def _handoff(handles: list[dict], token: str) -> None:
    for item in handles:
        fd = item["fd"]
        # _IOW('V', 1, char[36]) on the original FUSE descriptor. No file
        # contents, workspace handle IDs or private paths enter /execution.
        fcntl.ioctl(fd, 0x40245601, bytes.fromhex(token) + struct.pack("!I", fd))


async def _launch(bridge: Bridge, launch: dict, stdin: bool) -> None:
    # Copy the open file, not its pathname: a workspace rename or unlink must
    # not substitute another PDF after the harness has approved the read.
    files = launch.get("files", [])
    if sum(f["size"] for f in files) > 64 * 1024 * 1024:
        raise ValueError("workspace input files exceeded limit")
    data = json.dumps(launch).encode() + b"\n"
    for item in files:
        offset = 0
        while offset < item["size"]:
            size = min(256 * 1024, item["size"] - offset)
            chunk = await asyncio.to_thread(os.pread, item["fd"], size, offset)
            if not chunk:
                raise ValueError("workspace file truncated during transfer")
            await bridge.write(data + chunk)
            data = b""
            offset += len(chunk)
    if not stdin:
        data += b'{"eof":true}\n'
    if data:
        await bridge.write(data)


async def _events(bridge: Bridge) -> AsyncIterator[dict]:
    buf = bytearray()
    async for chunk in bridge.chunks("stdout"):
        buf.extend(chunk)
        while (end := buf.find(b"\n")) >= 0:
            yield json.loads(buf[:end])
            del buf[: end + 1]
        if len(buf) > 24 * 1024 * 1024:
            raise ValueError("oversized workspace event")
    if buf:
        raise ValueError("incomplete workspace event")


async def _input(bridge: Bridge, drained: asyncio.Event) -> None:
    loop = asyncio.get_running_loop()
    ready = asyncio.Event()
    remaining = _STDIN_WINDOW
    while True:
        ready.clear()
        loop.add_reader(0, ready.set)
        try:
            await ready.wait()
        finally:
            # Cancel queued callbacks before consuming the bytes. A stale
            # wakeup would block the whole relay on a second read.
            loop.remove_reader(0)
        data = os.read(0, min(65536, remaining))
        if not data:
            await bridge.write(b'{"eof":true}\n')
            return
        await bridge.write(b'{"stdin":"' + base64.b64encode(data) + b'"}\n')
        remaining -= len(data)
        if not remaining:
            # Backpressure the producer, not the shared control channel. A
            # resize can still pass while the command is not reading stdin.
            await bridge.write(b'{"drain":true}\n')
            await drained.wait()
            drained.clear()
            remaining = _STDIN_WINDOW


async def _resize(bridge: Bridge, changed: asyncio.Event, fd: int) -> None:
    while True:
        await changed.wait()
        changed.clear()
        size = os.get_terminal_size(fd)
        await bridge.write(
            json.dumps({"resize": [size.lines, size.columns]}).encode() + b"\n"
        )


async def run_with_output_prefix(
    client: SessionClient, root: Path, argv: list[str], prefix: str
) -> tuple[int, dict[str, bytes]]:
    """Append a shared output prefix instead of exposing a private destination."""
    if Path(prefix).name != prefix or prefix in ("", ".."):
        raise ValueError("expected an output basename")
    try:
        directory = tempfile.TemporaryDirectory(dir=root, prefix=".vf-output-")
    except OSError as exc:
        if exc.errno not in (errno.EACCES, errno.EROFS):
            raise
        # A read-only workdir can still render via the bounded return stream.
        scratch = f"/tmp/vf-{uuid.uuid4().hex}"
        return await run_process(
            client,
            {
                "argv": [*argv, f"{scratch}/{prefix}"],
                "cwd": os.getcwd(),
                "output_dir": scratch,
            },
            root=root,
        )
    with directory as scratch:
        status, _ = await run_process(
            client,
            {"argv": [*argv, f"{scratch}/{prefix}"], "cwd": os.getcwd()},
            root=root,
        )
        if status:
            return status, {}
        fd = os.open(scratch, os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            return status, _read_outputs(fd)
        finally:
            os.close(fd)


async def run_process(
    client: SessionClient, launch: dict, *, root: Path, stdin: bool = False
) -> tuple[int, dict[str, bytes]]:
    """The caller, never the worker, decides where to materialize returned files."""
    stdin_file = stdin and stat.S_ISREG(os.fstat(0).st_mode)
    launch = {**launch, **_workspace_files(root, launch["argv"], stdin_file=stdin_file)}
    handles = launch.get("handles", [])
    cursors = handles or [item for item in launch.get("files", []) if item["fd"] == 0]
    token = launch.get("token")
    bridge = Bridge(client, "raw", {})
    loop = asyncio.get_running_loop()
    files: dict[str, bytes] = {}
    remaining = 16 * 1024 * 1024
    status = None
    changed = asyncio.Event()
    drained = asyncio.Event()
    pty_fds = [stdin and os.isatty(0), os.isatty(1), os.isatty(2)]
    terminal = pty_fds.index(True) if any(pty_fds) else None
    echo = None
    original = None
    try:
        if terminal is not None:
            size = os.get_terminal_size(terminal)
            launch["pty"] = [size.lines, size.columns]
            launch["pty_fds"] = pty_fds
            loop.add_signal_handler(signal.SIGWINCH, changed.set)
            # Only the workspace PTY should echo, translate CR/LF or apply the
            # canonical line limit. Do not flush already queued keystrokes.
            original = termios.tcgetattr(terminal)
            if terminal == 0:
                tty.setraw(0, termios.TCSANOW)
                if not any(pty_fds[1:]):
                    fd = os.open("/proc/self/fd/0", os.O_WRONLY | os.O_NOCTTY)
                    echo = os.fdopen(fd, "wb", buffering=0)
            else:
                attrs = original.copy()
                attrs[1] &= ~termios.OPOST
                termios.tcsetattr(terminal, termios.TCSANOW, attrs)
        await bridge.rpc("open", worker="process")
        async with asyncio.TaskGroup() as tasks:
            # Native timeouts can SIGKILL this proxy. Establish the lifetime
            # stream before starting anything that can outlive the proxy.
            connected = asyncio.Event()
            tasks.create_task(bridge.stderr(connected))
            await connected.wait()
            stream_stdin = stdin and not stdin_file
            await _launch(
                bridge, launch, stream_stdin or any(f["fd"] == 0 for f in cursors)
            )
            sources = []
            if stream_stdin:
                sources.append(tasks.create_task(_input(bridge, drained)))
            if terminal is not None:
                sources.append(tasks.create_task(_resize(bridge, changed, terminal)))
            async for event in _events(bridge):
                if "handoff" in event and token:
                    await asyncio.to_thread(_handoff, handles, token)
                    token = None
                elif "drained" in event:
                    drained.set()
                elif "offsets" in event:
                    # FUSE and snapshots use positional I/O. Advance the shared
                    # cursor on return unless it moved independently.
                    for item, offset in zip(cursors, event["offsets"], strict=True):
                        fd = item["fd"]
                        if os.lseek(fd, 0, os.SEEK_CUR) == item["offset"]:
                            os.lseek(fd, offset, os.SEEK_SET)
                elif "exit" in event:
                    status = int(event["exit"])
                elif "error" in event:
                    print(event["error"], file=sys.stderr)
                    status = 127
                elif "path" in event:
                    data = base64.b64decode(event["data"], validate=True)
                    remaining -= len(data)
                    if remaining < 0 or len(files) >= 128:
                        raise ValueError("workspace output files exceeded limit")
                    files[os.fsdecode(event["path"].encode("latin1"))] = data
                elif "tty" in event and echo is not None:
                    data = base64.b64decode(event["tty"], validate=True)
                    await asyncio.to_thread(echo.write, data)
                else:
                    name = "stdout" if "stdout" in event else "stderr"
                    stream = sys.stdout if name == "stdout" else sys.stderr
                    data = base64.b64decode(event[name], validate=True)
                    await asyncio.to_thread(stream.buffer.write, data)
            for source in sources:
                source.cancel()
        if status is None:
            raise RuntimeError("workspace exited without reporting status")
        return status, files
    finally:
        if echo is not None:
            echo.close()
        if terminal is not None and original is not None:
            loop.remove_signal_handler(signal.SIGWINCH)
            with contextlib.suppress(termios.error):  # master already closed
                termios.tcsetattr(terminal, termios.TCSANOW, original)
        with contextlib.suppress(httpx.HTTPError, TimeoutError):
            await asyncio.wait_for(bridge.rpc("release"), 5)


async def relay_exec(client: SessionClient, root: Path, args: list[str]) -> int:
    metadata, executable, *argv = args
    control, settings = json.loads(metadata)
    # Don't consume ACP frames on inherited stdin. Dedicated regular files
    # need a workspace descriptor, not a pollable stream like a pipe or PTY.
    stdin = False
    if sys.stdin is not None:
        source = os.fstat(0)
        stdin = control != [source.st_dev, source.st_ino] and (
            stat.S_ISREG(source.st_mode)
            or stat.S_ISFIFO(source.st_mode)
            or stat.S_ISSOCK(source.st_mode)
            or os.isatty(0)
        )
    status, _ = await run_process(
        client,
        {
            "executable": executable,
            "argv": argv,
            "cwd": os.getcwd(),
            "terminal_settings": settings,
        },
        root=root,
        stdin=stdin,
    )
    return status


def run_proxy(
    adapter: Callable[[SessionClient, Path, Path, list[str]], Awaitable[int]],
) -> None:
    async def main(url: str, secret: str, root: str, config: str) -> int:
        task = asyncio.current_task()
        assert task is not None
        for sig in (signal.SIGTERM, signal.SIGHUP):
            asyncio.get_running_loop().add_signal_handler(sig, task.cancel)
        async with SessionClient(url, secret) as client:
            return await adapter(client, Path(root), Path(config), sys.argv[2:])

    try:
        code = asyncio.run(main(**json.loads(Path(sys.argv[1]).read_bytes())))
    except asyncio.CancelledError:
        code = 143
    except Exception as error:  # noqa: BLE001 - never expose private proxy settings to the tool
        while isinstance(error, BaseExceptionGroup):
            error = error.exceptions[0]
        print("workspace execution unavailable:", type(error).__name__, file=sys.stderr)
        code = 125
    sys.exit(code if code >= 0 else 128 - code)


if __name__ == "__main__":

    async def execute(client, root, config, argv):
        if argv[0] == "--exec":
            return await relay_exec(client, root, argv[1:])
        status, _ = await run_process(
            client, {"argv": argv, "cwd": os.getcwd()}, root=root
        )
        return status

    run_proxy(execute)
