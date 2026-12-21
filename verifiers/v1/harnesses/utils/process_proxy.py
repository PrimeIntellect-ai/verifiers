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
    """Non-FUSE fallback for tools that explicitly reference a read-only input."""
    path = Path(os.readlink(f"/proc/self/fd/{fd}"))
    info = os.fstat(fd)
    if (
        not path.is_relative_to(root)
        or not stat.S_ISREG(info.st_mode)
        or fcntl.fcntl(fd, fcntl.F_GETFL) & os.O_ACCMODE != os.O_RDONLY
    ):
        raise ValueError("expected a read-only workspace file")
    return {"fd": fd, "size": info.st_size, "offset": os.lseek(fd, 0, os.SEEK_CUR)}


def _workspace_files(root: Path, argv: list[str]) -> dict:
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
        return {"files": [workspace_file(fd, root) for fd in referenced]}
    # Only examine files inherited across exec. The relay's own descriptors
    # (session, zipapp, event loop) are close-on-exec.
    handles = []
    for fd in map(int, os.listdir("/proc/self/fd")):
        try:
            if not os.get_inheritable(fd):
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


async def _input(bridge: Bridge) -> None:
    loop = asyncio.get_running_loop()
    ready = asyncio.Event()
    while True:
        ready.clear()
        loop.add_reader(0, ready.set)
        try:
            await ready.wait()
        finally:
            # Cancel queued callbacks before consuming the bytes. A stale
            # wakeup would block the whole relay on a second read.
            loop.remove_reader(0)
        data = os.read(0, 65536)
        if not data:
            await bridge.write(b'{"eof":true}\n')
            return
        await bridge.write(b'{"stdin":"' + base64.b64encode(data) + b'"}\n')


async def _resize(bridge: Bridge, changed: asyncio.Event) -> None:
    while True:
        await changed.wait()
        changed.clear()
        size = os.get_terminal_size(0)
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
    launch = {**launch, **_workspace_files(root, launch["argv"])}
    handles = launch.get("handles", [])
    token = launch.get("token")
    bridge = Bridge(client, "raw", {})
    loop = asyncio.get_running_loop()
    files: dict[str, bytes] = {}
    remaining = 16 * 1024 * 1024
    status = None
    changed = asyncio.Event()
    original = None
    try:
        if stdin and os.isatty(0):
            size = os.get_terminal_size(0)
            launch["pty"] = [size.lines, size.columns]
            loop.add_signal_handler(signal.SIGWINCH, changed.set)
            # Only the workspace PTY should echo, translate CR/LF or apply the
            # canonical line limit. Do not flush already queued keystrokes.
            original = termios.tcgetattr(0)
            tty.setraw(0, termios.TCSANOW)
        await bridge.rpc("open", worker="process")
        async with asyncio.TaskGroup() as tasks:
            # Native timeouts can SIGKILL this proxy. Establish the lifetime
            # stream before starting anything that can outlive the proxy.
            connected = asyncio.Event()
            tasks.create_task(bridge.stderr(connected))
            await connected.wait()
            await _launch(bridge, launch, stdin)
            sources = []
            if stdin:
                sources.append(tasks.create_task(_input(bridge)))
            if launch.get("pty"):
                sources.append(tasks.create_task(_resize(bridge, changed)))
            async for event in _events(bridge):
                if "handoff" in event and token:
                    await asyncio.to_thread(_handoff, handles, token)
                    token = None
                elif "offsets" in event:
                    # FUSE uses positional I/O. Advance the parent's shared
                    # cursor on return unless it moved independently.
                    for item, offset in zip(handles, event["offsets"], strict=True):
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
        if original is not None:
            loop.remove_signal_handler(signal.SIGWINCH)
            with contextlib.suppress(termios.error):  # master already closed
                termios.tcsetattr(0, termios.TCSANOW, original)
        with contextlib.suppress(httpx.HTTPError, TimeoutError):
            await asyncio.wait_for(bridge.rpc("release"), 5)


async def relay_exec(client: SessionClient, root: Path, args: list[str]) -> int:
    metadata, executable, *argv = args
    control, settings = json.loads(metadata)
    # Don't consume ACP frames on inherited stdin. A dedicated pipe, socket
    # or PTY belongs to the tool. In particular /dev/null isn't pollable.
    stdin = False
    if sys.stdin is not None:
        source = os.fstat(0)
        stdin = control != [source.st_dev, source.st_ino] and (
            stat.S_ISFIFO(source.st_mode)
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
