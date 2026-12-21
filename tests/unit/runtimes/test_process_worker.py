"""Drive the standalone workspace worker through its real stdio protocol."""

import asyncio
import base64
import json
import os
import select
import signal
import socket
import struct
import sys

import pytest

from verifiers.v1.runtimes import worker_install

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="Linux process worker")


@pytest.fixture
async def worker():
    proc = await asyncio.create_subprocess_exec(
        worker_install.local_worker(),
        "exec",
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        limit=128 * 1024,
    )
    try:
        yield proc
    finally:
        if proc.returncode is None:
            assert proc.stdin is not None
            proc.stdin.close()
            await asyncio.wait_for(proc.communicate(), 5)


async def _send(worker, **message):
    worker.stdin.write(json.dumps(message).encode() + b"\n")
    await asyncio.wait_for(worker.stdin.drain(), 5)


async def _launch(worker, cwd, code, **options):
    await _send(
        worker,
        argv=[sys.executable, "-I", "-S", "-u", "-c", code],
        cwd=str(cwd),
        **options,
    )


async def _next(worker):
    line = await asyncio.wait_for(worker.stdout.readline(), 5)
    assert line, await worker.stderr.read()
    return json.loads(line)


async def _finish(worker, status=0):
    events = []
    while "exit" not in (event := await _next(worker)):
        assert "error" not in event, event
        events.append(event)
    assert event == {"exit": status}
    assert await asyncio.wait_for(worker.wait(), 5) == 0
    assert not await worker.stdout.read()
    assert not await worker.stderr.read()
    return events


async def test_inherit_files_and_stream_binary_stdin(worker, tmp_path):
    await _launch(
        worker,
        tmp_path,
        """
import fcntl, os, sys
assert (fcntl.fcntl(3, fcntl.F_GETFL) & os.O_ACCMODE) == os.O_RDONLY
assert os.read(8, 6) == b'header'
os.write(2, os.read(3, 88))
os.write(1, sys.stdin.buffer.read())
sys.exit(7)
""",
        files=[
            {"fd": fd, "size": 8, "offset": offset} for fd, offset in [(8, 0), (3, 6)]
        ],
    )
    worker.stdin.write(b"header\n\x00second\xff\x00")
    assert base64.b64decode((await _next(worker))["stderr"]) == b"\xff\x00"
    await _send(worker, stdin="AP8=")
    await _send(worker, eof=True)
    assert await _finish(worker, 7) == [{"stdout": "AP8="}]


async def test_live_files_share_offsets_and_keep_access_modes(worker, tmp_path):
    token = os.urandom(32)
    await _launch(
        worker,
        tmp_path,
        """
import os
os.write(1, os.read(3, 2))
os.write(4, os.read(0, 2))
os.write(2, b'!')
""",
        handles=[
            {"fd": fd, "offset": offset, "flags": flags}
            for fd, offset, flags in [
                (0, 1, os.O_RDONLY),
                (1, 2, os.O_RDWR),
                (3, 1, os.O_RDONLY),
                (4, 2, os.O_RDWR),
            ]
        ],
        token=token.hex(),
    )
    assert await _next(worker) == {"handoff": True}
    src = tmp_path / "src"
    src.write_bytes(b"0123456")
    dst = tmp_path / "dst"
    dst.write_bytes(b"abcdefgh")
    with (
        socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as sock,
        src.open("rb") as reader,
        dst.open("r+b") as writer,
    ):
        sock.connect(b"\0vf-" + token[:16].hex().encode())
        for fd, file in zip(
            [0, 1, 3, 4], [reader, writer, reader, writer], strict=True
        ):
            socket.send_fds(sock, [token[16:] + struct.pack("!I", fd)], [file.fileno()])
    assert await _finish(worker) == [{"stderr": "IQ=="}, {"offsets": [5, 6, 5, 6]}]
    assert dst.read_bytes() == b"ab1234gh"


@pytest.mark.parametrize("mismatch", ["token", "target", "access"])
async def test_invalid_handoff_never_launches_command(worker, tmp_path, mismatch):
    token = os.urandom(32)
    await _launch(
        worker,
        tmp_path,
        "open('ran', 'wb')",
        token=token.hex(),
        handles=[{"fd": 3, "offset": 0, "flags": os.O_RDONLY}],
    )
    assert await _next(worker) == {"handoff": True}
    with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as sock:
        sock.connect(b"\0vf-" + token[:16].hex().encode())
        proof = bytes(16) if mismatch == "token" else token[16:]
        target = 4 if mismatch == "target" else 3
        path = tmp_path / "input"
        path.touch()
        with path.open("wb" if mismatch == "access" else "rb") as file:
            socket.send_fds(sock, [proof + struct.pack("!I", target)], [file.fileno()])
    assert "descriptor" in (await _next(worker))["error"]
    assert await asyncio.wait_for(worker.wait(), 5) != 0
    assert not (tmp_path / "ran").exists()


async def test_bidirectional_backpressure(worker, tmp_path):
    await _launch(
        worker,
        tmp_path,
        """
import sys
sys.stdout.buffer.write(b'x' * 1048576)
assert sys.stdin.buffer.read() == b'y' * 1048576
""",
    )
    await _send(worker, stdin=base64.b64encode(b"y" * 1048576).decode())
    await _send(worker, eof=True)
    events = await _finish(worker)
    assert b"".join(base64.b64decode(e["stdout"]) for e in events) == b"x" * 1048576


async def test_cancel_buffered_at_stdin_limit(worker, tmp_path):
    await _send(worker, argv=["sleep", "15"], cwd=str(tmp_path))
    # Put the end of a full input queue and the signal in the same read.
    worker.stdin.write(b'{"stdin":"' + base64.b64encode(bytes(16 * 1024 * 1024)))
    worker.stdin.write(b'"}\n{"signal":15}\n')
    assert await _finish(worker, -signal.SIGTERM) == []


async def test_controlling_pty_resize_and_eof(worker, tmp_path):
    await _launch(
        worker,
        tmp_path,
        """
import os, sys
assert all(os.isatty(i) for i in (0, 1, 2))
assert os.tcgetpgrp(os.open('/dev/tty', os.O_RDONLY)) == os.getpgrp()
os.write(2, ('%d %d\\n' % os.get_terminal_size()).encode())
assert sys.stdin.buffer.read() == b'hello'
print(*os.get_terminal_size())
os.write(1, b'x' * 10000)
os._exit(0)
""",
        pty=[22, 80],
    )
    assert base64.b64decode((await _next(worker))["stdout"]) == b"80 22\r\n"
    await _send(worker, resize=[31, 101])
    await _send(worker, stdin=base64.b64encode(b"hello").decode())
    await _send(worker, eof=True)
    events = await _finish(worker)
    assert (
        b"".join(base64.b64decode(e["stdout"]) for e in events)
        == b"hello101 31\r\n" + b"x" * 10000
    )


async def test_only_regular_outputs_within_budget(worker, tmp_path):
    scratch = tmp_path / "scratch"
    await _launch(
        worker,
        tmp_path,
        """
import os
from pathlib import Path
scratch = Path('scratch')
assert scratch.stat().st_mode & 0o777 == 0o700
(scratch / 'ok').write_bytes(b'\\xff')
(scratch / 'nested').mkdir()
(scratch / 'nested' / 'no').touch()
(scratch / 'link').symlink_to('ok')
os.mkfifo(scratch / 'pipe')
""",
        output_dir=str(scratch),
        output_limit=1,
    )
    assert await _finish(worker) == [{"path": "ok", "data": "/w=="}]
    assert not scratch.exists()


async def test_excess_output_fails_instead_of_returning_partial_pages(worker, tmp_path):
    scratch = tmp_path / "scratch"
    await _launch(
        worker,
        tmp_path,
        "open('scratch/page', 'wb').write(b'12')",
        output_dir=str(scratch),
        output_limit=1,
    )
    assert "exceeded limit" in (await _next(worker))["error"]
    assert await asyncio.wait_for(worker.wait(), 5) != 0
    assert not scratch.exists()


@pytest.mark.parametrize("failure", ["reserved", "existing", "missing"])
async def test_setup_failure(worker, tmp_path, failure):
    options = {
        "reserved": {"files": [{"fd": 1, "size": 0, "offset": 0}]},
        "existing": {"output_dir": str(tmp_path)},
        "missing": {},
    }
    await _send(
        worker,
        argv=["/missing"] if failure == "missing" else ["true"],
        cwd=str(tmp_path),
        **options[failure],
    )
    assert (await _next(worker))["error"]
    assert await asyncio.wait_for(worker.wait(), 5) != 0
    assert not await worker.stdout.read()


async def test_detached_service_does_not_hold_worker_open(worker, tmp_path):
    await _launch(
        worker,
        tmp_path,
        "import subprocess; print(subprocess.Popen(['sleep', '15'], start_new_session=True).pid, end='')",
    )
    pid = int(base64.b64decode((await _next(worker))["stdout"]))
    fd = os.pidfd_open(pid)
    try:
        assert await _finish(worker) == []
        assert not select.select([fd], [], [], 0)[0]
    finally:
        signal.pidfd_send_signal(fd, signal.SIGKILL)
        os.close(fd)


@pytest.mark.parametrize("sig", [15, 9, None])
async def test_cancel_includes_children(worker, tmp_path, sig):
    await _launch(
        worker,
        tmp_path,
        """
import os, time
pid = os.fork()
if pid:
    print(pid, end='')
time.sleep(15)
""",
    )
    pid = int(base64.b64decode((await _next(worker))["stdout"]))
    fd = os.pidfd_open(pid)
    try:
        if sig is None:
            worker.stdin.close()
            await asyncio.wait_for(worker.wait(), 5)
        else:
            await _send(worker, signal=sig)
            assert await _finish(worker, -sig) == []
        assert select.select([fd], [], [], 2)[0]
    finally:
        os.close(fd)
