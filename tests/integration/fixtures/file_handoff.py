"""Run native child processes with files opened on the harness FUSE mount."""

import os
import subprocess
import tempfile
import time
from pathlib import Path


def main():
    path = Path("target")
    path.write_bytes(b"abcdef")
    with (
        path.open("r+b", buffering=0) as target,
        Path("out").open("wb") as out,
        Path("log").open("ab") as log,
        tempfile.TemporaryFile(dir="/tmp") as private,
    ):
        path.rename("original")
        path.write_bytes(b"decoy")
        target.seek(2)
        with Path("log").open("ab") as other:
            other.write(b"first:")
        result = subprocess.run(
            [
                "python3",
                "-c",
                """
import fcntl, os, sys
fd, private = map(int, sys.argv[1:])
assert not os.path.exists(f'/proc/self/fd/{private}')
assert os.path.samefile(f'/proc/self/fd/{fd}', 'original')
os.write(1, os.read(0, 2))
os.write(fd, b'XY')
fcntl.fcntl(fd, fcntl.F_SETFL, fcntl.fcntl(fd, fcntl.F_GETFL) | os.O_APPEND)
os.write(2, b'last')
""",
                str(target.fileno()),
                str(private.fileno()),
            ],
            pass_fds=(target.fileno(), private.fileno()),
            stdin=target,
            stdout=out,
            stderr=log,
            timeout=30,
            check=False,
        )
        assert result.returncode == 0, (result.returncode, Path("log").read_bytes())
        assert target.tell() == 6 and out.tell() == 2 and log.tell() == 10
        assert os.pread(target.fileno(), 6, 0) == b"abcdXY"
        os.pwrite(target.fileno(), b"Z", 0)
        assert os.pread(target.fileno(), 6, 0) == b"ZbcdXY"
    assert path.read_bytes() == b"decoy"
    assert Path("out").read_bytes() == b"cd"
    assert Path("log").read_bytes() == b"first:last"
    # A cancelled command must leave its already visible writes in place and
    # lose the ability to write anything further, even after the parent closes.
    with (
        Path("progress").open("wb") as progress,
        subprocess.Popen(
            ["sh", "-c", "printf started; sleep 5; printf late"], stdout=progress
        ) as child,
    ):
        deadline = time.monotonic() + 20
        while os.fstat(progress.fileno()).st_size == 0:
            assert time.monotonic() < deadline and child.poll() is None
            time.sleep(0.1)
        child.terminate()
        assert child.wait(timeout=10) != 0
    time.sleep(5)
    assert Path("progress").read_bytes() == b"started"


if __name__ == "__main__":
    main()
else:
    import verifiers.v1 as vf
    from verifiers.v1.harnesses.utils.launch import stage_supervisor
    from verifiers.v1.runtimes.runtime import python_program, stage_program

    __all__ = ["FileHandoffHarness"]

    class FileHandoffHarness(vf.Harness):
        NEEDS_WORKSPACE_FS = True

        async def launch(self, env):
            command = await stage_program(
                env.harness, python_program(Path(__file__)), {}
            )
            return await env.harness.run(
                await stage_supervisor(env, command), {}, program=env.program
            )
