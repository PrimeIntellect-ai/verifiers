"""An ordinary subprocess with a live terminal during a paired VM snapshot."""

import asyncio
import json
import os
import signal
import subprocess
import sys
import termios
import tty
from pathlib import Path

from verifiers.v1.runtimes.session_client import SessionClient

SCRIPT = """
test -n "$VF_EXEC_ID"
stty -echo
stty size
n=0
while read -r line; do
    n=$((n + 1))
    echo "$n:$line"
    if [ "$n" = 2 ]; then exit 0; fi
    while [ "$(stty size)" = '24 80' ]; do sleep 0.1; done
    stty size
done
"""


async def next_line():
    # The test holds this request until a different owner restores both VMs.
    request = json.loads(Path(sys.argv[1]).read_bytes())
    async with SessionClient(request["url"], request["secret"]) as client:
        reply = await client.post(
            "v1/chat/completions",
            json={
                "model": request["model"],
                "messages": [{"role": "user", "content": "Next?"}],
            },
        )
        return reply.raise_for_status().json()["choices"][0]["message"]["content"]


def main():
    master, slave = os.openpty()
    tty.setraw(slave)
    termios.tcsetwinsize(slave, (24, 80))
    with (
        subprocess.Popen(
            ["sh", "-ec", SCRIPT], stdin=slave, stdout=slave, stderr=slave
        ) as child,
        os.fdopen(master, "rb", buffering=0) as output,
    ):
        os.close(slave)
        assert output.readline() == b"24 80\r\n"
        os.write(master, b"before\n")
        assert output.readline() == b"1:before\r\n"
        line = asyncio.run(next_line())
        termios.tcsetwinsize(master, (31, 101))
        child.send_signal(signal.SIGWINCH)
        assert output.readline() == b"31 101\r\n"
        os.write(master, (line + "\n").encode())
        assert output.readline() == b"2:after\r\n"
        assert child.wait(timeout=10) == 0


if __name__ == "__main__":
    main()
else:
    import verifiers.v1 as vf
    from verifiers.v1.harnesses.utils.launch import stage_supervisor
    from verifiers.v1.runtimes import session_client
    from verifiers.v1.runtimes.runtime import python_program, stage_program

    __all__ = ["PtyRestoreHarness"]

    class PtyRestoreHarness(vf.Harness):
        SUPPORTS_MEMORY_RESTORE = True

        async def setup_worker(self, connection):
            await connection.register_process_worker()

        async def launch(self, env):
            command = await stage_program(
                env.harness,
                python_program(Path(__file__), session_client),
                {"url": env.base_url, "secret": env.secret, "model": env.ctx.model},
            )
            return await env.harness.run(
                await stage_supervisor(env, command), {}, program=env.program
            )
