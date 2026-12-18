"""The workspace holds a nonce in a process, so restoring files alone cannot pass.

Two shell calls copy it from a FIFO. The reward checks the live process and
the metric checks the file the agent wrote across those calls.
"""

import uuid

import verifiers.v1 as vf
from verifiers.v1.errors import SandboxError
from verifiers.v1.runtimes import Runtime

FIFO = "nonce.fifo"
STEP_ONE = "step1.txt"
DONE = "done.txt"
READ = f"timeout 10 cat {FIFO}"
# The nonce is the script's first argument: it lives in the process, not in a file. The
# sleep lets a reader see the end of one copy before the next write opens the FIFO.
SERVER = (
    f'rm -f {FIFO}; mkfifo {FIFO}; while :; do printf %s "$1" > {FIFO}; sleep 0.5; done'
)


class MemoryRestoreTask(vf.Task):
    async def setup(self, trace: vf.Trace, runtime: Runtime) -> None:
        nonce = uuid.uuid4().hex
        trace.info["nonce"] = nonce
        await runtime.run_background(
            ["sh", "-c", SERVER, "sh", nonce], {}, "server.log"
        )

    async def _read(self, runtime: Runtime, command: str) -> str:
        try:
            result = await runtime.run(["sh", "-c", command], {})
        except (SandboxError, OSError):
            return ""
        return result.stdout.strip()

    @vf.reward(weight=1.0)
    async def process_alive(self, trace: vf.Trace, runtime: Runtime) -> float:
        """The process `setup` started still runs and still holds the nonce."""
        return float(await self._read(runtime, READ) == trace.info["nonce"])

    @vf.metric
    async def copied(self, trace: vf.Trace, runtime: Runtime) -> float:
        """The agent's two commands left the nonce in the done file."""
        return float(await self._read(runtime, f"cat {DONE}") == trace.info["nonce"])


class MemoryRestoreTaskset(vf.Taskset[MemoryRestoreTask, vf.TasksetConfig]):
    def load(self) -> list[MemoryRestoreTask]:
        return [
            MemoryRestoreTask(
                vf.TaskData(
                    idx=0,
                    prompt=(
                        "Run these two shell commands in the working directory in "
                        "order. Make each command a separate tool call (never "
                        "combine them in one command or code block), and wait for "
                        "each tool result before running the next. Do not stop or "
                        "reply to the user until both commands have finished, then "
                        "reply with the single word: done. If you have no tool to "
                        "run shell commands, reply with the single word: done.\n"
                        f"1. `{READ} > {STEP_ONE}`\n"
                        f"2. `cp {STEP_ONE} {DONE}`\n"
                        "3. Reply with the single word: done."
                    ),
                )
            )
        ]


__all__ = ["MemoryRestoreTaskset"]
