"""interaction-restore: a multi-segment `Agent.interaction` task whose box holds a
memory-only `(nonce, counter)` FIFO server started only in `task.setup`, while the
host-side `Env.run` tracks each segment's reply and drives 3 sequential turns.

The task passes ONLY if:
- the sandbox's in-memory FIFO server survives the memory snapshot (same `nonce` and
  monotonic `counter` 1, 2, 3),
- completed segments replay from the saved trace without re-executing in the box,
- the checkpointed segment (mid-segment or idle between segments) continues cleanly
  without duplicating or skipping a tick, and
- host-side `trace.info` mutations are not duplicated by replay.
"""

import asyncio
import uuid

import verifiers.v1 as vf
from verifiers.v1.errors import SandboxError
from verifiers.v1.runtimes import Runtime

SEGMENTS = 3
FIFO = "tick.fifo"
LOG = "ticks.txt"
HOLD_SECONDS = 3
SERVER = (
    f"i=0; rm -f {FIFO}; mkfifo {FIFO}; "
    f'while :; do i=$((i+1)); printf "%s:%s\n" "$1" "$i" > {FIFO}; sleep 0.2; done'
)
STEP_COMMAND = f"timeout 20 cat {FIFO} >> {LOG}; tail -n 1 {LOG}"
SLOW_STEP_COMMAND = f"sleep {HOLD_SECONDS}; {STEP_COMMAND}"

# Optional test-controlled pause between segment 0 and segment 1, so an integration
# test can deterministically trigger an idle between-segments save.
_idle_gate: tuple[asyncio.Event, asyncio.Event] | None = None


def set_idle_gate(entered: asyncio.Event | None, release: asyncio.Event | None) -> None:
    global _idle_gate
    _idle_gate = (
        (entered, release) if entered is not None and release is not None else None
    )


class InteractionRestoreTask(vf.Task):
    async def setup(self, trace: vf.Trace, runtime: Runtime) -> None:
        nonce = uuid.uuid4().hex
        trace.info["nonce"] = nonce
        await runtime.run_background(
            ["sh", "-c", SERVER, "sh", nonce], {}, "server.log"
        )

    @vf.stop
    async def count_checks(self, trace: vf.Trace) -> bool:
        """A host write inside each segment, before each model call: a replay does not
        run it again, so a restore must bring its count back."""
        trace.info["stop_checks"] = trace.info.get("stop_checks", 0) + 1
        return False

    @vf.reward(weight=1.0)
    async def box_counter(self, trace: vf.Trace, runtime: Runtime) -> float:
        """The box recorded exactly nonce:1, nonce:2, nonce:3 — no duplicates, no skips."""
        nonce = trace.info.get("nonce")
        if not nonce:
            return 0.0
        expected = "\n".join(f"{nonce}:{i}" for i in range(1, SEGMENTS + 1))
        try:
            result = await runtime.run(["sh", "-c", f"cat {LOG}"], {})
        except (SandboxError, OSError):
            return 0.0
        return float(result.stdout.strip() == expected)


class InteractionRestoreEnv(vf.SingleAgentEnv):
    """Drives 3 sequential segments over `agents.agent.interaction(task)` and checks
    each segment's reply against the box's setup nonce."""

    async def run(self, task, agents):
        seen: list[str] = []
        async with agents.agent.interaction(task) as interaction:
            nonce = interaction.trace.info["nonce"]
            segment = await interaction.turn()
            for step in range(1, SEGMENTS + 1):
                if segment.terminated:
                    break
                reply = segment.last_reply.strip()
                seen.append(reply)
                interaction.trace.info.setdefault("interaction_replies", []).append(
                    reply
                )
                if step == SEGMENTS:
                    break
                if step == 1 and _idle_gate is not None:
                    entered, release = _idle_gate
                    entered.set()
                    await release.wait()
                cmd = SLOW_STEP_COMMAND if step == 1 else STEP_COMMAND
                segment = await interaction.turn(
                    f"Prior tick was {reply}. Now run `{cmd}` for step {step + 1} "
                    "and reply with its exact output."
                )
        expected = [f"{nonce}:{i}" for i in range(1, SEGMENTS + 1)]
        interaction.trace.record_metric("host_ledger", float(seen == expected))


class InteractionRestoreTaskset(vf.Taskset[InteractionRestoreTask, vf.TasksetConfig]):
    def load(self) -> list[InteractionRestoreTask]:
        return [
            InteractionRestoreTask(
                vf.TaskData(
                    idx=0,
                    prompt=f"Run `{STEP_COMMAND}` for step 1 and reply with its exact output.",
                )
            )
        ]


__all__ = ["InteractionRestoreEnv", "InteractionRestoreTaskset"]
