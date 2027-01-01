"""A scripted model answers one turn with a non-root workspace."""

import verifiers.v1 as vf
from verifiers.v1.runtimes import Runtime

__all__ = ["AgentUserHarnessTaskset"]

AGENT_USER = "vf-agent"


class AgentUserHarnessTask(vf.Task):
    async def setup(self, trace: vf.Trace, runtime: Runtime) -> None:
        setup = f"useradd -m {AGENT_USER} && chown -R {AGENT_USER} ."
        result = await runtime.run(["sh", "-c", setup], {})
        if result.exit_code != 0:
            raise RuntimeError(f"root setup failed: {result.stderr}")

    @vf.reward(weight=1.0)
    async def answered(self, trace: vf.Trace) -> float:
        return float(trace.num_turns >= 1)


class AgentUserHarnessTaskset(vf.Taskset[AgentUserHarnessTask, vf.TasksetConfig]):
    def load(self) -> list[AgentUserHarnessTask]:
        return [
            AgentUserHarnessTask(
                vf.TaskData(idx=0, prompt="Reply with OK.", agent_user=AGENT_USER)
            )
        ]
