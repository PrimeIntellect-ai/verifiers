"""parallel: one rollout whose harness sends `n` chat programs at the model at once,
so their requests overlap on one trace. With `same_prompt`, every copy sends the task
prompt; otherwise copy `i` appends its index, so the copies diverge after the system
prompt."""

import asyncio

from pydantic import PositiveInt

import verifiers.v1 as vf
from verifiers.v1.configs.harness import HarnessConfig
from verifiers.v1.harness import ExecutionEnv, Harness
from verifiers.v1.harnesses.utils.launch import (
    launch_chat_program,
)
from verifiers.v1.runtimes import ProgramResult

__all__ = ["ParallelHarness", "ParallelTaskset"]


class ParallelHarnessConfig(HarnessConfig):
    n: PositiveInt = 4
    same_prompt: bool = True


class ParallelHarness(Harness[ParallelHarnessConfig]):
    APPENDS_SYSTEM_PROMPT = True
    EXECUTES_CODE = False

    async def launch(self, env: ExecutionEnv) -> ProgramResult:
        system_prompt, prompt = self.resolve_prompt(env.data)

        def copy_prompt(i: int) -> str:
            return prompt if self.config.same_prompt else f"{prompt} ({i})"

        results = await asyncio.gather(
            *(
                launch_chat_program(
                    self.config,
                    env,
                    system_prompt,
                    copy_prompt(i),
                )
                for i in range(self.config.n)
            )
        )
        return next((r for r in results if r.exit_code != 0), results[0])


class ParallelTask(vf.Task):
    @vf.reward(weight=1.0)
    async def answered(self, trace: vf.Trace) -> float:
        return float(trace.num_turns >= 1)


class ParallelTaskset(vf.Taskset[ParallelTask, vf.TasksetConfig]):
    def load(self) -> list[ParallelTask]:
        return [
            ParallelTask(
                vf.TaskData(idx=0, system_prompt="Be brief.", prompt="Reply with OK.")
            )
        ]
