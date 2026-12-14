from math import ceil
from pathlib import Path
from typing import Literal

from verifiers.v1.configs.harness import HarnessConfig, PinnedVersion
from verifiers.v1.harness import ExecutionEnv, Harness
from verifiers.v1.harnesses.utils.launch import stage_tool_program
from verifiers.v1.harnesses.utils.remote_shell import WorkspaceShellTools
from verifiers.v1.runtimes import ProgramResult, Runtime
from verifiers.v1.runtimes.base import current_program
from verifiers.v1.runtimes.execution import ExecutionConnection
from verifiers.v1.trace import Trace

REPEATED_FORMAT_ERROR_EXIT_CODE = 98
PROGRAM_SOURCE = Path(__file__).with_name("program.py").read_text()


class MiniSWEAgentHarnessConfig(HarnessConfig):
    dialect: Literal["chat_completions"] = "chat_completions"
    version: PinnedVersion = "2.4.6"
    """mini-swe-agent release used by the harness image."""


class MiniSWEAgentHarness(Harness[MiniSWEAgentHarnessConfig]):
    HARNESS_TARGET = "mini-swe-agent"
    SUPPORTS_MEMORY_RESTORE = True
    SUPPORTS_TOOL_INTERCEPTION = True

    def remote_tools(self, connection: ExecutionConnection) -> WorkspaceShellTools:
        return WorkspaceShellTools(
            connection.runtime,
            "mini_swe_agent",
            timeout=float(ceil(self.config.tool_timeout)),
        )

    async def _check_result(
        self, trace: Trace, runtime: Runtime, result: ProgramResult
    ) -> None:
        if result.exit_code == REPEATED_FORMAT_ERROR_EXIT_CODE:
            trace.stop("format_violation")
            return
        await super()._check_result(trace, runtime, result)

    async def launch(self, env: ExecutionEnv) -> ProgramResult:
        if self.config.disabled_tools:
            raise ValueError("mini-swe-agent does not support disabling tools")
        _, prompt = self.resolve_text_prompt(env.data)
        if prompt is None:
            raise ValueError("mini-swe-agent requires a task prompt")
        program = await stage_tool_program(
            env,
            self.HARNESS_TARGET,
            PROGRAM_SOURCE,
            prompt=prompt,
            model=env.ctx.model,
            base_url=env.endpoint,
            timeout=ceil(self.config.tool_timeout),
            format_exit_code=REPEATED_FORMAT_ERROR_EXIT_CODE,
        )
        process_env = {
            **self.config.resolved_env,
            "MSWEA_CONFIGURED": "true",
            "MSWEA_SILENT_STARTUP": "true",
        }
        return await env.harness.run(
            program, process_env, program=current_program.get()
        )
