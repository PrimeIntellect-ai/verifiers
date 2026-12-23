from math import ceil
from typing import ClassVar, Literal

from verifiers.v1.configs.harness import PinnedVersion
from verifiers.v1.harness import ExecutionEnv, Harness
from verifiers.v1.harnesses.utils.launch import (
    SyscallProxyConfig,
    stage_supervisor,
    stage_tool_program,
)
from verifiers.v1.runtimes import ProgramResult
from verifiers.v1.runtimes.execution import ExecutionConnection
from verifiers.v1.runtimes.oom import confined_agent_command

REPEATED_FORMAT_ERROR_EXIT_CODE = 98


class MiniSWEAgentHarnessConfig(SyscallProxyConfig):
    dialect: Literal["chat_completions"] = "chat_completions"
    version: PinnedVersion = "3.1.0"
    """mini-swe-agent release used by the harness image."""


class MiniSWEAgentHarness(Harness[MiniSWEAgentHarnessConfig]):
    HARNESS_TARGET = "mini-swe-agent"
    SUPPORTS_MEMORY_RESTORE = True
    SUPPORTS_TOOL_INTERCEPTION = True
    REQUIRES_SAMPLED_TOOLS = True
    _STOP_EXITS: ClassVar[dict[int, str]] = {
        **Harness._STOP_EXITS,
        REPEATED_FORMAT_ERROR_EXIT_CODE: "format_violation",
    }

    async def setup_worker(self, connection: ExecutionConnection) -> None:
        await connection.register_process_worker()

    async def launch(self, env: ExecutionEnv) -> ProgramResult:
        if self.config.disabled_tools:
            raise ValueError("mini-swe-agent does not support disabling tools")
        _, prompt = self.resolve_text_prompt(env.data)
        if prompt is None:
            raise ValueError("mini-swe-agent requires a task prompt")
        program = await stage_tool_program(
            env,
            self.HARNESS_TARGET,
            prompt=prompt,
            model=env.ctx.model,
            base_url=env.endpoint,
            timeout=ceil(self.config.tool_timeout),
            format_exit_code=REPEATED_FORMAT_ERROR_EXIT_CODE,
        )
        program = await stage_supervisor(env, program)
        process_env = {
            **self.config.resolved_env,
            "MSWEA_CONFIGURED": "true",
            "MSWEA_SILENT_STARTUP": "true",
        }
        return await env.harness.run(
            confined_agent_command(program), process_env, program=env.program
        )
