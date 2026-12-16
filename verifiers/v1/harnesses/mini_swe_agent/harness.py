from math import ceil
from typing import Literal

from verifiers.v1.configs.harness import PinnedVersion
from verifiers.v1.harness import ExecutionEnv, Harness
from verifiers.v1.harnesses.utils.launch import (
    SyscallProxyConfig,
    stage_supervisor,
    stage_tool_program,
)
from verifiers.v1.harnesses.utils.remote_shell import WorkspaceShellTools
from verifiers.v1.runtimes import ProgramResult, Runtime
from verifiers.v1.runtimes.execution import ExecutionConnection
from verifiers.v1.runtimes.oom import confined_agent_command
from verifiers.v1.trace import Trace

REPEATED_FORMAT_ERROR_EXIT_CODE = 98


class MiniSWEAgentHarnessConfig(SyscallProxyConfig):
    dialect: Literal["chat_completions"] = "chat_completions"
    version: PinnedVersion = "2.4.6"
    """mini-swe-agent release used by the harness image."""


class MiniSWEAgentHarness(Harness[MiniSWEAgentHarnessConfig]):
    HARNESS_TARGET = "mini-swe-agent"
    SUPPORTS_MEMORY_RESTORE = True
    SUPPORTS_TOOL_INTERCEPTION = True

    @property
    def needs_workspace_fs(self) -> bool:
        return bool(self.config.process_proxy)

    async def setup_worker(self, connection: ExecutionConnection) -> None:
        if self.config.process_proxy:
            await connection.register_process_worker()

    def remote_tools(self, connection: ExecutionConnection) -> WorkspaceShellTools:
        tools = WorkspaceShellTools(
            connection.runtime,
            "mini_swe_agent",
            timeout=float(ceil(self.config.tool_timeout)),
        )
        if self.config.process_proxy:
            tools.native_tools = frozenset()
        return tools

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
            prompt=prompt,
            model=env.ctx.model,
            base_url=env.endpoint,
            timeout=ceil(self.config.tool_timeout),
            format_exit_code=REPEATED_FORMAT_ERROR_EXIT_CODE,
        )
        if self.config.process_proxy:
            program = await stage_supervisor(env, program)
        process_env = {
            **self.config.resolved_env,
            "MSWEA_CONFIGURED": "true",
            "MSWEA_SILENT_STARTUP": "true",
        }
        return await env.harness.run(
            confined_agent_command(program), process_env, program=env.program
        )
