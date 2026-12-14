import asyncio
from math import ceil
from pathlib import Path
from typing import Literal

from verifiers.v1.configs.harness import HarnessConfig, PinnedVersion
from verifiers.v1.harness import ExecutionEnv, Harness
from verifiers.v1.harnesses.utils.launch import stage_program, stage_text
from verifiers.v1.harnesses.utils.remote_runtime import REMOTE_TOOL_CLIENT_SOURCE
from verifiers.v1.harnesses.utils.remote_shell import WorkspaceShellTools
from verifiers.v1.runtimes import ProgramResult, Runtime
from verifiers.v1.runtimes.base import current_program
from verifiers.v1.task import TaskData
from verifiers.v1.trace import Trace

REPEATED_FORMAT_ERROR_EXIT_CODE = 98
PROGRAM_SOURCE = (
    (Path(__file__).resolve().parent / "program.py")
    .read_text()
    .replace("{repeated_format_error_exit_code}", str(REPEATED_FORMAT_ERROR_EXIT_CODE))
)


class MiniSWEAgentHarnessConfig(HarnessConfig):
    dialect: Literal["chat_completions"] = "chat_completions"
    version: PinnedVersion = "2.4.6"
    """mini-swe-agent release used by the harness image."""


class MiniSWEAgentHarness(Harness[MiniSWEAgentHarnessConfig]):
    HARNESS_TARGET = "mini-swe-agent"
    SUPPORTS_MEMORY_RESTORE = True
    SUPPORTS_TOOL_INTERCEPTION = True

    async def remote_tools(self, runtime: Runtime, data: TaskData):
        return WorkspaceShellTools(
            runtime,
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
        source = PROGRAM_SOURCE.replace(
            "# REMOTE_TOOL_CLIENT", REMOTE_TOOL_CLIENT_SOURCE
        )
        program, task_file = await asyncio.gather(
            stage_program(env.harness, source),
            stage_text(env.harness, prompt, "txt"),
        )
        args = [
            "--model",
            env.ctx.model,
            "--model-class",
            "litellm",
            "--task-file",
            task_file,
            "--exit-immediately",
            "--yolo",
            "-c",
            "mini",
            "-c",
            "agent.cost_limit=0",
            # mini-SWE-agent's timeout is in whole seconds.
            "-c",
            f"environment.timeout={ceil(self.config.tool_timeout)}",
            "-c",
            "model.cost_tracking=ignore_errors",
            "-c",
            "model.model_kwargs.custom_llm_provider=openai",
            "-c",
            "model.model_kwargs.parallel_tool_calls=true",
            "-c",
            f"model.model_kwargs.api_base={env.endpoint}",
            "-c",
            f"model.model_kwargs.api_key={env.secret}",
        ]
        process_env = {
            **self.config.resolved_env,
            "MSWEA_CONFIGURED": "true",
            "MSWEA_SILENT_STARTUP": "true",
            "VF_REMOTE_TOOL_URL": env.gate_url,
            "VF_REMOTE_TOOL_SECRET": env.secret,
        }
        return await env.harness.run(
            [*program, *args], process_env, program=current_program.get()
        )
