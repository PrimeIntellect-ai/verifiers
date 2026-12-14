import asyncio
import inspect
import json
import sys
import uuid
from abc import abstractmethod
from collections.abc import Sequence
from typing import TypeVar

from pydantic import PositiveInt
from pydantic_config import BaseConfig

from verifiers.v1.acp import ACPHarness
from verifiers.v1.configs.harness import HarnessConfig
from verifiers.v1.dialects.chat import message_to_wire
from verifiers.v1.harness import ExecutionEnv, Harness
from verifiers.v1.harnesses.utils import compaction, core, mcp
from verifiers.v1.harnesses.utils.remote_shell import WorkspaceShellTools
from verifiers.v1.runtimes import ProgramResult, Runtime
from verifiers.v1.runtimes.base import current_program
from verifiers.v1.task import TaskData
from verifiers.v1.types import Messages

ConfigT = TypeVar("ConfigT", bound=HarnessConfig)

# The program runs in the prepared image, isolated from imports in the workspace.
CHAT_PROGRAM_SOURCE = "\n".join(
    inspect.getsource(module) for module in (mcp, compaction, core)
)


class CompactionConfig(BaseConfig):
    """Context compaction policy for the shared chat program."""

    summarize_at_tokens: PositiveInt | None = None
    """Compact at this token count. When unset, compact when 16k tokens remain below the
    model context window when the provider advertises it."""
    max_attempts: PositiveInt | None = None
    """Summary attempts within one compaction; `None` = the chat program's default (3). A
    summary must be a complete, tool-free text reply, or it is resampled. When no attempt
    gives one, the rollout stops as a `format_violation` (`compaction_failed` when the
    conversation cannot be made to fit). Set 1 for training without summary resampling."""


async def stage_text(runtime: Runtime, text: str, suffix: str) -> str:
    """Use a private, per-launch file to keep prompts and secrets off argv."""
    path = runtime.temp_path(f"vf-{uuid.uuid4().hex}.{suffix}")
    await runtime.write(path, text.encode())
    return path


async def stage_program(
    runtime: Runtime, source: str, *, python: str | None = None
) -> list[str]:
    """The dedicated harness image already contains the program's dependencies."""
    path = await stage_text(runtime, source, "py")
    if python is None:
        python = sys.executable if runtime.config.type == "subprocess" else "python3"
    return [python, "-I", "-u", path]


class MountedACPHarness(ACPHarness[ConfigT]):
    """Native files use the mounted workspace. Shell commands run in the workspace."""

    APPENDS_SYSTEM_PROMPT = True
    SUPPORTS_MCP = True
    SUPPORTS_TOOL_INTERCEPTION = True
    NEEDS_WORKSPACE_FS = True
    SUPPORTS_SKILLS = True

    async def remote_tools(
        self, runtime: Runtime, data: TaskData
    ) -> WorkspaceShellTools:
        return WorkspaceShellTools(
            runtime,
            self.HARNESS_TARGET.replace("-", "_"),
            tuple(self.config.disabled_tools or ()),
        )


class ChatHarness(Harness[ConfigT]):
    """Built-in harnesses that use the same chat loop and tool gate."""

    APPENDS_SYSTEM_PROMPT = True
    SUPPORTS_MCP = True
    SUPPORTS_RESUME = True
    SUPPORTS_TOOL_INTERCEPTION = True

    @abstractmethod
    def _chat_options(self) -> tuple[str | None, list[str], CompactionConfig | None]:
        """System preamble, native tools and compaction policy."""

    async def launch(self, env: ExecutionEnv) -> ProgramResult:
        system, prompt = self.resolve_prompt(env.data)
        preamble, tools, policy = self._chat_options()
        # On default resume the transcript can already include the harness prompt.
        if preamble and not (
            system is None
            and isinstance(prompt, list)
            and any(m.role == "system" and m.content == preamble for m in prompt)
        ):
            system = f"{preamble}\n\n{system}" if system else preamble
        return await launch_chat_program(
            self.config,
            env,
            system,
            prompt,
            tools=tools,
            policy=policy,
        )


async def launch_chat_program(
    config: HarnessConfig,
    env: ExecutionEnv,
    system_prompt: str | None,
    prompt: str | Messages | None,
    *,
    tools: Sequence[str] = (),
    policy: CompactionConfig | None = None,
) -> ProgramResult:
    """Run the chat loop in the harness, with every tool call gated."""
    runtime = env.harness
    messages = [{"role": "system", "content": system_prompt}] if system_prompt else []
    if isinstance(prompt, str):
        if prompt:
            messages.append({"role": "user", "content": prompt})
    else:
        messages.extend(message_to_wire(message) for message in prompt or [])
    request = core.ChatRequest(
        base_url=env.endpoint,
        api_key=env.secret,
        tool_interception_url=env.gate_url,
        model=env.ctx.model,
        messages=messages,
        tools=list(tools),
        edit_root=env.workspace.info.workdir if "edit" in tools else None,
        compaction=policy.model_dump(exclude_none=True) if policy is not None else None,
        servers=config.mcp_servers(env.mcp, timeout=config.tool_timeout),
    )
    return await run_python_program(
        runtime, config.resolved_env, CHAT_PROGRAM_SOURCE, vars(request)
    )


async def run_python_program(
    runtime: Runtime, env: dict[str, str], source: str, request: dict
) -> ProgramResult:
    """Pass a program its private JSON request file as the only argument."""
    program, path = await asyncio.gather(
        stage_program(runtime, source),
        stage_text(runtime, json.dumps(request), "json"),
    )
    return await runtime.run([*program, path], env, program=current_program.get())
