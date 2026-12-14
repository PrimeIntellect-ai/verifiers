import asyncio
import inspect
import json
import sys
import uuid
from abc import abstractmethod
from collections.abc import Sequence
from pathlib import Path
from typing import Literal, TypeVar

from pydantic import PositiveInt
from pydantic_config import BaseConfig

from verifiers.v1.acp import ACPHarness
from verifiers.v1.configs.harness import HarnessConfig
from verifiers.v1.dialects import chat_stream
from verifiers.v1.dialects.chat import message_to_wire
from verifiers.v1.harness import ExecutionEnv, Harness
from verifiers.v1.harnesses.utils import (
    compaction,
    core,
    execution_bridge,
    gate_client,
    mcp,
)
from verifiers.v1.harnesses.utils.remote_shell import (
    WorkspaceShellTools,
    shell_tool_names,
)
from verifiers.v1.runtimes import ProgramResult, Runtime, session_client
from verifiers.v1.runtimes.execution import ExecutionConnection
from verifiers.v1.types import Messages

ConfigT = TypeVar("ConfigT", bound=HarnessConfig)

# The program runs in the prepared image, isolated from imports in the workspace.
CHAT_PROGRAM_SOURCE = "\n".join(
    inspect.getsource(module)
    for module in (session_client, chat_stream, mcp, compaction, core)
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


async def _stage_program(
    runtime: Runtime, source: str, request: dict, *, python: str | None = None
) -> list[str]:
    """The prepared interpreter gets a private request file, keeping prompts and keys off argv."""
    if python is None:
        python = sys.executable if runtime.type == "subprocess" else "python3"
    prefix = runtime.temp_path(f"vf-{uuid.uuid4().hex}")
    script, config = f"{prefix}.py", f"{prefix}.json"
    await asyncio.gather(
        runtime.write(script, source.encode()),
        runtime.write(config, json.dumps(request).encode()),
    )
    return [python, "-I", "-u", script, config]


async def stage_tool_program(
    env: ExecutionEnv, target: str, source: str, *, python: str | None = None, **options
) -> list[str]:
    """Package a Python agent or hook with the same fail-closed workspace gate."""
    return await _stage_program(
        env.harness,
        inspect.getsource(gate_client) + "\n" + source,
        {
            "api_key": env.secret,
            "gate_url": env.gate_url,
            "native_tools": sorted(shell_tool_names(target.replace("-", "_"))),
            **options,
        },
        python=python,
    )


async def stage_node_gate(
    env: ExecutionEnv, root: str, plugin: Path, *, shell: str | None = None
) -> None:
    """Install a native plugin and its private connection settings in the harness."""
    settings = {
        "url": env.gate_url,
        "secret": env.secret,
        "native": sorted(shell_tool_names(shell)) if shell else [],
        # OpenClaw loads a private copy of the plugin in a different directory.
        "readyFile": f"{root}/ready",
    }
    client = Path(__file__).with_name("gate_client.mjs")
    await asyncio.gather(
        env.harness.write(f"{root}/index{plugin.suffix}", plugin.read_bytes()),
        env.harness.write(f"{root}/{client.name}", client.read_bytes()),
        env.harness.write(f"{root}/gate.json", json.dumps(settings).encode()),
    )


async def worker_command(
    env: ExecutionEnv,
    worker: str,
    *,
    protocol: Literal["raw", "rlm", "prime", "codex"],
    mcp_configs: dict[str, dict] | None = None,
    module_dir: str | None = None,
) -> list[str]:
    """Connect the agent's stdio to a registered worker in the workspace."""
    return await _stage_program(
        env.harness,
        inspect.getsource(session_client) + "\n" + inspect.getsource(execution_bridge),
        {
            "base_url": env.base_url,
            "secret": env.secret,
            "worker": worker,
            "protocol": protocol,
            "mcp_configs": mcp_configs or {},
            "module_dir": module_dir,
        },
    )


class MountedACPHarness(ACPHarness[ConfigT]):
    """Native files use the mounted workspace. Shell commands run in the workspace."""

    APPENDS_SYSTEM_PROMPT = True
    SUPPORTS_MCP = True
    SUPPORTS_TOOL_INTERCEPTION = True
    NEEDS_WORKSPACE_FS = True
    SUPPORTS_SKILLS = True

    def remote_tools(self, connection: ExecutionConnection) -> WorkspaceShellTools:
        return WorkspaceShellTools(
            connection.runtime,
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
    messages = [{"role": "system", "content": system_prompt}] if system_prompt else []
    if isinstance(prompt, str):
        if prompt:
            messages.append({"role": "user", "content": prompt})
    else:
        messages.extend(message_to_wire(message) for message in prompt or [])
    request = core.ChatRequest(
        session_url=env.base_url,
        api_key=env.secret,
        model=env.ctx.model,
        messages=messages,
        tools=list(tools),
        edit_root=env.workspace.info.workdir if "edit" in tools else None,
        compaction=policy.model_dump(exclude_none=True) if policy is not None else None,
        servers=config.mcp_servers(env.mcp, timeout=config.tool_timeout),
    )
    return await run_python_program(
        env, config.resolved_env, CHAT_PROGRAM_SOURCE, vars(request)
    )


async def run_python_program(
    env: ExecutionEnv, process_env: dict[str, str], source: str, request: dict
) -> ProgramResult:
    """Pass a program its private JSON request file as the only argument."""
    command = await _stage_program(env.harness, source, request)
    return await env.harness.run(command, process_env, program=env.program)
