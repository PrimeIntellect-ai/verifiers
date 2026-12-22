import asyncio
import io
import json
import zipfile
from abc import abstractmethod
from collections.abc import Sequence
from pathlib import Path
from types import ModuleType
from typing import Literal, TypeVar

from pydantic import PositiveInt
from pydantic_config import BaseConfig

from verifiers.v1 import errors
from verifiers.v1.acp import ACPConfig, ACPHarness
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
    process_proxy,
)
from verifiers.v1.harnesses.utils.remote_shell import (
    WorkspaceShellTools,
    shell_tool_names,
)
from verifiers.v1.runtimes import ProgramResult, session_client
from verifiers.v1.runtimes.execution import ExecutionConnection
from verifiers.v1.runtimes.oom import confined_agent_command
from verifiers.v1.runtimes.runtime import python_program, stage_program
from verifiers.v1.types import Messages

ConfigT = TypeVar("ConfigT", bound=HarnessConfig)

CHAT_PROGRAM = python_program(
    core, session_client, mcp, compaction, errors, chat_stream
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


def _native_tools(env: ExecutionEnv, shell: str | None) -> list[str]:
    if not shell or "process" in env.bridge.commands:
        return []
    return sorted(shell_tool_names(shell))


async def stage_tool_program(
    env: ExecutionEnv, target: str, *, python: str | None = None, **options
) -> list[str]:
    """Package a Python agent or hook with the same fail-closed workspace gate."""
    name = target.replace("-", "_")
    main = Path(__file__).parents[1] / name / "program.py"
    return await stage_program(
        env.harness,
        python_program(main, gate_client),
        {
            "api_key": env.secret,
            "gate_url": env.gate_url,
            "native_tools": _native_tools(env, name),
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
        "native": _native_tools(env, shell),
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
    return await stage_program(
        env.harness,
        python_program(execution_bridge, session_client),
        {
            "base_url": env.base_url,
            "secret": env.secret,
            "worker": worker,
            "protocol": protocol,
            "mcp_configs": mcp_configs or {},
            "module_dir": module_dir,
        },
    )


class SyscallProxyConfig(HarnessConfig):
    process_proxy: Literal[False, "syscall"] = False
    """Experimental Linux x86-64 routing of child execs to the workspace."""


class ProcessProxyConfig(HarnessConfig):
    process_proxy: bool | Literal["syscall"] = False
    """Route supported native tool subprocesses through the workspace execution bridge."""


async def stage_process_proxy(
    env: ExecutionEnv, adapter: ModuleType | None = None
) -> list[str]:
    modules = [process_proxy, execution_bridge, session_client]
    if adapter is not None:
        modules.insert(0, adapter)
    return await stage_program(
        env.harness,
        python_program(*modules),
        {
            "url": env.base_url,
            "secret": env.secret,
            "root": env.workspace.info.workdir,
            "config": env.agent_dir,
        },
        prefix=f"{env.agent_dir}/proxy",
    )


# Source role, executable, exact argv (or a prefix for dynamic launchers), destination role.
LocalExec = tuple[str, str, list[str] | dict[str, list[str]], str]


def local_exec(
    source: str, target: str, command: str, *args: str, prefix: bool = False
) -> LocalExec:
    """Pin both argv[0] and the executable path in the dedicated CLI images."""
    bindir = "/usr/local/bin" if command in ("node", "python3") else "/usr/bin"
    path = command if command.startswith("/") else f"{bindir}/{command}"
    argv = [path if source == "init" else command, *args]
    return source, path, {"prefix": argv} if prefix else argv, target


async def stage_supervisor(
    env: ExecutionEnv,
    command: list[str],
    edges: Sequence[LocalExec] = (),
    adapter: ModuleType | None = None,
) -> list[str]:
    """Bundle the evaluator's launch policy with the supervisor, outside argv and PATH."""
    relay = await stage_process_proxy(env, adapter)
    relay[0] = "/usr/local/bin/python3" if relay[0] == "python3" else relay[0]
    root = local_exec("init", "root", *command)
    policy = {"edges": [root, *edges], "relay": [*relay, "--exec"]}
    data = io.BytesIO(python_program(Path(__file__).with_name("exec_supervisor.py")))
    with zipfile.ZipFile(data, "a") as app:
        app.writestr("policy.json", json.dumps(policy))
    path = f"{env.agent_dir}/supervisor.pyz"
    await env.harness.write(path, data.getvalue())
    return [relay[0], "-I", "-u", path]


class MountedACPHarness(ACPHarness[ConfigT]):
    """Native files use the mounted workspace. Shell commands run in the workspace."""

    APPENDS_SYSTEM_PROMPT = True
    SUPPORTS_MCP = True
    SUPPORTS_TOOL_INTERCEPTION = True
    NEEDS_WORKSPACE_FS = True
    SUPPORTS_SKILLS = True

    @property
    def _proxy(self) -> bool | Literal["syscall"]:
        if isinstance(self.config, (SyscallProxyConfig, ProcessProxyConfig)):
            return self.config.process_proxy
        return False

    async def setup_worker(self, connection: ExecutionConnection) -> None:
        if self._proxy:
            await connection.register_process_worker()

    def remote_tools(self, connection: ExecutionConnection) -> WorkspaceShellTools:
        handler = WorkspaceShellTools(
            connection.runtime,
            self.HARNESS_TARGET.replace("-", "_"),
            tuple(self.config.disabled_tools or ()),
        )
        if self._proxy:
            # Still require a sampled, approved call. Leave execution to the
            # native tool so the gate doesn't also run the command itself.
            handler.native_tools = frozenset()
        return handler

    async def _acp(
        self,
        env: ExecutionEnv,
        command: list[str],
        process_env: dict[str, str],
        *edges: LocalExec,
        adapter: ModuleType | None = None,
        **session,
    ) -> ACPConfig:
        """Apply common CLI launch settings after staging the agent's own files."""
        if self._proxy == "syscall":
            command = await stage_supervisor(env, command, edges, adapter)
        # Agents which consumed the system prompt themselves pass the user prompt.
        if "prompt" not in session:
            session["system_prompt"], session["prompt"] = self.resolve_prompt(env.data)
        return ACPConfig(
            {**self.config.resolved_env, **process_env}, command, **session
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
            self.config, env, system, prompt, tools=tools, policy=policy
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
        env, config.resolved_env, CHAT_PROGRAM, vars(request)
    )


async def run_python_program(
    env: ExecutionEnv, process_env: dict[str, str], program: bytes, request: dict
) -> ProgramResult:
    """Pass a program its private JSON request file as the only argument."""
    command = await stage_program(env.harness, program, request)
    return await env.harness.run(
        confined_agent_command(command), process_env, program=env.program
    )
