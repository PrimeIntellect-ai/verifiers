import asyncio
import io
import json
import sys
import uuid
import zipfile
from abc import abstractmethod
from collections.abc import Sequence
from pathlib import Path
from typing import ClassVar, Literal, TypeVar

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
    gate_client,
    mcp,
    stdio_gate,
)
from verifiers.v1.runtimes import ProgramResult, Runtime, session_client
from verifiers.v1.runtimes.oom import confined_agent_command
from verifiers.v1.runtimes.runtime import python_program, run_control, stage_program
from verifiers.v1.runtimes.worker_install import harness_worker
from verifiers.v1.types import Messages

ConfigT = TypeVar("ConfigT", bound=HarnessConfig)

CHAT_PROGRAM = python_program(
    core,
    session_client,
    mcp,
    compaction,
    errors,
    chat_stream,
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
            **options,
        },
        # Only programs in private directories run under the supervisor.
        prefix=f"{env.agent_dir}/{name}",
        python=python,
    )


async def stage_node_gate(env: ExecutionEnv, root: str, plugin: Path) -> None:
    """Install a native plugin and its private connection settings in the harness."""
    settings = {
        "url": env.gate_url,
        "secret": env.secret,
        # OpenClaw loads a private copy of the plugin in a different directory.
        "readyFile": f"{root}/ready",
    }
    client = Path(__file__).with_name("gate_client.mjs")
    await asyncio.gather(
        env.harness.write(f"{root}/index{plugin.suffix}", plugin.read_bytes()),
        env.harness.write(f"{root}/{client.name}", client.read_bytes()),
        env.harness.write(f"{root}/gate.json", json.dumps(settings).encode()),
    )


async def stdio_gate_command(
    env: ExecutionEnv,
    command: list[str],
    *,
    protocol: Literal["rlm", "prime", "codex"],
    mcp_configs: dict[str, dict] | None = None,
    module_dir: str | None = None,
    probe_python: list[str] | None = None,
) -> list[str]:
    """Gate or filter a workspace kernel's stdio locally before supervised exec."""
    tag = uuid.uuid4().hex[:12]
    return await stage_program(
        env.harness,
        python_program(stdio_gate, session_client),
        {
            "base_url": env.base_url,
            "secret": env.secret,
            "command": command,
            "protocol": protocol,
            "mcp_configs": mcp_configs or {},
            "module_dir": module_dir,
            "probe_python": probe_python,
        },
        prefix=f"{env.agent_dir}/gate-{tag}",
    )


def workspace_workdir(workspace: Runtime) -> str:
    return getattr(workspace.info, "workdir", None) or str(
        getattr(workspace.backend, "workdir", None) or "/"
    )


async def stage_supervisor(
    env: ExecutionEnv,
    command: list[str],
    *launches: list[str],
    shared: Sequence[str] = (),
    adapter: Literal["claude"] | None = None,
    keep_detached: bool = True,
    forward_stdin: bool = False,
) -> list[str]:
    """Run a native agent here and its child programs in the workspace.

    `launches` lists the exact hook and launcher commands that use system programs.
    `shared` directories exist on both sides, so their programs run in the workspace.
    """
    tag = uuid.uuid4().hex[:12]
    worker = await harness_worker(env.harness)
    relay_config = f"{env.agent_dir}/relay-{tag}.json"
    settings = {
        "url": env.base_url,
        "secret": env.secret,
        "root": workspace_workdir(env.workspace),
        "config": env.agent_dir,
        "adapter": adapter,
        "keep_detached": keep_detached,
    }
    policy: dict[str, object] = {
        "command": command,
        "launches": launches,
        "private": [f"{env.agent_dir}/", "/var/tmp/vf-"],
        "shared": [f"{path}/" for path in shared],
        "relay": [worker, "relay", relay_config],
    }
    if forward_stdin:
        policy["control"] = [0, 0]
    data = io.BytesIO(python_program(Path(__file__).with_name("exec_supervisor.py")))
    with zipfile.ZipFile(data, "a") as app:
        app.writestr("policy.json", json.dumps(policy))
    path = f"{env.agent_dir}/supervisor-{tag}.pyz"
    await asyncio.gather(
        env.harness.write(relay_config, json.dumps(settings).encode()),
        env.harness.write(path, data.getvalue()),
    )
    python = sys.executable if env.harness.type == "subprocess" else "python3"
    return [python, "-I", "-u", path]


class MountedACPHarness(ACPHarness[ConfigT]):
    """Native files use the mounted workspace. Child programs run in the workspace."""

    APPENDS_SYSTEM_PROMPT = True
    SUPPORTS_MCP = True
    SUPPORTS_TOOL_INTERCEPTION = True
    REQUIRES_SAMPLED_TOOLS = True
    NEEDS_WORKSPACE_FS = True
    SUPPORTS_SKILLS = True

    async def _acp(
        self,
        env: ExecutionEnv,
        command: list[str],
        process_env: dict[str, str],
        *launches: list[str],
        adapter: Literal["claude"] | None = None,
        **session,
    ) -> ACPConfig:
        """Apply common CLI launch settings after staging the agent's own files."""
        command = await stage_supervisor(
            env, command, *launches, shared=self.readable_roots, adapter=adapter
        )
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
    KEEP_DETACHED: ClassVar[bool] = True

    @abstractmethod
    def _chat_options(self) -> tuple[str | None, list[str], CompactionConfig | None]:
        """System preamble, native tools and compaction policy."""

    def _browser_command(self) -> list[str]:
        return []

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
            browser_command=self._browser_command(),
            keep_detached=self.KEEP_DETACHED,
        )


async def launch_chat_program(
    config: HarnessConfig,
    env: ExecutionEnv,
    system_prompt: str | None,
    prompt: str | Messages | None,
    *,
    tools: Sequence[str] = (),
    policy: CompactionConfig | None = None,
    browser_command: Sequence[str] = (),
    keep_detached: bool = True,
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
        # Only containers have a workdir, and only they run native tools.
        workdir=workspace_workdir(env.workspace) if tools else "/",
        compaction=policy.model_dump(exclude_none=True) if policy is not None else None,
        servers=config.mcp_servers(env.mcp, timeout=config.tool_timeout),
        browser_command=list(browser_command),
    )
    if not tools:
        return await run_python_program(
            env, config.resolved_env, CHAT_PROGRAM, vars(request)
        )
    paths = [env.agent_dir]
    if workdir := getattr(env.workspace.info, "workdir", None):
        paths.append(workdir)
    created = await run_control(env.harness, ["mkdir", "-p", "-m", "700", "--", *paths])
    if created.exit_code:
        raise errors.HarnessError(f"cannot create {env.agent_dir}: {created.stderr}")
    command = await stage_program(
        env.harness,
        CHAT_PROGRAM,
        vars(request),
        prefix=f"{env.agent_dir}/chat-{uuid.uuid4().hex[:12]}",
    )
    supervised = await stage_supervisor(env, command, keep_detached=keep_detached)
    return await env.harness.run(
        confined_agent_command(supervised), config.resolved_env, program=env.program
    )


async def run_python_program(
    env: ExecutionEnv, process_env: dict[str, str], program: bytes, request: dict
) -> ProgramResult:
    """Pass a program its private JSON request file as the only argument."""
    command = await stage_program(env.harness, program, request)
    return await env.harness.run(
        confined_agent_command(command), process_env, program=env.program
    )
