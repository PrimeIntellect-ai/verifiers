import inspect
import json
import logging
import shlex
import uuid
from abc import abstractmethod
from collections.abc import Mapping, Sequence
from types import ModuleType
from typing import TYPE_CHECKING, ClassVar, TypeVar

from pydantic import PositiveInt
from pydantic_config import BaseConfig

from verifiers.v1.acp import ACPHarness
from verifiers.v1.clients import ModelContext
from verifiers.v1.configs.harness import HarnessConfig
from verifiers.v1.dialects.chat import message_to_wire
from verifiers.v1.harness import ExecutionEnv, Harness
from verifiers.v1.harnesses.utils import compaction, core, mcp
from verifiers.v1.harnesses.utils.install import require_prebaked
from verifiers.v1.runtimes import ProgramResult, Runtime
from verifiers.v1.runtimes.base import current_program
from verifiers.v1.task import TaskData
from verifiers.v1.trace import Trace
from verifiers.v1.types import Messages
from verifiers.v1.utils.aio import run_concurrently
from verifiers.v1.utils.logging import clip, get_logger

if TYPE_CHECKING:
    from verifiers.v1.mcp.auth import MCPEndpoint

logger = get_logger(__name__)
ConfigT = TypeVar("ConfigT", bound=HarnessConfig)

PEP_723_END = "# ///\n"


def bundle_program(program: str, *modules: ModuleType) -> str:
    """Embed utils modules so PEP 723 programs need only their declared packages."""
    metadata, body = program.split(PEP_723_END, 1)
    sources = "\n".join(inspect.getsource(module) for module in modules)
    return f"{metadata}{PEP_723_END}{sources}\n{body}"


# The shared Null/Bash/Browser Use chat program is the utils modules themselves: `core` ends with
# the `__main__` entry point, so the program text is only the script metadata. Secrets
# use argv so tools do not inherit them.
CHAT_PROGRAM = (
    '# /// script\n# requires-python = ">=3.10"\n'
    '# dependencies = ["openai", "mcp==2.3.0", "httpx", "httpx2", "tenacity", "certifi"]\n'
    "# ///\n"
)
CHAT_PROGRAM_SOURCE = bundle_program(CHAT_PROGRAM, mcp, compaction, core)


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


def compaction_args(compaction: CompactionConfig | None) -> list[str]:
    """Chat-program flags for a compaction policy; `None` leaves compaction off."""
    if compaction is None:
        return []
    args = ["--compaction"]
    if compaction.summarize_at_tokens is not None:
        args.append(f"--summarize-at-tokens={compaction.summarize_at_tokens}")
    if compaction.max_attempts is not None:
        args.append(f"--compaction-attempts={compaction.max_attempts}")
    return args


class PrebakedACPHarness(ACPHarness[ConfigT]):
    """ACP CLIs installed by images/harness/Dockerfile, with versioned paths."""

    APPENDS_SYSTEM_PROMPT = True
    SUPPORTS_MCP = True
    SUPPORTS_TOOL_INTERCEPTION = True
    IMAGE_LABEL: ClassVar[str]
    READY_DIR: ClassVar[str | None] = None
    EXECUTABLES: ClassVar[tuple[str, ...]] = ()
    VERSION_FILE: ClassVar[str | None] = None
    ADAPTER_VERSION: ClassVar[str | None] = None

    async def setup(self, runtime: Runtime) -> None:
        version = getattr(self.config, "version", None)
        if not version:
            raise ValueError(f"{self.IMAGE_LABEL} requires a pinned version")
        adapter = self.ADAPTER_VERSION

        def path(template: str) -> str:
            return shlex.quote(template.format(version=version, acp_version=adapter))

        checks = [f"test -x {path(binary)}" for binary in self.EXECUTABLES]
        if self.READY_DIR:
            checks.append(f"test -f {path(self.READY_DIR + '/.ready')}")
        if self.VERSION_FILE:
            expected = f"{version}:{adapter}" if adapter else version
            checks.append(
                f'test "$(cat {path(self.VERSION_FILE)} 2>/dev/null)" = {shlex.quote(expected)}'
            )
        await run_concurrently(
            require_prebaked(
                runtime,
                check=" && ".join(checks),
                label=self.IMAGE_LABEL,
                version=f"{version} / {adapter}" if adapter else version,
            ),
            super().setup(runtime),
        )


class ChatHarness(Harness[ConfigT]):
    """Built-in harnesses that use the same chat loop and tool gate."""

    APPENDS_SYSTEM_PROMPT = True
    SUPPORTS_MCP = True
    SUPPORTS_RESUME = True
    SUPPORTS_TOOL_INTERCEPTION = True

    @abstractmethod
    def _chat_options(self) -> tuple[str | None, list[str]]:
        """Additional system prompt and flags for this harness."""

    async def setup(self, runtime: Runtime) -> None:
        await runtime.prepare_uv_script(CHAT_PROGRAM_SOURCE, self.config.resolved_env)

    async def launch(
        self,
        ctx: ModelContext,
        trace: Trace,
        env: ExecutionEnv,
        endpoint: str,
        secret: str,
        data: TaskData,
    ) -> ProgramResult:
        system, prompt = self.resolve_prompt(data)
        preamble, args = self._chat_options()
        # On default resume the transcript can already include the harness prompt.
        if preamble and not (
            system is None
            and isinstance(prompt, list)
            and any(m.role == "system" and m.content == preamble for m in prompt)
        ):
            system = f"{preamble}\n\n{system}" if system else preamble
        return await launch_chat_program(
            CHAT_PROGRAM_SOURCE,
            self.config,
            ctx,
            trace,
            env.harness,
            endpoint,
            secret,
            env.mcp,
            system,
            prompt,
            extra_args=[*args, f"--tool-interception-url={env.gate_url}"],
            activate=not self.EXECUTES_CODE,
        )


def _prompt_path(
    runtime: Runtime, trace: Trace, name: str, env: dict[str, str] | None
) -> str:
    stem, dot, suffix = name.partition(".")
    return runtime.temp_path(
        f"{stem}-{trace.id}-{uuid.uuid4().hex[:8]}{dot}{suffix}", env=env
    )


async def stage_text(
    runtime: Runtime,
    trace: Trace,
    name: str,
    text: str,
    *,
    env: dict[str, str] | None = None,
) -> str:
    """Write `text` to a new file in `runtime` and return its path.

    Prompt text reaches programs by file, never on argv: an agent's `pkill -f <word>`
    kills every process whose command line contains the word, and Linux caps one
    argument at 128 KiB. Each call gets its own path, so concurrent launches on one
    trace do not collide. The program that reads the file deletes it."""
    path = _prompt_path(runtime, trace, name, env)
    await runtime.write(path, text.encode())
    return path


async def launch_chat_program(
    source: str,
    config: HarnessConfig,
    ctx: ModelContext,
    trace: Trace,
    runtime: Runtime,
    endpoint: str,
    secret: str,
    mcp_endpoints: Mapping[str, "MCPEndpoint"],
    system_prompt: str | None,
    prompt: str | Messages | None,
    *,
    extra_args: Sequence[str] = (),
    env: dict[str, str] | None = None,
    activate: bool = True,
) -> ProgramResult:
    """Prepare and run a standalone chat program with the shared wire arguments."""
    args = [
        f"--base-url={endpoint}",
        f"--api-key={secret}",
        f"--model={ctx.model}",
        *extra_args,
    ]
    process_env = env if env is not None else {**config.resolved_env}
    if mcp_endpoints:
        headers = config.resolve_mcp_headers(mcp_endpoints)
        servers = {
            name: {
                "url": ep.url,
                "headers": headers.get(name, {}),
                "timeout": config.tool_timeout,
            }
            for name, ep in mcp_endpoints.items()
        }
        args.append("--mcp-config=" + json.dumps({"mcpServers": servers}))

    if isinstance(prompt, str):
        initial = [{"role": "user", "content": prompt}] if prompt else []
    else:
        initial = [message_to_wire(message) for message in prompt or []]
    program = await runtime.prepare_uv_script(source, process_env, activate=activate)
    # Track paths before writing so a failed sibling upload cannot leave prompts behind.
    prompt_files = {}
    for flag, filename, text in (
        ("--system-prompt-file", "system-prompt.txt", system_prompt),
        (
            "--initial-messages-file",
            "initial-messages.json",
            json.dumps(initial) if initial else None,
        ),
    ):
        if text:
            path = _prompt_path(runtime, trace, filename, process_env)
            prompt_files[path] = text.encode()
            args.append(f"{flag}={path}")
    try:
        await run_concurrently(
            *(runtime.write(path, data) for path, data in prompt_files.items())
        )
        return await runtime.run(
            [*program, *args], process_env, program=current_program.get()
        )
    finally:
        if prompt_files:
            try:
                result = await runtime.run(["rm", "-f", "--", *prompt_files], {})
                if result.exit_code != 0:
                    raise RuntimeError(result.stderr.strip()[-500:])
            except Exception as error:
                # Teardown is the backstop if the runtime is gone or the agent
                # changed permissions. Preserve the result or original failure.
                logger.warning(
                    "Failed to clean up prompt file - %s: %s",
                    type(error).__name__,
                    clip(str(error)),
                    exc_info=logger.isEnabledFor(logging.DEBUG),
                )
