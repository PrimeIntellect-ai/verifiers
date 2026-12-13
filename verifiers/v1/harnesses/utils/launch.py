import inspect
import json
import logging
import uuid
from collections.abc import Awaitable, Sequence
from dataclasses import dataclass, field
from types import ModuleType
from typing import TypeVar

from pydantic import PositiveInt
from pydantic_config import BaseConfig

from verifiers.v1.clients import ModelContext
from verifiers.v1.configs.harness import HarnessConfig
from verifiers.v1.dialects import reasoning
from verifiers.v1.dialects.chat import message_to_wire
from verifiers.v1.harnesses.utils import chat_inputs, compaction, core, mcp
from verifiers.v1.runtimes import ProgramResult, Runtime
from verifiers.v1.runtimes.base import Program, current_program
from verifiers.v1.trace import Trace
from verifiers.v1.types import Messages
from verifiers.v1.utils import network
from verifiers.v1.utils.aio import run_shielded
from verifiers.v1.utils.logging import clip, get_logger

logger = get_logger(__name__)

PEP_723_END = "# ///\n"


def bundle_program(program: str, *modules: ModuleType) -> str:
    """Embed utils modules so PEP 723 programs need only their declared packages."""
    metadata, body = program.split(PEP_723_END, 1)
    sources = "\n".join(inspect.getsource(module) for module in modules)
    return f"{metadata}{PEP_723_END}{sources}\n{body}"


# The shared Null/Bash chat program is the utils modules themselves: `core` ends with
# the `__main__` entry point, so the program text is only the script metadata. Secrets
# use argv so tools do not inherit them.
CHAT_PROGRAM = (
    '# /// script\n# requires-python = ">=3.10"\n'
    '# dependencies = ["openai", "mcp==2.3.0", "httpx", "httpx2", "tenacity", "certifi"]\n'
    "# ///\n"
)
CHAT_PROGRAM_SOURCE = bundle_program(
    CHAT_PROGRAM, network, chat_inputs, mcp, compaction, reasoning, core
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


_T = TypeVar("_T")


def _prompt_io(runtime: Runtime, operation: Awaitable[_T]) -> Awaitable[_T]:
    # A worker thread can create the file after its awaiter is cancelled. Finish
    # that write before removing the file and let removal survive a second cancel.
    if runtime.config.type == "subprocess":
        return run_shielded(operation)
    return operation


async def stage_text(
    runtime: Runtime,
    trace: Trace,
    name: str,
    text: str,
    *,
    env: dict[str, str] | None = None,
    pending: list[str] | None = None,
) -> str:
    """Write `text` to a new file in `runtime` and return its path.

    Prompt text reaches programs by file, never on argv: an agent's `pkill -f <word>`
    kills every process whose command line contains the word, and Linux caps one
    argument at 128 KiB. Each call gets its own path, so concurrent launches on one
    trace do not collide. The caller or the program must remove the file."""
    stem, dot, suffix = name.partition(".")
    path = runtime.temp_path(
        f"{stem}-{trace.id}-{uuid.uuid4().hex[:8]}{dot}{suffix}", env=env
    )
    if pending is not None:
        pending.append(path)  # A failed or cancelled write can leave a partial file.
    await _prompt_io(runtime, runtime.write(path, text.encode()))
    return path


@dataclass(frozen=True)
class PromptFile:
    """An argument that should contain a file path in place of its text."""

    name: str
    content: str | list[dict] = field(repr=False)
    prefix: str = ""


async def run_staged(
    runtime: Runtime,
    trace: Trace,
    args: Sequence[str | PromptFile],
    env: dict[str, str],
    *,
    program: Program | None = None,
    consumes_files: bool = True,
) -> ProgramResult:
    """Stage prompt arguments and clean up any files the program may have left."""
    argv: list[str] = []
    pending: list[str] = []
    try:
        for arg in args:
            if isinstance(arg, PromptFile):
                # Serialize message history only while staging. Do not keep the
                # encoded copy in argv throughout the model turn.
                path = await stage_text(
                    runtime,
                    trace,
                    arg.name,
                    arg.content
                    if isinstance(arg.content, str)
                    else json.dumps(arg.content),
                    env=env,
                    pending=pending,
                )
                argv.append(arg.prefix + path)
            else:
                argv.append(arg)
        result = await runtime.run(argv, env, program=program)
        if consumes_files and result.exit_code == 0:
            # Built-in programs unlink every input before doing any model work.
            pending.clear()
        return result
    finally:
        if pending:
            try:
                cleanup = await _prompt_io(
                    runtime, runtime.run(["rm", "-f", "--", *pending], {})
                )
                if cleanup.exit_code != 0:
                    raise RuntimeError(cleanup.stderr.strip()[-500:])
            except Exception as error:
                # Preserve the original result or exception if the runtime is gone.
                logger.warning(
                    "Failed to clean up prompt files - %s: %s",
                    type(error).__name__,
                    clip(str(error)),
                    exc_info=logger.isEnabledFor(logging.DEBUG),
                )


async def launch_chat_program(
    source: str,
    config: HarnessConfig,
    ctx: ModelContext,
    trace: Trace,
    runtime: Runtime,
    endpoint: str,
    secret: str,
    mcp_urls: dict[str, str],
    system_prompt: str | None,
    prompt: str | Messages | None,
    *,
    extra_args: Sequence[str] = (),
    env: dict[str, str] | None = None,
    activate: bool = True,
    consumes_files: bool = False,
) -> ProgramResult:
    """Prepare and run a standalone chat program with the shared wire arguments."""
    args: list[str | PromptFile] = [
        f"--base-url={endpoint}",
        f"--api-key={secret}",
        f"--model={ctx.model}",
        *extra_args,
    ]
    process_env = env if env is not None else {**config.resolved_env}
    if system_prompt:
        args.append(
            PromptFile("system-prompt.txt", system_prompt, "--system-prompt-file=")
        )
    if mcp_urls:
        mcp_headers = config.resolve_mcp_headers(mcp_urls)
        args.append(
            "--mcp-config="
            + json.dumps(
                {
                    "mcpServers": {
                        name: {
                            "url": url,
                            "headers": mcp_headers.get(name, {}),
                            "timeout": config.tool_timeout,
                        }
                        for name, url in mcp_urls.items()
                    }
                }
            )
        )
    if isinstance(prompt, str):
        initial = [{"role": "user", "content": prompt}] if prompt else []
    else:
        initial = [message_to_wire(message) for message in prompt or []]
    if initial:
        args.append(
            PromptFile("initial-messages.json", initial, "--initial-messages-file=")
        )
    program = await runtime.prepare_uv_script(
        source, config.resolved_env, activate=activate
    )
    return await run_staged(
        runtime,
        trace,
        [*program, *args],
        process_env,
        program=current_program.get(),
        consumes_files=consumes_files,
    )
