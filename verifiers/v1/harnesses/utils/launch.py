import inspect
import json
import logging
import uuid
from collections.abc import Sequence
from types import ModuleType

from pydantic import PositiveInt
from pydantic_config import BaseConfig

from verifiers.v1.clients import ModelContext
from verifiers.v1.configs.harness import HarnessConfig
from verifiers.v1.dialects.chat import message_to_wire
from verifiers.v1.harnesses.utils import compaction, core, mcp
from verifiers.v1.harnesses.utils.install import remove_dir
from verifiers.v1.runtimes import ProgramResult, Runtime
from verifiers.v1.runtimes.base import current_program
from verifiers.v1.trace import Trace
from verifiers.v1.types import Messages
from verifiers.v1.utils import network
from verifiers.v1.utils.logging import clip, get_logger

logger = get_logger(__name__)

PEP_723_END = "# ///\n"


def bundle_program(program: str, *modules: ModuleType) -> str:
    """Embed utils modules so PEP 723 programs need only their declared packages."""
    metadata, body = program.split(PEP_723_END, 1)
    sources = "\n".join(inspect.getsource(module) for module in modules)
    return f"{metadata}{PEP_723_END}{sources}\n{body}"


# The shared Null/Bash chat program is the utils modules themselves: `core` ends with
# the `__main__` entry point, so the program text is only the script metadata.
CHAT_PROGRAM = (
    '# /// script\n# requires-python = ">=3.10"\n'
    '# dependencies = ["openai", "mcp==2.3.0", "httpx", "httpx2", "tenacity", "certifi"]\n'
    "# ///\n"
)
CHAT_PROGRAM_SOURCE = bundle_program(CHAT_PROGRAM, network, mcp, compaction, core)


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


async def stage_text(
    runtime: Runtime,
    trace: Trace,
    name: str,
    text: str,
    *,
    env: dict[str, str] | None = None,
    mode: str | None = None,
) -> str:
    """Write `text` to a new file in `runtime` and return its path.

    Prompt text and credentials reach programs by file, never on argv: an agent's
    `pkill -f <word>` kills every process whose command line contains the word,
    `/proc/<pid>/cmdline` exposes argv to subprocesses, and Linux caps one argument at
    128 KiB. Each call gets its own path, so concurrent launches on one trace do not
    collide. The program that reads the file deletes it."""
    stem, dot, suffix = name.partition(".")
    path = runtime.temp_path(
        f"{stem}-{trace.id}-{uuid.uuid4().hex[:8]}{dot}{suffix}", env=env
    )
    await runtime.write(path, text.encode())
    if mode is not None:
        result = await runtime.run(["chmod", mode, path], {})
        if result.exit_code != 0:
            try:
                await remove_dir(runtime, path, "staged file")
            except Exception as error:
                logger.warning(
                    "Failed to clean up staged file - %s: %s",
                    type(error).__name__,
                    clip(str(error)),
                    exc_info=logger.isEnabledFor(logging.DEBUG),
                )
            raise RuntimeError(
                f"failed to chmod staged file {path!r}: {result.stderr.strip()[-500:]}"
            )
    return path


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
    serper_key: str | None = None,
) -> ProgramResult:
    """Prepare and run a standalone chat program with the shared wire arguments."""
    args = [
        f"--base-url={endpoint}",
        f"--api-key={secret}",
        f"--model={ctx.model}",
        *extra_args,
    ]
    process_env = env if env is not None else {**config.resolved_env}
    staged_files = []
    try:
        if system_prompt:
            path = await stage_text(
                runtime, trace, "system-prompt.txt", system_prompt, env=process_env
            )
            staged_files.append(path)
            args.append(f"--system-prompt-file={path}")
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
            path = await stage_text(
                runtime,
                trace,
                "initial-messages.json",
                json.dumps(initial),
                env=process_env,
            )
            staged_files.append(path)
            args.append(f"--initial-messages-file={path}")
        if serper_key:
            path = await stage_text(
                runtime,
                trace,
                "serper-key.txt",
                serper_key,
                env=process_env,
                mode="600",
            )
            staged_files.append(path)
            args.append(f"--serper-key-file={path}")
        program = await runtime.prepare_uv_script(
            source, config.resolved_env, activate=activate
        )
        return await runtime.run(
            [*program, *args], process_env, program=current_program.get()
        )
    finally:
        for path in staged_files:
            try:
                await remove_dir(runtime, path, "staged file")
            except Exception as error:
                # Teardown is the backstop if the runtime is gone or the agent
                # changed permissions. Preserve the result or original failure.
                logger.warning(
                    "Failed to clean up staged file - %s: %s",
                    type(error).__name__,
                    clip(str(error)),
                    exc_info=logger.isEnabledFor(logging.DEBUG),
                )
