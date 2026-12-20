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


# Bootstrap that moves a one-shot credential from an env var into an inherited in-memory fd
# (memfd on Linux, anonymous pipe otherwise) and replaces itself via `execvp`, so the chat
# program starts with the key absent from disk, argv, and `/proc/<pid>/environ`.
_SERPER_KEY_BOOTSTRAP_ENV = "_VERIFIERS_SERPER_KEY_INIT"
_SERPER_FD_BOOTSTRAP = """\
import os, sys
data = os.environ.pop(sys.argv[1]).encode()
fd = -1
if hasattr(os, "memfd_create"):
    try:
        fd = os.memfd_create("serper-key", 0)
    except OSError:
        fd = -1
if fd >= 0:
    view = memoryview(data)
    while view:
        view = view[os.write(fd, view):]
    os.lseek(fd, 0, os.SEEK_SET)
elif len(data) <= 4096:
    fd, w = os.pipe()
    try:
        view = memoryview(data)
        while view:
            view = view[os.write(w, view):]
    finally:
        os.close(w)
else:
    import tempfile
    tmp = tempfile.TemporaryFile()
    try:
        tmp.write(data)
        tmp.seek(0)
        fd = os.dup(tmp.fileno())
    finally:
        tmp.close()
os.set_inheritable(fd, True)
os.execvp(sys.argv[2], [*sys.argv[2:], f"--serper-key-fd={fd}"])
"""


def _wrap_with_serper_fd_bootstrap(
    program: Sequence[str],
    args: Sequence[str],
    process_env: dict[str, str],
    serper_key: str,
) -> tuple[list[str], dict[str, str]]:
    """Wrap `program` + `args` so `serper_key` arrives via an inherited fd, never disk or env."""
    # `prepare_uv_script` returns `[interpreter, script]` (activate=False) or
    # `[..., interpreter, script]` (activate=True), so `program[-2]` is always
    # the resolved Python interpreter. `-I` keeps CWD, `PYTHONPATH`, and user
    # site off `sys.path` while `-S` skips `site`/`sitecustomize`, preventing
    # workspace files from hijacking bootstrap imports before the env var is popped.
    interpreter = program[-2]
    run_argv = [
        interpreter,
        "-I",
        "-S",
        "-c",
        _SERPER_FD_BOOTSTRAP,
        _SERPER_KEY_BOOTSTRAP_ENV,
        *program,
        *args,
    ]
    run_env = {**process_env, _SERPER_KEY_BOOTSTRAP_ENV: serper_key}
    return run_argv, run_env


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
    stem, dot, suffix = name.partition(".")
    path = runtime.temp_path(
        f"{stem}-{trace.id}-{uuid.uuid4().hex[:8]}{dot}{suffix}", env=env
    )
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
    prompt_files = []
    try:
        if system_prompt:
            path = await stage_text(
                runtime, trace, "system-prompt.txt", system_prompt, env=process_env
            )
            prompt_files.append(path)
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
            prompt_files.append(path)
            args.append(f"--initial-messages-file={path}")
        program = await runtime.prepare_uv_script(
            source, config.resolved_env, activate=activate
        )
        run_argv = [*program, *args]
        run_env = process_env
        if serper_key:
            run_argv, run_env = _wrap_with_serper_fd_bootstrap(
                program, args, process_env, serper_key
            )
        return await runtime.run(run_argv, run_env, program=current_program.get())
    finally:
        for path in prompt_files:
            try:
                await remove_dir(runtime, path, "prompt file")
            except Exception as error:
                # Teardown is the backstop if the runtime is gone or the agent
                # changed permissions. Preserve the result or original failure.
                logger.warning(
                    "Failed to clean up prompt file - %s: %s",
                    type(error).__name__,
                    clip(str(error)),
                    exc_info=logger.isEnabledFor(logging.DEBUG),
                )
