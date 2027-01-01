from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import os
from abc import ABC, abstractmethod
from collections import deque
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path, PurePosixPath
from typing import (
    TYPE_CHECKING,
    Any,
    ClassVar,
    Generic,
    TypeVar,
)

from verifiers.v1.clients import ModelContext
from verifiers.v1.configs.deployment import harness_image
from verifiers.v1.configs.harness import (
    DialectName,
    HarnessConfig,
    SkillSource,
    skill_destination,
)
from verifiers.v1.errors import (
    COMPACTION_FAILED_EXIT_CODE,
    COMPACTION_FORMAT_VIOLATION_EXIT_CODE,
    MODEL_TRANSPORT_ERROR_EXIT_CODE,
    HarnessError,
    InterceptionError,
    SandboxError,
    boundary,
)
from verifiers.v1.runtimes import Program, ProgramResult, Runtime
from verifiers.v1.runtimes.base import require_separate_harness
from verifiers.v1.task import TaskData
from verifiers.v1.types import Message, Messages, ToolCall
from verifiers.v1.utils.decorators import discover_decorated, score_metrics
from verifiers.v1.utils.logging import get_logger

if TYPE_CHECKING:
    # Annotation-only: `Trace`, `MCPEndpoint`, and `ExecutionConnection` appear in
    # signatures only, keeping this module free of interception/mcp import cycles.
    from verifiers.v1.mcp.auth import MCPEndpoint
    from verifiers.v1.runtimes.execution import ExecutionConnection
    from verifiers.v1.trace import Trace

logger = get_logger(__name__)

_WARNED_SYSTEM_PROMPT: set[str] = set()
"""Harness ids already warned about folding the system prompt: the warning is per
config, so it fires once per process, not once per rollout."""


ConfigT = TypeVar("ConfigT", bound=HarnessConfig)


_UPLOAD_BATCH = 64
_MAX_SKILL_FILE_BYTES = 16 * 1024 * 1024
_MAX_SKILL_TOTAL_BYTES = 64 * 1024 * 1024
_MAX_SKILL_ENTRIES = 16_384
_MAX_SKILL_RECORD_BYTES = (_MAX_SKILL_FILE_BYTES + 2) // 3 * 4 + 1024 * 1024


def _read_skill(
    skill: Path, dest: str
) -> tuple[deque[tuple[str, bytes]], list[str], list[str]]:
    """Stage the whole host folder before the first write, off the event loop."""
    skill = skill.resolve()
    if not skill.is_dir():
        raise ValueError(f"skill {str(skill)!r} is not a folder")
    root = PurePosixPath(skill_destination(skill, dest))
    uploads: deque[tuple[str, bytes]] = deque()
    scripts = []
    empty_dirs = []
    for entry in skill.rglob("*"):
        target = str(root / entry.relative_to(skill).as_posix())
        if entry.is_dir():
            if not any(entry.iterdir()):
                empty_dirs.append(target)
            continue
        if not entry.is_file():
            continue
        uploads.append((target, entry.read_bytes()))
        if os.access(entry, os.X_OK):
            scripts.append(target)
    return uploads, scripts, empty_dirs


async def _skill_files(
    workspace: Runtime,
    source: SkillSource,
    dest: str,
    *,
    from_harness: bool = False,
) -> tuple[deque[tuple[str, bytes]], list[str], list[str], bool]:
    """Read a skill once, preserving executable files and empty folders across sandboxes."""
    if not isinstance(source, dict):
        uploads, scripts, empty_dirs = await asyncio.to_thread(
            _read_skill, source, dest
        )
        return uploads, scripts, empty_dirs, False

    from verifiers.v1.runtimes.worker_install import harness_worker, workspace_worker

    worker = await (
        harness_worker(workspace) if from_harness else workspace_worker(workspace)
    )
    # Prime's run() keeps only the last 10 MiB. Stream every JSONL record with a cap.
    process = await workspace.exec([worker, "skills", source["runtime"], dest], {})
    root = PurePosixPath(dest)
    uploads: deque[tuple[str, bytes]] = deque()
    scripts: list[str] = []
    empty_dirs: list[str] = []
    same_dir = False
    stderr_chunks: list[bytes] = []

    async def read_stderr() -> None:
        size = 0
        async for chunk in process.stderr:
            if size < 65536:
                stderr_chunks.append(chunk[: 65536 - size])
                size += len(chunk)

    def add_line(raw_line: bytes, total: int, count: int) -> tuple[int, int]:
        nonlocal same_dir
        if not raw_line:
            return total, count
        parsed = json.loads(raw_line)
        if isinstance(parsed, dict) and parsed.get("same_dir") is True:
            same_dir = True
            return total, count
        count += 1
        if count > _MAX_SKILL_ENTRIES:
            raise ValueError(
                f"runtime skill {source['runtime']!r} exceeds {_MAX_SKILL_ENTRIES} entries"
            )
        rel, executable, content = parsed
        rel = os.fsdecode(rel.encode("latin1"))
        path = PurePosixPath(rel)
        if not path.parts or path.is_absolute() or ".." in path.parts or "\x00" in rel:
            raise ValueError(f"invalid runtime skill path {rel!r}")
        target = str(root / path)
        if executable is None:
            total += len(rel)
            if total > _MAX_SKILL_TOTAL_BYTES:
                raise ValueError(
                    f"runtime skill {source['runtime']!r} exceeds 64 MiB limit"
                )
            empty_dirs.append(target)
            return total, count
        data = base64.b64decode(content, validate=True)
        if len(data) > _MAX_SKILL_FILE_BYTES:
            raise ValueError(f"runtime skill file {rel!r} exceeds 16 MiB")
        total += len(data) + len(rel)
        if total > _MAX_SKILL_TOTAL_BYTES:
            raise ValueError(
                f"runtime skill {source['runtime']!r} exceeds 64 MiB limit"
            )
        uploads.append((target, data))
        if executable is True:
            scripts.append(target)
        return total, count

    err_task = asyncio.create_task(read_stderr())
    buf = bytearray()
    total_bytes = 0
    entry_count = 0
    try:
        async for chunk in process.stdout:
            buf.extend(chunk)
            while (nl := buf.find(b"\n")) != -1:
                line = bytes(memoryview(buf)[:nl]).rstrip(b"\r")
                del buf[: nl + 1]
                total_bytes, entry_count = add_line(line, total_bytes, entry_count)
            if len(buf) > _MAX_SKILL_RECORD_BYTES:
                raise ValueError(
                    f"runtime skill record in {source['runtime']!r} exceeds 16 MiB"
                )
        if buf:
            total_bytes, _ = add_line(
                bytes(buf).rstrip(b"\r"), total_bytes, entry_count
            )
        exit_code = await process.wait()
        await err_task
    except BaseException:
        err_task.cancel()
        await process.kill()
        raise
    if exit_code:
        err_text = b"".join(stderr_chunks).decode(errors="replace")
        raise RuntimeError(
            f"installing runtime skills from {source['runtime']!r} failed: {err_text}"
        )
    return uploads, scripts, empty_dirs, same_dir


@dataclass(frozen=True, repr=False)
class ExecutionEnv:
    """The harness side of a rollout. Only the bridge can select the workspace.

    `data` is the task as presented to this segment, including any rewritten or
    resumed prompt. `trace.task.data` retains the original task.
    """

    harness: Runtime
    bridge: ExecutionConnection
    ctx: ModelContext
    trace: Trace
    data: TaskData
    base_url: str
    secret: str
    mcp: Mapping[str, MCPEndpoint] = field(default_factory=dict)
    program: Program = field(default_factory=Program, repr=False, compare=False)
    """The main harness job to follow across Prime checkpoints."""
    restored_program: dict[str, Any] | None = None
    """If present the first turn attaches to this job in the restored harness VM."""

    def __post_init__(self) -> None:
        require_separate_harness(self.harness.backend, self.workspace.backend)

    @property
    def workspace(self) -> Runtime:
        return self.bridge.runtime

    @property
    def agent_dir(self) -> str:
        """Private state for this rollout, including any mirrored skill paths."""
        return self.harness.temp_path(f"vf-agent-{self.trace.id}")

    async def write_agent_file(self, name: str, data: bytes | str | dict | list) -> str:
        """Stage a private file, encoding structured CLI settings as JSON."""
        path = f"{self.agent_dir}/{name}"
        if isinstance(data, (dict, list)):
            data = json.dumps(data)
        await self.harness.write(path, data.encode() if isinstance(data, str) else data)
        return path

    @property
    def endpoint(self) -> str:
        return f"{self.base_url}/v1"

    @property
    def gate_url(self) -> str:
        return f"{self.base_url}/tool"


class Harness(ABC, Generic[ConfigT]):
    HARNESS_TARGET: ClassVar[str] = "base"
    """Dockerfile stage for this harness's dedicated image."""
    APPENDS_SYSTEM_PROMPT: ClassVar[bool] = False
    """Emit `TaskData.system_prompt` separately instead of folding it into the user prompt."""
    SUPPORTS_MCP: ClassVar[bool] = False
    SUPPORTS_TOOL_INTERCEPTION: ClassVar[bool] = False
    """Whether the program asks the rollout's `/tool` gate (handed over as
    `env.gate_url`) before executing each tool call, so a request hook can
    deny a call and the model sees the policy's result in its place. Without the gate
    a pre-execution rewrite can only end the rollout."""
    REQUIRES_SAMPLED_TOOLS: ClassVar[bool] = False
    """Whether the gate refuses calls the model did not sample. Leave this off for
    programs whose tools make nested calls."""
    SUPPORTS_RESUME: ClassVar[bool] = False
    """Whether the default `resume()` can relaunch this harness from the
    accumulated Messages transcript."""
    EXECUTES_CODE: ClassVar[bool] = True
    """Whether the program hands the model workspace execution and therefore requires
    a container runtime — true for every real harness; tool-less chat loops (`null`)
    override to False."""
    NEEDS_WORKSPACE_FS: ClassVar[bool] = False
    """Whether the program runs native file/search/patch tools inside the harness
    sandbox against the mounted workspace (`workdir`). Built-in harnesses that execute
    local file tools in the harness sandbox set True; custom `Harness` subclasses and
    harnesses whose tools execute remotely in the workspace sandbox default to False."""
    SUPPORTS_SKILLS: ClassVar[bool] = False
    """Whether the program discovers SKILL.md skills — it calls
    `install_skills` with a run-scoped discovery location; configuring
    `skills` on a harness without support is rejected up front."""

    SUPPORTS_MEMORY_RESTORE: ClassVar[bool] = False
    """Whether a box restored from a memory snapshot continues this harness: its
    program runs as a job of the box that the host only waits for (`Runtime.run(...,
    program=)`), and it reaches the host only through the endpoint it was given."""

    # These exits end a rollout like a framework limit, not as an error.
    _STOP_EXITS: ClassVar[dict[int, str]] = {
        COMPACTION_FORMAT_VIOLATION_EXIT_CODE: "format_violation",
        COMPACTION_FAILED_EXIT_CODE: "compaction_failed",
    }

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        if "__init__" in cls.__dict__:
            raise TypeError(
                f"{cls.__name__} must not override Harness.__init__; initialize per run in launch()"
            )

    def __init__(self, config: ConfigT) -> None:
        self.config = config
        self.readable_roots: tuple[str, ...] = ()
        """Harness directories open to native read tools, such as skills. Programs in
        them run in the workspace."""

    @property
    def needs_workspace_fs(self) -> bool:
        """Whether this harness instance needs the workspace filesystem mounted."""
        return bool(self.EXECUTES_CODE and self.NEEDS_WORKSPACE_FS)

    def harness_image(self, runtime_type: str = "prime") -> str:
        """Select the image built for the configured CLI release or commit."""
        if self.HARNESS_TARGET == "base":
            return harness_image(runtime_type)
        version = getattr(self.config, "version", None) or getattr(
            self.config, "commit", "v1"
        )
        return harness_image(runtime_type, self.HARNESS_TARGET, version)

    def replay_view(self, message: Message, dialect: DialectName | None) -> Message:
        """`message` as this harness re-sends it on later requests over `dialect` (None
        before the first intercepted request). Override only for
        deterministic cosmetic rewrites (e.g. dropped whitespace-only text), never for
        content changes, so a replayed turn matches the turn it came from in the trace
        graph instead of forking it."""
        return message

    def replay_view_for(
        self, workdir: str | None
    ) -> Callable[[Message, DialectName | None], Message]:
        """Bind any directory-specific replay rules to this trace."""
        return self.replay_view

    def _launch_system_prompt(self, system: str | None) -> str | None:
        """The separate system message this harness prepends at launch, if any."""
        return system if self.APPENDS_SYSTEM_PROMPT else None

    def resolve_prompt(
        self, task: TaskData
    ) -> tuple[str | None, str | Messages | None]:
        """Resolve system-prompt placement without constraining the initial prompt.

        Each `launch()` owns the prompt shapes its program accepts. In particular,
        accepting initial Messages is distinct from `SUPPORTS_RESUME`, which means
        the default `resume()` can replay an accumulated conversation.
        """
        prompt = task.prompt
        system = task.system_prompt
        if system is None or self.APPENDS_SYSTEM_PROMPT:
            return self._launch_system_prompt(system), prompt
        if not isinstance(prompt, str):
            raise TypeError(
                f"Harness {self.config.id!r} cannot fold a system prompt into a "
                f"{'Messages' if prompt is not None else 'None'} prompt; set "
                "APPENDS_SYSTEM_PROMPT to emit it as a system message."
            )
        if self.config.id not in _WARNED_SYSTEM_PROMPT:
            _WARNED_SYSTEM_PROMPT.add(self.config.id)
            logger.warning(
                "Harness %s does not support a separate system prompt - prepending "
                "task.system_prompt to the user prompt",
                self.config.id,
            )
        return None, f"{system}\n\n{prompt}"

    def resolve_text_prompt(self, task: TaskData) -> tuple[str | None, str | None]:
        """Resolve a harness prompt whose launch program accepts only plain text."""
        system, prompt = self.resolve_prompt(task)
        if prompt is not None and not isinstance(prompt, str):
            raise ValueError(
                f"Harness {self.config.id!r} does not support a Messages prompt; "
                "task.prompt must be a string or None."
            )
        return system, prompt

    async def setup_worker(self, connection: ExecutionConnection) -> None:
        """Provision native tool bundles in the workspace before egress is locked."""

    def can_gate_tool(self, call: ToolCall) -> bool:
        """Whether this native call can consume a policy replacement at its gate."""
        return self.SUPPORTS_TOOL_INTERCEPTION

    def check_tool_call(self, call: ToolCall, *, intercepted: bool) -> None:
        """Refuse native modes whose execution cannot satisfy the active policy."""

    async def _write_skill_entries(
        self,
        targets: list[Runtime],
        uploads: deque[tuple[str, bytes]],
        scripts: list[str],
        empty_dirs: list[str],
    ) -> None:
        uploaded_paths = [path for path, _ in uploads]
        if empty_dirs and targets:
            for runtime in targets:
                result = await runtime.run(["mkdir", "-p", "--", *empty_dirs], {})
                if result.exit_code:
                    raise HarnessError(
                        f"cannot create skill directories: {result.stderr}"
                    )
        # Bound writes across both sandboxes (one process per file on Docker).
        # Finish this source before the next one overwrites matching files.
        failure = None
        while targets and uploads:
            count = min(len(uploads), _UPLOAD_BATCH // len(targets))
            batch = (uploads.popleft() for _ in range(count))
            results = await asyncio.gather(
                *(
                    runtime.write(path, data)
                    for path, data in batch
                    for runtime in targets
                ),
                return_exceptions=True,
            )
            for result in results:
                if failure is None and isinstance(result, BaseException):
                    failure = result
        if failure is not None:
            raise failure
        if uploaded_paths and targets:
            for runtime in targets:
                for offset in range(0, len(uploaded_paths), _UPLOAD_BATCH):
                    chunk = uploaded_paths[offset : offset + _UPLOAD_BATCH]
                    result = await runtime.run(["chmod", "a-x", "--", *chunk], {})
                    if result.exit_code:
                        raise HarnessError(
                            f"cannot reset skill file permissions: {result.stderr}"
                        )
        if scripts and targets:
            for runtime in targets:
                for offset in range(0, len(scripts), _UPLOAD_BATCH):
                    chunk = scripts[offset : offset + _UPLOAD_BATCH]
                    result = await runtime.run(["chmod", "+x", "--", *chunk], {})
                    if result.exit_code:
                        raise HarnessError(
                            f"cannot mark skill files executable: {result.stderr}"
                        )

    async def mirror_harness_skills(self, env: ExecutionEnv, path: str) -> None:
        """Stage a harness-bundled skill directory into the workspace at `path`."""
        self.readable_roots = (*self.readable_roots, path)
        if not hasattr(env.harness, "exec"):
            return
        uploads, scripts, empty_dirs, _ = await _skill_files(
            env.harness, {"runtime": path}, path, from_harness=True
        )
        target = (
            env.workspace.with_user("root")
            if getattr(env.workspace.backend, "SUPPORTS_USER_SWITCHING", False)
            else env.workspace
        )
        has_entries = bool(uploads or empty_dirs)
        await self._write_skill_entries([target], uploads, scripts, empty_dirs)
        if has_entries:
            chmod = await target.run(["chmod", "-R", "a+rX", "--", path], {})
            if chmod.exit_code:
                raise HarnessError(
                    f"cannot expose bundled skills at {path!r}: {chmod.stderr}"
                )

    async def install_skills(self, env: ExecutionEnv, dest: str | None = None) -> str:
        """Expose the same skill paths to the agent and workspace commands."""
        dest = dest or f"{env.agent_dir}/skills"
        root = PurePosixPath(dest)
        mounted = self.needs_workspace_fs and not root.is_absolute()
        if self.config.skills and not mounted:
            self.readable_roots = (*self.readable_roots, dest)
        for skill in self.config.skills:
            uploads, scripts, empty_dirs, same_workspace_dir = await _skill_files(
                env.workspace, skill, dest
            )
            # A relative discovery directory on the shared mount needs only
            # one copy. Never copy a workspace skill over its own source.
            targets = [] if mounted else [env.harness]
            if not same_workspace_dir:
                targets.append(env.workspace)
            await self._write_skill_entries(targets, uploads, scripts, empty_dirs)
        return dest

    async def _check_result(
        self, trace: Trace, runtime: Runtime, result: ProgramResult
    ) -> None:
        code = result.exit_code
        if not code or trace.stop_condition is not None:
            return  # a @stop refused a turn mid-rollout; the exit is expected
        if condition := self._STOP_EXITS.get(code):
            trace.stop(condition)
            return
        # The real cause is at the END of a traceback, so keep the tail.
        detail = (result.stderr or result.stdout).strip()[-2000:] or "<no output>"
        name = f"harness {self.config.id!r}"
        if not await runtime.alive():
            raise SandboxError(f"runtime died under {name} (exit {code}): {detail}")
        if code == MODEL_TRANSPORT_ERROR_EXIT_CODE:
            raise InterceptionError(
                f"{name} model connection to interception failed: {detail}"
            )
        if code == 137:
            from verifiers.v1.runtimes.oom import AGENT_CGROUP
            from verifiers.v1.runtimes.runtime import run_control

            killed = False
            with contextlib.suppress(Exception):
                events = await run_control(
                    runtime, ["cat", f"{AGENT_CGROUP}/memory.events"]
                )
                if not events.exit_code:
                    for line in events.stdout.splitlines():
                        match line.split():
                            case ["oom_kill", n] if n.isdecimal() and int(n) > 0:
                                killed = True
            if killed:
                raise HarnessError(
                    f"{name} was OOM-killed by harness memory limit (exit {code}): {detail}"
                )
        raise HarnessError(f"{name} exited {code}: {detail}")

    async def session(self, env: ExecutionEnv) -> HarnessSession:
        """Create the rollout-scoped handle that drives this harness."""
        return HarnessSession(self, env)

    async def score(self, trace: Trace, runtime: Runtime) -> None:
        """Run this harness's `@metric` methods over the finished trace, recording
        each into `trace.metrics`. Metrics declare what they need (`task`, `trace`,
        `runtime`) and can read what the harness left behind in the runtime."""
        fns = discover_decorated(self, "metric")
        if fns:
            async with boundary(HarnessError, f"harness {self.config.id!r} metric"):
                await score_metrics(
                    fns, {"task": trace.task.data, "trace": trace, "runtime": runtime}
                )

    @classmethod
    def supports_interaction(cls) -> bool:
        """A user can continue a live session or replay the conversation."""
        return (
            cls.SUPPORTS_RESUME
            or cls.resume is not Harness.resume
            or cls.session is not Harness.session
        )

    async def resume(self, env: ExecutionEnv, messages: Messages) -> ProgramResult:
        """Relaunch a stateless harness with the conversation so far."""
        if not self.SUPPORTS_RESUME:
            raise HarnessError(f"harness {self.config.id!r} cannot resume an exchange")
        branch = env.trace.messages
        # Launch regenerates just this leading message. Later system messages,
        # including intentional duplicates, are part of the conversation.
        prefix = self._launch_system_prompt(env.data.system_prompt)
        if (
            prefix
            and branch
            and branch[0].role == "system"
            and branch[0].content == prefix
        ):
            branch = branch[1:]
        data = env.data.model_copy(update={"prompt": [*branch, *messages]})
        return await self.launch(replace(env, data=data))

    @abstractmethod
    async def launch(self, env: ExecutionEnv) -> ProgramResult:
        """Run the agent program in `env.harness` using `resolve_prompt(env.data)`.

        Route model calls through `env.endpoint` with `env.secret`. Bind task
        commands to `env.workspace` and wire `env.mcp` into the program.
        """


class HarnessSession:
    """One rollout's stateful handle onto one harness execution.

    The base adapter preserves the segment-oriented harness interface by invoking
    `launch()` once and `resume()` for later caller turns. Specialized handles can
    override `_run()` and `close()` to retain transport state across those turns.
    """

    def __init__(self, harness: Harness, env: ExecutionEnv) -> None:
        self.harness = harness
        self.env = env
        self._closed = False
        self._attached = env.restored_program

    async def steer(self, message: str, *, message_id: str | None = None) -> dict:
        """Deliver a user message during a running turn, if supported by the harness."""
        raise NotImplementedError(
            f"harness {self.harness.config.id!r} does not support steering"
        )

    def _ensure_open(self) -> None:
        if self._closed:
            raise HarnessError(
                f"harness {self.harness.config.id!r} session is already closed"
            )

    async def turn(self, messages: Messages | None = None) -> None:
        """Run one harness segment while retaining session state for the next."""
        self._ensure_open()
        attached, self._attached = self._attached, None
        async with boundary(HarnessError, f"harness {self.harness.config.id!r}"):
            result = await self._run(messages, attached)
        await self.harness._check_result(self.env.trace, self.env.harness, result)

    def memory_state(self) -> dict[str, Any] | None:
        """The running program to reattach after a checkpoint, if any."""
        job = self.env.program.job
        return {"job": dict(job)} if job is not None else None

    async def _run(
        self, messages: Messages | None, attached: dict[str, Any] | None
    ) -> ProgramResult:
        if attached is not None:
            return await self.env.harness.attach(
                attached["job"], program=self.env.program
            )
        if messages is None:
            return await self.harness.launch(self.env)
        return await self.harness.resume(self.env, messages)

    async def close(self) -> None:
        """Close session-owned resources. Idempotent."""
        self._closed = True
