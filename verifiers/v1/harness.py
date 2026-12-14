from __future__ import annotations

import asyncio
import base64
import os
from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from pathlib import PurePosixPath
from typing import (
    TYPE_CHECKING,
    Any,
    ClassVar,
    Generic,
    Protocol,
    TypeVar,
    runtime_checkable,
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
from verifiers.v1.runtimes.base import current_program, require_separate_harness
from verifiers.v1.task import TaskData
from verifiers.v1.types import Message, Messages, ToolCall, ToolMessage
from verifiers.v1.utils.decorators import (
    discover_decorated,
    invoke_all,
    seed,
    unseed,
)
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


# Task images need neither Python nor tar. Encode names as well as contents so
# embedded tabs and newlines cannot create extra entries.
_READ_SKILLS = r"""
[ -d "$1" ] || { echo "skill directory not found: $1" >&2; exit 1; }
cd -- "$1"
find . -type f -exec sh -ec '
    for f do
        printf "%s" "${f#./}" | base64 | tr -d "\r\n"
        if [ -x "$f" ]; then printf "\t1\t"; else printf "\t0\t"; fi
        base64 < "$f" | tr -d "\r\n"
        echo
    done
' vf-skills {} +
"""


async def _skill_files(
    workspace: Runtime, source: SkillSource
) -> dict[str, tuple[bytes, bool]]:
    """Read a skill once, preserving executable files across both sandboxes."""
    if not isinstance(source, dict):
        folder = source.resolve()
        if not folder.is_dir():
            raise ValueError(f"skill {str(folder)!r} is not a folder")
        return {
            file.relative_to(folder).as_posix(): (
                file.read_bytes(),
                os.access(file, os.X_OK),
            )
            for file in folder.rglob("*")
            if file.is_file()
        }

    result = await workspace.run(
        ["sh", "-ec", _READ_SKILLS, "vf-skills", source["runtime"]], {}
    )
    if result.exit_code:
        raise RuntimeError(
            f"installing runtime skills from {source['runtime']!r} failed: {result.stderr}"
        )
    files = {}
    for line in result.stdout.splitlines():
        name, mode, content = line.split("\t")
        rel = base64.b64decode(name, validate=True).decode(errors="surrogateescape")
        path = PurePosixPath(rel)
        if not path.parts or path.is_absolute() or ".." in path.parts or "\x00" in rel:
            raise ValueError(f"invalid runtime skill path {rel!r}")
        files[rel] = base64.b64decode(content, validate=True), mode == "1"
    return files


@runtime_checkable
class RemoteToolHandler(Protocol):
    """Workspace-side native tool executor for split harnesses."""

    @property
    def native_tools(self) -> frozenset[str] | None: ...

    async def __call__(self, call: ToolCall) -> ToolMessage: ...

    async def aclose(self) -> None: ...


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

    def __post_init__(self) -> None:
        require_separate_harness(self.harness.backend, self.workspace.backend)

    @property
    def workspace(self) -> Runtime:
        return self.bridge.runtime

    @property
    def agent_dir(self) -> str:
        """Private state for this rollout, including any mirrored skill paths."""
        return self.harness.temp_path(f"vf-agent-{self.trace.id}")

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

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        if "__init__" in cls.__dict__:
            raise TypeError(
                f"{cls.__name__} must not override Harness.__init__; initialize per run in launch()"
            )

    def __init__(self, config: ConfigT) -> None:
        self.config = config
        self.skill_roots: tuple[str, ...] = ()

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
            return system if self.APPENDS_SYSTEM_PROMPT else None, prompt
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
        """Provision and register native processes in the workspace before launch."""

    def remote_tools(self, connection: ExecutionConnection) -> RemoteToolHandler | None:
        """Bind workspace tools to the connection prepared by setup_worker()."""
        return None

    def can_gate_tool(self, call: ToolCall) -> bool:
        """Whether this native call can consume a policy replacement at its gate."""
        return self.SUPPORTS_TOOL_INTERCEPTION

    def check_tool_call(self, call: ToolCall, *, intercepted: bool) -> None:
        """Refuse native modes whose execution cannot satisfy the active policy."""

    async def install_skills(
        self,
        env: ExecutionEnv,
        dest: str,
        *,
        mirror: bool = False,
    ) -> None:
        """Install skills in the harness, mirroring private paths used by remote tools."""
        harness, workspace = env.harness, env.workspace
        if not self.config.skills:
            return
        if self.needs_workspace_fs and not PurePosixPath(dest).is_absolute():
            # Both runtimes see the same working directory through FUSE or a volume.
            targets = (workspace,)
        else:
            targets = (harness, workspace) if mirror else (harness,)
            if dest not in self.skill_roots:
                self.skill_roots = (*self.skill_roots, dest)
        for skill in self.config.skills:
            root = PurePosixPath(skill_destination(skill, dest))
            files = await _skill_files(workspace, skill)
            for runtime in targets:
                if (
                    runtime is workspace
                    and isinstance(skill, dict)
                    and PurePosixPath(skill["runtime"]) == root
                ):
                    continue
                await asyncio.gather(
                    *(
                        runtime.write(str(root / name), data)
                        for name, (data, _) in files.items()
                    )
                )
                scripts = [
                    str(root / name)
                    for name, (_, executable) in files.items()
                    if executable
                ]
                if scripts:
                    result = await runtime.run(["chmod", "+x", "--", *scripts], {})
                    if result.exit_code:
                        raise HarnessError(
                            f"cannot mark skill files executable: {result.stderr}"
                        )

    async def _check_result(
        self, trace: Trace, runtime: Runtime, result: ProgramResult
    ) -> None:
        if trace.stop_condition is not None:
            return  # a @stop refused a turn mid-rollout; the exit is expected
        if result.exit_code == 0:
            return
        # A failed compaction ends the rollout like a framework limit, not as an error.
        if result.exit_code == COMPACTION_FORMAT_VIOLATION_EXIT_CODE:
            trace.stop("format_violation")
            return
        if result.exit_code == COMPACTION_FAILED_EXIT_CODE:
            trace.stop("compaction_failed")
            return
        # The real cause is at the END of a traceback, so keep the tail.
        detail = (result.stderr or result.stdout).strip()[-2000:] or "<no output>"
        if not await runtime.alive():
            raise SandboxError(
                f"runtime died under harness {self.config.id!r} "
                f"(exit {result.exit_code}): {detail}"
            )
        if result.exit_code == MODEL_TRANSPORT_ERROR_EXIT_CODE:
            raise InterceptionError(
                f"harness {self.config.id!r} model connection to interception failed: {detail}"
            )
        raise HarnessError(
            f"harness {self.config.id!r} exited {result.exit_code}: {detail}"
        )

    async def session(self, env: ExecutionEnv) -> HarnessSession:
        """Create the rollout-scoped handle that drives this harness."""
        return HarnessSession(self, env)

    async def restore_session(self, env: ExecutionEnv) -> HarnessSession:
        """Stateful harnesses override this to reattach without repeating setup."""
        return await self.session(env)

    async def score(self, trace: Trace, runtime: Runtime) -> None:
        """Run this harness's `@metric` methods over the finished trace, recording
        each into `trace.metrics`. Metrics declare what they need (`task`, `trace`,
        `runtime`) and can read what the harness left behind in the runtime."""
        available = {
            "task": trace.task.data,
            "trace": trace,
            "runtime": runtime,
        }
        fns = discover_decorated(self, "metric")
        seed(trace.metrics, (fn.__name__ for fn in fns))
        async with boundary(HarnessError, f"harness {self.config.id!r} metric"):
            results = await invoke_all(fns, available)
        for fn, result in zip(fns, results):
            if isinstance(result, Mapping):
                unseed(trace.metrics, fn.__name__)
                trace.record_metrics(result)
            else:
                trace.record_metric(fn.__name__, result)

    async def resume(self, env: ExecutionEnv, messages: Messages) -> ProgramResult:
        """Relaunch a stateless harness with the conversation so far."""
        if not self.SUPPORTS_RESUME:
            raise HarnessError(f"harness {self.config.id!r} cannot resume an exchange")
        # resolve_prompt re-emits the system prompt, if present. Otherwise
        # preserve explicit system messages from a Messages prompt.
        conversation = [
            m
            for m in env.trace.messages
            if m.role != "system" or env.data.system_prompt is None
        ]
        data = env.data.model_copy(update={"prompt": [*conversation, *messages]})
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
        self.program = Program()
        """The main program's job while a segment runs (`Runtime.run(..., program=)`)."""
        self._attached: dict[str, Any] | None = None
        """The state of the segment the restored box still runs (`reattach`)."""

    async def steer(self, message: str, *, message_id: str | None = None) -> dict:
        """Deliver a user message during a running turn, if supported by the harness."""
        raise NotImplementedError(
            f"harness {self.harness.config.id!r} does not support steering"
        )

    async def turn(self, messages: Messages | None = None) -> None:
        """Run one harness segment while retaining session state for the next."""
        if self._closed:
            raise HarnessError(
                f"harness {self.harness.config.id!r} session is already closed"
            )
        attached, self._attached = self._attached, None
        token = current_program.set(self.program)
        try:
            async with boundary(HarnessError, f"harness {self.harness.config.id!r}"):
                if attached is not None:
                    result = await self._continue(attached)
                else:
                    result = await self._run(messages)
        finally:
            current_program.reset(token)
        await self.harness._check_result(self.env.trace, self.env.harness, result)

    def memory_state(self) -> dict[str, Any] | None:
        """What `reattach` needs to continue the running segment in a box restored from
        a memory snapshot taken now, or None when no segment runs."""
        if self.program.job is None:
            return None
        return {"job": dict(self.program.job)}

    def reattach(self, state: dict[str, Any]) -> None:
        """Prepare this new session for a box restored from a memory snapshot: its
        first `turn` waits for the segment the box still runs instead of starting
        one. `state` is what `memory_state` returned when the snapshot was taken."""
        self._attached = state

    async def _continue(self, state: dict[str, Any]) -> ProgramResult:
        return await self.env.harness.attach(state["job"], program=self.program)

    async def _run(self, messages: Messages | None) -> ProgramResult:
        if messages is None:
            return await self.harness.launch(self.env)
        return await self.harness.resume(self.env, messages)

    async def close(self) -> None:
        """Close session-owned resources. Idempotent."""
        self._closed = True
