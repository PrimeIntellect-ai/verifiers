from __future__ import annotations

import asyncio
import base64
import os
import posixpath
from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass, field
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
from verifiers.v1.configs.deployment import (
    DOCKER_HARNESS_IMAGE,
    DOCKER_HARNESS_IMAGE_PREFIX,
    HARNESS_IMAGE,
    HARNESS_IMAGE_PREFIX,
)
from verifiers.v1.configs.harness import DialectName, HarnessConfig, skill_destination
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
from verifiers.v1.runtimes.base import current_program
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
    from verifiers.v1.runtimes.deployment import ExecutionConnection
    from verifiers.v1.trace import Trace

logger = get_logger(__name__)

_WARNED_SYSTEM_PROMPT: set[str] = set()
"""Harness ids already warned about folding the system prompt: the warning is per
config, so it fires once per process, not once per rollout."""


ConfigT = TypeVar("ConfigT", bound=HarnessConfig)


@runtime_checkable
class RemoteToolHandler(Protocol):
    """Workspace-side native tool executor for split harnesses."""

    @property
    def native_tools(self) -> frozenset[str] | None: ...

    async def __call__(self, call: ToolCall) -> ToolMessage: ...

    async def aclose(self, *, abandon: bool = False) -> None: ...


@dataclass(frozen=True)
class ExecutionEnv:
    """Typed rollout execution environment passed to harness launch/session hooks."""

    harness: Runtime
    workspace: Runtime
    bridge: ExecutionConnection
    gate_url: str
    mcp: Mapping[str, MCPEndpoint] = field(default_factory=dict)


class Harness(ABC, Generic[ConfigT]):
    HARNESS_TARGET: ClassVar[str | None] = None
    """Dockerfile stage for this harness's dedicated image (`None` = `base`)."""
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
                f"{cls.__name__} must not override Harness.__init__; use setup() instead"
            )

    def __init__(self, config: ConfigT) -> None:
        self.config = config
        self.skill_roots: tuple[str, ...] = ()

    @property
    def needs_workspace_fs(self) -> bool:
        """Whether this harness instance needs the workspace filesystem mounted."""
        return bool(self.EXECUTES_CODE and self.NEEDS_WORKSPACE_FS)

    @property
    def harness_target(self) -> str:
        """Dockerfile build target for this harness's sandbox image."""
        return self.HARNESS_TARGET or "base"

    @property
    def harness_tag(self) -> str:
        """Image tag corresponding to this harness's default pinned version."""
        default_cfg = type(self.config).model_construct()
        raw = getattr(default_cfg, "version", getattr(default_cfg, "commit", None))
        if not raw:
            return "v1"
        tag = "".join(c if c.isalnum() or c in "._-" else "-" for c in str(raw)).strip(
            ".-"
        )
        return tag[:24] if len(tag) == 40 else tag

    def harness_image(self, runtime_type: str = "prime") -> str:
        """Prepared container image for this harness's dedicated sandbox."""
        prefix = (
            DOCKER_HARNESS_IMAGE_PREFIX
            if runtime_type == "docker"
            else HARNESS_IMAGE_PREFIX
        )
        target = self.harness_target
        if target == "base":
            return DOCKER_HARNESS_IMAGE if runtime_type == "docker" else HARNESS_IMAGE
        return f"{prefix}-{target}:{self.harness_tag}"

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

    async def setup(self, runtime: Runtime) -> None:
        """Provision this harness through `runtime` before its execution timeout starts."""

    async def remote_tools(
        self, runtime: Runtime, data: TaskData
    ) -> RemoteToolHandler | None:
        """Prepare an adapter to run in A against B. Native workers return None and register
        their workspace commands with the connection in setup_execution()."""
        from verifiers.v1.harnesses.utils.remote_shell import (
            _SHELL_TOOLS,
            WorkspaceShellTools,
        )

        key = (self.HARNESS_TARGET or self.config.id or "").replace("-", "_")
        if key in _SHELL_TOOLS:
            return WorkspaceShellTools(
                runtime, key, tuple(self.config.disabled_tools or ())
            )
        return None

    def can_gate_tool(self, call: ToolCall) -> bool:
        """Whether this native call can consume a policy replacement at its gate."""
        return self.SUPPORTS_TOOL_INTERCEPTION

    def check_tool_call(self, call: ToolCall, *, intercepted: bool) -> None:
        """Refuse native modes whose execution cannot satisfy the active policy."""

    async def setup_execution(
        self, runtime: Runtime, connection: ExecutionConnection
    ) -> None:
        """Concurrently with `setup(runtime)` in the harness sandbox, prepare native
        workers in `connection.runtime` and register them with the shared execution connection.
        The connection owns worker streams and cleanup on every runtime."""
        # Adapters bind through remote_tools(); native workers override this hook.

    async def install_skills(
        self,
        env: ExecutionEnv,
        dest: str,
        *,
        mirror: bool = False,
    ) -> None:
        """Install `config.skills` in the program's discovery directory.
        Runtime roots are bridged from `env.workspace`; host skill folders are uploaded.
        When `mirror=True`, skills are also copied into `env.workspace`."""
        if self.config.skills and dest not in self.skill_roots:
            self.skill_roots = (*self.skill_roots, dest)
        await self._install_skills_between(
            env.harness, env.workspace, dest, mirror=mirror
        )

    async def _install_skills_between(
        self,
        harness: Runtime,
        workspace: Runtime,
        dest: str,
        *,
        mirror: bool = False,
    ) -> None:
        copy_script = (
            '[ -d "$1" ] || { echo "skill directory not found: $1" >&2; exit 1; }; '
            'mkdir -p -- "$2"; '
            'src=$(CDPATH= cd -- "$1" && pwd -P); '
            'dst=$(CDPATH= cd -- "$2" && pwd -P); '
            '[ "$src" != "$dst" ] || exit 0; '
            'case "$dst" in "$src"/*) echo "skill destination $dst is inside source $src" >&2; exit 1;; esac; '
            'cp -pR -- "$src"/. "$dst"/'
        )

        archive_script = (
            '[ -d "$1" ] || { echo "skill directory not found: $1" >&2; exit 1; }; '
            'cd -- "$1"; '
            "find . -type f -exec sh -e -c '"
            "for f do "
            '  rel="${f#./}"; '
            '  name_b64=$(printf "%s" "$rel" | base64 | tr -d "\\r\\n"); '
            '  mode=0; [ -x "$f" ] && mode=1; '
            '  data_b64=$(base64 < "$f" | tr -d "\\r\\n"); '
            '  printf "%s\\t%s\\t%s\\n" "$name_b64" "$mode" "$data_b64"; '
            "done' vf-skills {} +"
        )

        async def copy_in_place(rt: Runtime, src: str, dst: str) -> None:
            copied = await rt.run(
                ["sh", "-e", "-c", copy_script, "vf-skills", src, dst], {}
            )
            if copied.exit_code:
                raise RuntimeError(
                    f"installing runtime skills from {src!r} failed: {copied.stderr}"
                )

        for skill in self.config.skills:
            target_dir = posixpath.normpath(skill_destination(skill, dest))
            if isinstance(skill, dict):
                archived = await workspace.run(
                    [
                        "sh",
                        "-e",
                        "-c",
                        archive_script,
                        "vf-skills",
                        skill["runtime"],
                    ],
                    {},
                )
                if archived.exit_code:
                    raise RuntimeError(
                        f"installing runtime skills from {skill['runtime']!r} failed: {archived.stderr}"
                    )
                uploads = []
                executables = []
                if archived.stdout:
                    for line in archived.stdout.splitlines():
                        if not line:
                            continue
                        parts = line.split("\t")
                        if len(parts) != 3:
                            raise RuntimeError(
                                f"malformed skill archive entry from {skill['runtime']!r}"
                            )
                        name_b64, mode, b64 = parts
                        rel = base64.b64decode(name_b64).decode(
                            "utf-8", errors="surrogateescape"
                        )
                        if "\x00" in rel or rel.startswith("/"):
                            raise ValueError(
                                f"invalid runtime skill path {rel!r} in {skill['runtime']!r}"
                            )
                        target = posixpath.normpath(posixpath.join(target_dir, rel))
                        if target == target_dir or not target.startswith(
                            f"{target_dir}/"
                        ):
                            raise ValueError(
                                f"runtime skill path {rel!r} escapes {target_dir!r}"
                            )
                        uploads.append((target, base64.b64decode(b64)))
                        if mode == "1":
                            executables.append(target)
                if mirror and skill["runtime"] != target_dir:
                    await copy_in_place(workspace, skill["runtime"], target_dir)
                targets: tuple[Runtime, ...] = (harness,)
            else:
                # Resolve so `.`/`..` entries get their real folder name (and can't
                # place files outside `dest`).
                skill = skill.resolve()
                if not skill.is_dir():
                    raise ValueError(f"skill {str(skill)!r} is not a folder")
                uploads = []
                executables = []
                for file in skill.rglob("*"):
                    if not file.is_file():
                        continue
                    target = f"{target_dir}/{file.relative_to(skill).as_posix()}"
                    uploads.append((target, file.read_bytes()))
                    if os.access(file, os.X_OK):
                        executables.append(target)
                targets = (harness, workspace) if mirror else (harness,)
            for rt in targets:
                await asyncio.gather(
                    *(rt.write(target, data) for target, data in uploads)
                )
                if executables:
                    await rt.run(["chmod", "+x", *executables], {})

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

    async def session(
        self,
        ctx: ModelContext,
        trace: Trace,
        env: ExecutionEnv,
        endpoint: str,
        secret: str,
        data: TaskData,
    ) -> HarnessSession:
        """Create the rollout-scoped handle that drives this harness."""
        return HarnessSession(
            self,
            ctx,
            trace,
            env,
            endpoint,
            secret,
            data,
        )

    async def restore_session(
        self,
        ctx: ModelContext,
        trace: Trace,
        env: ExecutionEnv,
        endpoint: str,
        secret: str,
        data: TaskData,
    ) -> HarnessSession:
        """Create a session handle for a rollout restored from a memory snapshot.

        Defaults to `session()` for harnesses whose session setup has no side effects
        on the restored VM. Stateful harnesses (such as `ACPHarness`) override this to
        reattach without running initial setup against the already-running VM."""
        return await self.session(ctx, trace, env, endpoint, secret, data)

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

    async def resume(
        self,
        ctx: ModelContext,
        trace: Trace,
        env: ExecutionEnv,
        endpoint: str,
        secret: str,
        data: TaskData,
        messages: Messages,
    ) -> ProgramResult:
        """Run the next segment of an exchange this trace already carries: the user
        spoke (`messages`), the program answers — with the whole conversation behind
        it. The default relaunches the program on the accreted conversation (the
        trace's current branch plus `messages`) as a Messages prompt: correct for any
        stateless chat program, including the very first segment of an exchange the
        user opens (an empty branch). A harness with its own session state overrides
        this or returns a specialized session handle with a native continuation
        instead of replaying a conversation it already owns."""
        if not self.SUPPORTS_RESUME:
            raise HarnessError(
                f"harness {self.config.id!r} cannot continue an exchange: it neither "
                "overrides resume() nor supports a Messages prompt for the default "
                "relaunch-on-the-conversation."
            )
        branch = trace.branches[-1].messages if trace.branches else []
        # `resolve_prompt` re-emits `data.system_prompt`; only de-duplicate those
        # system messages when it has something to re-emit. Explicit system
        # messages in a Messages prompt must survive a resumed segment.
        conversation = [
            *(m for m in branch if m.role != "system" or data.system_prompt is None),
            *messages,
        ]
        return await self.launch(
            ctx,
            trace,
            env,
            endpoint,
            secret,
            data.model_copy(update={"prompt": conversation}),
        )

    @abstractmethod
    async def launch(
        self,
        ctx: ModelContext,
        trace: Trace,
        env: ExecutionEnv,
        endpoint: str,
        secret: str,
        data: TaskData,
    ) -> ProgramResult:
        """Run the harness program through `env.harness` to completion and return its result.
        `data` is this segment's wire view of the task (`resolve_prompt(data)` — for
        a resumed exchange its prompt is the accreted conversation, and it may
        differ from `trace.task.data`, the run's recorded view); model calls must
        reach the interception server at `endpoint` (bearer token `secret`);
        `env.mcp` holds the task's tool servers to wire in. Each harness owns the
        env its program needs (the compact harness sets OPENAI_*).

        The interception is the contract, not the process: a harness may run its
        loop in-process instead of launching a program, as long as every model call
        goes through `endpoint` + `secret` — it then returns a synthetic success
        `ProgramResult`, and the trace is the record of what ran."""


class HarnessSession:
    """One rollout's stateful handle onto one harness execution.

    The base adapter preserves the segment-oriented harness interface by invoking
    `launch()` once and `resume()` for later caller turns. Specialized handles can
    override `_run()` and `close()` to retain transport state across those turns.
    """

    def __init__(
        self,
        harness: Harness,
        ctx: ModelContext,
        trace: Trace,
        env: ExecutionEnv,
        endpoint: str,
        secret: str,
        data: TaskData,
    ) -> None:
        self.harness = harness
        self.ctx = ctx
        self.trace = trace
        self.env = env
        self.runtime = env.harness
        self.endpoint = endpoint
        self.secret = secret
        self.data = data
        self._closed = False
        self.program = Program()
        """The main program's job while a segment runs (`Runtime.run(..., program=)`)."""
        self.memory = False
        """Whether the rollout takes memory snapshots: the session then keeps no
        connection into the box that a stopped box would break."""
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
        await self.harness._check_result(self.trace, self.runtime, result)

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
        return await self.runtime.attach(state["job"], program=self.program)

    async def _run(self, messages: Messages | None) -> ProgramResult:
        if messages is None:
            return await self.harness.launch(
                self.ctx,
                self.trace,
                self.env,
                self.endpoint,
                self.secret,
                self.data,
            )
        return await self.harness.resume(
            self.ctx,
            self.trace,
            self.env,
            self.endpoint,
            self.secret,
            self.data,
            messages,
        )

    async def close(self) -> None:
        """Close session-owned resources. Idempotent."""
        self._closed = True
