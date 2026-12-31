from __future__ import annotations

import asyncio
import os
from abc import ABC, abstractmethod
from collections import deque
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, Generic, Literal, TypeVar

from verifiers.v1.clients import ModelContext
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
from verifiers.v1.types import (
    AssistantMessage,
    Message,
    Messages,
    UserMessage,
    content_text,
)
from verifiers.v1.utils.decorators import (
    discover_decorated,
    invoke_all,
    seed,
    unseed,
)
from verifiers.v1.utils.logging import get_logger

if TYPE_CHECKING:
    # Annotation-only: `Trace` appears in signatures only, so this module stays
    # importable below the trace record.
    from verifiers.v1.trace import Trace

logger = get_logger(__name__)

_WARNED_SYSTEM_PROMPT: set[str] = set()
"""Harness ids already warned about folding the system prompt: the warning is per
config, so it fires once per process, not once per rollout."""


ConfigT = TypeVar("ConfigT", bound=HarnessConfig)

CompactionBoundary = Literal["pre_compaction", "post_compaction"]


def match_compaction_boundary(
    messages: Messages, *, pre_prefix: str, post_prefix: str
) -> CompactionBoundary | None:
    """Classify an incoming model prompt as a pre- or post-compaction boundary.

    Pre-compaction prompts append a compaction instruction (`pre_prefix`) after at
    least one assistant turn. Post-compaction prompts contain the compacted summary
    framing (`post_prefix`); they may also include a preserved assistant/tool suffix
    when compaction fell back to an earlier prefix (`messages[:last_good]`), so the
    caller deduplicates post-compaction capture per compaction cycle.
    """
    if not messages:
        return None
    has_assistant = any(isinstance(m, AssistantMessage) for m in messages)
    last = messages[-1]
    if (
        has_assistant
        and isinstance(last, UserMessage)
        and content_text(last.content).lstrip().startswith(pre_prefix)
    ):
        return "pre_compaction"
    if any(
        isinstance(m, UserMessage)
        and content_text(m.content).lstrip().startswith(post_prefix)
        for m in messages
    ):
        return "post_compaction"
    return None


_UPLOAD_BATCH = 64


def _read_skill(skill: Path, dest: str) -> tuple[deque[tuple[str, bytes]], list[str]]:
    """Stage the whole folder before the first write, off the event loop."""
    skill = skill.resolve()
    if not skill.is_dir():
        raise ValueError(f"skill {str(skill)!r} is not a folder")
    target_dir = skill_destination(skill, dest)
    uploads: deque[tuple[str, bytes]] = deque()
    executables = []
    for file in skill.rglob("*"):
        if not file.is_file():
            continue
        target = f"{target_dir}/{file.relative_to(skill).as_posix()}"
        uploads.append((target, file.read_bytes()))
        if os.access(file, os.X_OK):
            executables.append(target)
    return uploads, executables


class Harness(ABC, Generic[ConfigT]):
    APPENDS_SYSTEM_PROMPT: ClassVar[bool] = False
    """Emit `TaskData.system_prompt` separately instead of folding it into the user prompt."""
    SUPPORTS_MCP: ClassVar[bool] = False
    SUPPORTS_TOOL_INTERCEPTION: ClassVar[bool] = False
    """Whether the program asks the rollout's `/tool` gate (handed over as
    `tool_interception_url`) before executing each tool call, so a request hook can
    deny a call and the model sees the policy's result in its place. Without the gate
    a pre-execution rewrite can only end the rollout."""
    SUPPORTS_RESUME: ClassVar[bool] = False
    """Whether the default `resume()` can relaunch this harness from the
    accumulated Messages transcript."""
    EXECUTES_CODE: ClassVar[bool] = True
    """Whether the program hands the model local execution in the runtime — true for
    every real harness; the tool-less chat loops (`null`) override to False. Read
    where model-directed execution changes the rules: the subprocess-on-host
    warning, the judge env's sandbox requirement."""
    SUPPORTS_SKILLS: ClassVar[bool] = False
    """Whether the program discovers SKILL.md skills — it calls
    `install_skills` with a run-scoped discovery location; configuring
    `skills` on a harness without support is rejected up front."""
    NEEDS_CONTAINER: ClassVar[bool] = True
    """Whether the program must run in a container runtime: True for every harness
    that installs and drives a third-party program — on the host (subprocess) it
    leaks host state (auth, config, processes) both ways. Only the minimal
    in-house loops (`bash`, `null`) override to False."""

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

    def replay_view(self, message: Message, dialect: DialectName | None) -> Message:
        """`message` as this harness re-sends it on later requests over `dialect` (None
        before the first intercepted request). Override only for
        deterministic cosmetic rewrites (e.g. dropped whitespace-only text), never for
        content changes, so a replayed turn matches the turn it came from in the trace
        graph instead of forking it."""
        return message

    def compaction_boundary(self, messages: Messages) -> CompactionBoundary | None:
        """Classify an incoming model request prompt as a ``pre_compaction`` or
        ``post_compaction`` fork boundary, or ``None`` for ordinary turns."""
        return None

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

    async def install_skills(self, runtime: Runtime, dest: str) -> None:
        """Install `config.skills` in the program's discovery directory.
        Runtime roots are copied in place; host skill folders are uploaded."""
        for skill in self.config.skills:
            if isinstance(skill, dict):
                target_dir = skill_destination(skill, dest)
                result = await runtime.run(
                    [
                        "sh",
                        "-e",
                        "-c",
                        r"""
[ -d "$1" ]
source=$(CDPATH= cd -- "$1/." && pwd -P)
mkdir -p -- "$2"
target=$(CDPATH= cd -- "$2/." && pwd -P)
[ "$source" != "$target" ] || exit 0
# A source such as "." must not copy the destination back into itself.
exclude=$(printf '%s' "./${target#"${source%/}/"}" | sed 's/[][\\*?]/\\&/g')
# POSIX sh returns only the extractor's status; fd 3 also reports producer failure.
copy_failed=$(
    exec 3>&1
    { tar -C "$source" --exclude="$exclude" -cf - . || printf failed >&3; } |
        tar -xpf - -C "$target"
)
[ -z "$copy_failed" ]
""",
                        "vf-skills",
                        skill["runtime"],
                        target_dir,
                    ],
                    {},
                )
                if result.exit_code:
                    raise RuntimeError(
                        f"installing runtime skills from {skill['runtime']!r} failed: {result.stderr}"
                    )
                continue
            uploads, executables = await asyncio.to_thread(_read_skill, skill, dest)
            # Bound outstanding writes (one process per file on Docker). Finish
            # this source before the next one overwrites matching files.
            failure = None
            # Release completed files before staging the next folder.
            while uploads:
                count = min(len(uploads), _UPLOAD_BATCH)
                batch = (uploads.popleft() for _ in range(count))
                results = await asyncio.gather(
                    *(runtime.write(target, data) for target, data in batch),
                    return_exceptions=True,
                )
                for result in results:
                    if failure is None and isinstance(result, BaseException):
                        failure = result
            if failure is not None:
                raise failure
            if executables:
                # `write` moves bytes, not modes; restore the execute bits scripts need.
                await runtime.run(["chmod", "+x", *executables], {})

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
        runtime: Runtime,
        endpoint: str,
        secret: str,
        mcp_urls: dict[str, str],
        data: TaskData,
        tool_interception_url: str | None = None,
    ) -> HarnessSession:
        """Create the rollout-scoped handle that drives this harness.

        The default adapts the existing launch/resume contract. Stateful harness
        transports override this factory so one handle can own their live process,
        connection, or native session for the rollout's full interaction.
        """
        return HarnessSession(
            self,
            ctx,
            trace,
            runtime,
            endpoint,
            secret,
            mcp_urls,
            data,
            tool_interception_url,
        )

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

    def _launch_system_prompt(self, system: str | None) -> str | None:
        """The separate system message this harness prepends at launch, if any."""
        return system if self.APPENDS_SYSTEM_PROMPT else None

    async def resume(
        self,
        ctx: ModelContext,
        trace: Trace,
        runtime: Runtime,
        endpoint: str,
        secret: str,
        mcp_urls: dict[str, str],
        data: TaskData,
        messages: Messages,
        tool_interception_url: str | None = None,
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
        branch = trace.messages
        # Launch regenerates just this leading message. Later system messages,
        # including intentional duplicates, are part of the conversation.
        prefix = self._launch_system_prompt(data.system_prompt)
        if (
            prefix
            and branch
            and branch[0].role == "system"
            and branch[0].content == prefix
        ):
            branch = branch[1:]
        conversation = [*branch, *messages]
        kwargs = (
            {"tool_interception_url": tool_interception_url}
            if self.SUPPORTS_TOOL_INTERCEPTION
            else {}
        )
        return await self.launch(
            ctx,
            trace,
            runtime,
            endpoint,
            secret,
            mcp_urls,
            data.model_copy(update={"prompt": conversation}),
            **kwargs,
        )

    async def cleanup(self, trace: Trace, runtime: Runtime) -> None:
        """Remove harness-owned per-rollout state after scoring and before the
        runtime is released. Implementations should be idempotent."""

    @abstractmethod
    async def launch(
        self,
        ctx: ModelContext,
        trace: Trace,
        runtime: Runtime,
        endpoint: str,
        secret: str,
        mcp_urls: dict[str, str],
        data: TaskData,
    ) -> ProgramResult:
        """Run the harness program through `runtime` to completion and return its result.
        `data` is this segment's wire view of the task (`resolve_prompt(data)` — for
        a resumed exchange its prompt is the accreted conversation, and it may
        differ from `trace.task.data`, the run's recorded view); model calls must
        reach the interception server at `endpoint` (bearer token `secret`);
        wire in `mcp_urls` with the per-server headers returned by
        `self.config.resolve_mcp_headers(mcp_urls)`. Each harness owns the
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
        runtime: Runtime,
        endpoint: str,
        secret: str,
        mcp_urls: dict[str, str],
        data: TaskData,
        tool_interception_url: str | None = None,
    ) -> None:
        self.harness = harness
        self.ctx = ctx
        self.trace = trace
        self.runtime = runtime
        self.endpoint = endpoint
        self.secret = secret
        self.mcp_urls = mcp_urls
        self.data = data
        self.tool_interception_url = tool_interception_url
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

    def idle_state(self) -> dict[str, Any] | None:
        """What `reattach_idle` needs to continue this session between segments in a
        box restored from an idle memory snapshot, or None when no live harness state
        persists between segments."""
        return None

    def reattach_idle(self, state: dict[str, Any]) -> None:
        """Prepare this new session to continue from an idle between-segment memory
        snapshot (`idle_state`)."""

    async def _continue(self, state: dict[str, Any]) -> ProgramResult:
        return await self.runtime.attach(state["job"], program=self.program)

    async def _run(self, messages: Messages | None) -> ProgramResult:
        if messages is None:
            kwargs = (
                {"tool_interception_url": self.tool_interception_url}
                if self.harness.SUPPORTS_TOOL_INTERCEPTION
                else {}
            )
            return await self.harness.launch(
                self.ctx,
                self.trace,
                self.runtime,
                self.endpoint,
                self.secret,
                self.mcp_urls,
                self.data,
                **kwargs,
            )
        return await self.harness.resume(
            self.ctx,
            self.trace,
            self.runtime,
            self.endpoint,
            self.secret,
            self.mcp_urls,
            self.data,
            messages,
            self.tool_interception_url,
        )

    async def close(self) -> None:
        """Close session-owned resources. Idempotent."""
        self._closed = True
