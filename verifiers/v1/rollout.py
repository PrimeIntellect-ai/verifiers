"""Lifecycle of one agent rollout."""

import asyncio
import contextlib
import logging
import time
import uuid
from collections.abc import Awaitable, Callable
from contextlib import AsyncExitStack
from dataclasses import dataclass
from typing import Any, Literal
from urllib.parse import urlsplit

from pydantic import BaseModel, Field

from verifiers.v1.clients import ModelRoute
from verifiers.v1.configs.agent import AgentConfig, RolloutCheckpointConfig
from verifiers.v1.configs.runtime import NetworkPolicyConfig
from verifiers.v1.configs.scoring import resolve_scoring
from verifiers.v1.errors import (
    HarnessError,
    RelayError,
    RolloutError,
    SandboxError,
    TaskError,
    ToolsetError,
    boundary,
)
from verifiers.v1.grading import (
    grade_task,
    score_shared,
    scoring_transaction,
    verifier_runtime,
)
from verifiers.v1.harness import ExecutionEnv, Harness, HarnessSession
from verifiers.v1.harnesses.codex import CodexHarness
from verifiers.v1.interception import Interception, serve_interception
from verifiers.v1.interception.launcher import HarnessSessionHandle
from verifiers.v1.interception.relay import RELEASE_ATTEMPTS, Relay
from verifiers.v1.mcp import MCPEndpoint, SharedToolServer, serve_tools
from verifiers.v1.restore import LIVE, restorable, restore_entry, unsaveable
from verifiers.v1.runtimes import (
    Runtime,
    RuntimeConfig,
    RuntimeLoss,
    Snapshot,
    backend_cls,
    make_backend,
)
from verifiers.v1.runtimes.deployment import HarnessSpec
from verifiers.v1.runtimes.fuse_mount import WorkspaceFSClient, WorkspaceFuseHandle
from verifiers.v1.runtimes.lifecycle import Checkpointable
from verifiers.v1.runtimes.private_network import tool_vms
from verifiers.v1.session import (
    RolloutLimits,
    RolloutSession,
    hook_boundary,
)
from verifiers.v1.state import state_cls
from verifiers.v1.task import Task
from verifiers.v1.trace import (
    WORKSPACE,
    AgentInfo,
    Checkpoint,
    TimeSpan,
    Trace,
    TraceTask,
)
from verifiers.v1.types import Messages, Request, Response, SystemMessage, UserMessage
from verifiers.v1.utils.aio import run_shielded
from verifiers.v1.utils.artifacts import collect
from verifiers.v1.utils.decorators import discover_decorated, invoke
from verifiers.v1.utils.format import format_time
from verifiers.v1.utils.logging import clip, get_logger

logger = get_logger(__name__)


def _group(name: str, fields: list[tuple[str, object]]) -> str:
    """`name=(k=v k=v)`, or nothing when there are no fields."""
    if not fields:
        return ""
    return f"{name}=({' '.join(f'{k}={v}' for k, v in fields)})"


@dataclass(frozen=True)
class RolloutTimeouts:
    """Per-stage rollout timeouts, each bounding one rollout stage."""

    setup: float | None = None
    """Timeout (in seconds) for task/harness setup through session preparation."""
    agent: float | None = None
    """Timeout (in seconds) for the agent's solve attempt."""
    finalize: float | None = None
    """Timeout (in seconds) for the task + harness finalize hooks."""
    scoring: float | None = None
    """Combined budget (in seconds) for harness metrics and task scoring, including
    isolated verifier setup and retries. Finalization has its own budget."""


class EndpointState(BaseModel):
    """Serialized connection state for a checkpointed tool server endpoint."""

    url: str
    secret: str = ""
    relay: dict[str, Any] | None = None


class LiveState(BaseModel):
    """Typed schema for `Checkpoint.session['live']`."""

    program: dict[str, Any]
    relay: dict[str, Any] = Field(default_factory=dict)
    harness_session: dict[str, Any] | None = None
    secret: str
    components: dict[str, dict[str, Any]] = Field(default_factory=dict)
    workspace_tools: dict[str, EndpointState] = Field(default_factory=dict)
    tools: dict[str, EndpointState] = Field(default_factory=dict)


HOLD_SECONDS = 120
"""How long a saved rollout waits for its owner's `release` before it goes on by itself."""
TOOLS_REST_SECONDS = 60
"""How long a snapshot of a box with tool server VMs waits for the box to ask for a
model turn or a tool verdict, when no tool call is under way between them."""
REATTACH_BACKOFFS = (0.25, 0.5)
"""Delays between retries when reattaching detached components after a snapshot."""


def _origin(url: str) -> str:
    parts = urlsplit(url)
    return f"{parts.scheme}://{parts.netloc}"


def _unpin(taken: asyncio.Future[Checkpoint]) -> None:
    if not taken.cancelled():
        taken.result().pinned = False


_HOME_PROBE = (
    "home=$(awk -F: -v u=\"$1\" '$1 == u { print $6 }' /etc/passwd); "
    'test -n "$home" || exit 1; home=${2:-$home}; echo "$home"; test -d "$home"'
)


async def resolve_agent_runtime(
    runtime: Runtime, user: str | None, home: str | None = None
) -> Runtime:
    """The workspace view for the agent’s tools. Bind `user` when declared,
    with `HOME` set to `home` or its passwd home. `user` must exist with a home it can write
    (task authors ship it in the image), and the view must really run as it, so a
    runtime ignoring the user never runs the agent as root."""
    if user is None:
        return runtime
    lookup = await runtime.run(["sh", "-c", _HOME_PROBE, "sh", user, home or ""], {})
    home = lookup.stdout.strip()
    if not home:
        raise TaskError(f"agent_user {user!r} does not exist in the image")
    if lookup.exit_code != 0:
        raise TaskError(f"agent_user {user!r} has no home directory ({home})")
    view = runtime.with_user(user, home=home)
    probe = await view.run(["sh", "-c", 'id -un; test -w "$HOME" && echo writable'], {})
    effective, *rest = probe.stdout.split() or [""]
    if effective != user:
        raise SandboxError(
            f"{type(runtime.backend).__name__} ran as {effective!r} instead of agent_user "
            f"{user!r}; refusing to run the agent"
        )
    if rest != ["writable"]:
        raise TaskError(f"agent_user {user!r} cannot write its home directory ({home})")
    return view


def kept(checkpoints: list[Checkpoint], keep: Literal["last"] | int) -> set[str]:
    """The ids of the restorable `checkpoints` (durable, not deleted) that the `keep`
    policy holds on to (`RolloutCheckpointConfig.keep`): the newest always, plus every
    k-th (by position among the rollout's own snapshots, the 1st, the 1+k-th, ...) for
    `k`. An owner's pinned snapshots take no position; deleted and pending ones keep
    theirs, so a snapshot dropped once stays dropped."""
    own = [c for c in checkpoints if not c.pinned]
    live = [(index, c) for index, c in enumerate(own) if c.time.end and not c.deleted]
    if not live:
        return set()
    held = {live[-1][1].id}
    if keep != "last":
        held.update(c.id for index, c in live if index % keep == 0)
    return held


class Rollout:
    """Manages one rollout's lifecycle (open, step, close)."""

    _remote_session: HarnessSessionHandle | None = None
    _remote_session_finalized: bool = False
    _workspace_gateway_url: str | None = None

    def __init__(
        self,
        *,
        task: Task,
        agent_config: AgentConfig,
        harness: Harness,
        route: ModelRoute,
        runtime_config: RuntimeConfig,
        has_user: bool = False,
        timeouts: RolloutTimeouts,
        limits: RolloutLimits,
        shared_tools: dict[str, SharedToolServer] | None = None,
        interception: Interception | None = None,
        runtime: Runtime | None = None,
        on_trace: Callable[[Trace], None] | None = None,
        collect_artifacts: bool = False,
        on_score: Callable[[Trace, Runtime], Awaitable[None]] | None = None,
        trace_id: str | None = None,
        attempt: int = 1,
        restore: tuple[Trace, Checkpoint] | None = None,
        checkpoint: RolloutCheckpointConfig | None = None,
    ) -> None:
        """`attempt` numbers this run among the trace's retries, from 1 (stamped on
        the trace and the errors it captures). `restore` continues a failed attempt's trace from one of
        its checkpoints: the trace rewinds to it and this run boots its box from the
        snapshot instead of setting the task up again. `checkpoint` configures periodic
        box snapshots for a retry to restore, and deletes the ones its `keep` policy
        drops as newer ones become restorable; the owner of the retries deletes the
        rest once the run is final — this rollout deletes them only when it aborts."""
        self._on_score = on_score
        self.task = task
        self.harness = harness
        self.route = route
        self.runtime_config = runtime_config
        self._scoring_policy = resolve_scoring(task.scoring, agent_config.scoring)
        self._grading_config = None
        self._scoring_task = task
        self._grader = None
        self.deployment = None
        self._deployment_config = agent_config.deployment
        self._lost: RuntimeLoss | None = None
        self._has_user = has_user
        self._timeouts = timeouts
        self._agent_time_remaining = self._timeouts.agent
        self._agent_time_spent = 0.0
        """Seconds of the agent's time budget the finished segments spent."""
        self._segment_start: float | None = None
        """When the running segment began (loop time), or None between segments."""
        self._shared_tools = shared_tools or {}
        self._interception = interception
        self.runtime = runtime
        self._borrowed_runtime = runtime
        self._collect_artifacts = collect_artifacts
        self._checkpointing = checkpoint
        self._durable: dict[str, asyncio.Task[None]] = {}
        """The snapshots still on their way to restorable, by checkpoint id."""
        self._captures: set[asyncio.Task] = set()
        """Snapshots being taken (`_checkpoint`), for `_settle_checkpoints` to wait for."""
        self._attempt = attempt
        self._restore: Checkpoint | None = None
        self.restored_turns: int | None = None
        """The model turns the restored trace held when this run began (None for a run
        that did not restore)."""
        self.deleted_snapshots: set[str] = set()
        """The snapshots this run deleted."""
        self._pruning = asyncio.Lock()
        self.rewound_snapshots: list[Snapshot] = []
        """The snapshots of the checkpoints the restored trace dropped (taken after the
        one restored)."""
        self._last_capture = 0.0
        self._snapshot_request = asyncio.Lock()
        self._snapshot_timer: asyncio.TimerHandle | None = None
        self.resumes_scoring = False
        """Whether this run continues a rollout saved in scoring: its agent's turns are
        done, and its scoring runs again from the box a run of its scoring saved
        (`scoring_point`)."""
        self._finalized = False
        self._grading_box: Snapshot | None = None
        """With isolated scoring, the grading box to restore instead of making one."""
        self._grading_state: dict | None = None
        self._grading_task: dict | None = None
        if restore is not None:
            self.trace, self._restore = restore
            self.trace.attempt = attempt
            # The agent's time budget is the rollout's, not the attempt's: what ran
            # before the snapshot is spent.
            self._agent_time_spent = self._restore.agent_time
            if self._agent_time_remaining is not None:
                self._agent_time_remaining = max(
                    0.0, self._agent_time_remaining - self._agent_time_spent
                )
            self.rewound_snapshots = self.trace.rewind(self._restore)
            self.restored_turns = self.trace.num_turns
            self._restore.restored = True
            session = self._restore.session or {}
            if session.get("stage") == "scoring":
                self.resumes_scoring = True
                self._finalized = session["finalized"]
                self.trace.stop_condition, self.trace.stop_info = session["stop"]
                self.trace.metrics = dict(session["metrics"])
                self.trace.is_timeout = session["timeout"]
                self.trace.root_reply = session["root_reply"]
                if session["box"] == "grading":
                    self._grading_box = self._restore.workspace
                    self._grading_state = session["grading_state"]
                    self._grading_task = session["grading_task"]
        else:
            self.trace = Trace(
                **({"id": trace_id} if trace_id is not None else {}),
                attempt=attempt,
                task=TraceTask.from_task(task),
                state=state_cls(type(task))(),
                # The seat's resolved config, role overrides included — the agent
                # this trace can be reproduced with.
                agent=AgentInfo(config=agent_config),
            )
            if on_trace is not None:
                on_trace(self.trace)
        # Earlier attempts still own their snapshots and may clean them up on cancellation.
        self._inherited_checkpoints = len(self.trace.checkpoints)
        self.trace._replay_view = harness.replay_view
        interceptors = [
            (hook_boundary(fn, allow_trace=False), fn)
            for fn in discover_decorated(task, "intercept")
        ]
        stops = [(hook_boundary(fn, allow_trace=True), fn) for fn in task.hooks("stop")]
        # Each `skip_scoring` stop, mapped to its fixed reward (None for `True`).
        self._skip_scoring_stops = {
            fn.__name__: None if skip is True else float(skip)
            for _, fn in stops
            if (skip := getattr(fn, "stop_skip_scoring", False)) is not False
        }
        self._session = RolloutSession(
            route=route,
            trace=self.trace,
            network_policy=(
                runtime_config
                if isinstance(runtime_config, NetworkPolicyConfig)
                else NetworkPolicyConfig()
            ),
            trace_stops=[fn for boundary, fn in stops if boundary is Trace],
            limits=limits,
            request_interceptors=[
                fn for boundary, fn in interceptors if boundary is Request
            ],
            response_interceptors=[
                fn for boundary, fn in interceptors if boundary is Response
            ],
            request_stops=[fn for boundary, fn in stops if boundary is Request],
            response_stops=[fn for boundary, fn in stops if boundary is Response],
            gates_tools=harness.SUPPORTS_TOOL_INTERCEPTION,
            tool_gate_can_deny=harness.can_gate_tool,
            check_tool_call=harness.check_tool_call,
            codex_version=harness.config.version
            if isinstance(harness, CodexHarness)
            else None,
        )
        self._memory = False
        """Whether this run can take memory snapshots: decided at `open`, once the box,
        its relay and the task's tool servers are known."""
        self.unsaveable: str | None = "it has not booted its box yet"
        """Why this run takes no memory snapshots, so `save` returns nothing; None when
        it takes them."""
        self.save_skipped: str | None = None
        """Why the last `save` returned nothing."""
        self._state_unsaved: str | None = None
        """Why the newest snapshot could not record the task state, if it could not."""
        self._tools_busy = False
        """Whether the newest snapshot was given up because a tool call was under way."""
        self._hold_id: str | None = None
        """Identifies the pending owner save, then its exported snapshot, until release."""
        self._release_timer: asyncio.TimerHandle | None = None
        self._unheld = asyncio.Event()
        """Cleared while an owner holds the rollout at its checkpoint."""
        self._unheld.set()
        self._deadline: asyncio.Timeout | None = None
        """The running segment's agent deadline, which a hold stops."""
        self._hold_started: float | None = None
        self._hold_deadline: float | None = None
        """When the agent deadline was due as the hold stopped it."""
        self._held_time = 0.0
        """Seconds the running segment spent held: the owner's time, not the agent's."""
        self._capturing = asyncio.Lock()
        if self._restore is not None:
            assert self._restore.session is not None
            self._session.restore(self._restore.session)
        self._stack = AsyncExitStack()
        self._failed = False
        self._failure: Exception | None = None
        self._opened = False
        self._deployment_started = False
        self._closed = False
        self._closing = asyncio.Event()
        self._endpoint: str | None = None
        self._relay: Relay | None = None
        """The relay a harness in a remote box reaches the interception server through."""
        self._fuse: WorkspaceFuseHandle | None = None
        """Standalone FUSE mount daemon inside a Prime harness VM (when not using remote session)."""
        self._remote_session: HarnessSessionHandle | None = None
        """Harness-side split `InterceptionServer` daemon running inside a Prime harness VM."""
        self._remote_session_finalized = False
        self._workspace_gateway_url: str | None = None
        """Workspace sandboxd gateway URL allowlisted on the harness VM's egress policy."""
        self._urls: dict[str, MCPEndpoint] = {}
        self._tool_relays: dict[str, tuple[Relay, MCPEndpoint]] = {}
        """Each tool server VM's relay in the box, with the endpoint it forwards to."""
        self._harness_session: HarnessSession | None = None
        self._agent_runtime: Runtime | None = None
        self._workspace_runtime: Runtime | None = None
        self._components: list[tuple[str, Checkpointable]] = []
        self._live_state: LiveState | None = (
            LiveState.model_validate(self._restore.session["live"])
            if self._restore is not None
            and self._restore.session is not None
            and "live" in self._restore.session
            else None
        )
        self.deadline_at: float | None = None
        """The active harness segment's absolute deadline (event-loop clock), or
        None between segments / when unbounded. An interaction spends one cumulative
        `timeouts.agent` budget only while its own segments run, so time awaiting
        the caller (including another interleaved agent) cannot starve it."""

    @property
    def ok(self) -> bool:
        """Whether the exchange can continue: nothing failed, nothing stopped it."""
        return not self._failed and self.trace.stop_condition is None

    @property
    def closed(self) -> bool:
        """Whether `close()` (or `abort()`) already ran — no further segments."""
        return self._closed

    @property
    def failure(self) -> Exception | None:
        """The original exception most recently captured onto the trace."""
        return self._failure

    def fail(self, error: Exception, stage: str | None = None) -> None:
        """Record `error` as this rollout's outcome (captured onto the trace, the
        remaining stages skipped) — the run's owner reporting a failure the run
        itself couldn't see, e.g. its user raising between segments. `stage` names
        the rollout stage it broke in, when known."""
        if (
            self._borrowed_runtime is not None
            and self._borrowed_runtime.backend.stopped
        ):
            # The owner tore the borrowed box down mid-run — a lifetime bug in the
            # borrowing program: raise to the caller instead of capturing a
            # misattributed error onto the trace.
            raise ValueError(
                f"borrowed runtime {self._borrowed_runtime.name!r} was torn down by its owner "
                "mid-run; keep the provisioning context open until every run "
                "placed into the box has completed"
            ) from error
        if not isinstance(error, RolloutError):
            logger.exception("Failed rollout with an unexpected error")
        self._failed = True
        self._failure = error
        self.trace.record_error(error, attempt=self._attempt, stage=stage)

    def timeout(self, stage: str) -> None:
        """Record `stage`'s expired deadline as this rollout's outcome: a stop, not
        a failure — no further segments run, but finalize and scoring still do."""
        logger.debug("Hit the %s timeout", stage)
        self.trace.record_timeout(stage)

    async def _workspace_lost(self) -> RuntimeLoss | None:
        """Confirm a lost workspace with its provider before classifying the trace."""
        backend = getattr(self.deployment, "execution_backend", None)
        return await backend.lost() if backend is not None else None

    def _workspace_gone(self, loss: RuntimeLoss) -> None:
        """End the agent's execution on a lost workspace. A loss the provider attributes
        to its own infrastructure fails the rollout, so that it can be retried; any
        other leaves nothing to finalize or score, so the trace keeps no rewards."""
        self.trace.info["workspace_loss"] = {"cause": loss.cause, **loss.evidence}
        if loss.infra:
            self.fail(SandboxError(f"workspace lost by its provider ({loss.cause})"))
            return
        logger.warning("Lost workspace cause=%s", loss.cause)
        self._lost = loss
        self.trace.stop("workspace_lost", override=True)
        self._session.release()

    async def open(self) -> bool:
        """Boot the rollout's world up to the point where segments can run: start
        (or borrow) the runtime, run task + harness setup, bring up the
        interception slot and tool servers. Returns whether the exchange can
        proceed; a setup failure is captured onto the trace."""
        self._opened = True
        LIVE.add(self)
        self.trace.timing.boot.start = time.time()
        self.trace.notify()
        if self._borrowed_runtime is None:
            config = self.runtime_config
            name = self.trace.id
            if self._restore is not None:
                # A restored trace keeps its id; its new box must not collide with the
                # box an earlier attempt or process left behind.
                name = f"{self.trace.id}-{uuid.uuid4().hex[:8]}"
                # A rollout graded in a box of its own needs only a workspace: the
                # snapshot is of the grading box.
                if self._grading_box is None:
                    config = backend_cls(config).restore_config(
                        config, self._restore.workspace
                    )
            self.runtime = make_backend(config, name=name).bind()
        elif (
            self._borrowed_runtime is not None
            and self._borrowed_runtime.backend.stopped
        ):
            # A lifetime bug in the borrowing program: raise to the caller instead
            # of capturing onto the trace.
            raise ValueError(
                f"borrowed runtime {self.runtime.name!r} was already torn "
                "down by its owner; keep the provisioning context open for every run "
                "placed into the box"
            )
        runtime = self.runtime
        assert self.trace.agent is not None  # minted with the trace
        self.trace.agent.runtime = runtime.info.model_copy()
        if self._restore is None:
            logger.debug(
                "Starting rollout harness=%s runtime=%s",
                self.harness.config.name,
                self.runtime_config.type,
            )
        else:
            logger.info(
                "Restoring rollout from checkpoint %s at turn %d harness=%s runtime=%s",
                self._restore.id,
                self.trace.num_turns,
                self.harness.config.name,
                self.runtime_config.type,
            )
        restored = self._restore is not None
        loop = asyncio.get_running_loop()
        setup_timeout: asyncio.Timeout | None = None
        setup_deadline = (
            None if self._timeouts.setup is None else loop.time() + self._timeouts.setup
        )
        try:
            # Provisioning, hooks, and service setup share one budget.
            async with asyncio.timeout_at(setup_deadline) as setup_timeout:
                runtime_env = dict(self.task.runtime_env())
                if self._borrowed_runtime is None:
                    runtime.backend.env = runtime_env
                    runtime = self.runtime = runtime.with_env(runtime_env)
                else:
                    runtime = runtime.with_env({**runtime.env, **runtime_env})
                    self.runtime = runtime
                if self.task.data.prompt is None and not self._has_user:
                    raise TaskError(
                        "task has no prompt and no user to open the conversation; set "
                        "task.prompt, or drive the run through agent.interaction() and open "
                        "it with the first turn(message)"
                    )
                async with boundary(ToolsetError, "building tool servers"):
                    toolsets = self.task.toolsets(self.task.config)
                spec = self.task.deployment_spec()
                harness_restore = (
                    self._restore.harness if self._restore is not None else None
                )
                if restored and not self.resumes_scoring and harness_restore is None:
                    raise SandboxError(
                        "split rollout restore requires a paired harness snapshot"
                    )
                # Tool servers on Prime VMs of their own boot with the workspace.
                vms = tool_vms(
                    toolsets,
                    runtime.backend.config,
                    borrowed=self._borrowed_runtime is not None,
                )
                if self._restore is not None:
                    # Each continues its snapshot from the box's stop, still serving.
                    saved = self._restore.tool_snapshots()
                    if set(saved) != set(vms):
                        raise SandboxError(
                            "the rollout cannot continue from its memory snapshot: "
                            f"it holds tool server VMs {sorted(saved)}, the task "
                            f"runs {sorted(vms)}"
                        )
                    vms = {
                        name: backend_cls(config).restore_config(config, saved[name])
                        for name, config in vms.items()
                    }
                self.deployment = runtime.backend.deploy(
                    spec=spec,
                    tool_vms=vms,
                    tool_services={
                        service
                        for toolset in toolsets
                        if (service := getattr(toolset.config, "service", None))
                    },
                    env=runtime.env,
                    config=self._deployment_config,
                    borrowed_runtime=self._borrowed_runtime,
                    harness=(
                        None
                        if self.resumes_scoring
                        else HarnessSpec(
                            image=self.harness.harness_image,
                            restore=harness_restore,
                            network=self.runtime_config,
                            needs_workspace_fs=getattr(
                                self.harness, "needs_workspace_fs", True
                            ),
                        )
                    ),
                )
                try:
                    await self.deployment.start()
                    self._deployment_started = True
                    runtime = self.runtime = self.deployment.workspace
                    if not self.resumes_scoring:
                        self.trace.agent.harness_runtime = (
                            self.deployment._harness_runtime.info.model_copy()
                        )
                finally:
                    # Providers may assign an ID before startup fails; retain it for diagnostics.
                    self.trace.agent.runtime = runtime.info.model_copy()
                if not self.task.scoring_deferred:
                    isolated = self._scoring_policy.mode == "isolated"
                    self._scoring_task = self.task.grading_task(
                        runtime, scoring=self._scoring_policy
                    )
                    if isolated:
                        self._grader = self._scoring_task
                        self._grading_config = verifier_runtime(
                            self._grader,
                            runtime,
                            # Solver task requirements must not override the verifier's.
                            self.trace.agent.config.runtime,
                            self._scoring_policy,
                        )
                    elif self._scoring_policy.runtime is not None:
                        raise TaskError(
                            "verifier runtime overrides require isolated verification"
                        )
                await runtime.backend.prepare_setup()
                now = time.time()
                self.trace.timing.boot.end = now
                self.trace.timing.setup.start = now
                self.trace.notify()
                if self.resumes_scoring:
                    # The agent's turns are done: the restored box only gets scored.
                    self.unsaveable = "it continues its scoring"
                    if self._grading_box is not None:
                        # Grading restores this box under the scoring budget, which a
                        # snapshot still uploading must not use up.
                        await backend_cls(self._grading_config).wait_restorable(
                            self._grading_box
                        )
                    self.trace.timing.setup.end = time.time()
                    return True
                # A restored box already holds the task's setup.
                if self._restore is None:
                    started = time.perf_counter()
                    async with boundary(TaskError, "task setup"):
                        await invoke(
                            self.task.setup,
                            {
                                "trace": self.trace,
                                "runtime": runtime,
                                "deployment": self.deployment,
                            },
                        )
                    logger.debug(
                        "Set up task in %s", format_time(time.perf_counter() - started)
                    )
                started = time.perf_counter()
                async with (
                    boundary(HarnessError, "harness setup"),
                ):
                    self._agent_runtime = await resolve_agent_runtime(
                        runtime, self.task.data.agent_user, self.task.data.agent_home
                    )
                    await self._setup_harness(restore=restored)
                    # A Prime harness VM runs the split HarnessSessionServer daemon directly
                    # inside the harness box (replacing Relay) using a workspace-scoped auth
                    # token so /tool, FUSE, @intercept/@stop, and /execution never cross Prime Tunnel.
                    if self._uses_remote_session(restored=restored):
                        self._remote_session = HarnessSessionHandle(
                            self._agent_runtime,
                            self.trace.id,
                            running=self._live_state.harness_session
                            if restored and self._live_state is not None
                            else None,
                        )
                        self._stack.push_async_callback(self._remote_session.stop)
                    elif not self._agent_runtime.is_local:
                        self._relay = Relay(
                            self._agent_runtime,
                            self.trace.id,
                            running=self._live_state.relay
                            if restored and self._live_state is not None
                            else None,
                        )
                        self._stack.push_async_callback(self._relay.stop)
                        await self._relay.installed()
                self.unsaveable = unsaveable(self.trace.agent.config, self.harness) or (
                    # Only `Agent.run` continues a rollout from a checkpoint.
                    "it is an interaction, which no checkpoint can continue"
                    if self._has_user
                    else "its agent takes no checkpoints"
                    if self._checkpointing is None
                    # A pause of one LAN member drops its routes: only the owner's
                    # network pause stops a box that its tool server VMs reach.
                    # A 2-VM split rollout with no tool/service peers has no peer LAN
                    # routes to lose, so a borrowed judge can still snapshot it.
                    else "it borrows a box on a private network"
                    if self._borrowed_runtime is not None
                    and getattr(self._borrowed_runtime.backend, "_lan_has_peers", False)
                    # Everything the box reaches must follow it to a new box: the
                    # relay/session daemon and checkpointable toolsets do, and so do tool
                    # servers on VMs of their own, which stop and restore with the box.
                    # Other tool servers and services do not.
                    else "its task has services, shared tools or tool servers off VMs "
                    "of their own"
                    if self._shared_tools
                    or self.deployment.spec is not None
                    or any(
                        not toolset.checkpointable
                        and toolset.server_name not in self.deployment.tool_vms
                        for toolset in toolsets
                    )
                    else None
                )
                self._memory = self.unsaveable is None and (
                    self._relay is not None or self._remote_session is not None
                )
                if restored and not self._memory:
                    raise SandboxError(
                        "the rollout cannot continue from its memory snapshot"
                    )
                logger.debug(
                    "Set up %s harness in %s",
                    self.harness.config.name,
                    format_time(time.perf_counter() - started),
                )
                started = time.perf_counter()
                # `base_url` is the interception server's reachable URL for this rollout.
                # The harness reaches the model at `{base_url}/v1`; tool servers reach this
                # rollout's `/state` + `/task` at `base_url` — it's universally reachable
                # (the interception is exposed whenever any consumer is remote).
                # The relay follows the server to a replacement tunnel, unless tool
                # servers or services reach the server too. Set before the server
                # registers the session: a tunnel lost while the relay starts waits.
                if (
                    (self._relay is not None or self._remote_session is not None)
                    and not any(not toolset.checkpointable for toolset in toolsets)
                    and not self._shared_tools
                    and self.deployment.spec is None
                ):
                    self._session.reroute = self._reroute
                (
                    base_url,
                    model_secret,
                    state_secret,
                ) = await self._stack.enter_async_context(
                    serve_interception(
                        self._interception,
                        self._agent_runtime,
                        self._session,
                        toolsets,
                        self._shared_tools,
                    )
                )
                harness_base = self._agent_runtime.host_url(
                    base_url.rstrip("/")
                ).rstrip("/")
                # A harness restored from memory still sends the secret it got at its
                # launch; the relay/session daemon maps it to this session's gateway token.
                self._secret = (
                    self._live_state.secret
                    if restored and self._live_state is not None
                    else model_secret
                )
                upstream = base_url.rstrip("/")
                workspace_auth: dict[str, Any] | None = None
                use_direct_lan = False
                if self._remote_session is not None:
                    assert self._workspace_runtime is not None
                    assert self._session.workspace_auth_provider is not None
                    workspace_auth = await self._session.workspace_auth_provider()
                    use_direct_lan = (
                        getattr(self._workspace_runtime.backend, "lan", None)
                        is not None
                        and getattr(self._agent_runtime.backend, "lan", None)
                        is not None
                    )
                    self._workspace_gateway_url = str(
                        workspace_auth.get("gateway_url", "")
                    ).rstrip("/")
                    if restored:
                        harness_base = self._remote_session.url
                    else:
                        workers = (
                            dict(self._session.execution_bridge.commands)
                            if self._session.execution_bridge is not None
                            else {}
                        )
                        async with boundary(
                            RelayError, "starting the harness session server"
                        ):
                            harness_base = await self._remote_session.start(
                                gateway_url=upstream,
                                gateway_token=model_secret,
                                box_secret=self._secret,
                                workspace=self._workspace_runtime,
                                workspace_auth=workspace_auth,
                                harness=self.harness,
                                task=self.task,
                                session=self._session,
                                workers=workers,
                                direct_lan=use_direct_lan,
                            )
                elif self._relay is not None:
                    harness_base = self._relay.url
                    if not restored:
                        # The harness holds the model secret anyway; the relay gets
                        # nothing more, so reading its config grants no capability.
                        async with boundary(RelayError, "starting the relay"):
                            harness_base = await self._relay.connect(
                                upstream, {self._secret: model_secret}
                            )
                        if (
                            self._session.workspace_fs is not None
                            and self._session.workspace_root
                            and self._session.workspace_root != "/"
                        ):
                            self._fuse = WorkspaceFuseHandle(
                                self._agent_runtime,
                                self.trace.id,
                                self._session.workspace_root,
                                self._relay.fs_invalidate_path,
                            )
                            self._stack.push_async_callback(self._fuse.stop)
                            async with boundary(RelayError, "mounting workspace FUSE"):
                                await self._fuse.start(harness_base, self._secret)
                self._endpoint = f"{harness_base}/v1"
                services = (
                    {
                        name: self.deployment.target(name)
                        for name in self.deployment.target_backends
                        if name not in self.deployment.tool_vms
                    }
                    if self.deployment.spec is not None
                    else {}
                )
                restored_workspace_tools = (
                    {
                        name: (ep.url, ep.secret)
                        for name, ep in self._live_state.workspace_tools.items()
                    }
                    if restored and self._live_state is not None
                    else None
                )
                # The relays the restored harness reaches its tool server VMs by.
                held = (
                    self._live_state.tools
                    if restored and self._live_state is not None
                    else {}
                )
                self._urls = await self._stack.enter_async_context(
                    serve_tools(
                        toolsets,
                        self._agent_runtime,
                        shared=self._shared_tools,
                        execution_bridge=self._session.execution_bridge,
                        model_secret=self._secret,
                        state_secret=state_secret,
                        proxy_mcp=self._session.proxy_mcp,
                        state_route=self.trace.id,
                        state_base=base_url,
                        execution_base=harness_base,
                        services=services,
                        hosts=self.deployment.hosts,
                        # Tool servers on VMs of their own, by server name; an explicit
                        # `service` names a task-declared service.
                        placements={
                            name: self.deployment.target(name)
                            for name in self.deployment.tool_vms
                        },
                        restored={
                            name: (ep.url, ep.secret) for name, ep in held.items()
                        },
                        restored_workspace_tools=restored_workspace_tools,
                    )
                )
                # Sync any workers registered by WorkspaceToolset (e.g. Harbor MCP) during
                # `serve_tools` into the harness-side session server.
                if (
                    self._remote_session is not None
                    and not restored
                    and self._session.execution_bridge is not None
                ):
                    for name, (
                        argv,
                        env,
                    ) in self._session.execution_bridge.commands.items():
                        await self._remote_session.register_worker(name, argv, env)
                if self._memory:
                    # The harness reaches each tool server VM through a relay in the
                    # harness box: its connections then end in the box and survive a
                    # restore, which moves only the relay to the VM that continues the server.
                    for name in self.deployment.tool_vms:
                        relay = Relay(
                            self._agent_runtime,
                            f"{self.trace.id}-{name}",
                            running=held[name].relay if restored else None,
                            direct=True,
                        )
                        self._stack.push_async_callback(relay.stop)
                        self._tool_relays[name] = relay, self._urls[name]
                    if not restored:
                        async with boundary(RelayError, "starting the tool relays"):
                            await asyncio.gather(
                                *(
                                    relay.connect(_origin(endpoint.url), {})
                                    for relay, endpoint in self._tool_relays.values()
                                )
                            )
                    for name, (relay, endpoint) in self._tool_relays.items():
                        relayed = relay.url + endpoint.url.removeprefix(
                            _origin(endpoint.url)
                        )
                        self._urls[name] = endpoint.with_url(relayed)
                logger.debug(
                    "Started interception and tool servers in %s",
                    format_time(time.perf_counter() - started),
                )
                # Setup and service provisioning are complete. Apply the runtime's
                # execution policy while preserving the framework routes the agent uses.
                # Service hosts resolve inside the deployment (Compose names, LAN
                # names), not as egress.
                internal = {*services, *self.deployment.hosts.values()}
                remote_tools = [
                    endpoint.url
                    for endpoint in self._urls.values()
                    if not endpoint.harness_local
                ]
                # Only allowlist the public sandboxd gateway when the deployment is
                # not gang-scheduled on one node (e.g. borrowed workspaces, checkpoint
                # restores across nodes, or topologies exceeding gang limits). On
                # gang-scheduled Prime LAN rollouts, workspace RPCs stay strictly on
                # `<workspace_id>.sandbox.internal:49983` with zero gateway egress.
                needs_gateway_fallback = not use_direct_lan or not getattr(
                    self._workspace_runtime.backend, "_gang_scheduled", False
                )
                framework_routes = [
                    url
                    for url in [
                        self._endpoint,
                        *remote_tools,
                        *(
                            [upstream]
                            if (
                                self._relay is not None
                                or self._remote_session is not None
                            )
                            else []
                        ),
                        *(
                            [self._workspace_gateway_url]
                            if self._workspace_gateway_url and needs_gateway_fallback
                            else []
                        ),
                    ]
                    if urlsplit(url).hostname not in internal
                ]
                control_routes = [
                    base_url,
                    self._endpoint,
                    *remote_tools,
                ]
                harness_data = self.trace.task.data
                async with boundary(HarnessError, "opening harness session"):
                    policy = self._session.network_policy
                    if (
                        self.trace.agent.config.network_notice
                        and policy.network_restricted
                    ):
                        if not policy.allow:
                            network_prompt = "External network access is disabled."
                        elif policy.block:
                            network_prompt = (
                                "External network access is allowed except for these blocked "
                                f"destinations: {', '.join(policy.block)}. "
                                "Do not circumvent this selection of domains."
                            )
                        else:
                            network_prompt = (
                                "External network access is limited to these destinations: "
                                f"{', '.join(policy.allow)}. "
                                "Do not circumvent this selection of domains."
                            )
                        network_prompt = "\n\n".join(
                            text
                            for text in (harness_data.system_prompt, network_prompt)
                            if text
                        )
                        # Keep existing transcript system messages intact on resume;
                        # user-only lists must stay user-only for ACP harnesses.
                        if (
                            harness_data.system_prompt is None
                            and isinstance(harness_data.prompt, list)
                            and any(m.role == "system" for m in harness_data.prompt)
                        ):
                            harness_data = harness_data.model_copy(
                                update={
                                    "prompt": [
                                        SystemMessage(content=network_prompt),
                                        *harness_data.prompt,
                                    ]
                                }
                            )
                        else:
                            harness_data = harness_data.model_copy(
                                update={"system_prompt": network_prompt}
                            )
                    # A restored trace already carries its prompt's rewrites.
                    if (
                        self._session.request_interceptors
                        and harness_data.prompt is not None
                        and self._restore is None
                    ):
                        prompt = harness_data.prompt
                        system_prompt = harness_data.system_prompt
                        if isinstance(prompt, str):
                            system_prompt, prompt = self.harness.resolve_prompt(
                                harness_data
                            )
                        messages = (
                            [UserMessage(content=prompt)]
                            if isinstance(prompt, str)
                            else list(prompt)
                        )
                        has_system = system_prompt is not None
                        if has_system:
                            messages.insert(0, SystemMessage(content=system_prompt))
                        messages, _ = await self._prepare_users(messages)
                        if has_system:
                            messages = messages[1:]
                        rewritten_prompt = (
                            messages[0].content
                            if isinstance(prompt, str)
                            and len(messages) == 1
                            and isinstance(messages[0], UserMessage)
                            and isinstance(messages[0].content, str)
                            else messages
                        )
                        harness_data = harness_data.model_copy(
                            update={
                                "prompt": rewritten_prompt,
                                "system_prompt": system_prompt,
                            }
                        )

                async def open_session() -> None:
                    if self._session.stopped:
                        return
                    assert self._agent_runtime is not None
                    assert self._workspace_runtime is not None
                    assert self._session.execution_bridge is not None
                    async with boundary(HarnessError, "opening harness session"):
                        exec_env = ExecutionEnv(
                            harness=self._agent_runtime,
                            workspace=self._workspace_runtime,
                            bridge=self._session.execution_bridge,
                            gate_url=f"{harness_base}/tool",
                            mcp=self._urls,
                        )
                        if restored:
                            self._harness_session = await self.harness.restore_session(
                                self.route.ctx,
                                self.trace,
                                exec_env,
                                self._endpoint,
                                self._secret,
                                harness_data,
                            )
                        else:
                            self._harness_session = await self.harness.session(
                                self.route.ctx,
                                self.trace,
                                exec_env,
                                self._endpoint,
                                self._secret,
                                harness_data,
                            )
                        self._harness_session.memory = self._memory

                # Adapter and session configuration are trusted setup. They run while
                # policy is applying, and no harness process starts until all succeed.
                try:
                    async with asyncio.TaskGroup() as group:
                        group.create_task(
                            self.deployment.prepare_execution(
                                framework_routes,
                                state_route=f"{upstream}/state",
                                control_routes=control_routes,
                            )
                        )
                        group.create_task(open_session())
                except ExceptionGroup as failed:
                    raise failed.exceptions[0]
                if restored and (
                    self._remote_session is not None or self._relay is not None
                ):
                    label = (
                        "reconnecting the harness session server"
                        if self._remote_session is not None
                        else "starting the relay"
                    )
                    async with boundary(RelayError, label):
                        reconnect = (
                            self._remote_session.configure(
                                gateway_url=upstream,
                                gateway_token=model_secret,
                                workspace_auth=workspace_auth,
                                abort_inflight=True,
                            )
                            if self._remote_session is not None
                            else self._relay.connect(
                                upstream, {self._secret: model_secret}
                            )
                        )
                        await asyncio.gather(
                            reconnect,
                            *(
                                relay.connect(_origin(endpoint.url), {})
                                for relay, endpoint in self._tool_relays.values()
                            ),
                        )
                        if self._remote_session is not None:
                            await self._remote_session.resume()
                        # The snapshot held the tool relays (`_capture`).
                        await asyncio.gather(
                            *(
                                relay.release()
                                for relay, _ in self._tool_relays.values()
                            )
                        )
                self.trace.agent.runtime = runtime.info.model_copy()
                if self._borrowed_runtime is not None:
                    self.trace.agent.runtime.borrowed = True
        except TimeoutError as e:
            # Only our expired setup budget owns the timeout; a provider can
            # raise its own TimeoutError before the overall deadline.
            if setup_timeout is not None and setup_timeout.expired():
                self.timeout("setup")
                if not self._deployment_started:
                    self.fail(
                        SandboxError("deployment provisioning exceeded setup timeout"),
                        stage="setup",
                    )
            else:
                self.fail(e, stage="setup")
            return False
        except Exception as e:  # noqa: BLE001 - setup boundary records every rollout failure
            self.fail(e, stage="setup")
            return False
        except BaseException:
            # A cancellation mid-setup kills the driver's await with it, so no
            # caller reaches close() — free the started runtime and entered
            # servers here rather than relying on the driver's own guard.
            await self.abort()
            raise
        now = time.time()
        self.trace.timing.setup.end = now
        self.trace.timing.agent.start = now
        self.trace.notify()
        logger.debug("Starting agent")
        return not self._session.stopped

    async def _reattach_components(
        self,
        detached: list[tuple[str, Checkpointable]],
        quiesced_remote: bool,
    ) -> None:
        """Reattach every detached component stream after a snapshot; abort on persistent failure."""
        if quiesced_remote and self._remote_session is not None:
            resume_error: BaseException | None = None
            # After a VM pause/resume, the platform's gateway can briefly return
            # `The sandbox is paused` for a few seconds even after status reports RUNNING,
            # or a member pause from a failed network checkpoint may land asynchronously.
            resume_backoffs = (*REATTACH_BACKOFFS, 1.0, 2.0, 4.0)
            total_attempts = 1 + len(resume_backoffs)
            for attempt in range(total_attempts):
                try:
                    await run_shielded(self._remote_session.resume())
                    resume_error = None
                    break
                except Exception as error:  # noqa: BLE001
                    resume_error = error
                    if (
                        "sandbox is paused" in str(error).lower()
                        and not self._closed
                        and self._agent_runtime is not None
                    ):
                        ensure = getattr(
                            self._agent_runtime.backend, "ensure_running", None
                        )
                        if callable(ensure):
                            with contextlib.suppress(Exception):
                                await run_shielded(ensure())
                    if attempt < len(resume_backoffs) and not self._closed:
                        await run_shielded(asyncio.sleep(resume_backoffs[attempt]))
            if resume_error is not None and not self._closed:
                abort_error = SandboxError(
                    f"failed to resume harness session after snapshot: {resume_error}"
                )
                abort_error.__cause__ = resume_error
                self._session.abort(abort_error)
        if not detached:
            return
        pending = list(detached)
        failures: dict[str, BaseException] = {}
        total_attempts = 1 + len(REATTACH_BACKOFFS)
        for attempt in range(total_attempts):
            results = await run_shielded(
                asyncio.gather(
                    *(component.reattach() for _, component in pending),
                    return_exceptions=True,
                )
            )
            next_pending: list[tuple[str, Checkpointable]] = []
            failures = {}
            for (key, component), result in zip(pending, results):
                if isinstance(result, BaseException):
                    failures[key] = result
                    next_pending.append((key, component))
            if not next_pending:
                break
            pending = next_pending
            if attempt < len(REATTACH_BACKOFFS) and not self._closed:
                delay = REATTACH_BACKOFFS[attempt]
                for key, error in failures.items():
                    logger.warning(
                        "Retrying reattach component %s in %s (attempt %d/%d) - %s: %s",
                        key,
                        format_time(delay),
                        attempt + 2,
                        total_attempts,
                        type(error).__name__,
                        clip(str(error)),
                        exc_info=logger.isEnabledFor(logging.DEBUG),
                    )
                await run_shielded(asyncio.sleep(delay))
            else:
                break
        if failures and not self._closed:
            first_key, first_error = next(iter(failures.items()))
            for key, error in failures.items():
                logger.warning(
                    "Failed to reattach component %s after snapshot - %s: %s",
                    key,
                    type(error).__name__,
                    clip(str(error)),
                    exc_info=logger.isEnabledFor(logging.DEBUG),
                )
            abort_error = SandboxError(
                f"failed to reattach component {first_key!r} after "
                f"snapshot: {first_error}"
            )
            abort_error.__cause__ = first_error
            self._session.abort(abort_error)

    async def _prepare_users(self, messages: Messages) -> tuple[Messages, bool]:
        """Run user-message request interceptors locally or via the in-VM session server.
        Returns `(rewritten_messages, stopped)`."""
        if self._remote_session is not None:
            from pydantic import TypeAdapter

            from verifiers.v1.types import Message

            resp = await self._remote_session.prepare_users(messages)
            rewritten = TypeAdapter(list[Message]).validate_python(resp["messages"])
            if resp.get("stopped"):
                self.trace.stop(str(resp["stopped"]))
                return rewritten, True
            return rewritten, False
        prepared, _ = await self._session.prepare_users(Request(messages=messages))
        return prepared.messages, self._session.stopped

    def _abandon_on_close(self) -> bool:
        return bool(
            self.deployment is not None and self.deployment.destroys_workspace_on_close
        )

    def _uses_remote_session(self, *, restored: bool) -> bool:
        """Whether this rollout runs the split `HarnessSessionServer` inside the harness VM.

        Used for Prime split rollouts (where `ScopedPrimeBackend` reaches workspace
        `sandboxd` using a per-sandbox scoped auth token). On restore, only used if the
        checkpoint itself was taken with a `harness_session` handle.
        """
        from verifiers.v1.runtimes import PrimeBackend

        if (
            self._agent_runtime is None
            or self._agent_runtime.is_local
            or self._workspace_runtime is None
            or not isinstance(self._workspace_runtime.backend, PrimeBackend)
            or self._session.workspace_auth_provider is None
        ):
            return False
        if restored:
            return (
                self._live_state is not None
                and self._live_state.harness_session is not None
            )
        return True

    async def _reroute(self, base_url: str) -> None:
        """Move the harness's relay or session daemon to the gateway's new URL
        (`RolloutSession.reroute`)."""
        if self._closed:
            # Closing: the agent is done and the relay unused, and scoring keeps its
            # own egress policy.
            return
        upstream = base_url.rstrip("/")
        assert self.deployment is not None and self._endpoint is not None
        needs_gateway_fallback = self._workspace_runtime is None or not getattr(
            self._workspace_runtime.backend, "_gang_scheduled", False
        )
        routes = [
            self._endpoint,
            upstream,
            *(
                [self._workspace_gateway_url]
                if self._workspace_gateway_url and needs_gateway_fallback
                else []
            ),
        ]
        target = self._remote_session or self._relay
        assert target is not None
        await target.wait_connected()
        await self.deployment.update_harness_routes(routes)
        if self._remote_session is not None:
            await self._remote_session.configure(
                gateway_url=upstream, abort_inflight=True
            )
        else:
            assert self._relay is not None
            await self._relay.reroute(upstream)

    async def _setup_harness(self, *, restore: bool = False) -> None:
        """Bind adapters and native workers to the workspace, with one lifecycle."""
        from verifiers.v1.runtimes import DockerBackend, PrimeBackend

        assert self.deployment is not None
        assert self._agent_runtime is not None
        workspace = self._workspace_runtime = self._agent_runtime
        if workspace.type == "subprocess" and self.harness.EXECUTES_CODE:
            raise SandboxError(
                f"Harness {self.harness.config.id!r} executes code and requires a "
                "container runtime (docker or prime), not subprocess"
            )
        workdir = getattr(workspace.info, "workdir", None) or "/app"
        needs_fs = getattr(self.harness, "needs_workspace_fs", True)
        if needs_fs and workdir == "/" and workspace.type in ("docker", "prime"):
            raise SandboxError(
                f"Harness {self.harness.config.id!r} requires a non-root workspace "
                "workdir (got '/') to mount the workspace filesystem"
            )
        if isinstance(workspace.backend, PrimeBackend):
            from verifiers.v1.runtimes.backends.scoped_prime import mint_workspace_auth

            ws_backend = workspace.backend
            self._session.workspace_auth_provider = lambda b=ws_backend: (
                mint_workspace_auth(b)
            )
            if needs_fs:
                self._session.workspace_root = workdir
                self._session.workspace_fs = WorkspaceFSClient(workspace, workdir)
        elif isinstance(workspace.backend, DockerBackend) and needs_fs:
            self._session.workspace_root = workdir
        bridge = self._session.execution_bridge = self.deployment.connection(workspace)
        if self._session.workspace_fs is not None:
            self._session.workspace_fs.bridge = bridge
            self._session.workspace_fs._worker_state = "unprobed"
        self._components = [("execution", bridge)]
        self._agent_runtime = self.deployment._harness_runtime
        # When running the split HarnessSessionServer inside a Prime harness VM,
        # remote_tools() executes locally inside the harness VM (not on the host).
        remote_in_vm = self._uses_remote_session(restored=restore)
        if not remote_in_vm:
            handler = await self.harness.remote_tools(workspace, self.task.data)
            if handler is not None:
                self._session.remote_tool_handler = handler
                self._components.append(("remote_tools", handler))
        if restore and self._live_state is not None:
            for key, component in self._components:
                if (state := self._live_state.components.get(key)) is not None:
                    await component.restore(state)
        if restore:
            return
        try:
            async with asyncio.TaskGroup() as group:
                group.create_task(self.harness.setup(self._agent_runtime))
                group.create_task(
                    self.harness.setup_execution(self._agent_runtime, bridge)
                )
        except ExceptionGroup as failed:
            raise failed.exceptions[0]

    async def steer(self, message: str, *, message_id: str | None = None) -> dict:
        if self._closed or not self.ok:
            raise RuntimeError("this rollout is closed or stopped")
        if self._harness_session is None:
            return {"outcome": "promptRequired", "reason": "noRunningTurn"}
        return await self._harness_session.steer(message, message_id=message_id)

    async def step(
        self,
        messages: Messages | None = None,
        *,
        on_input: Callable[[], None] | None = None,
    ) -> bool:
        """Run ONE segment: the harness program to its exit. With `messages`, the
        segment resumes the exchange with the user's turn(s) (`Harness.resume` —
        for an exchange the user opens, this is also the first segment, on an
        empty conversation); without, it launches on the task's own prompt.
        Returns whether the exchange can continue — a refused turn (limit,
        @stop), a failure (an expired agent timeout included), or a segment that
        made no progress all end it."""
        if not self._opened or self._closed or not self.ok:
            return False
        trace = self.trace
        turns_before = trace.num_turns
        root_reply_before = trace.root_reply
        trace.root_reply = None
        loop = asyncio.get_running_loop()
        segment_start = self._segment_start = loop.time()
        if self._memory and self._checkpointing and self._checkpointing.interval:
            self._last_capture = self._last_capture or segment_start
            self._schedule_snapshot()
        self.deadline_at = (
            None
            if self._agent_time_remaining is None
            else segment_start + max(0.0, self._agent_time_remaining)
        )
        # Prefer an intercepted model/tool error to the harness exit it caused.
        deadline = self._deadline = asyncio.timeout_at(self.deadline_at)
        try:
            async with deadline:
                assert self._harness_session is not None
                if messages is not None and self._session.request_interceptors:
                    messages, stopped = await self._prepare_users(messages)
                    if stopped:
                        return False
                self._session.on_turn_input = on_input
                assert self.deployment is not None
                if await self._turn(messages):
                    assert self._session.aborted is not None
                    self.fail(self._session.aborted, stage="agent")
                    return False
        except Exception as e:  # noqa: BLE001 - harness boundary records every rollout failure
            if self._session.stopped:
                return False
            # A harness that dies with its workspace, or loses its tools' worker
            # there, can either fail immediately or hang until the agent deadline.
            # Check provider workspace loss before recording a timeout or failure.
            if loss := await self._workspace_lost():
                self._workspace_gone(loss)
                return False
            # An expired rollout deadline is a timeout stop (even when a provider
            # surfaces the cancellation as its own error); an unrelated TimeoutError
            # from the harness's own I/O stays the raw failure.
            if deadline.expired() or (
                isinstance(e, TimeoutError)
                and self.deadline_at is not None
                and loop.time() >= self.deadline_at
            ):
                self.timeout("agent")
                return False
            real = self._session.error
            if real is None and self._relay is not None:
                # A harness that dies on its relay's failure records the relay's.
                real = await self._relay.failure()
            if real is not None and isinstance(e, RolloutError):
                real.__cause__ = e
                self.fail(real, stage="agent")
            else:
                self.fail(e, stage="agent")
            return False
        finally:
            self._session.on_turn_input = None
            if trace.num_turns == turns_before:
                trace.root_reply = root_reply_before
            if self._snapshot_timer is not None:
                self._snapshot_timer.cancel()
                self._snapshot_timer = None
            spent = self._segment_agent_time()
            self._segment_start = None
            self._deadline = self._hold_deadline = None
            self._held_time = 0.0
            if self._hold_started is not None:
                self._hold_started = loop.time()
            self._agent_time_spent += spent
            if self._agent_time_remaining is not None:
                self._agent_time_remaining = max(
                    0.0, self._agent_time_remaining - spent
                )
            self.deadline_at = None
        # A harness that completes cleanly after a failed model call handled it (e.g. it
        # ends its run on context overflow); the failure stays recorded on the call. A
        # harness that dies on it surfaces the stashed error through the except above.
        self._session.error = None
        # A segment that committed nothing can't be waiting on the user; treating
        # it as continuable would consult the user against a conversation that
        # never moved, forever.
        return self.ok and trace.num_turns > turns_before

    async def _turn(self, messages: Messages | None) -> bool:
        """Run one harness segment. A request hook that fails ends it at once (the
        session aborts): the harness's turn is cancelled, so the harness never handles
        the failure. Returns whether the segment was aborted."""
        assert self._harness_session is not None
        turn = asyncio.ensure_future(self._harness_session.turn(messages))
        aborted = asyncio.ensure_future(self._session.abort_event.wait())
        try:
            await asyncio.wait({turn, aborted}, return_when=asyncio.FIRST_COMPLETED)
        finally:
            aborted.cancel()
            if not turn.done():
                turn.cancel()
                # Joined even through another cancellation: a turn left running
                # could still write the trace or use the box during teardown.
                await run_shielded(asyncio.wait({turn}))
        if self._session.aborted is not None:
            if not turn.cancelled():
                turn.exception()  # the abort decides the outcome, whatever the turn did
            # An aborted rollout ends too: not before the owner lets it go on.
            await self._unheld.wait()
            return True
        if not turn.cancelled():
            turn.exception()  # retrieved now, raised after the release
        # An owner that saved this rollout records it as running: it does not finish,
        # nor fail, before the owner lets it go on.
        await self._unheld.wait()
        turn.result()
        return False

    def _segment_agent_time(self) -> float:
        """The agent time the running segment used so far: its time, less the time
        an owner held it."""
        if self._segment_start is None:
            return 0.0
        now = asyncio.get_running_loop().time()
        held = self._held_time
        if self._hold_started is not None:
            held += now - max(self._hold_started, self._segment_start)
        return max(0.0, now - self._segment_start - held)

    def _begin_hold(self) -> None:
        """Hold the rollout for its owner. The hold is the owner's time: the agent
        deadline stops until `release`."""
        if self._hold_started is not None:
            return
        self._hold_started = asyncio.get_running_loop().time()
        if self._segment_start is not None and self._deadline is not None:
            when = self._deadline.when()
            if when is not None:
                self._hold_deadline = when
                self._deadline.reschedule(None)

    def _end_hold(self) -> None:
        if self._hold_started is None:
            return
        held = asyncio.get_running_loop().time() - self._hold_started
        self._hold_started = None
        if self._segment_start is None:
            return
        self._held_time += held
        if self._hold_deadline is not None and self._deadline is not None:
            self._deadline.reschedule(self._hold_deadline + held)
            if self.deadline_at is not None:
                self.deadline_at += held
        self._hold_deadline = None

    async def restore(self) -> bool:
        """Run the restored attempt's first segment: the box restored from the
        checkpoint still runs the harness program, so this waits for it
        (`HarnessSession.reattach`) instead of starting one."""
        assert self._live_state is not None and self._harness_session is not None
        self._harness_session.reattach(self._live_state.program)
        return await self.step()

    def _schedule_snapshot(self) -> None:
        assert self._checkpointing and self._checkpointing.interval
        loop = asyncio.get_running_loop()
        self._snapshot_timer = loop.call_at(
            self._last_capture + self._checkpointing.interval,
            self._start_periodic_snapshot,
        )

    def _start_periodic_snapshot(self) -> None:
        self._snapshot_timer = None
        task = asyncio.create_task(self._periodic_snapshot())
        self._captures.add(task)
        task.add_done_callback(self._captures.discard)

    async def _periodic_snapshot(self) -> None:
        try:
            await self._checkpoint()
        except Exception:
            logger.warning("Failed to take periodic snapshot", exc_info=True)
        finally:
            if (
                self._segment_start is not None
                and not self._closed
                and self._snapshot_timer is None
            ):
                self._schedule_snapshot()

    async def _checkpoint(self) -> Checkpoint | None:
        async with self._snapshot_request:
            if (
                self._closed
                or not self._checkpointing
                or not self._checkpointing.interval
            ):
                return None
            now = asyncio.get_running_loop().time()
            if now - self._last_capture < self._checkpointing.interval:
                return None
            # Pace failed attempts too, including a program that exited before capture.
            self._last_capture = now
            return await self._take_snapshot()

    async def _owner_checkpoint(self, *, hold: bool) -> Checkpoint | None:
        async with self._snapshot_request:
            if hold and self._checkpointing and self._checkpointing.interval:
                max_age = self._checkpointing.interval
                cutoff = time.time() - max_age
                point = next(
                    (
                        c
                        for c in reversed(
                            self.trace.checkpoints[self._inherited_checkpoints :]
                        )
                        if c.captured >= cutoff
                        and c.session is not None
                        and not c.deleted
                        and not c.pinned
                    ),
                    None,
                )
                if point is not None:
                    # Its upload may still run: the owner checks that the snapshot is
                    # durable before it restores from it.
                    async with self._pruning:
                        if (
                            not point.deleted
                            and time.time() - point.captured <= max_age
                        ):
                            point.pinned = True
                            return point
            return await self._take_snapshot(pinned=True)

    def _last_node(self) -> int | None:
        return len(self.trace.nodes) - 1 if self.trace.nodes else None

    async def save(
        self, *, hold: bool = False, watchdog: bool = True
    ) -> dict[str, Any] | None:
        """Take a memory checkpoint of the running rollout now and return its trace as
        saved (`restorable`), for an owner that continues the rollout in another
        process (`save_all`). The owner holds the snapshot (`Checkpoint.pinned`). The
        save returns once the provider names the snapshot, before the box has
        stopped, so a save of thousands of boxes waits neither for their stops nor
        for their uploads: a restore waits until the snapshot is durable
        (`PrimeBackend.start`), and one from a snapshot that failed later starts
        over (`_drop_capture`). With `hold`,
        nothing the box asked for is answered until `release`, so the rollout cannot
        move past its checkpoint while the owner records it; `watchdog` arms the
        release that ends a hold no owner ends (`arm_hold_watchdog`), which an owner
        saving many rollouts arms only once it has them all.
        None when the rollout takes no memory snapshots (`unsaveable`), runs no
        segment, or the snapshot failed; `save_skipped` then says which."""
        self.save_skipped = None
        if self._closed:
            self.save_skipped = "it is finishing"
        elif not self._memory:
            self.save_skipped = self.unsaveable or "its box has no relay"
        elif self._harness_session is None or (
            self._harness_session.memory_state() is None
        ):
            self.save_skipped = "its harness program is not running (setup or scoring)"
        if self.save_skipped is not None:
            return None
        # Before the hold, which stops the agent deadline: the tool call runs on it.
        loop = asyncio.get_running_loop()
        if not await self._tools_rest(loop.time() + TOOLS_REST_SECONDS):
            self.save_skipped = (
                "it is finishing"
                if self._closed
                else "a tool call was under way throughout the save"
            )
            return None
        task = asyncio.current_task()
        if task is not None:
            self._captures.add(task)
        # A save without a hold does not end the hold of an earlier one.
        hold_id = uuid.uuid4().hex if hold else None
        if hold_id is not None:
            self._hold_id = hold_id
            self._unheld.clear()
            self._begin_hold()
        checkpoint = None
        try:
            checkpoint = await self._owner_checkpoint(hold=hold)
            ended = (
                self._harness_session is None
                or self._harness_session.memory_state() is None
            )
            if checkpoint is None:
                self._release_hold(hold_id)
                self.save_skipped = (
                    "its harness program ended during the save"
                    if ended
                    else "a tool call was under way throughout the save"
                    if self._tools_busy
                    else self._state_unsaved or "its memory snapshot failed"
                )
                return None
            if ended:
                # The program left before the snapshot was named: the snapshot may
                # hold a box with nothing to continue.
                checkpoint.pinned = False
                self._release_hold(hold_id)
                self.save_skipped = "its harness program ended during the save"
                return None
            saved = restorable(self.trace, checkpoint)
        except BaseException:
            # The owner never gets this save: nobody would release the hold or delete
            # the snapshot, so both go back to the rollout.
            if checkpoint is not None:
                checkpoint.pinned = False
            self._release_hold(hold_id)
            raise
        finally:
            self._captures.discard(task)
        if hold_id is not None and self._hold_id == hold_id:
            self._hold_id = checkpoint.id
            self._session.hold()
            if watchdog:
                self.arm_hold_watchdog()
        return saved

    def arm_hold_watchdog(self) -> None:
        """Release the hold by itself after `HOLD_SECONDS`, unless the owner does first:
        an owner that never releases must not stall the rollout for good."""
        if self._hold_id is None:
            return
        if self._release_timer is not None:
            self._release_timer.cancel()
        self._release_timer = asyncio.get_running_loop().call_later(
            HOLD_SECONDS, self._release_hold, self._hold_id
        )

    def disown(self, saved: dict[str, Any]) -> None:
        """Give back a `save` whose owner never got it: the rollout goes on, and its
        teardown deletes the snapshot."""
        saved_checkpoint = Checkpoint.model_validate(restore_entry(saved))
        found = False
        for checkpoint in self.trace.checkpoints:
            if checkpoint.id == saved_checkpoint.id:
                checkpoint.pinned = False
                found = True
        if not found and self.runtime is not None:
            # Its durable wait failed and dropped it: the box's teardown frees it.
            stray = self.runtime.backend.stray_snapshots
            held = {snapshot.id for snapshot in stray}
            stray.extend(
                snapshot
                for snapshot in saved_checkpoint.snapshots.values()
                if snapshot.id not in held
            )
        self._release_hold(saved_checkpoint.id)

    def _release_hold(self, hold_id: str | None) -> None:
        if hold_id is not None and self._hold_id == hold_id:
            self.release()

    def release(self) -> None:
        """Answer the box again after a `save(hold=True)`."""
        self._hold_id = None
        self._unheld.set()
        if self._release_timer is not None:
            self._release_timer.cancel()
            self._release_timer = None
        # A snapshot that is being taken holds the box for itself. It ends the hold
        # and lets the replies flow when the box runs again.
        if not self._capturing.locked():
            self._end_hold()
            self._session.resume()

    async def _take_snapshot(self, *, pinned: bool = False) -> Checkpoint | None:
        """Hold replies and snapshot the box at a replayable trace boundary. Returns
        the checkpoint once the provider names the snapshot, before the box has
        stopped. The rest of the capture goes on in the background (`_capture`)."""
        assert self.runtime is not None and (
            self._relay is not None or self._remote_session is not None
        )
        if self._harness_session is None:
            return None
        taken: asyncio.Future[Checkpoint] = asyncio.get_running_loop().create_future()
        capture = asyncio.create_task(self._capture(taken, pinned))
        self._captures.add(capture)
        capture.add_done_callback(self._captures.discard)
        try:
            await asyncio.wait({taken, capture}, return_when=asyncio.FIRST_COMPLETED)
        except asyncio.CancelledError:
            # Nobody gets the checkpoint: it is the rollout's own.
            taken.add_done_callback(_unpin)
            raise
        # A capture that ended already may have dropped the snapshot it named.
        if capture.done():
            return capture.result()
        return taken.result()

    async def _capture(
        self, taken: asyncio.Future[Checkpoint], pinned: bool
    ) -> Checkpoint | None:
        """Take the snapshot `_take_snapshot` hands out through `taken`, and hold the
        box's replies until it runs again. A snapshot that fails after it was handed
        out is dropped (`_drop_capture`). So is a snapshot that no owner holds and
        whose program ended while the box stopped."""
        assert self.runtime is not None and (
            self._relay is not None or self._remote_session is not None
        )
        assert self._harness_session is not None
        session = self._session
        loop = asyncio.get_running_loop()
        checkpoint: Checkpoint | None = None
        self._tools_busy = False
        deadline = loop.time() + TOOLS_REST_SECONDS
        # The pace is waited for before the box is held, not while, and so is the rest
        # of its tool calls: a busy box keeps no snapshot slot. The tool relays' drain
        # below makes the stop safe if a call started meanwhile.
        if not await self._tools_rest(deadline):
            self._tools_busy = not self._closed
            return None
        vm_count = (
            1
            + int(getattr(self.deployment, "harness_backend", None) is not None)
            + len(self.deployment.tool_vms)
        )
        held = AsyncExitStack()
        try:
            await held.enter_async_context(self.runtime.backend.snapshot_pace(vm_count))
            await held.enter_async_context(self._capturing)
        except BaseException:
            await held.aclose()
            raise
        async with held:
            if self._closed:
                return None
            relays = [relay for relay, _ in self._tool_relays.values()]
            if relays:
                # `asking` does not rule out a call that a harness runs beside its
                # model call or another tool's verdict. The relays send no new call,
                # and the snapshot waits for the open ones. Before the box is held: a
                # call may need the host to end (`/state`).
                async def release() -> None:
                    # A closing rollout may stop its relays meanwhile: one attempt,
                    # and no error for a relay that is gone.
                    closing = self._closed
                    attempts = 1 if closing else RELEASE_ATTEMPTS
                    # Shielded: a relay left held never sends the rollout's calls.
                    results = await run_shielded(
                        asyncio.gather(
                            *(relay.release(attempts=attempts) for relay in relays),
                            return_exceptions=True,
                        )
                    )
                    for error in results:
                        if isinstance(error, BaseException) and not closing:
                            # Its tool calls now wait until the agent's deadline.
                            logger.error(
                                "tool relay held after a memory snapshot "
                                "(rollout %s): %s",
                                self.trace.id,
                                error,
                            )

                held.push_async_callback(release)
                left = max(deadline - loop.time(), 1.0)
                # Waits for every hold, also after one failed: a release that ran
                # before a hold landed would leave that relay held.
                drained = await asyncio.gather(
                    *(relay.hold(left) for relay in relays), return_exceptions=True
                )
                if errors := [e for e in drained if isinstance(e, BaseException)]:
                    if not isinstance(errors[0], RelayError):
                        raise errors[0]
                    logger.warning(
                        "rollout %s took no memory snapshot: %s",
                        self.trace.id,
                        errors[0],
                    )
                    return None
                if not all(drained):
                    self._tools_busy = not self._closed
                    return None
            session.hold()
            try:
                # Another commit can begin after the previous one wakes this waiter.
                while not session.settled.is_set():
                    await session.settled.wait()
                # Detach all registered Checkpointable components atomically before pausing
                # so the captured cursors (after_sequence + queued chunks) are complete
                # before `on_taken` hands the checkpoint out.
                detached_components: list[tuple[str, Checkpointable]] = []
                component_states: dict[str, dict[str, Any]] = {}
                quiesced_remote = False
                try:
                    program = self._harness_session.memory_state()
                    if program is None:
                        return None
                    if self._remote_session is not None:
                        quiesce_info = await self._remote_session.quiesce()
                        quiesced_remote = True
                        if quiesce_info.get("pending_outcomes"):
                            from verifiers.v1.interception.gateway import (
                                _apply_outcome_to_trace,
                            )

                            for outcome in quiesce_info["pending_outcomes"]:
                                _apply_outcome_to_trace(
                                    session, int(outcome["node"]), outcome
                                )
                        if (
                            quiesce_info.get("state_dirty")
                            and quiesce_info.get("state") is not None
                        ):
                            session.trace.state = session.state_adapter.validate_python(
                                quiesce_info["state"]
                            )
                    else:
                        if self._session.workspace_fs is not None and hasattr(
                            self._session.workspace_fs, "close_reader"
                        ):
                            await self._session.workspace_fs.close_reader()
                        for key, component in self._components:
                            state = await component.checkpoint()
                            if state is not None:
                                component_states[key] = state
                                detached_components.append((key, component))

                    node = self._last_node()
                    try:
                        data = session.checkpoint()
                        self._state_unsaved = None
                    except Exception as e:  # noqa: BLE001 - the state's values decide it
                        # The task state lives on the host, not in the box: a restore
                        # needs it, so a state that does not serialize rules the
                        # snapshot out. Before the pause, so the box never stops for it.
                        if self._state_unsaved is None:
                            logger.warning(
                                "rollout %s took no memory snapshot: its task state "
                                "cannot be serialized - %s: %s",
                                self.trace.id,
                                type(e).__name__,
                                e,
                            )
                        self._state_unsaved = "its task state cannot be serialized"
                        return None
                    live = LiveState(
                        program=program,
                        relay=self._relay.state if self._relay is not None else {},
                        harness_session=(
                            self._remote_session.state
                            if self._remote_session is not None
                            else None
                        ),
                        secret=self._secret,
                        components=component_states,
                        workspace_tools={
                            name: EndpointState(
                                url=endpoint.url, secret=endpoint.secret
                            )
                            for name, endpoint in self._urls.items()
                            if endpoint.harness_local
                        },
                        tools={
                            name: EndpointState(
                                url=endpoint.url,
                                secret=endpoint.secret,
                                relay=relay.state,
                            )
                            for name, (relay, endpoint) in self._tool_relays.items()
                        },
                    )
                    data["live"] = live.model_dump(exclude_defaults=True)
                    started = time.time()

                    def on_taken(snapshots: dict[str, Snapshot]) -> None:
                        nonlocal checkpoint
                        self._last_capture = loop.time()
                        checkpoint = Checkpoint(
                            id=snapshots[WORKSPACE].id,
                            node=node,
                            session=data,
                            agent_time=self._agent_time_spent
                            + self._segment_agent_time(),
                            snapshots=snapshots,
                            time=TimeSpan(start=started),
                            captured=time.time(),
                            pinned=pinned,
                        )
                        self.trace.checkpoints.append(checkpoint)
                        if not taken.done():
                            taken.set_result(checkpoint)

                    try:
                        assert self.deployment is not None
                        snapshots = await self.deployment.snapshot(on_taken)
                    except Exception:
                        logger.warning(
                            "memory snapshot failed (rollout %s)",
                            self.trace.id,
                            exc_info=True,
                        )
                        self._drop_capture(checkpoint)
                        return None
                    if checkpoint is None:
                        on_taken(snapshots)
                    assert checkpoint is not None
                finally:
                    await self._reattach_components(
                        detached_components, quiesced_remote
                    )
                if not checkpoint.pinned and (
                    self._harness_session is None
                    or self._harness_session.memory_state() is None
                ):
                    # The program left while the box was being stopped: the snapshot
                    # may hold a box with nothing to continue. An owner's snapshot
                    # stays the owner's, since the owner may have ended the rollout
                    # itself. A restore that leads nowhere starts over.
                    self._drop_capture(checkpoint)
                    return None
                # The box's connections to the server did not survive the stop: its
                # relay/session daemon opens new ones and repeats the requests that wait.
                try:
                    if self._remote_session is not None:
                        await self._remote_session.configure(abort_inflight=True)
                    elif self._relay is not None:
                        await self._relay.reroute()
                except Exception:
                    logger.warning(
                        "relay did not reconnect after a memory snapshot (rollout %s)",
                        self.trace.id,
                        exc_info=True,
                    )
            finally:
                if self._hold_id is None:
                    self._end_hold()
                    session.resume()
        checkpoint.held = time.time() - started
        self._durable[checkpoint.id] = asyncio.create_task(
            self._make_durable(checkpoint)
        )
        logger.debug(
            "memory checkpoint %s taken in %s: id=%s node=%s",
            checkpoint.id,
            format_time(checkpoint.held),
            self.trace.id,
            node,
        )
        return checkpoint

    async def _tools_rest(self, deadline: float) -> bool:
        """Wait, without holding the box, until it asks for its model or a tool verdict:
        the tool server VMs stop beside the box, and a call between them does not
        survive the stop. A harness that runs one tool at a time then runs none. False
        when a call still runs at `deadline`, or the rollout closes; True at once
        without tool server VMs."""
        if not self.deployment.tool_vms:
            return True
        session = self._session
        loop = asyncio.get_running_loop()
        while not session.asking.is_set():
            left = deadline - loop.time()
            if self._closed or left <= 0:
                return False
            waits = {
                asyncio.ensure_future(session.asking.wait()),
                asyncio.ensure_future(self._closing.wait()),
            }
            try:
                await asyncio.wait(
                    waits, timeout=left, return_when=asyncio.FIRST_COMPLETED
                )
            finally:
                for wait in waits:
                    wait.cancel()
        return True

    def _drop_capture(self, checkpoint: Checkpoint | None) -> None:
        """Drop a snapshot that failed after `_take_snapshot` handed it out. No retry
        restores from it. The box's teardown frees it, also when an owner holds it.
        The owner's restore from it then starts over."""
        if checkpoint is None:
            return
        assert self.runtime is not None
        # Deleted for an owner that picked it before the drop (`_owner_checkpoint`).
        checkpoint.deleted = True
        with contextlib.suppress(ValueError):
            self.trace.checkpoints.remove(checkpoint)
        checkpoint.pinned = False
        stray = self.runtime.backend.stray_snapshots
        stray.extend(s for s in checkpoint.snapshots.values() if s not in stray)

    async def _make_durable(self, checkpoint: Checkpoint) -> None:
        assert self.runtime is not None
        backend = self.runtime.backend
        parts = list(checkpoint.snapshots.values())
        try:
            sizes = await asyncio.gather(
                *(backend.wait_snapshot(part) for part in parts),
                return_exceptions=True,
            )
            if failed := [e for e in sizes if isinstance(e, BaseException)]:
                # A part that became durable left the strays: it goes back, since
                # nothing restores a checkpoint with a part missing.
                backend.stray_snapshots.extend(
                    p for p in parts if p not in backend.stray_snapshots
                )
                raise failed[0]
            checkpoint.bytes = None if None in sizes else sum(sizes)
        except Exception:
            # Not restorable: no retry may pick it. The backend still holds it as
            # stray and frees it with the box, unless an owner holds it: the owner
            # has its restore point and deletes it.
            logger.warning(
                "checkpoint %s never became durable (rollout %s)",
                checkpoint.id,
                self.trace.id,
                exc_info=True,
            )
            if checkpoint.pinned:
                for part in parts:
                    with contextlib.suppress(ValueError):
                        backend.stray_snapshots.remove(part)
            with contextlib.suppress(ValueError):
                self.trace.checkpoints.remove(checkpoint)
        else:
            checkpoint.time.end = time.time()
            self.trace.notify()
            await self._prune()
        finally:
            self._durable.pop(checkpoint.id, None)

    async def _prune(self) -> None:
        """Delete the snapshots the `keep` policy drops now that a newer one is
        restorable, and the ones a restore rewound past."""
        assert self.runtime is not None and self._checkpointing is not None
        async with self._pruning:
            keep = kept(self.trace.checkpoints, self._checkpointing.keep)
            drop = [
                *(
                    s
                    for c in self.trace.checkpoints
                    if c.time.end and not c.pinned and c.id not in keep
                    for s in c.snapshots.values()
                    if s.id not in self.deleted_snapshots
                ),
                *(
                    s
                    for s in self.rewound_snapshots
                    if s.id not in self.deleted_snapshots
                ),
            ]
            if drop:
                self.record_deleted(await self.runtime.backend.discard_snapshots(drop))

    def record_deleted(self, ids: list[str]) -> None:
        """Mark the snapshots with these ids deleted, and a checkpoint deleted once any
        of its snapshots is: it restores no more, though its other snapshots may still
        wait to be deleted."""
        self.deleted_snapshots.update(ids)
        for checkpoint in self.trace.checkpoints:
            if any(
                s.id in self.deleted_snapshots for s in checkpoint.snapshots.values()
            ):
                checkpoint.deleted = True
                checkpoint.session = None

    async def _settle_checkpoints(self, *, wait: bool) -> None:
        """Before the box goes: wait for the snapshots still uploading, so a retry
        can restore them (its teardown would fail them), or, with nothing to retry,
        stop waiting and leave them to be freed."""
        # A snapshot still being taken would start its upload after this returned.
        await asyncio.gather(*self._captures, return_exceptions=True)
        tasks = list(self._durable.values())
        if not wait:
            # An owner waits for its snapshots whatever becomes of this run (`save`).
            pinned = {c.id for c in self.trace.checkpoints if c.pinned}
            for checkpoint_id, task in self._durable.items():
                if checkpoint_id not in pinned:
                    task.cancel()
        # Shielded: a cancelled close must not cancel the uploads an owner waits for.
        await asyncio.gather(
            *(asyncio.shield(t) for t in tasks), return_exceptions=True
        )
        # A task cancelled before it first ran never reached its own cleanup.
        for checkpoint_id, task in list(self._durable.items()):
            if task.done():
                del self._durable[checkpoint_id]

    def _stray_snapshots(self, runtime: Runtime | None = None) -> list[Snapshot]:
        if self.deployment is not None:
            return self.deployment.stray_snapshots()
        rt = runtime if runtime is not None else self.runtime
        return list(rt.backend.stray_snapshots) if rt is not None else []

    async def abort(self) -> None:
        """Free everything this run holds — the entered servers and an owned
        runtime — without finalizing or scoring: the escape path when an exception
        (a cancellation mid-setup, a lifetime bug raised to the caller) means the
        driver will never reach `close()`. Safe after a partial `close()`."""
        self._closed = True
        self._closing.set()
        LIVE.discard(self)
        await self._settle_checkpoints(wait=False)
        await self._close_harness(abandon=self._abandon_on_close())
        if self.deployment is not None:
            with contextlib.suppress(Exception):
                await self.deployment.close()
        elif (
            self._borrowed_runtime is None
            and self.runtime is not None
            and not self.runtime.backend.stopped
        ):
            with contextlib.suppress(Exception):
                await self.runtime.backend.stop()
        if self.runtime is not None:
            # Strays were never restorable, so nobody else knows of them.
            with contextlib.suppress(Exception):
                self.record_deleted(
                    await self.runtime.backend.discard_snapshots(
                        [
                            *self.rewound_snapshots,
                            *(
                                s
                                for c in self.trace.checkpoints
                                if not c.pinned
                                for s in c.snapshots.values()
                                if s.id not in self.deleted_snapshots
                            ),
                            *self._stray_snapshots(),
                        ]
                    )
                )

    async def _score_harness(self, runtime: Runtime, deadline: float | None) -> None:
        """Collect best-effort metrics without replacing a task failure."""
        try:
            async with asyncio.timeout_at(deadline):
                await self.harness.score(self.trace, self._agent_runtime or runtime)
        except Exception as error:
            self.trace.info["harness_scoring_error"] = {
                "type": type(error).__name__,
                "message": str(error),
            }
            logger.warning(
                "Failed to score harness - %s: %s",
                type(error).__name__,
                error,
                exc_info=logger.isEnabledFor(logging.DEBUG),
            )

    async def _finalize_remote_session(self) -> None:
        """Flush final semantic state/outcomes from the in-VM HarnessSessionServer."""
        if self._remote_session is None or self._remote_session_finalized:
            return
        self._remote_session_finalized = True
        try:
            summary = await self._remote_session.finalize()
        except Exception as err:
            logger.warning(
                "Failed to finalize harness session server - %s: %s",
                type(err).__name__,
                clip(str(err)),
                exc_info=logger.isEnabledFor(logging.DEBUG),
            )
            return
        # Only overwrite host `trace.state` when the HarnessSessionServer actually
        # mutated local `/state` (otherwise host/tool-VM MCP servers own `/state`
        # directly on the Host Gateway and overwriting with the VM's initial copy
        # would wipe their updates!).
        if summary.get("state_dirty") and summary.get("state") is not None:
            with contextlib.suppress(Exception):
                self.trace.state = self._session.state_adapter.validate_python(
                    summary["state"]
                )
        if summary.get("info"):
            self.trace.info.update(summary["info"])
        if summary.get("stop_condition") and self.trace.stop_condition is None:
            self.trace.stop(
                str(summary["stop_condition"]),
                info=dict(summary.get("stop_info") or {}),
            )

    async def _close_harness(self, *, abandon: bool = False) -> None:
        """Close the harness session, then the tool servers, components, and interception. Idempotent.

        Generation has already completed, so a teardown failure is logged rather than
        raised: it must not discard an otherwise scoreable (or already scored)
        trajectory."""
        await self._finalize_remote_session()
        if abandon and self._remote_session is not None:
            await self._remote_session.abandon()
        if self._harness_session is not None:
            try:
                await self._harness_session.close()
            except Exception as e:
                logger.warning(
                    "Failed to close harness session - %s: %s",
                    type(e).__name__,
                    e,
                    exc_info=logger.isEnabledFor(logging.DEBUG),
                )
        try:
            await self._stack.aclose()
        except Exception as e:
            logger.warning(
                "Failed to stop tool servers or interception - %s: %s",
                type(e).__name__,
                e,
                exc_info=logger.isEnabledFor(logging.DEBUG),
            )
        components, self._components = self._components, []
        for key, component in reversed(components):
            try:
                await component.aclose(abandon=abandon)
            except Exception as e:
                logger.warning(
                    "Failed to close component %s - %s: %s",
                    key,
                    type(e).__name__,
                    e,
                    exc_info=logger.isEnabledFor(logging.DEBUG),
                )

    def _agent_finished(self) -> bool:
        """Whether the agent ended its last segment on its own, or waits between the
        segments of an exchange: nothing it runs is still acting on the box."""
        return not self._failed and self.trace.stop_condition in (
            None,
            "agent_completed",
        )

    def _scoring_skip(self) -> tuple[str, float | None] | None:
        """Why the resolved scoring policy, or the `skip_scoring` stop that ended this trace,
        skips task scoring for it, with the fixed reward that reason sets, if either does."""
        skip = self._scoring_policy.skip
        if self.trace.is_format_violation:
            return "format_violation", skip.get("format_violation")
        if (stop := self.trace.stop_condition) in skip:
            return stop, skip[stop]
        if "truncated" in skip and self.trace.is_truncated:
            return "truncated", skip["truncated"]
        if "timeout" in skip and self.trace.is_timeout:
            return "timeout", skip["timeout"]
        if stop in self._skip_scoring_stops:
            return stop, self._skip_scoring_stops[stop]
        return None

    def _metrics_deadline(self) -> float:
        """Best-effort metrics get at most 30 seconds, and a tenth of a finite scoring budget."""
        budget = (
            min(30.0, self._timeouts.scoring / 10)
            if self._timeouts.scoring is not None
            else 30.0
        )
        return asyncio.get_running_loop().time() + budget

    async def close(self) -> Trace:
        """Finish the rollout: task `finalize` and per-rollout scoring (skipped when the
        run already failed, but a stopped run is complete and scores its partial
        trajectory), the harness session, tool servers and interception, then runtime
        teardown.

        An agent that finished its turn keeps its harness session open while its
        environment is collected and, when grading runs in the agent's own box, graded:
        harnesses stop the processes their commands started when the session closes,
        and a service the task asked the agent to leave running is part of what gets
        graded. A run stopped mid-turn (a timeout or a stop condition) closes the
        session first, so an agent that may still be acting cannot change the box while
        it is graded. Isolated grading runs in its own box after the session closes.
        Harness metrics run after the close, which hands over the session's final state.
        Idempotent; always returns the trace."""
        if self._closed:
            return self.trace
        self._closed = True
        self._closing.set()
        LIVE.discard(self)
        trace = self.trace
        skip = self._scoring_skip()
        runtime = self.runtime
        try:
            if trace.timing.agent.start and not trace.timing.agent.end:
                trace.timing.agent.end = time.time()
                logger.debug(
                    "Stopped agent in %s turns=%d stop=%s",
                    format_time(trace.timing.agent.duration),
                    trace.num_turns,
                    trace.stop_condition,
                )
            if not self._agent_finished():
                await self._close_harness()
            else:
                await self._finalize_remote_session()
            # A harness can finish on its own after its tools lost the workspace, and
            # a timed-out agent's workspace can be gone too: neither can be graded, so
            # the loss decides the outcome (is_timeout stays). Loss before the agent
            # started is a setup outcome, not an execution one.
            if (
                not self._failed
                and self._lost is None
                and trace.timing.agent.start
                and (loss := await self._workspace_lost())
            ):
                self._workspace_gone(loss)
            self._session.flush_rewrites()
            trace.notify()
            if self._lost is not None:
                trace.info["scoring_skipped"] = "workspace_lost"
            elif not self._failed and self._opened:
                assert runtime is not None
                assert self.deployment is not None
                grader = self._grader
                isolated = self._scoring_policy.mode == "isolated"
                loop = asyncio.get_running_loop()
                trace.timing.finalize.start = time.time()
                finalize_deadline = (
                    loop.time() + self._timeouts.finalize
                    if self._timeouts.finalize is not None
                    else None
                )
                scoring_elapsed = 0.0
                metrics_done = False
                finalize_phase = "task finalization"
                try:
                    async with (
                        asyncio.timeout_at(finalize_deadline),
                        boundary(TaskError, "task finalize"),
                    ):
                        # A rollout saved in scoring already ran it.
                        if not self._finalized:
                            await invoke(
                                self.task.finalize,
                                {
                                    "trace": trace,
                                    "runtime": runtime,
                                    "deployment": self.deployment,
                                },
                            )
                        if (
                            self._collect_artifacts or grader is not None
                        ) and not trace.state.artifacts:
                            finalize_phase = "submission collection"
                            trace.state.artifacts = await collect(
                                runtime,
                                self.task.data.artifacts,
                                max_bytes=self.task.data.artifact_max_bytes,
                            )
                    if grader is not None and not self._finalized:
                        # The submission is collected: close the solver's session, then
                        # capture its metrics before the workspace stops and the verifier
                        # starts. Neither counts against finalization; the metrics count
                        # against scoring.
                        interlude_started = loop.time()
                        await self._close_harness()
                        metrics_started = loop.time()
                        await self._score_harness(runtime, self._metrics_deadline())
                        metrics_done = True
                        scoring_elapsed = loop.time() - metrics_started
                        if finalize_deadline is not None:
                            finalize_deadline += loop.time() - interlude_started
                        finalize_phase = "service finalization"
                        async with (
                            asyncio.timeout_at(finalize_deadline),
                            boundary(TaskError, "task finalize"),
                        ):
                            await self.deployment.stop_execution()
                            await self.task.finalize_services(
                                trace,
                                {
                                    name: self.deployment.target(name)
                                    for name in self.deployment.target_backends
                                },
                            )
                except TimeoutError:
                    self.timeout("finalize")
                    if isolated:
                        await self._close_harness()
                        if not metrics_done:
                            await self._score_harness(runtime, self._metrics_deadline())
                        raise TaskError(
                            f"{finalize_phase} exceeded its finalize deadline"
                        ) from None
                now = time.time()
                trace.timing.finalize.end = now
                trace.timing.scoring.start = now
                trace.notify()
                logger.debug(
                    "Finalized task in %s", format_time(trace.timing.finalize.duration)
                )
                scoring_deadline = (
                    loop.time() + max(0.0, self._timeouts.scoring - scoring_elapsed)
                    if self._timeouts.scoring is not None
                    else None
                )
                try:
                    if scoring_deadline is not None and loop.time() >= scoring_deadline:
                        raise TimeoutError("scoring budget exhausted")
                    async with (
                        asyncio.timeout_at(
                            None if grader is not None else scoring_deadline
                        ),
                        boundary(TaskError, "scoring"),
                    ):
                        # Cross-trace judgement runs later, after the runtime is gone.
                        if skip := skip or self._scoring_skip():
                            reason, reward = skip
                            logger.debug("Skipped scoring - %s", reason)
                            trace.info["scoring_skipped"] = reason
                            if reward is not None:
                                trace.record_reward(reason, reward)
                        elif grader is not None:
                            # Grading in a box of its own stops this one first: an
                            # owner's snapshot must finish its upload before.
                            await self._settle_checkpoints(wait=False)
                            try:
                                grading_config = self._grading_config
                                if self._grading_box is not None:
                                    grading_config = backend_cls(
                                        grading_config
                                    ).restore_config(grading_config, self._grading_box)
                                await grade_task(
                                    grader,
                                    trace,
                                    grading_config,
                                    self._timeouts,
                                    self._scoring_policy,
                                    self.deployment,
                                    on_score=self._on_score,
                                    scoring_elapsed=scoring_elapsed,
                                    interception=self._interception,
                                    staged=self._grading_box is not None,
                                    staged_state=self._grading_state,
                                    staged_task=self._grading_task,
                                    # Each attempt restores the same grading box: the
                                    # calls of its scoring continue from their saved
                                    # points again.
                                    on_retry=getattr(
                                        self._on_score, "retry_saved", None
                                    )
                                    if self._grading_box is not None
                                    else None,
                                )
                            except TimeoutError:
                                self.timeout("scoring")
                                if self._on_score is not None:
                                    self.fail(
                                        TaskError(
                                            "verification exceeded its scoring deadline"
                                        )
                                    )
                        else:
                            with (
                                scoring_transaction(trace)
                                if self._on_score is not None
                                else contextlib.nullcontext()
                            ):
                                if self._scoring_task.scoring_deferred:
                                    await self._scoring_task.score(
                                        trace, runtime, self.deployment
                                    )
                                    if self._on_score is not None:
                                        await self._on_score(trace, runtime)
                                else:
                                    await score_shared(
                                        self._scoring_task,
                                        trace,
                                        runtime,
                                        self.trace.agent.config.runtime,
                                        self._scoring_policy,
                                        self.deployment,
                                        interception=self._interception,
                                        on_score=self._on_score,
                                    )
                except TimeoutError:
                    self.timeout("scoring")
                    if self._on_score is not None:
                        self.fail(
                            TaskError("verification exceeded its scoring deadline")
                        )
                finally:
                    if grader is None:
                        # Graded in the agent's own box: now the session can close, and
                        # the metrics read what it handed over and left behind.
                        await self._close_harness(abandon=self._abandon_on_close())
                        await self._score_harness(runtime, self._metrics_deadline())
                trace.timing.scoring.end = time.time()
                trace.notify()
                logger.debug(
                    "Scored rollout in %s", format_time(trace.timing.scoring.duration)
                )
        except Exception as e:  # noqa: BLE001 - finalize boundary records every rollout failure
            self.fail(e, stage="scoring" if trace.timing.scoring.start else "finalize")
        finally:
            await self._close_harness(abandon=self._abandon_on_close())
            trace.is_completed = True
            trace.ok = not self._failed
            now = time.time()
            for span in (
                trace.timing.boot,
                trace.timing.setup,
                trace.timing.agent,
                trace.timing.finalize,
                trace.timing.scoring,
            ):
                if span.start and not span.end:
                    span.end = now
            # A failed attempt's retry restores the newest snapshot, which must be
            # durable before the box goes.
            await self._settle_checkpoints(wait=not trace.ok)
            # After the settle: a capture that was still running has its hold time now.
            trace.split_agent_time()
            # Tear down here — the env's `finalize()` (later) needs only the traces,
            # not a live runtime. A borrowed runtime is its creator's to tear down,
            # not this rollout's.
            started = time.perf_counter()
            try:
                if self.deployment is not None:
                    await self.deployment.close()
                elif (
                    self._borrowed_runtime is None
                    and runtime is not None
                    and not runtime.backend.stopped
                ):
                    # Setup can fail before a deployment takes ownership.
                    await runtime.backend.stop()
                if runtime is not None and (strays := self._stray_snapshots(runtime)):
                    await runtime.backend.discard_snapshots(strays)
            except Exception as e:
                logger.warning(
                    "Failed to tear down runtime - %s: %s",
                    type(e).__name__,
                    e,
                    exc_info=logger.isEnabledFor(logging.DEBUG),
                )
            teardown = time.perf_counter() - started
        timing = trace.timing
        spans = (
            ("boot", timing.boot),
            ("setup", timing.setup),
            ("agent", timing.agent),
            ("finalize", timing.finalize),
            ("score", timing.scoring),
        )
        timings = [(k, format_time(v.duration)) for k, v in spans if v.start]
        timings.append(("teardown", format_time(teardown)))
        summary = " ".join(
            filter(
                None,
                [
                    f"stop={trace.stop_condition}" if trace.ok else "",
                    f"turns={trace.num_turns} branches={trace.num_branches}",
                    f"dropped={trace.dropped}" if trace.is_dropped else "",
                    f"reward={trace.reward:.3f}" if trace.ok else "",
                    _group(
                        "rewards",
                        [
                            (k, "none" if r is None else f"{r.score:.3f}")
                            for k, r in trace.rewards.items()
                        ],
                    ),
                    _group(
                        "metrics",
                        [
                            (k, "none" if v is None else f"{v:.4g}")
                            for k, v in trace.metrics.items()
                        ],
                    ),
                    _group(
                        "tokens",
                        [
                            ("input", trace.num_input_tokens),
                            ("output", trace.num_output_tokens),
                        ],
                    ),
                    _group("timing", timings),
                ],
            )
        )
        elapsed = format_time(time.time() - timing.start)
        if trace.ok:
            logger.info("Finished rollout in %s %s", elapsed, summary)
        else:
            error = trace.last_error
            logger.warning(
                "Failed rollout in %s %s - %s: %s",
                elapsed,
                summary,
                error.type if error else "Error",
                clip(error.message) if error else "",
            )
        return trace
