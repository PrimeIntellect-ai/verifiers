"""Compose a taskset, its agents, and how one task becomes one episode."""

import asyncio
import contextlib
import time
import traceback
import uuid
from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import (
    Any,
    Generic,
    TypeVar,
)

from verifiers.v1.agent import Agent, Agents, _EpisodeAgent
from verifiers.v1.clients import ModelContext
from verifiers.v1.configs.agent import (
    AgentConfig,
    agent_config_fields,
    resolve_agent,
)
from verifiers.v1.configs.env import EnvConfig, default_agent_harness
from verifiers.v1.episode import EnvInfo, Episode
from verifiers.v1.errors import EnvError, TaskError, boundary
from verifiers.v1.harness import Harness, HarnessConfig
from verifiers.v1.interception import (
    Interception,
    make_interception,
    requires_tunnel,
)
from verifiers.v1.mcp import SharedToolServer, serve_shared
from verifiers.v1.restore import EpisodeCalls
from verifiers.v1.runtimes import SubprocessConfig, runtime_is_local
from verifiers.v1.task import Task
from verifiers.v1.trace import Error, Trace, TraceTask
from verifiers.v1.utils.format import format_time
from verifiers.v1.utils.generic import concrete_type
from verifiers.v1.utils.logging import clip, get_logger, scope, short_id
from verifiers.v1.utils.memory import trim_memory_periodically
from verifiers.v1.utils.retries import run_episode_with_retry

logger = get_logger(__name__)


def _as_error(e: Exception) -> Error:
    """`e` as an episode-level `Error`. Call inside the `except` handling `e` — the
    traceback comes from the active exception context."""
    return Error(
        type=type(e).__name__,
        message=str(e),
        status_code=getattr(e, "status_code", None),
        traceback=traceback.format_exc(),
    )


@dataclass
class RunSlot:
    """One planned episode, observable while it happens: `traces` collects the
    current attempt (a retry restarts the list), `episode`/`done` land when final.
    A runner that can't watch live traces stamps `started`
    at dispatch so the slot still reads as running."""

    task: Task
    id: str = field(default_factory=lambda: uuid.uuid4().hex)
    """The episode's id. Stable across retries."""
    traces: list[Trace] = field(default_factory=list)
    episode: Episode | None = None
    done: bool = False
    started: float | None = None
    restore: dict[str, Any] | None = None
    """What another process saved of this episode (`episode_restore_point`, or a single
    rollout's saved trace): the episode's first attempt continues it instead of starting
    over."""
    calls: EpisodeCalls | None = None
    """The agent calls of the attempt in flight, for an owner that saves the episode
    (`episode_restore_point`)."""


ConfigT = TypeVar("ConfigT", bound=EnvConfig)


class Env(ABC, Generic[ConfigT]):
    """A taskset, the agents that play it, and how one task becomes one episode.

    Abstract: every run gets a concrete subclass — `SingleAgentEnv` for every plain
    taskset. A multi-agent env declares each role as an `AgentConfig` field on an
    `EnvConfig` subclass (bound via `Env[YourConfig]`) and writes
    `run(task, agents)`; optional overrides: `setup`, `finalize`, `start`/`stop`
    — the base owns everything else. Task x agent fit is validated per run, on the
    task the agent actually receives — an env-minted task carries its own needs."""

    def __init__(self, config: ConfigT) -> None:
        from verifiers.v1.utils.loaders import load_harness, load_taskset

        config_cls = concrete_type(type(self), EnvConfig, origin=Env) or EnvConfig
        if not isinstance(config, config_cls):
            raise TypeError(
                f"{type(self).__name__} declares Env[{config_cls.__name__}], "
                f"but was handed a {type(config).__name__}; build the run config "
                "naming this env (its `env` field narrows to it), or pass "
                f"{config_cls.__name__}(...) explicitly"
            )
        self.config: ConfigT = config
        if not config.taskset.id:
            raise ValueError(
                f"{type(self).__name__} needs a seed taskset — every rollout starts "
                "from one of its tasks: set --env.taskset.id (or the positional "
                "`eval <taskset-id>`)"
            )
        self.taskset = load_taskset(config.taskset)
        self._default_harness = default_agent_harness(config.taskset.id)
        task_cls = type(self.taskset).task_type()
        self._task_cls: type[Task] = task_cls
        self._agent_specs: dict[str, AgentConfig] = agent_config_fields(self.config)
        if not self._agent_specs:
            raise ValueError(
                f"{type(self).__name__} declares no agents; declare each as an "
                "AgentConfig field on the env's config "
                "(`solver: vf.AgentConfig = vf.AgentConfig()`) — the field name is "
                "the agent's name. The single-agent case is SingleAgentEnv."
            )
        # Same harness config -> one loaded object (harnesses are stateless values).
        loaded: dict[str, Harness] = {}
        self._harnesses: dict[str, Harness] = {}
        for name, spec in self._agent_specs.items():
            cfg = self._agent_harness(spec)
            key = cfg.model_dump_json()
            if key not in loaded:
                loaded[key] = load_harness(cfg)
            self._harnesses[name] = loaded[key]
        warned: set[str] = set()
        for name, harness in self._harnesses.items():
            # Warn once per distinct harness; tool-less chat loops are exempt.
            if (
                harness.EXECUTES_CODE
                and isinstance(self._agent_specs[name].runtime, SubprocessConfig)
                and harness.config.id not in warned
            ):
                warned.add(harness.config.id)
                logger.warning(
                    "Harness %r is running in the subprocess runtime on the local system. "
                    "Local files and settings may affect the evaluation; use subprocess only "
                    "for debugging. Use --env.<role>.runtime.type docker or prime "
                    "for an isolated run.",
                    harness.config.id,
                )
        # Serving resources, live only inside `serving()`; the env's agents borrow them.
        self._shared_tools: dict[str, SharedToolServer] = {}
        self._interception: Interception | None = None
        # Resource warnings dedupe env-wide (agents are per-episode).
        self._warned_resources: set = set()
        # Resolve and validate env-level hooks at construction, not mid-episode.
        from verifiers.v1.session import hook_boundary

        self._interceptors = self.hooks("intercept")
        for fn in self._interceptors:
            hook_boundary(fn, allow_trace=False)
        self._stops = self.hooks("stop")
        for fn in self._stops:
            hook_boundary(fn, allow_trace=True)

    # --- the multi-agent surface (override these) ------------------------------

    async def setup(self, agents: Agents) -> None:
        """Before `run()` sees this episode's agents — standing the env hardcodes,
        today `trainable` (`agents.judge.trainable = False`); once per episode."""

    @abstractmethod
    async def run(self, task: Task, agents: Agents) -> None:
        """One episode: how the agents interact on `task`, returning nothing —
        every finished run joins the episode automatically, stamped with its seat's
        standing. An agent-run failure is data on its trace (this hook decides what
        it means); an exception raised here is the episode itself failing.
        Independent agents are written as such (`asyncio.gather`); how many of them
        actually run at once is the run's bound, not this hook's
        (`--env.max-concurrent-agents`, one at a time by default)."""

    async def finalize(self, task: Task, episode: Episode) -> None:
        """Cross-agent judgement — THE programmable judgement surface: plain
        imperative Python over the finished episode (per-trace judgement already
        ran on each trace's own task). `episode.traces` is the flat episode in
        completion order, each trace's `agent.name` stamp naming its agent; attach
        signals via `record_reward`/`record_metric`, in program order. A raise
        fails the episode (the retryable unit) — validate strictly, never
        record a guess."""

    def complete(self, episode: Episode) -> bool:
        """Whether a finished episode is a valid result — what `--resume` keeps
        vs. redoes (default `episode.ok`). An env whose `run()` tolerates a
        failed participant overrides this, else resume re-runs accepted rollouts."""
        return episode.ok

    async def start(self) -> None:
        """Bring up env-owned shared resources — inside `serving()`, after the
        framework's resources are live and before any rollout. Default: no-op."""

    async def stop(self) -> None:
        """Tear down what `start()` built. Runs when `serving()` exits, even when
        `start()` failed partway — so it must tolerate partial state. Default: no-op."""

    # --- machinery (the base owns everything below) -----------------------------

    def hooks(self, attr: str) -> list[Callable[..., Any]]:
        """The env's `@vf.<attr>` methods merged with the config-plugged functions —
        a plugged function replaces a decorated method with the same name (a `fn`-less
        entry only overrides its metadata) — sorted by descending priority then name."""
        from verifiers.v1.utils.decorators import discover_decorated, hook_name
        from verifiers.v1.utils.loaders import load_plugged_fn

        plugged = {
            "stop": self.config.stops,
            "intercept": self.config.interceptors,
        }[attr]
        merged = {hook_name(fn): fn for fn in discover_decorated(self, attr)}
        merged |= {
            name: load_plugged_fn(
                name, spec, attr, decorated=merged.get(name), owner="env"
            )
            for name, spec in plugged.items()
        }
        fns = list(merged.values())
        fns.sort(
            key=lambda fn: (
                -getattr(fn, f"{attr}_priority", 0),
                hook_name(fn),
            )
        )
        return fns

    def _agent_harness(self, agent: AgentConfig) -> HarnessConfig:
        """The role's harness config: its own pin, else the taskset's default."""
        return agent.harness if agent.harness is not None else self._default_harness

    def _episode_agents(
        self,
        ctx: ModelContext,
        completed: list[Trace],
        on_trace: Callable[[Trace], None] | None,
        on_discard: Callable[[Trace], None] | None,
        calls: EpisodeCalls | None = None,
    ) -> Agents:
        """One episode's `Agents` — fresh value objects riding the live serving
        resources (nothing shared across concurrent episodes), sharing one semaphore
        so the episode plays `--env.max-concurrent-agents` of them at a time, and one
        call log (`calls`); `setup()` sees them first."""
        limit = self.config.max_concurrent_agents
        gate = asyncio.Semaphore(limit) if limit else None

        def make(name: str, spec: AgentConfig) -> Agent:
            # Unpinned fields fall back to the run's ctx / the taskset's harness.
            resolved = resolve_agent(
                spec,
                model=ctx.model,
                client=ctx.client,
                sampling=ctx.sampling,
                harness=self._default_harness,
            )
            return _EpisodeAgent(
                resolved,
                interception=self._interception,
                name=name,
                shared_tools=self._shared_tools,
                task_cls=self._task_cls,
                gate=gate,
                completed=completed,
                on_trace=on_trace,
                on_discard=on_discard,
                warned_resources=self._warned_resources,
                calls=calls,
                interceptors=self._interceptors,
                stops=self._stops,
            )

        agents = Agents(self.config, make)
        return agents

    async def run_episode(
        self,
        task: Task,
        ctx: ModelContext,
        *,
        on_trace: Callable[[Trace], None] | None = None,
        on_discard: Callable[[Trace], None] | None = None,
        episode_id: str | None = None,
        attempt: int = 1,
        restore: dict[str, Any] | None = None,
        calls: EpisodeCalls | None = None,
    ) -> Episode:
        """One episode of `task`, minted as the wire atom: `setup()` then `run()`
        over fresh agents, then `finalize()`. Its agents run one at a time
        (`--env.max-concurrent-agents`), so one live episode is one live agent run
        however `run()` fans out.
        Traces join the episode as runs complete — a hook raising mid-way yields the
        completed subset, its exception on the episode's `errors`. `on_trace` observes
        each agent-run's trace at mint; `on_discard` its abandonment (a per-agent
        retry replaces it). `episode_id` and `attempt` place a retry under the
        episode it repeats. `restore` continues a saved episode (`RunSlot.restore`);
        `calls` is the attempt's call log, made from `restore` when not given."""
        episode = Episode(
            **({"id": episode_id} if episode_id is not None else {}),
            attempt=attempt,
            env=EnvInfo(id=self.config.env_id),
            task=TraceTask.from_task(task),
        )
        calls = EpisodeCalls.continuing(restore) if calls is None else calls
        agents = self._episode_agents(ctx, episode.traces, on_trace, on_discard, calls)
        try:
            async with asyncio.timeout(self.config.timeout.episode):
                async with boundary(EnvError, f"{type(self).__name__}.setup()"):
                    await self.setup(agents)
                async with boundary(EnvError, f"{type(self).__name__}.run()"):
                    await self.run(task, agents)
                    if not episode.traces:
                        raise ValueError(
                            f"{type(self).__name__}.run() ran no agent — every "
                            "episode must carry at least one run"
                        )
        except Exception as e:  # noqa: BLE001 - episode boundary records every hook failure
            # Only the deadline's expiry: inner TimeoutErrors became EnvError already.
            if isinstance(e, TimeoutError):
                e = TimeoutError(
                    f"{type(self).__name__}.run() exceeded its "
                    f"{self.config.timeout.episode:g}s deadline (--env.timeout.episode)"
                )
                episode.is_timeout = True
            episode.errors.append(_as_error(e))
            # The completed subset is the crash-safe episode; ok stays False.
            return episode
        try:
            async with asyncio.timeout(self.config.timeout.finalize):
                async with boundary(EnvError, f"{type(self).__name__}.finalize()"):
                    await self.finalize(task, episode)
        except Exception as e:  # noqa: BLE001 - episode boundary records every hook failure
            # As above: a TimeoutError here is the deadline's own expiry.
            if isinstance(e, TimeoutError):
                e = TimeoutError(
                    f"{type(self).__name__}.finalize() exceeded its "
                    f"{self.config.timeout.finalize:g}s deadline (--env.timeout.finalize)"
                )
                episode.is_timeout = True
            episode.errors.append(_as_error(e))
            return episode
        # Rewards are final only after `finalize()`; a verdict the env set stands.
        # Only the task a trace ran judges it: a replayed scoring call's task is not
        # saved, so its verdict stays unknown rather than come from another seat's task.
        try:
            for trace in episode.traces:
                judge = trace._task
                if trace.ok and trace.passed is None and judge is not None:
                    async with boundary(TaskError, f"{type(judge).__name__}.passed()"):
                        trace.passed = judge.passed(trace)
        except Exception as e:  # noqa: BLE001 - a verdict hook that raises fails the episode
            episode.errors.append(_as_error(e))
            return episode
        # Both hooks and every trace concluded — stamp the attempt's verdict
        # (retry history merges into `errors` later without touching it).
        episode.ok = all(t.ok for t in episode.traces)
        return episode

    def slots(self, task: Task, n: int = 1) -> list[RunSlot]:
        """Plan `n` independent episodes of `task` (`-r n`): nothing couples them."""
        if n < 1:
            raise ValueError("a task needs at least one rollout (n >= 1)")
        return [RunSlot(task) for _ in range(n)]

    async def run_slot(
        self,
        slot: RunSlot,
        ctx: ModelContext,
        semaphore: asyncio.Semaphore | None = None,
        on_complete: Callable[[Episode], Awaitable[None]] | None = None,
        on_trace: Callable[[Trace], None] | None = None,
    ) -> Episode:
        """Run one planned episode to completion, with whole-episode
        retries per `--env.retries`; `semaphore` bounds concurrent EPISODES — one
        permit for the attempt in flight, held across the whole of it (its agents,
        their boxes, `finalize()`) and released before a retry's backoff and before
        `on_complete` (the runners' persistence hook, which fires when final).
        `on_trace` sees each trace at mint, after it joined `slot.traces`."""

        attempts = 0

        async def attempt() -> Episode:
            nonlocal attempts, started
            attempts += 1
            slot.traces = []  # a retry shows the fresh attempt's traces
            live = slot.traces

            def minted(trace: Trace) -> None:
                live.append(trace)
                if on_trace is not None:
                    on_trace(trace)

            def discard(trace: Trace) -> None:
                # Retries replace the exact trace. Comparing two different
                # traces can also try to compare their NumPy token streams.
                for i, other in enumerate(live):
                    if other is trace:
                        del live[i]
                        break

            async with semaphore or contextlib.nullcontext():
                if started is None:
                    started = time.perf_counter()
                    data = slot.task.data
                    optional = (
                        ("name", data.name),
                        ("id", data.id),
                        ("image", data.image),
                    )
                    logger.info(
                        "Starting episode env=%s idx=%s%s",
                        self.config.env_id,
                        data.idx,
                        "".join(f" {k}={v}" for k, v in optional if v is not None),
                    )
                # A retry of the episode starts over.
                restore = slot.restore if attempts == 1 else None
                while True:
                    slot.calls = EpisodeCalls.continuing(restore)
                    episode = await self.run_episode(
                        slot.task,
                        ctx,
                        on_trace=minted,
                        on_discard=discard,
                        episode_id=slot.id,
                        attempt=attempts,
                        calls=slot.calls,
                    )
                    if restore is None or slot.calls.diverged is None:
                        return episode
                    # The env's program took another path than in the saved
                    # episode: it starts over, and keeps its retries. Calls the
                    # program started beside the diverged one may still run.
                    logger.warning("Starting episode over: %s", slot.calls.diverged)
                    await slot.calls.cancel_running()
                    restore = None
                    live.clear()

        started: float | None = None
        with scope(episode=short_id(slot.id)):
            episode = await run_episode_with_retry(attempt, self.config.retries)
            elapsed = format_time(
                time.perf_counter() - (started or time.perf_counter())
            )
            failed = 0
            error = None
            for trace in episode.traces:
                if not trace.ok:
                    failed += 1
                    if error is None:
                        error = trace.last_error
            if episode.ok:
                logger.info(
                    "Finished episode in %s rollouts=%d failed=%d",
                    elapsed,
                    len(episode.traces),
                    failed,
                )
            else:
                # Prefer a failed rollout's error. Earlier episode attempts
                # can also have errors, so only use the latest as a fallback.
                if error is None and episode.errors:
                    error = episode.errors[-1]
                reason = f" - {error.type}: {clip(error.message)}" if error else ""
                logger.warning(
                    "Failed episode in %s rollouts=%d failed=%d%s",
                    elapsed,
                    len(episode.traces),
                    failed,
                    reason,
                )
        slot.traces = list(episode.traces)
        slot.episode = episode
        slot.done = True
        if on_complete is not None:
            await on_complete(episode)
        # hand freed per-turn request bodies (base64 images) back to the OS
        await trim_memory_periodically()
        return episode

    @contextlib.asynccontextmanager
    async def serving(self):
        """Hold the env-level serving resources for the duration of an eval; plan and
        run slots inside. Torn down on exit (`stop()`, then the framework's)."""
        async with self.shared_tools() as shared:
            interception = make_interception(
                self.config.interception,
                requires_tunnel=self._requires_tunnel(shared),
                state_service_secrets=tuple(
                    server.state_secret
                    for server in shared.values()
                    if server.state_secret
                ),
            )
            async with interception:
                self._shared_tools = shared
                self._interception = interception
                try:
                    await self.start()
                    yield
                finally:
                    try:
                        # stop() sees what start() saw; the framework unwinds after.
                        await self.stop()
                    finally:
                        self._shared_tools = {}
                        self._interception = None

    def _runs_local(self) -> bool:
        """Whether every role's runtime policy is local (any remote role means tunnels)."""
        return all(
            runtime_is_local(spec.runtime) for spec in self._agent_specs.values()
        )

    def _requires_tunnel(self, shared: dict[str, SharedToolServer]) -> bool:
        """`requires_tunnel` over the consumers known before any rollout: role
        runtimes, live `shared` servers, and the task class's tool servers
        (`Task.toolsets` is a classmethod, so no task instance is needed)."""
        task_cls = type(self.taskset).task_type()
        configs = [
            server.config for server in task_cls.toolsets(self.taskset.config.task)
        ]
        return requires_tunnel(self._runs_local(), configs, shared.values())

    @contextlib.asynccontextmanager
    async def shared_tools(self):
        servers = self.taskset.toolsets(self.taskset.config)
        if not servers:
            yield {}
            return
        async with serve_shared(servers, harness_is_local=self._runs_local()) as shared:
            yield shared
