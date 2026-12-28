"""Task scoring in a fresh runtime, independent of environment control flow."""

import asyncio
import copy
import json
import logging
import time
from contextlib import AsyncExitStack, asynccontextmanager, contextmanager
from dataclasses import dataclass, field, fields
from pathlib import PurePosixPath
from typing import Any

import numpy as np

from verifiers.v1.configs.scoring import ScoringConfig
from verifiers.v1.errors import TaskError, boundary
from verifiers.v1.graph import MessageNode
from verifiers.v1.runtimes import (
    NetworkPolicyConfig,
    PrimeConfig,
    Runtime,
    RuntimeConfig,
    backend_cls,
)
from verifiers.v1.runtimes.base import Program, ProgramResult
from verifiers.v1.task import Task
from verifiers.v1.trace import Error, Trace
from verifiers.v1.utils.artifacts import restore
from verifiers.v1.utils.compile import resolve_runtime_config
from verifiers.v1.utils.decorators import invoke
from verifiers.v1.utils.env import resolve_env
from verifiers.v1.utils.logging import clip, get_logger
from verifiers.v1.utils.retries import RetryState, backoff

logger = get_logger(__name__)
_SCORING_INFO_KEYS = ("judge_calls", "scoring_diagnostics")
MAX_SCORING_OUTPUT_CHARS = 1024 * 1024
"""Default trailing characters kept from each recorded scoring command's output."""
_grading: dict[int, tuple[Trace, Task, Task]] = {}
"""What a running `grade_task` grades, by the id of the trace it grades: the staged
copy of the trace, the grader task staging prepared, and the task it was copied from."""


def grading_copy(trace: Trace) -> Trace | None:
    """The staged copy of `trace` that its isolated grading works on now, if any: what
    a save of its scoring must keep, since a restored grading box is not staged again."""
    grading = _grading.get(id(trace))
    return grading[0] if grading is not None else None


def staged_task_state(trace: Trace) -> dict[str, Any]:
    """What staging set on the grader task of `trace`'s running grading, besides the
    task it copied (for example Harbor's `verifier_staged`), as JSON values."""
    grading = _grading.get(id(trace))
    if grading is None:
        return {}
    _, grader, task = grading
    changed = {}
    for name, value in vars(grader).items():
        if name in vars(task) and vars(task)[name] == value:
            continue
        try:
            json.dumps(value)
        except (TypeError, ValueError):
            continue
        changed[name] = value
    return changed


@dataclass(frozen=True, eq=False, kw_only=True)
class RecordingRuntime(Runtime):
    """A runtime view that records each command it runs to
    `trace.info["scoring_diagnostics"]["runs"]`. Derived views (`with_env`,
    `with_user`) keep recording to the same trace."""

    trace: Trace = field(repr=False)
    max_output_chars: int = MAX_SCORING_OUTPUT_CHARS

    @classmethod
    def wrap(
        cls,
        runtime: Runtime,
        trace: Trace,
        *,
        max_output_chars: int = MAX_SCORING_OUTPUT_CHARS,
    ) -> "RecordingRuntime":
        return cls(
            **{f.name: getattr(runtime, f.name) for f in fields(Runtime)},
            trace=trace,
            max_output_chars=max_output_chars,
        )

    async def run(
        self, argv: list[str], env: dict[str, str], *, program: Program | None = None
    ) -> ProgramResult:
        record: dict[str, Any] = {"command": list(argv), "exit_code": None}
        started = time.monotonic()
        try:
            result = await super().run(argv, env, program=program)
        except BaseException as error:
            record["error"] = {"type": type(error).__name__, "message": str(error)}
            raise
        else:
            record["exit_code"] = result.exit_code
            cap = self.max_output_chars
            for name in ("stdout", "stderr"):
                output = getattr(result, name)
                record[name] = output[-cap:] if cap > 0 else ""
                record[f"{name}_truncated"] = len(output) > cap
            return result
        finally:
            record["duration_s"] = round(time.monotonic() - started, 4)
            self.trace.info.setdefault("scoring_diagnostics", {}).setdefault(
                "runs", []
            ).append(record)


@contextmanager
def scoring_transaction(trace: Trace):
    """Discard partial shared scores when a required scoring callback fails."""
    saved = copy.deepcopy(
        (trace.state, trace.rewards, trace.metrics, trace.info, trace.dropped)
    )
    try:
        yield
    except BaseException:
        retained = {
            key: trace.info[key] for key in _SCORING_INFO_KEYS if key in trace.info
        }
        trace.state, trace.rewards, trace.metrics, trace.info, trace.dropped = saved
        trace.info.update(retained)
        raise


def verifier_runtime(
    task: Task, solver_runtime: Runtime, base: RuntimeConfig, policy: ScoringConfig
) -> RuntimeConfig:
    source = policy.runtime or base
    if isinstance(source, PrimeConfig):
        if policy.runtime is not None and source.checkpoint:
            raise TaskError("isolated verification requires an image, not a checkpoint")
        source = source.model_copy(update={"checkpoint": None})
    # A task without its own image/workdir inherits the actual workspace's values,
    # including a Compose image or split execution configuration.
    task = task.with_data(
        image=task.data.image or getattr(solver_runtime.config, "image", None),
        workdir=task.data.workdir or getattr(solver_runtime.config, "workdir", None),
    )
    if policy.network is not None:
        task = task.with_data(network=policy.network)
    config = resolve_runtime_config(source, task)
    if policy.runtime is not None and "image" in policy.runtime.model_fields_set:
        config = config.model_copy(update={"image": policy.runtime.image})
    if not backend_cls(config).SUPPORTS_TASK_IMAGES:
        raise TaskError(
            f"isolated verification requires an isolated filesystem; the "
            f"{config.type} runtime cannot run images"
        )
    relative = [
        a.source
        for a in task.data.artifacts
        if not PurePosixPath(a.source).is_absolute()
    ]
    solver_dir = PurePosixPath(getattr(solver_runtime.config, "workdir", "/") or "/app")
    grader_dir = PurePosixPath(getattr(config, "workdir", "/") or "/app")
    if relative and solver_dir != grader_dir:
        raise TaskError(
            f"cannot restore relative artifacts {relative!r} from {solver_dir} into {grader_dir}; use matching workdirs or absolute paths"
        )
    return config


def scoring_network(
    base: RuntimeConfig, network: NetworkPolicyConfig
) -> NetworkPolicyConfig:
    """`network` as the task's policy while scoring, combined with the runtime's own
    rules the way `TaskData.network` is."""
    if isinstance(base, NetworkPolicyConfig):
        return base.with_task_network_policy(network)
    if network.network_restricted:
        raise TaskError(
            f"scoring requires a network policy, but the {base.type} runtime does not "
            "support one"
        )
    return network


def bind_scoring_env(runtime: Runtime, policy: ScoringConfig) -> Runtime:
    """Bind scoring variables without changing the solver's runtime or backend."""
    env = dict(policy.env or {})
    if policy.judge is not None:
        # Setup must not resolve provider credentials that the proxy replaces.
        env.update(dict.fromkeys(policy.judge.env, ""))
    return runtime.with_env({**runtime.env, **resolve_env(env)})


@asynccontextmanager
async def scoring_session(
    trace: Trace,
    runtime: Runtime,
    policy: ScoringConfig,
    *,
    interception=None,
    network: NetworkPolicyConfig | None = None,
):
    """Bind a revocable inference capability for this scoring attempt only, and
    record the commands scoring runs."""
    runtime = RecordingRuntime.wrap(
        runtime, trace, max_output_chars=policy.max_output_chars
    )
    policy_network = (
        network
        if network is not None
        else runtime.config
        if isinstance(runtime.config, NetworkPolicyConfig)
        else NetworkPolicyConfig()
    )
    if policy.judge is None:
        if network is not None:
            await runtime.set_network(network)
        yield runtime
        return

    from verifiers.v1.clients import ModelContext, ModelRoute
    from verifiers.v1.interception import serve_interception
    from verifiers.v1.session import RolloutSession

    judge = policy.judge
    session = RolloutSession(
        ModelRoute(
            ModelContext(model=judge.model or "", client=judge, sampling=judge.sampling)
        ),
        trace,
        network_policy=policy_network,
        network_policy_source=lambda: (
            getattr(runtime.backend, "active_network", None) or policy_network
        ),
        judge_only=True,
    )
    async with serve_interception(interception, runtime, session, [], {}) as (
        base_url,
        token,
        _,
    ):
        connection = {
            "base_url": runtime.host_url(f"{base_url.rstrip('/')}/v1"),
            "api_key": token,
        }
        bound = runtime.with_env(
            {
                **runtime.env,
                **{key: connection[value] for key, value in judge.env.items()},
            }
        )
        if network is not None or runtime.network_restricted:
            await runtime.set_network(policy_network, routes=[connection["base_url"]])
        yield bound


async def score_shared(
    task: Task,
    trace: Trace,
    runtime: Runtime,
    base_runtime: RuntimeConfig,
    policy: ScoringConfig,
    deployment,
    *,
    interception=None,
    on_score=None,
) -> None:
    """Prepare and score a task inside an existing runtime."""
    scoring_runtime = bind_scoring_env(runtime, policy)
    await invoke(task.stage_verifier, {"trace": trace, "runtime": scoring_runtime})
    network = (
        scoring_network(base_runtime, policy.network)
        if policy.network is not None
        else None
    )
    async with scoring_session(
        trace,
        scoring_runtime,
        policy,
        interception=interception,
        network=network,
    ) as scoring_runtime:
        await task.score(trace, scoring_runtime, deployment)
        if on_score is not None:
            await on_score(trace, scoring_runtime)


async def stage_verifier(task: Task, trace: Trace, runtime: Runtime) -> None:
    artifacts = dict(trace.state.artifacts)
    async with boundary(TaskError, "verifier task setup"):
        await invoke(task.setup, {"trace": trace, "runtime": runtime})
    await restore(runtime, artifacts)
    async with boundary(TaskError, "verifier staging"):
        await invoke(task.stage_verifier, {"trace": trace, "runtime": runtime})


def _copy_grading_nodes(nodes: list[MessageNode]) -> list[MessageNode]:
    """Copy messages and node metadata, sharing read-only views of the training arrays."""
    memo = {}
    for node in nodes:
        values = list(vars(node).values())
        if node.loss_weights:
            values.extend(node.loss_weights.values())
        if node.sampler_support is not None:
            values.extend(vars(node.sampler_support).values())
        for value in values:
            if isinstance(value, np.ndarray) and id(value) not in memo:
                view = value.view()
                view.flags.writeable = False
                memo[id(value)] = view
    return copy.deepcopy(nodes, memo)


def _copy_trace_for_grading(trace: Trace) -> Trace:
    """Give each attempt its own scoring state and editable message graph."""
    result = trace.model_copy(
        update={
            "state": copy.deepcopy(trace.state),
            "rewards": copy.deepcopy(trace.rewards),
            "metrics": copy.deepcopy(trace.metrics),
            "info": copy.deepcopy(trace.info),
            "extra_usage": list(trace.extra_usage),
            "stop_info": copy.deepcopy(trace.stop_info),
            "errors": list(trace.errors),
            "nodes": _copy_grading_nodes(trace.nodes),
            "calls": list(trace.calls),
            "tools": list(trace.tools),
            "checkpoints": list(trace.checkpoints),
            "request_rewrites": list(trace.request_rewrites),
            "response_rewrites": list(trace.response_rewrites),
        }
    )
    result._on_change = None
    result._pending = {}
    result._head_index = {}
    return result


async def grade_task(
    task: Task,
    trace: Trace,
    config: RuntimeConfig,
    timeouts,
    policy: ScoringConfig,
    deployment,
    *,
    scoring_elapsed: float = 0.0,
    on_score=None,
    interception=None,
    staged: bool = False,
    staged_state: dict | None = None,
    staged_task: dict | None = None,
    on_retry=None,
) -> None:
    """`staged`: `config` restores a verifier box that was already staged (a rollout
    that continues its scoring), which staging again would undo. `staged_state` is the
    state staging gave the graded copy then (`grading_copy`), and `staged_task` what it
    set on the grader task (`staged_task_state`). `on_retry` runs before each retry."""
    await deployment.prepare_verifier()
    # Provisioning, scoring, and retry backoff share the remaining scoring budget.
    # Setup may have an additional, stricter limit; retries do not reset scoring.
    deadline = (
        asyncio.get_running_loop().time() + max(0.0, timeouts.scoring - scoring_elapsed)
        if timeouts.scoring is not None
        else None
    )
    retry = RetryState(policy.retries)
    for attempt in range(retry.max_retries + 1):
        if attempt:
            if on_retry is not None:
                on_retry()
            async with asyncio.timeout_at(deadline):
                await asyncio.sleep(backoff(attempt - 1))
        try:
            if deadline is not None and asyncio.get_running_loop().time() >= deadline:
                raise TimeoutError("scoring budget exhausted")
            async with AsyncExitStack() as stack:
                grader, result = copy.deepcopy(task), _copy_trace_for_grading(trace)
                async with (
                    asyncio.timeout_at(deadline),
                    asyncio.timeout(timeouts.setup),
                    boundary(TaskError, "verifier setup"),
                ):
                    runtime = await stack.enter_async_context(
                        deployment.verifier(
                            config,
                            env=grader.runtime_env(),
                        )
                    )
                    runtime = bind_scoring_env(runtime, policy)
                    await runtime.backend.prepare_setup()
                    if not staged:
                        await stage_verifier(grader, result, runtime)
                    else:
                        if staged_state is not None:
                            result.state = type(result.state).model_validate(
                                staged_state
                            )
                        for name, value in (staged_task or {}).items():
                            setattr(grader, name, value)
                _grading[id(trace)] = (result, grader, task)
                try:
                    async with (
                        asyncio.timeout_at(deadline),
                        boundary(TaskError, "verifier scoring"),
                        scoring_session(
                            result,
                            runtime,
                            policy,
                            interception=interception,
                            network=config
                            if isinstance(config, NetworkPolicyConfig)
                            else None,
                        ) as scoring_runtime,
                    ):
                        await grader.score(result, scoring_runtime, deployment)
                        if on_score is not None:
                            await on_score(result, scoring_runtime)
                finally:
                    _grading.pop(id(trace), None)
                    # Preserve failed attempts' evidence and accounting without
                    # committing partial rewards/state.
                    trace.extra_usage = result.extra_usage
                    trace.info.update(
                        {
                            key: result.info[key]
                            for key in _SCORING_INFO_KEYS
                            if key in result.info
                        }
                    )
                # Cleanup failure must not discard an authoritative completed score.
                trace.state, trace.rewards, trace.metrics, trace.dropped = (
                    result.state,
                    result.rewards,
                    result.metrics,
                    result.dropped,
                )
                trace.info = result.info
                try:
                    await stack.aclose()
                except Exception as e:
                    logger.warning(
                        "Failed to tear down verifier - %s: %s",
                        type(e).__name__,
                        e,
                        exc_info=logger.isEnabledFor(logging.DEBUG),
                    )
                return
        except Exception as error:
            recorded = Error(
                type=type(error).__name__,
                message=str(error),
                status_code=getattr(error, "status_code", None),
            )
            if attempt == retry.max_retries or retry.next_error([recorded]) is None:
                raise
            logger.warning(
                "Retrying grading (attempt %d/%d) - %s: %s",
                attempt + 2,
                retry.max_retries + 1,
                recorded.type,
                clip(recorded.message),
                exc_info=logger.isEnabledFor(logging.DEBUG),
            )


async def grade_submission(
    task: Task,
    trace: Trace,
    runtime: Runtime,
    *,
    scoring: ScoringConfig | None = None,
) -> None:
    """Grade captured artifacts in a fresh verifier, leaving the borrowed solver alive.

    The caller finalizes the submission and collects artifacts into the trace first.
    Uses the task's grader, scoring policy, and timeouts, including retry behavior.
    As in a rollout, the verifier derives from the agent's runtime config on the trace
    (`trace.agent.config.runtime`), not from the solver's resolved one, so the solver
    task's requirements, such as its network policy, don't carry over.
    """
    from verifiers.v1.runtimes.deployment import Deployment

    policy = scoring if scoring is not None else task.scoring
    if policy.mode != "isolated":
        raise ValueError("grade_submission requires isolated scoring")
    grader = task.grading_task(runtime, scoring=policy)
    config = verifier_runtime(grader, runtime, trace.agent.config.runtime, policy)
    deployment = Deployment(
        runtime.backend, borrowed_runtime=runtime, env=dict(runtime.env)
    )
    await deployment.start()
    try:
        await grade_task(grader, trace, config, task.data.timeout, policy, deployment)
    except TimeoutError:
        trace.record_timeout("scoring")
        raise
    except Exception as error:
        trace.record_error(error)
        raise
    finally:
        await deployment.close()
