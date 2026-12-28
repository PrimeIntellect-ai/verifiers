"""Whole-rollout retries (per-call model/runtime retries are owned by the SDKs, not us).

Transient model-call and runtime faults are retried by the harness/runtime SDKs; the
framework adds targeted retries only where no SDK sits underneath (`retrying()`).
Two opt-in whole-run retry atoms sit above that: `Agent.run` reruns ITS OWN rollout
while the trace ends with a retryable error (`--env.<agent>.retries` — a flaky
grader retries without re-burning the solver), and `run_episode_with_retry` reruns
the entire episode (`--env.retries`) — the coarse fallback for faults no agent
owns: the env's own hooks, cross-agent state. Both use ordered retry rules;
both off by default.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import random
import re
from collections.abc import Awaitable, Callable, Iterable
from typing import TYPE_CHECKING

from tenacity import (
    AsyncRetrying,
    RetryCallState,
    retry_if_exception_type,
    retry_if_not_exception_type,
    stop_after_attempt,
    wait_exponential_jitter,
)

from verifiers.v1.configs.retries import RetryConfig, RetryRule
from verifiers.v1.utils.format import format_time
from verifiers.v1.utils.logging import clip, get_logger

if TYPE_CHECKING:
    from verifiers.v1.episode import Episode
    from verifiers.v1.trace import Error

logger = get_logger(__name__)


def backoff(attempt: int) -> float:
    """Multiply the capped exponential delay (up to 30 s) by a factor in [0.5, 1.5)."""
    delay = 30.0 if attempt >= 6 else 0.5 * 2**attempt
    return delay * (0.5 + random.random())


def retrying(
    *,
    on: type[BaseException] | tuple[type[BaseException], ...] = Exception,
    give_up: type[BaseException] | tuple[type[BaseException], ...] = (),
    retries: int,
    label: str | None = None,
) -> AsyncRetrying:
    """The shared retry policy: retry on `on` (minus `give_up`) up to `retries`
    times with exponential backoff + jitter, logging each retry. `label` names the
    operation in the log; omitted, it falls back to the retried callable's name, so
    the `async for attempt in retrying(...)` form should pass it."""

    def _log(state: RetryCallState) -> None:
        exc = state.outcome.exception()
        logger.warning(
            "Retrying %s (attempt %d/%d) - %s: %s",
            label or getattr(state.fn, "__name__", "call"),
            state.attempt_number + 1,
            retries + 1,
            type(exc).__name__,  # some errors stringify empty
            clip(str(exc)),
        )

    return AsyncRetrying(
        stop=stop_after_attempt(retries + 1),
        wait=wait_exponential_jitter(initial=0.5, max=30),
        retry=retry_if_exception_type(on) & retry_if_not_exception_type(give_up),
        before_sleep=_log,
        reraise=True,
    )


class RetryState:
    """Per-run budgets, shared across attempts but never across concurrent runs."""

    def __init__(self, config: RetryConfig) -> None:
        self.rules = [*config.rules, RetryRule(max_retries=config.max_retries)]
        # Each retry consumes one finite budget, so their sum bounds the run.
        self.max_retries = sum(rule.max_retries for rule in self.rules)
        self.used = [0] * len(self.rules)
        self._inactive: dict[str, int] = {}
        self.patterns = [
            re.compile(rule.message) if rule.message is not None else None
            for rule in self.rules
        ]

    def _key(self, index: int) -> str:
        # Keep counters attached to their matchers across rule reordering and
        # budget changes. Do not copy message patterns into checkpoint metadata.
        if index == len(self.rules) - 1:
            return "default"
        rule = self.rules[index]
        statuses = (
            sorted(set(rule.status_code), key=str)
            if rule.status_code is not None
            else None
        )
        data = json.dumps((rule.type, statuses, rule.message))
        return hashlib.sha256(data.encode()).hexdigest()

    def snapshot(self) -> dict[str, int]:
        """Counters for the retry rules that admitted another attempt."""
        return self._inactive | {self._key(i): n for i, n in enumerate(self.used) if n}

    def restore(self, usage: dict[str, int]) -> None:
        for key, count in usage.items():
            if key != "default" and not re.fullmatch("[a-f0-9]{64}", key):
                raise ValueError("invalid saved retry rule")
            if type(count) is not int or count < 0:
                raise ValueError("invalid saved retry count")
        # Keep history even if a rule is disabled or removed temporarily.
        # Only the first of two identical matchers can admit a retry.
        self._inactive = usage.copy()
        self.used = [
            self._inactive.pop(self._key(i), 0) for i in range(len(self.rules))
        ]

    @property
    def spent(self) -> int:
        """Count only the current budget consumed by each rule."""
        return sum(min(n, rule.max_retries) for n, rule in zip(self.used, self.rules))

    def next_error(self, errors: Iterable[Error]) -> Error | None:
        """Consume one retry for the first eligible error in capture order.

        A denied/exhausted first match shadows later rules for that error only.
        Return the triggering error so logs identify the actual retry cause.
        """
        for error in errors:
            for index, rule in enumerate(self.rules):
                if rule.type is not None and error.type != rule.type:
                    continue
                if rule.status_code is not None and (
                    error.status_code is None
                    or not any(
                        error.status_code == status
                        if isinstance(status, int)
                        else error.status_code // 100 == int(status[0])
                        for status in rule.status_code
                    )
                ):
                    continue
                pattern = self.patterns[index]
                if pattern is not None and pattern.search(error.message) is None:
                    continue
                if self.used[index] < rule.max_retries:
                    self.used[index] += 1
                    return error
                break
        return None


async def run_episode_with_retry(
    run: Callable[[], Awaitable[Episode]],
    retry: RetryConfig,
) -> Episode:
    """Run one episode (each attempt builds a fresh one under the same id),
    retrying while it ends with a retryable error. Earlier attempts' errors are
    prepended onto the final episode so it carries the full history."""
    history: list = []
    state = RetryState(retry)
    for attempt in range(state.max_retries + 1):
        final = await run()
        if attempt == state.max_retries or final.ok:
            break
        # Successful traces may contain recovered failures from agent retries.
        errors = list(final.errors)
        errors.extend(e for trace in final.traces if not trace.ok for e in trace.errors)
        cause = state.next_error(errors)
        if cause is None:
            break
        history.extend(final.errors)
        for trace in final.traces:
            history.extend(trace.errors)
        delay = backoff(attempt)
        logger.warning(
            "Retrying episode in %s (attempt %d/%d) - %s: %s",
            format_time(delay),
            attempt + 2,
            state.max_retries + 1,
            cause.type,
            clip(cause.message),
        )
        await asyncio.sleep(delay)
    if history:
        # The full history rides the final episode either way; success is the
        # `ok` stamp, never errors-emptiness. In place: the envelope, the stamp,
        # and every consumer share this one list.
        final.errors[:0] = history
    return final
