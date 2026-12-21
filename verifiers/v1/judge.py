"""A reusable per-task LLM judge for v1 tasksets.

Most tasksets that can't grade deterministically reach for the same shape: an OpenAI-compatible
endpoint, a prompt built from `(question, answer, response)`, one chat call, and a verdict parsed
out of the reply. `Judge` centralizes that — the client construction (incl. the Prime key/team
fallback), the call, and usage/cost capture — and leaves the two things that actually differ as
hooks: `build_messages` (prompt setup) and `parse`
(verdict parsing). Set `schema` to use OpenAI structured outputs (where the provider supports it),
in which case `JudgeResponse.parsed` is the validated pydantic object.

    class CorrectnessJudge(vf.Judge[bool]):
        prompt = "Question: {question}\\nAnswer: {answer}\\nResponse: {response}\\nCorrect? yes/no"

        def parse(self, response: vf.JudgeResponse[bool]) -> bool:
            return response.text.strip().lower().startswith("yes")

    class MyData(vf.TaskData):
        answer: str

    class MyTask(vf.Task[MyData, vf.State, MyConfig]):
        @vf.reward
        async def correct(self, trace) -> float:
            judge = CorrectnessJudge(self.config.judge)  # config.judge: vf.JudgeConfig
            result = await judge.evaluate(
                trace=trace,
                question=self.data.prompt_text,
                answer=self.data.answer,
                response=...,
            )
            return float(result.parsed)

Building a judge opens no connection. Direct calls own their HTTP client. Batches of
one rubric or decision score can share a client until the last active call finishes.

Passing `trace=` records the call onto it — a request/response record appended to
`trace.info["judge_calls"]` and
the call's tokens + cost added to `trace.extra_usage` (kept separate from the agent's `trace.usage`),
so judge behaviour and spend are no longer invisible. The record lands even if the judge refuses, an
empty structured output comes back, or `parse` raises (the request was already billed). Omit `trace`
for a pure call (e.g. in tests).

A judge can also be *plugged* rather than called from task code: a judge with an `id` and a
`score` implementation is a plugin (like a taskset or harness — see `verifiers.v1.judges` for the
built-ins and `verifiers.v1.utils.loaders` for resolution). Its config lives on `TaskConfig.judges`
only — judges are config, never row data (`--env.taskset.task.judges`; a taskset config may
pre-plug them as class defaults) — and `Task.score` builds and runs it after the task's own
`@reward`s.
"""

from __future__ import annotations

import asyncio
import re
from collections.abc import AsyncIterator, Callable, Mapping, Sequence
from contextlib import AbstractAsyncContextManager, AsyncExitStack, asynccontextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from http.cookiejar import DefaultCookiePolicy
from typing import TYPE_CHECKING, Any, Generic, Literal, cast

from openai.types.chat.completion_create_params import (
    CompletionCreateParamsNonStreaming,
)
from pydantic import BaseModel
from typing_extensions import TypeVar

from verifiers.v1.clients import base as clients
from verifiers.v1.configs.client import resolve_api_key, resolve_headers
from verifiers.v1.configs.judge import (
    JudgeConfig,
    judge_key,
)
from verifiers.v1.configs.sampling import SamplingConfig
from verifiers.v1.dialects.chat import message_to_wire
from verifiers.v1.types import Messages, Usage
from verifiers.v1.utils.aio import run_shielded
from verifiers.v1.utils.generic import concrete_type, merge_defaults
from verifiers.v1.utils.score import parse_judge_choice

if TYPE_CHECKING:
    from openai import AsyncOpenAI

    from verifiers.v1.task import TaskData
    from verifiers.v1.trace import Trace

ParsedT = TypeVar("ParsedT")


class JudgeResponse(BaseModel, Generic[ParsedT]):
    text: str
    parsed: ParsedT | None = None
    usage: Usage | None = None


JudgeView = Literal["last_reply", "full_trace"]


def judge_question(task: TaskData, question_field: str) -> str:
    if not question_field:
        return task.prompt_text
    question = getattr(task, question_field, None)
    if question is None:
        raise ValueError(
            f"judge found no {question_field!r} field on the task; point "
            "`question_field` at the task's question field, or leave it empty for the "
            "task prompt"
        )
    return str(question)


def judge_answer(task: TaskData, field: str, judge: str) -> Any:
    """Keep scalar answers intact and render alternatives one per line."""
    answer = getattr(task, field, None)
    if answer is None:
        optional = " or leave it empty" if judge == "rubric" else ""
        raise ValueError(
            f"{judge} judge found no {field!r} field on the task; "
            f"point `answer_field` at the task's reference-answer field{optional}"
        )
    if isinstance(answer, (list, tuple)):
        return "\n".join(map(str, answer))
    return answer


def judge_response(trace: Trace, view: JudgeView) -> str:
    return trace.transcript if view == "full_trace" else trace.last_reply


def judge_verdict(text: str, choices: Sequence[str]) -> str:
    """Parse a verdict, raising so judge failures are not scored against the model."""
    verdict = parse_judge_choice(text, choices)
    if verdict is None:
        raise ValueError(f"judge returned no {'/'.join(choices)} verdict: {text!r}")
    return verdict


def judge_fence(*texts: object) -> str:
    """A code fence longer than any backtick run in `texts` (at least ```), so text put
    inside it can't close it early and spill into the prompt as instructions."""
    longest = max(
        (len(run) for text in texts for run in re.findall(r"`+", str(text))),
        default=0,
    )
    return "`" * max(3, longest + 1)


ConfigT = TypeVar("ConfigT", bound=JudgeConfig, default=JudgeConfig)


def judge_config_cls(cls: type) -> type[JudgeConfig]:
    """Resolve a judge's config specialization through its MRO, else `JudgeConfig`."""
    return concrete_type(cls, JudgeConfig) or JudgeConfig


@dataclass(repr=False)
class _BatchClient:
    owner: Judge[Any, Any] | None
    loop: asyncio.AbstractEventLoop | None
    settings: tuple | None = None
    client: AsyncOpenAI | None = None
    active: int = 0
    stack: AsyncExitStack | None = None

    @asynccontextmanager
    async def borrow(
        self, first: AsyncOpenAI | None = None
    ) -> AsyncIterator[AsyncOpenAI]:
        self.active += 1
        try:
            if first is not None:
                # Record ownership before awaiting the client. Cleanup must not
                # depend on receiving the result of __aenter__.
                self.stack = AsyncExitStack()
                self.client = await self.stack.enter_async_context(first)
            assert self.client is not None
            yield self.client
        finally:
            self.active -= 1
            await self.close_if_idle()

    async def close_if_idle(self) -> None:
        # A custom grade_batch may have a completion still waiting for a
        # response when the score exits. Let the last such call close it.
        if self.owner is None and not self.active and self.stack is not None:
            stack, self.stack = self.stack, None
            self.client = None
            await run_shielded(stack.aclose())


_batch: ContextVar[_BatchClient | None] = ContextVar("judge_batch", default=None)


def build_async_openai(config: JudgeConfig) -> AsyncOpenAI:
    batch = _batch.get()
    if batch is None or batch.owner is None or batch.owner.config is not config:
        return clients.build_async_openai(config)
    # Reuse transport connections without accepting cookies for a later call.
    http = clients.build_async_httpx(config)
    http.cookies.jar.set_policy(DefaultCookiePolicy(allowed_domains=()))
    return clients.openai_from_httpx(config, http)


class Judge(Generic[ParsedT, ConfigT]):
    prompt: str | None = None
    """Default prompt template, overridden by a config `prompt` file."""
    schema: type[BaseModel] | None = None

    def __init__(self, config: ConfigT | None = None) -> None:
        self.config = cast(ConfigT, config or judge_config_cls(type(self))())
        if self.config.prompt is not None:
            self.prompt = self.config.prompt.read_text()

    @property
    def reward_name(self) -> str:
        if key := judge_key(self.config):
            return key
        fallback = re.sub(
            r"(?<!^)(?=[A-Z])", "_", type(self).__name__.removesuffix("Judge")
        ).lower()
        return fallback or "judge"

    def build_messages(self, **fields: Any) -> str | Messages:
        template = self.prompt
        if template is None:
            raise ValueError(
                f"{type(self).__name__} has no `prompt`; set it or override build_messages"
            )
        # Substitute only this judge's documented placeholders, in one pass over the
        # original template — str.format would crash on any literal brace in a custom
        # prompt (a JSON-shaped instruction), and sequential replaces would re-scan
        # substituted values (a question containing a literal "{answer}" must not
        # pull in the answer). An unknown placeholder stays as written.
        if not fields:
            return template
        # `{fence}`, which the built-in prompts put around each field, is longer than
        # any backtick run in the values. With a fixed ```, a reply holding its own ```
        # line would end its block, and a "Reference answer:" written after it would
        # read as part of the prompt.
        if "fence" not in fields:
            fields["fence"] = judge_fence(*fields.values())
        pattern = re.compile(r"\{(" + "|".join(map(re.escape, fields)) + r")\}")
        return pattern.sub(lambda m: str(fields[m.group(1)]), template)

    async def score(self, task: TaskData, trace: Trace) -> float | Mapping[str, float]:
        raise NotImplementedError(
            f"{type(self).__name__} implements no `score`, so it can't be plugged via "
            "`taskset.task.judges`; implement `score` (see verifiers.v1.judges for examples) or "
            "call it from a task `@reward` instead."
        )

    def parse(self, response: JudgeResponse[ParsedT]) -> ParsedT:
        if self.schema is not None:
            return cast(ParsedT, response.parsed)
        return cast(ParsedT, response.text)

    @asynccontextmanager
    async def _share_client(self) -> AsyncIterator[None]:
        """Share one lazy client among this score's child tasks only."""
        batch = _BatchClient(self, asyncio.get_running_loop())
        token = _batch.set(batch)
        try:
            yield
        finally:
            _batch.reset(token)
            # A custom hook can spawn a task that inherits this context and
            # outlives the score. It must acquire a new client after exit.
            batch.owner = batch.loop = batch.settings = None
            await batch.close_if_idle()

    def _completion_client(
        self, factory: Callable[[JudgeConfig], AsyncOpenAI] | None = None
    ) -> AbstractAsyncContextManager[AsyncOpenAI]:
        factory = factory or build_async_openai
        batch = _batch.get()
        # A hook may copy this context to a worker thread. Only the scoring
        # loop can own the shared transport, even on the first request.
        if (
            batch is None
            or batch.owner is not self
            or batch.loop is not asyncio.get_running_loop()
        ):
            return factory(self.config)
        # Check resolved credentials too. A hook may change the endpoint or
        # environment between batches even when the config object is the same.
        settings = (
            self.config.base_url,
            resolve_api_key(self.config),
            resolve_headers(self.config),
            self.config.timeout.model_dump(),
        )
        if batch.settings is None:
            first = factory(self.config)
            batch.settings = settings
            return batch.borrow(first)
        # A second caller can arrive before the first client finishes opening.
        if batch.client is None or batch.settings != settings:
            return factory(self.config)
        return batch.borrow()

    async def complete(
        self,
        messages: str | Messages,
        *,
        trace: Trace | None = None,
        schema: type[BaseModel] | None = None,
        parse: Callable[[JudgeResponse[Any]], Any] | None = None,
        **sampling: Any,
    ) -> JudgeResponse[Any]:
        """Call the judge and record billed usage even when parsing fails."""
        wire = (
            [{"role": "user", "content": messages}]
            if isinstance(messages, str)
            else [message_to_wire(m) for m in messages]
        )
        kwargs: dict[str, Any] = {"model": self.config.model, "messages": wire}
        # Transport options are SDK arguments, not model sampling parameters.
        request_options = {
            key: sampling.pop(key)
            for key in ("extra_headers", "extra_query", "timeout")
            if key in sampling
        }
        params = SamplingConfig.model_validate(
            merge_defaults(self.config.sampling, sampling)
        ).model_dump(exclude_none=True)
        sdk_fields = CompletionCreateParamsNonStreaming.__annotations__
        kwargs.update(
            {key: value for key, value in params.items() if key in sdk_fields}
        )
        # The SDK accepts provider-specific parameters only through extra_body.
        kwargs["extra_body"] = {
            key: value for key, value in params.items() if key not in sdk_fields
        }
        kwargs.update(request_options)

        response: JudgeResponse[Any] | None = None
        try:
            async with self._completion_client() as client:
                if schema is not None:
                    completion = await client.beta.chat.completions.parse(
                        response_format=schema, **kwargs
                    )
                    choice = completion.choices[0]
                    response = JudgeResponse(
                        text=choice.message.content or "",
                        parsed=choice.message.parsed,
                        usage=Usage.from_openai(completion.usage),
                    )
                    if choice.message.refusal is not None:
                        raise RuntimeError(
                            f"judge refused structured output: {choice.message.refusal}"
                        )
                    if response.parsed is None:
                        raise RuntimeError(
                            f"judge returned no parseable structured output (finish_reason={choice.finish_reason})"
                        )
                else:
                    completion = await client.chat.completions.create(**kwargs)
                    response = JudgeResponse(
                        text=completion.choices[0].message.content or "",
                        usage=Usage.from_openai(completion.usage),
                    )
            if parse is not None:
                response.parsed = parse(response)
            return response
        finally:
            if trace is not None and response is not None:
                trace.record_judge_call(
                    name=self.reward_name,
                    request={
                        "model": kwargs["model"],
                        "messages": kwargs["messages"],
                    },
                    response=response,
                )

    async def evaluate(
        self, *, trace: Trace | None = None, **fields: Any
    ) -> JudgeResponse[ParsedT]:
        messages = self.build_messages(**fields)
        return await self.complete(
            messages, trace=trace, schema=self.schema, parse=self.parse
        )
