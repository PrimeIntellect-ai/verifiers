"""LLM judges for v1 tasksets. See docs/tasksets.md for a complete reward example.

Override `build_messages` and `parse`, or set `schema` for structured outputs.
Call `evaluate` from a reward or implement `score` for `TaskConfig.judges`.
The evaluator owns the provider credentials even when the harness runs the hook.
Passing `trace=` records billed calls in `trace.info["judge_calls"]` and
`trace.extra_usage` even if the judge refuses or parsing fails.
"""

from __future__ import annotations

import asyncio
import re
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping, Sequence
from contextlib import AbstractAsyncContextManager, AsyncExitStack, asynccontextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from http.cookiejar import DefaultCookiePolicy
from typing import TYPE_CHECKING, Any, Generic, Literal, cast

from openai.lib._parsing import type_to_response_format_param
from openai.types.chat.completion_create_params import (
    CompletionCreateParamsNonStreaming,
)
from pydantic import BaseModel
from typing_extensions import TypeVar

from verifiers.v1.clients import base as clients
from verifiers.v1.configs.client import (
    BaseClientConfig,
    resolve_api_key,
    resolve_headers,
)
from verifiers.v1.configs.judge import JudgeConfig, judge_key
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


class JudgeResult(BaseModel):
    """The billed reply, before the caller applies its schema or scoring function."""

    response: JudgeResponse[Any]
    refusal: str | None = None
    finish_reason: str | None = None
    answers: dict | None = None


class JudgeRequest(BaseModel):
    """One provider call. Only the evaluator resolves the endpoint credentials."""

    config: BaseClientConfig
    name: str
    body: dict[str, Any]
    decision: bool = False
    trace_state: dict[str, Any] | None = None

    async def run(
        self,
        judge: Judge[Any, Any],
        factory: Callable[[JudgeConfig], AsyncOpenAI] | None = None,
    ) -> JudgeResult:
        if proxy := _judge_gateway_proxy.get():
            return await proxy(self)
        return await self.fetch(judge._completion_client(factory))

    async def fetch(
        self, connection: AbstractAsyncContextManager[AsyncOpenAI] | None = None
    ) -> JudgeResult:
        async with connection or clients.build_async_openai(self.config) as client:
            if self.decision:
                from verifiers.v1.judges.decision import _post_evaluation

                return await _post_evaluation(self, client)
            completion = await client.chat.completions.create(**self.body)
        choice = completion.choices[0]
        return JudgeResult(
            response=JudgeResponse(
                text=choice.message.content or "",
                usage=Usage.from_openai(completion.usage),
            ),
            refusal=choice.message.refusal,
            finish_reason=choice.finish_reason,
        )

    def record(self, trace: Trace, response: JudgeResponse) -> None:
        if self.decision:
            logged = self.body.copy()
            if images := logged.pop("images", None):
                logged["image_count"] = len(images)
            if self.trace_state is not None:
                logged["state"] = self.trace_state
        else:
            logged = {key: self.body[key] for key in ("model", "messages")}
        trace.record_judge_call(name=self.name, request=logged, response=response)


_judge_gateway_proxy: ContextVar[
    Callable[[JudgeRequest], Awaitable[JudgeResult]] | None
] = ContextVar("vf_judge_gateway_proxy", default=None)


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
        # One pass preserves literal JSON braces and placeholders inside field values.
        if not fields:
            return template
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
        # The SDK accepts provider-specific parameters only through extra_body.
        kwargs["extra_body"] = {}
        for key, value in params.items():
            target = kwargs if key in sdk_fields else kwargs["extra_body"]
            target[key] = value
        kwargs.update(request_options)

        if schema is not None:
            kwargs["response_format"] = type_to_response_format_param(schema)
        request = JudgeRequest(config=self.config, name=self.reward_name, body=kwargs)
        result = await request.run(self)
        response = result.response
        try:
            if schema is not None:
                if result.refusal is not None:
                    raise RuntimeError(
                        f"judge refused structured output: {result.refusal}"
                    )
                if not response.text or result.finish_reason in (
                    "length",
                    "content_filter",
                ):
                    raise RuntimeError(
                        f"judge returned no parseable structured output (finish_reason={result.finish_reason})"
                    )
                response.parsed = schema.model_validate_json(response.text)
            if parse is not None:
                response.parsed = parse(response)
            return response
        finally:
            if trace is not None:
                request.record(trace, response)

    async def evaluate(
        self, *, trace: Trace | None = None, **fields: Any
    ) -> JudgeResponse[ParsedT]:
        messages = self.build_messages(**fields)
        return await self.complete(
            messages, trace=trace, schema=self.schema, parse=self.parse
        )
