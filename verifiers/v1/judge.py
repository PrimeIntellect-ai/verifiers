"""LLM judges for v1 tasksets. See docs/tasksets.md for a complete reward example.

Override `build_messages` and `parse`, or set `schema` for structured outputs.
Call `evaluate` from a reward or implement `score` for `TaskConfig.judges`.
The evaluator owns the provider credentials even when the harness runs the hook.
Passing `trace=` records billed calls in `trace.info["judge_calls"]` and
`trace.extra_usage` even if the judge refuses or parsing fails.
"""

from __future__ import annotations

import re
from collections.abc import Awaitable, Callable, Mapping, Sequence
from contextvars import ContextVar
from typing import TYPE_CHECKING, Any, Generic, Literal, cast

from openai.lib._parsing import type_to_response_format_param
from openai.types.chat.completion_create_params import (
    CompletionCreateParamsNonStreaming,
)
from pydantic import BaseModel
from typing_extensions import TypeVar

from verifiers.v1.clients.base import build_async_openai
from verifiers.v1.configs.client import BaseClientConfig
from verifiers.v1.configs.judge import JudgeConfig, judge_key
from verifiers.v1.configs.sampling import SamplingConfig
from verifiers.v1.dialects.chat import message_to_wire
from verifiers.v1.types import Messages, Usage
from verifiers.v1.utils.generic import concrete_type, merge_defaults
from verifiers.v1.utils.score import parse_judge_choice

if TYPE_CHECKING:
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

    async def run(self) -> JudgeResult:
        proxy = _judge_gateway_proxy.get()
        return await proxy(self) if proxy else await self.fetch()

    async def fetch(self) -> JudgeResult:
        if self.decision:
            from verifiers.v1.judges.decision import _post_evaluation

            return await _post_evaluation(self)
        async with build_async_openai(self.config) as client:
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
        fallback = re.sub(
            r"(?<!^)(?=[A-Z])", "_", type(self).__name__.removesuffix("Judge")
        ).lower()
        return judge_key(self.config) or fallback or "judge"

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
        result = await request.run()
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
