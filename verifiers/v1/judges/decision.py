"""Decision-model judge using Prime's evaluations API by default."""

import json
from collections.abc import Callable, Sequence
from contextlib import nullcontext
from typing import Any, TypeVar, cast

from openai import AsyncOpenAI
from pydantic import Field

from verifiers.v1.configs.harness import ID
from verifiers.v1.configs.judge import JudgeConfig
from verifiers.v1.judge import (
    Judge,
    JudgeRequest,
    JudgeResponse,
    JudgeResult,
    JudgeView,
    build_async_openai,
    judge_question,
    judge_response,
)
from verifiers.v1.task import TaskData
from verifiers.v1.trace import Trace
from verifiers.v1.types import Messages, Usage

_Result = TypeVar("_Result")
_MAX_QUESTIONS = 64


class DecisionScoreError(ValueError):
    """The evaluations response has no valid numeric grade."""


class DecisionJudgeConfig(JudgeConfig):
    id: ID = "decision"
    model: str = "cloudflare/clef"
    base_url: str = "https://api.pinference.ai/api/v1/evaluations"
    """Full URL to POST evaluation requests to."""
    levels: list[str] = Field(
        default_factory=lambda: ["Incorrect", "Correct"], min_length=2, max_length=10
    )
    """Grading levels, worst to best. The model's probability-weighted level is
    normalized to [0, 1], so a two-level grade is the probability of correctness."""
    question_field: str = ""
    """Task field containing the question; empty uses the task's prompt text."""
    answer_field: str = ""
    """Optional task field containing a reference answer to include in the state."""
    images_field: str = ""
    """Optional task field containing an ordered list of image data URLs."""
    view: JudgeView = "last_reply"


async def _post_evaluation(request: JudgeRequest, client: AsyncOpenAI) -> JudgeResult:
    raw = await client.post(
        request.config.base_url, cast_to=dict[str, Any], body=request.body
    )
    result = raw.get("result", raw)  # Workers AI wraps the response.
    answers = result.get("answers") if isinstance(result, dict) else None
    # Some providers echo the input state and image data in the response.
    compact = bool(request.body.get("images")) or request.trace_state is not None
    response = JudgeResponse(text=json.dumps(answers if compact else raw))
    if isinstance(result, dict) and (usage := result.get("usage")):
        response.usage = Usage(
            prompt_tokens=usage.get("inputTokens", usage.get("input_tokens", 0)),
            completion_tokens=usage.get("outputTokens", usage.get("output_tokens", 0)),
            cost=usage.get("cost"),
        )
    return JudgeResult(
        response=response, answers=answers if isinstance(answers, dict) else None
    )


class DecisionJudge(Judge[float, DecisionJudgeConfig]):
    prompt = (
        "Grade how well the response satisfies the task in question. "
        "Use the reference answer when provided; equivalent answers are acceptable."
    )

    async def evaluate(
        self,
        *,
        images: list[str] | None = None,
        trace: Trace | None = None,
        trace_state: dict[str, Any] | None = None,
        **fields: Any,
    ) -> JudgeResponse[float]:
        """Score fields with optional image evidence. Supply trace_state to log compact artifact metadata."""
        return await self._evaluate_questions(
            {"grade": self.build_messages(**fields)},
            fields,
            images,
            trace,
            trace_state,
            lambda scores: scores[0],
        )

    async def evaluate_batch(
        self,
        questions: Sequence[str | Messages],
        /,
        *,
        images: list[str] | None = None,
        trace: Trace | None = None,
        trace_state: dict[str, Any] | None = None,
        **fields: Any,
    ) -> list[float]:
        """Score ordered question prompts against shared evidence, up to 64 questions per request."""
        if isinstance(questions, str):
            raise TypeError("evaluate_batch expects a sequence of question prompts")
        scores = []
        count = len(questions)
        async with self._share_client() if count > _MAX_QUESTIONS else nullcontext():
            for start in range(0, count, _MAX_QUESTIONS):
                batch = {
                    f"criterion_{i}": prompt
                    for i, prompt in enumerate(
                        questions[start : start + _MAX_QUESTIONS], start
                    )
                }
                result = await self._evaluate_questions(
                    batch, fields, images, trace, trace_state, list
                )
                scores.extend(cast(list[float], result.parsed))
        return scores

    async def _evaluate_questions(
        self,
        questions: dict[str, str | Messages],
        fields: dict[str, Any],
        images: list[str] | None,
        trace: Trace | None,
        trace_state: dict[str, Any] | None,
        parse: Callable[[list[float]], _Result],
    ) -> JudgeResponse[_Result]:
        body = {
            **self.config.sampling.model_dump(exclude_none=True),
            "model": self.config.model,
            "state": fields,
            "questions": {
                key: {
                    "type": "score",
                    "instructions": prompt,
                    "criteria": self.config.levels,
                }
                for key, prompt in questions.items()
            },
        }
        if images:
            body["images"] = images
        request = JudgeRequest(
            config=self.config,
            name=self.reward_name,
            body=body,
            decision=True,
            trace_state=trace_state,
        )
        result = await request.run(self, build_async_openai)
        response = result.response
        try:
            maximum = len(self.config.levels) - 1
            scores = []
            for key in questions:
                grade = result.answers.get(key) if result.answers else None
                score = grade.get("score") if isinstance(grade, dict) else None
                if (
                    not isinstance(score, (int, float))
                    or isinstance(score, bool)
                    or not 0 <= score <= maximum
                ):
                    raise DecisionScoreError(
                        f"invalid decision judge score for {key}: {score!r}"
                    )
                scores.append(score / maximum)
            response.parsed = parse(scores)
            return response
        finally:
            # The call was billed even if the score could not be parsed.
            if trace is not None:
                request.record(trace, response)

    async def score(self, task: TaskData, trace: Trace) -> float:
        response = judge_response(trace, self.config.view)
        if not response.strip():
            return 0.0
        fields = {
            "question": judge_question(task, self.config.question_field),
            "response": response,
        }
        if self.config.answer_field:
            answer = getattr(task, self.config.answer_field, None)
            if answer is None:
                raise ValueError(
                    f"decision judge found no {self.config.answer_field!r} field on the task"
                )
            fields["answer"] = answer
        if self.config.images_field:
            images = getattr(task, self.config.images_field, None)
            if not isinstance(images, list) or not all(
                isinstance(url, str) for url in images
            ):
                raise ValueError(
                    f"decision judge expected a list of image URLs in {self.config.images_field!r}"
                )
            fields["images"] = images
        result = await self.evaluate(trace=trace, **fields)
        return cast(float, result.parsed)


__all__ = ["DecisionJudge", "DecisionJudgeConfig", "DecisionScoreError"]
