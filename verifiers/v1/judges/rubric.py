"""Built-in weighted rubric judge."""

import asyncio
import json
import math
import re
import tomllib
from contextlib import nullcontext
from functools import cached_property, partial
from pathlib import Path
from typing import Annotated, cast

from pydantic import BaseModel, Field, TypeAdapter, field_validator, model_validator

from verifiers.v1.configs.harness import ID
from verifiers.v1.configs.judge import JudgeConfig
from verifiers.v1.judge import (
    Judge,
    JudgeView,
    judge_answer,
    judge_question,
    judge_response,
)
from verifiers.v1.task import TaskData
from verifiers.v1.trace import Trace
from verifiers.v1.utils.aio import run_shielded

CriterionWeight = Annotated[float, Field(ge=0, allow_inf_nan=False)]

RUBRIC_PROMPT = (Path(__file__).resolve().parent / "rubric.txt").read_text(
    encoding="utf-8"
)

# Appended to the prompt when `structured_output` is off, so the reply is JSON we can parse. Each
# criterion carries a one-sentence `reason` written *before* the verdict (chain-of-thought), so the
# verdict follows from it and the reasoning is auditable in `trace.info["judge_calls"]`.
JSON_SUFFIX = (
    "\n\nRespond with ONLY a JSON object and nothing else, in exactly this shape:\n"
    '{"verdicts": [{"name": "<criterion name>", "reason": "<one sentence citing specific '
    'evidence from the response>", "verdict": "<answer>"}, ...]}\n'
    "with one entry per criterion, using each criterion's exact name. For each, first write the "
    "one-sentence reason grounded in the response, then set verdict to exactly one of the options "
    "listed in parentheses after that criterion."
)


def first_verdicts_object(text: str) -> dict | None:
    """The first balanced JSON object in `text` that carries a `verdicts` key. Scanning for the
    key (not just the first `{`) skips prose and, crucially, an echoed format example — the one
    in `JSON_SUFFIX` fails to parse (its trailing `...` isn't JSON) and is passed over rather
    than mistaken for the answer. Returns `None` if no such object is found."""
    decoder = json.JSONDecoder()
    idx = text.find("{")
    while idx != -1:
        try:
            obj, _ = decoder.raw_decode(text[idx:])
        except json.JSONDecodeError:
            obj = None
        if isinstance(obj, dict) and "verdicts" in obj:
            return obj
        idx = text.find("{", idx + 1)
    return None


def _last_verdicts_object(text: str) -> dict | None:
    """The final JSON object outside `<think>...</think>` carrying a `verdicts` key.

    Anchors at the end of `text` (allowing only trailing whitespace and an optional closing
    Markdown fence per `JSON_SUFFIX`) so earlier prose, math intervals like `[0, 1)`, or
    unmatched braces before the answer never break parsing, while unclosed `<think>` blocks
    and trailing prose or malformed JSON fail closed.
    """
    text = text.rstrip().removesuffix("```").rstrip()
    if not text.endswith("}"):
        return None
    pos = text.rfind("{")
    while pos != -1:
        try:
            obj = json.loads(text[pos:])
        except json.JSONDecodeError:
            pos = text.rfind("{", 0, pos)
            continue
        if not (isinstance(obj, dict) and "verdicts" in obj):
            return None
        prefix = text[:pos]
        if prefix.rfind("<think>") > prefix.rfind("</think>"):
            return None
        return obj
    return None


class Criterion(BaseModel):
    name: str
    """Key for the criterion's metric (`<judge name>/<name>`) and its `weights` override."""
    text: str
    weight: CriterionWeight = 1.0
    """The criterion's share of the reward (overridable per name via `weights` in config)."""
    choices: list[str] | dict[str, float] = Field(
        default_factory=lambda: ["no", "yes"], min_length=1
    )
    """Scored answers. A list is ordered **worst → best**: the first scores 0.0, the last 1.0,
    the rest evenly spaced by rank (needs >= 2). A mapping gives each answer its own finite
    score, in any order. Default `["no", "yes"]` is a binary check. No duplicates."""
    drop: list[str] = Field(default_factory=list)
    """Answers that drop the trace (`Trace.dropped`) instead of scoring it, whatever the
    criterion's weight: a verdict the trace carries no reward signal for, such as a task
    defect."""

    @field_validator("choices")
    @classmethod
    def _check_choices(
        cls, v: list[str] | dict[str, float]
    ) -> list[str] | dict[str, float]:
        if isinstance(v, list) and len(set(v)) != len(v):
            raise ValueError(f"`choices` has duplicate options: {v}")
        if isinstance(v, list) and len(v) < 2:
            raise ValueError(f"a ranked `choices` list needs at least 2 options: {v}")
        if isinstance(v, dict) and not all(math.isfinite(s) for s in v.values()):
            raise ValueError(f"`choices` scores must be finite: {v}")
        return v

    @model_validator(mode="after")
    def _check_drop(self) -> "Criterion":
        if len(set(self.drop)) != len(self.drop):
            raise ValueError(f"`drop` has duplicate answers: {self.drop}")
        if both := sorted(set(self.drop) & set(self.choices)):
            raise ValueError(f"answers {both} are in both `choices` and `drop`")
        if len(self.answers) < 2:
            raise ValueError(f"criterion {self.name!r} needs at least 2 answers")
        return self

    @property
    def answers(self) -> list[str]:
        """Every answer the judge may give: the scored choices, then the drop answers."""
        return [*self.choices, *self.drop]

    def score(self, choice: str) -> float:
        """The score of `choice`, one of `choices`."""
        if isinstance(self.choices, dict):
            return self.choices[choice]
        return self.choices.index(choice) / (len(self.choices) - 1)

    def render(self) -> str:
        """The criterion as a prompt line, with its allowed answers."""
        if isinstance(self.choices, dict):
            return (
                f"- {self.name}: {self.text} (answer one of: {', '.join(self.answers)})"
            )
        listing = f"answer one of, worst to best: {', '.join(self.choices)}"
        if self.drop:
            listing += f"; or one of: {', '.join(self.drop)}"
        return f"- {self.name}: {self.text} ({listing})"


def weighted_score(scores: dict[str, float], criteria: list[Criterion]) -> float:
    """The criteria's weighted mean score, for a verdict that drops nothing (`drop_reason`).
    Zero-weight criteria never contribute."""
    weighted = [c for c in criteria if c.weight]
    total = sum(c.weight for c in weighted)
    return sum(c.weight * scores[c.name] for c in weighted) / total


CRITERIA_ADAPTER = TypeAdapter(list[Criterion])


def load_criteria(
    path: Path, weights: dict[str, CriterionWeight] | None = None
) -> list[Criterion]:
    """Load a JSON or TOML rubric and apply validated config overrides."""
    text = path.read_text(encoding="utf-8")
    data = tomllib.loads(text) if path.suffix.lower() == ".toml" else json.loads(text)
    items = data.get("criteria", []) if isinstance(data, dict) else data
    criteria = CRITERIA_ADAPTER.validate_python(items)
    if not criteria:
        raise ValueError(f"rubric file '{path}' lists no criteria")
    names = [criterion.name for criterion in criteria]
    if len(set(names)) != len(names):
        raise ValueError(f"rubric file '{path}' has duplicate criterion names")
    overrides = weights or {}
    if unknown := set(overrides) - set(names):
        raise ValueError(
            f"`weights` overrides name no criterion in '{path}': {sorted(unknown)}"
        )
    # These fresh models came from the file, so no other caller holds them.
    for criterion in criteria:
        criterion.weight = overrides.get(criterion.name, criterion.weight)
    total = sum(criterion.weight for criterion in criteria)
    if total == float("inf"):
        raise ValueError(f"rubric '{path}' has a non-finite total criterion weight")
    if total <= 0:
        raise ValueError(f"rubric '{path}' has no positive criterion weight")
    return criteria


class RubricJudgeConfig(JudgeConfig):
    id: ID = "rubric"
    """Pinned to the built-in, so a code-level default entry needs no explicit id."""
    path: Path
    """A `.toml` or `.json` file containing a `criteria` list. Relative paths resolve
    against the evaluation's working directory."""
    weights: dict[str, CriterionWeight] = Field(default_factory=dict)
    """Per-criterion weight overrides by criterion name (config wins over the file)."""
    question_field: str = ""
    """Task field to fill the prompt's `{question}`; empty = the task's prompt rendered as
    text (`TaskData.prompt_text`)."""
    answer_field: str = ""
    """Optional task field holding a reference answer (e.g. a gold patch) to show the judge, like
    the reference judge. Empty (default) shows none — `{reference}` renders blank. A list-valued
    field is joined one item per line. Needs `{reference}` in the prompt (the built-in `rubric.txt`
    has it)."""
    view: JudgeView = "full_trace"
    """How much of the rollout fills `{response}` (see `JudgeView`). Defaults to the whole
    transcript — rubric criteria typically grade the process (tool use, citations,
    intermediate steps), not just the final answer."""
    max_criteria: int | None = Field(default=None, ge=1)
    """How many criteria to grade per judge call. `None` (default) grades all criteria in one
    call. `1` sends one call per criterion (n independent judges); `k` batches them k-at-a-time.
    Batches are graded concurrently and merged. Smaller batches trade more calls for focus/
    robustness. Must be >= 1."""
    structured_output: bool = False
    """Grade via JSON-schema structured output (`response_format`) when `True`; grade via plain-text
    output parsed as JSON when `False` (the default). Plain text is far more reliable on endpoints
    whose structured decoding is flaky (e.g. GLM-5.2 and other non-OpenAI models on some providers
    return empty completions for structured calls, especially over long transcripts); OpenAI models
    handle either. Transient HTTP failures are already retried by the OpenAI client."""


class CriterionVerdict(BaseModel):
    name: str
    reason: str
    verdict: str


class RubricVerdicts(BaseModel):
    verdicts: list[CriterionVerdict]


def score_verdicts(
    verdicts: list[CriterionVerdict],
    criteria: list[Criterion],
    expected: str,
) -> dict[str, float]:
    """Validate a complete named verdict set and score each answer that scores: a criterion
    answered with one of its `drop` answers has no score."""
    by_criterion = {criterion.name: criterion for criterion in criteria}
    answers: dict[str, str] = {}
    for verdict in verdicts:
        if verdict.name in answers:
            raise ValueError(
                f"judge answered criterion {verdict.name!r} more than once"
            )
        answers[verdict.name] = verdict.verdict
    if answers.keys() != by_criterion.keys():
        raise ValueError(
            f"judge verdicts name {sorted(answers)}, expected {expected} "
            f"{sorted(by_criterion)}"
        )
    scores: dict[str, float] = {}
    for name, answer in answers.items():
        criterion = by_criterion[name]
        if answer not in criterion.answers:
            raise ValueError(
                f"judge answered {answer!r} for '{name}', expected one of "
                f"{criterion.answers}"
            )
        if answer in criterion.choices:
            scores[name] = criterion.score(answer)
    return scores


def criterion_metrics(
    prefix: str,
    verdicts: list[CriterionVerdict],
    criteria: list[Criterion],
    scores: dict[str, float],
) -> dict[str, float]:
    """Each criterion's score as `<prefix>/<name>` when it scored, and for a criterion with
    scored choices (a mapping) or drop answers an indicator per answer,
    `<prefix>/<name>/<answer>`, since several answers can share a score or have none."""
    answers = {verdict.name: verdict.verdict for verdict in verdicts}
    metrics: dict[str, float] = {}
    for criterion in criteria:
        if criterion.name in scores:
            metrics[f"{prefix}/{criterion.name}"] = scores[criterion.name]
        if isinstance(criterion.choices, dict) or criterion.drop:
            for answer in criterion.answers:
                metrics[f"{prefix}/{criterion.name}/{answer}"] = float(
                    answers[criterion.name] == answer
                )
    return metrics


def drop_reason(
    prefix: str, verdicts: list[CriterionVerdict], criteria: list[Criterion]
) -> str | None:
    """`<prefix>: <name>=<answer>, ...` for each criterion answered with one of its `drop`
    answers; None when the verdict drops nothing."""
    answers = {verdict.name: verdict.verdict for verdict in verdicts}
    dropped = [
        f"{criterion.name}={answers[criterion.name]}"
        for criterion in criteria
        if answers[criterion.name] in criterion.drop
    ]
    return f"{prefix}: {', '.join(dropped)}" if dropped else None


class RubricJudge(Judge[RubricVerdicts, RubricJudgeConfig]):
    prompt = RUBRIC_PROMPT
    schema = RubricVerdicts

    @cached_property
    def criteria(self) -> list[Criterion]:
        return load_criteria(self.config.path, self.config.weights)

    def _inputs(self, task: TaskData, trace: Trace) -> tuple[str, str, str]:
        reference = ""
        if self.config.answer_field:
            answer = judge_answer(task, self.config.answer_field, "rubric")
            # A clearly-announced section (leading blank separates it from the Task block; the
            # template's newline before Response closes it). Absent when `answer_field` is unset.
            # Fence longer than any backtick run in the answer, so a patch/markdown containing ```
            # can't close it early and spill into the prompt as instructions.
            fence = "`" * (
                max((len(m) for m in re.findall(r"`+", answer)), default=2) + 1
            )
            reference = (
                "\nReference solution (a correct implementation of this task, for comparison):\n"
                f"{fence}\n{answer}\n{fence}\n"
            )

        return (
            judge_question(task, self.config.question_field),
            judge_response(trace, self.config.view),
            reference,
        )

    async def grade_batch(
        self, task: TaskData, trace: Trace, batch: list[Criterion]
    ) -> list[CriterionVerdict]:
        return await self._grade(trace, self._inputs(task, trace), batch)

    async def _grade(
        self, trace: Trace, inputs: tuple[str, str, str], batch: list[Criterion]
    ) -> list[CriterionVerdict]:
        question, response, reference = inputs
        fields = {
            "question": question,
            "response": response,
            "criteria": "\n".join(c.render() for c in batch),
            "reference": reference,
        }
        if self.config.structured_output:
            result = await self.evaluate(trace=trace, **fields)
            verdicts = cast(RubricVerdicts, result.parsed).verdicts
        else:
            messages = cast(str, self.build_messages(**fields)) + JSON_SUFFIX
            result = await self.complete(messages, trace=trace)
            obj = _last_verdicts_object(result.text)
            if obj is None:
                raise ValueError(
                    f"judge returned no verdicts JSON object: {result.text!r}"
                )
            verdicts = RubricVerdicts.model_validate(obj).verdicts
        # A malformed verdict is a judge failure and must error the rollout, not score the model.
        scores = score_verdicts(verdicts, batch, "the batch's")
        trace.record_metrics(
            criterion_metrics(self.reward_name, verdicts, batch, scores)
        )
        return verdicts

    async def score(self, task: TaskData, trace: Trace) -> float | None:
        """The weighted score, or None when an answer drops the trace."""
        criteria = self.criteria
        k = self.config.max_criteria
        batches = (
            [criteria]
            if k is None
            else [criteria[i : i + k] for i in range(0, len(criteria), k)]
        )
        # Render the shared transcript and reference once per score. Overrides
        # still get the original objects, including any custom view of the trace.
        grade_batch = self.grade_batch
        if (
            len(batches) > 1
            and getattr(grade_batch, "__func__", None) is _BUILTIN_GRADE_BATCH
        ):
            grade = partial(self._grade, trace, self._inputs(task, trace))
        else:
            grade = partial(grade_batch, task, trace)

        # Fan out one call per batch; if any fails, cancel the siblings so a judge failure
        # doesn't keep billing the remaining batches.
        async with self._share_client() if len(batches) > 1 else nullcontext():
            tasks = []
            try:
                for batch in batches:
                    tasks.append(asyncio.ensure_future(grade(batch)))
                results = await asyncio.gather(*tasks)
            except BaseException:
                for t in tasks:
                    if not isinstance(t, asyncio.Task) or not t.cancelling():
                        t.cancel()
                await run_shielded(asyncio.gather(*tasks, return_exceptions=True))
                raise
        verdicts = [verdict for batch_verdicts in results for verdict in batch_verdicts]
        if (reason := drop_reason(self.reward_name, verdicts, criteria)) is not None:
            trace.drop(reason)
            return None
        return weighted_score(
            score_verdicts(verdicts, criteria, "the rubric's"), criteria
        )


_BUILTIN_GRADE_BATCH = RubricJudge.grade_batch

__all__ = [
    "Criterion",
    "CriterionVerdict",
    "RubricJudge",
    "RubricJudgeConfig",
    "RubricVerdicts",
    "criterion_metrics",
    "drop_reason",
    "weighted_score",
]
