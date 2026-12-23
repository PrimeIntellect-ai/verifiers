from __future__ import annotations

import re
from collections.abc import Sequence
from decimal import Decimal, InvalidOperation
from itertools import chain
from typing import TYPE_CHECKING

from math_verify import parse, verify
from math_verify.errors import TimeoutException as MathVerifyTimeout

from verifiers.v1.errors import SandboxError

if TYPE_CHECKING:
    from verifiers.v1.runtimes import Runtime
    from verifiers.v1.trace import Trace

BOXED_START = "\\boxed{"
ANSI_RE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
PYTEST_OUTCOMES = ("PASSED", "FAILED", "ERROR", "SKIPPED", "XFAIL", "XPASS")


def extract_boxed_answer(text: str, strict: bool = False) -> str:
    start = text.rfind(BOXED_START)
    if start == -1:
        return "" if strict else text

    # Begin the depth walk at the first close and avoid copying trailing prose.
    answer_start = start + len(BOXED_START)
    end = text.find("}", answer_start)
    if end == -1:
        return "" if strict else text
    depth = text.count("{", answer_start, end)
    if not depth:
        return text[answer_start:end]
    for index in range(end + 1, len(text)):
        char = text[index]
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if not depth:
                return text[answer_start:index]

    return "" if strict else text


async def read_answer_file_or_last_reply(
    runtime: Runtime, path: str, trace: Trace
) -> str:
    try:
        answer = (await runtime.read(path)).decode(errors="replace").strip()
    except (FileNotFoundError, OSError, SandboxError):
        answer = ""
    return answer or trace.last_reply


def _answer_text(content: str | None) -> str | None:
    """Skip reasoning without copying the discarded prefix."""
    if not content:
        return None
    end = content.rfind("</think>")
    if end >= 0:
        return content[end + len("</think>") :]
    return None if "<think>" in content else content


def parse_judge_choice(
    content: str | None, choices: Sequence[str] = ("A", "B", "C")
) -> str | None:
    answer = _answer_text(content)
    if answer is None:
        return None

    text = answer.strip()
    text_upper = text.upper()
    choices_by_upper = {choice.upper(): choice for choice in choices}
    if len(text_upper) == 1 and text_upper.isalnum():
        return choices_by_upper.get(text_upper)
    allowed = "|".join(map(re.escape, choices_by_upper))
    choice_re = rf"(?<!\w)({allowed})(?!\w)"
    horizontal_space = r"[^\S\n]"
    # Keep trailing whitespace inside each optional group. Adjacent runs of
    # whitespace would retry every possible split when a choice is missing.
    final_choices = re.findall(
        rf"^{horizontal_space}*FINAL{horizontal_space}+"
        rf"(?:JUDGMENT|ANSWER|VERDICT){horizontal_space}*"
        rf"(?:IS{horizontal_space}*)?(?:[:-]{horizontal_space}*)?{choice_re}",
        text_upper,
        re.MULTILINE,
    )
    if final_choices:
        return choices_by_upper.get(final_choices[-1])

    if boxed := extract_boxed_answer(text, strict=True).strip():
        text_upper = boxed.upper()
    verdict_re = (
        rf"(?:^|\n){horizontal_space}*(?:FINAL\s+JUDGMENT|FINAL\s+ANSWER|FINAL\s+VERDICT|"
        r"JUDGMENT|VERDICT|ANSWER)\s*(?:IS\s*)?(?:[:-]\s*)?"
    )

    verdict = re.search(verdict_re, text_upper)
    if verdict:
        # `verdict.end()` also indexes `text`: upper() keeps ASCII offsets.
        rest = text[verdict.end() :].lstrip(" \t\n*_([{'\"")
        matches = _find_choices(choice_re, rest)
        return choices_by_upper.get(matches[0]) if matches else None

    matches = _find_choices(choice_re, text)
    return choices_by_upper.get(matches[-1]) if matches else None


def _find_choices(choice_re: str, text: str) -> list[str]:
    """Uppercased choices named in `text`, in order. A lowercase "a" counts only
    when nothing but punctuation surrounds it; anywhere else it
    is the English article, not a vote for choice A."""
    found = []
    for match in re.finditer(choice_re, text, re.IGNORECASE):
        token = match.group(1)
        if token == "a" and re.search(
            r"\w", text[: match.start()] + text[match.end() :]
        ):
            continue
        found.append(token.upper())
    return found


def verify_boxed_math_answer(
    response: str | None, answer: str, *, timeout_seconds: int = 5
) -> float:
    prediction_text = _answer_text(response)
    if prediction_text is None:
        return 0.0
    prediction = extract_boxed_answer(prediction_text, strict=True).strip()
    gold = (extract_boxed_answer(answer, strict=True) or answer).strip()
    if not prediction or not gold:
        return 0.0

    # math-verify expects both sides as boxed math expressions.
    try:
        parsed_gold = parse(f"\\boxed{{{gold}}}", parsing_timeout=timeout_seconds)
        parsed_prediction = parse(
            f"\\boxed{{{prediction}}}",
            parsing_timeout=timeout_seconds,
        )
        return float(
            verify(
                parsed_gold,
                parsed_prediction,
                timeout_seconds=timeout_seconds,
            )
        )
    except (Exception, MathVerifyTimeout):  # noqa: BLE001 - malformed answers score zero
        return 0.0


def compare_stdout_results(
    exec_stdout: str, expected: str, *, tolerance: float = 1e-3
) -> bool:
    if exec_stdout.strip() == expected.strip():
        return True

    actual_tokens = exec_stdout.split()
    expected_tokens = expected.split()
    if actual_tokens == expected_tokens:
        return True
    if len(actual_tokens) != len(expected_tokens) or not actual_tokens:
        return False

    # Code datasets often allow tiny floating-point drift in stdout.
    try:
        actual_numbers = [Decimal(token) for token in actual_tokens]
        expected_numbers = [Decimal(token) for token in expected_tokens]
    except (InvalidOperation, ValueError):
        return False
    if not all(map(Decimal.is_finite, chain(actual_numbers, expected_numbers))):
        return False

    limit = Decimal(str(tolerance))
    return all(
        abs(actual - expected) <= limit
        for actual, expected in zip(actual_numbers, expected_numbers)
    )


def parse_pytest_outcomes(output: str | None) -> dict[str, str]:
    outcomes: dict[str, str] = {}
    for raw_line in ANSI_RE.sub("", output or "").splitlines():
        parts = raw_line.strip().split(maxsplit=1)
        if len(parts) != 2:
            continue

        outcome, test_id = parts
        if outcome not in PYTEST_OUTCOMES:
            continue

        # SKIPPED short-summary rows use "[N] file.py:line: reason", not a node id.
        if test_id.startswith("["):
            continue

        # A parameterized node ID can itself contain the reason separator.
        if outcome in ("FAILED", "ERROR", "XFAIL", "XPASS"):
            start = depth = 0
            while (end := test_id.find(" - ", start)) != -1:
                depth += test_id.count("[", start, end) - test_id.count("]", start, end)
                if not depth:
                    test_id = test_id[:end]
                    break
                start = end + 3
        outcomes[test_id.rstrip()] = outcome
    return outcomes
