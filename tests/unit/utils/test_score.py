"""Scoring helpers: stdout comparison, pytest outcome parsing, and judge-choice parsing."""

import verifiers.v1 as vf


def test_compare_stdout_results_accepts_token_equal_text() -> None:
    assert vf.compare_stdout_results("hello   world\n", "hello world\n")


def test_compare_stdout_results_keeps_numeric_tolerance() -> None:
    assert vf.compare_stdout_results("1.0001 2.0\n", "1.0002 2.0009\n")


def test_parse_pytest_outcomes_strips_xfail_xpass_reasons() -> None:
    output = (
        "XFAIL tests/test_mod.py::test_xfail - known bug - still tracked\n"
        "XPASS tests/test_mod.py::test_xpass - always xfail - unexpectedly passed\n"
        "FAILED tests/test_mod.py::test_param[a - b] - assert left - right\n"
        "PASSED tests/test_mod.py::test_ok"
    )

    assert vf.parse_pytest_outcomes(output) == {
        "tests/test_mod.py::test_xfail": "XFAIL",
        "tests/test_mod.py::test_xpass": "XPASS",
        "tests/test_mod.py::test_param[a - b]": "FAILED",
        "tests/test_mod.py::test_ok": "PASSED",
    }


def test_parse_judge_choice_prefers_final_marker_then_boxed() -> None:
    assert (
        vf.parse_judge_choice(
            "Draft: \\boxed{A}\nFinal Judgment: B", choices=("A", "B")
        )
        == "B"
    )
    assert (
        vf.parse_judge_choice(
            "Draft: \\boxed{A}\nFinal Judgment:\nReasoning mentions B",
            choices=("A", "B"),
        )
        == "A"
    )
    assert (
        vf.parse_judge_choice(
            "Draft: \\boxed{B}\nFinal Judgment: This is a \\boxed{B}",
            choices=("A", "B"),
        )
        == "B"
    )
    assert (
        vf.parse_judge_choice(
            "Final Judgment: A better choice is \\boxed{B}", choices=("A", "B")
        )
        == "A"
    )
    assert (
        vf.parse_judge_choice(
            "Final Judgment: \\boxed{A}\nFinal Judgment: B", choices=("A", "B")
        )
        == "B"
    )
    assert (
        vf.parse_judge_choice("Draft: \\boxed{A}\nAnswer: B", choices=("A", "B")) == "A"
    )


def test_parse_judge_choice_uses_last_verdict_marker() -> None:
    # Earlier CoT "Answer:" line must not shadow a later markdown-formatted final verdict
    assert (
        vf.parse_judge_choice(
            "Answer: The candidate claims yes, but let's verify step by step.\n"
            "The derivation fails step 2.\n"
            "**Final judgment:** no",
            choices=("yes", "no"),
        )
        == "no"
    )
    # Earlier "Answer:" line must not shadow a later "Verdict:" line
    assert (
        vf.parse_judge_choice(
            "Answer: The candidate claims yes, but let's verify step by step.\n"
            "The derivation fails step 2.\n"
            "Verdict: no",
            choices=("yes", "no"),
        )
        == "no"
    )
    # Earlier "Answer:" line must not shadow a later multiline "Final judgment:" block
    assert (
        vf.parse_judge_choice(
            "Answer: yes (initial claim)\nThe derivation fails step 2.\nFinal judgment:\nno",
            choices=("yes", "no"),
        )
        == "no"
    )
    # Consecutive verdict markers across newline (empty first line) still match the last marker
    assert (
        vf.parse_judge_choice(
            "Answer:\nVerdict: no",
            choices=("yes", "no"),
        )
        == "no"
    )
    # Markdown bold variants around verdict markers and choices
    assert (
        vf.parse_judge_choice(
            "Answer: yes\n**Verdict**: **no**",
            choices=("yes", "no"),
        )
        == "no"
    )
    # Prose after the final verdict still takes the choice right after the final marker
    assert (
        vf.parse_judge_choice(
            "Verdict: A\nOption A is better than B.",
            choices=("A", "B"),
        )
        == "A"
    )
    # Trailing verdict marker with no valid choice returns None instead of an earlier CoT choice
    assert (
        vf.parse_judge_choice(
            "Answer: The candidate claims yes.\nVerdict: unable to determine",
            choices=("yes", "no"),
        )
        is None
    )
    # Earlier single-line "Final judgment:" must not beat a later multiline "Final judgment:" or "Verdict:"
    assert (
        vf.parse_judge_choice(
            "Final judgment: yes (initial hypothesis)\n"
            "Step 2 fails on closer inspection.\n"
            "Final judgment:\nno",
            choices=("yes", "no"),
        )
        == "no"
    )
    assert (
        vf.parse_judge_choice(
            "Final judgment: yes (initial hypothesis)\n"
            "Step 2 fails on closer inspection.\n"
            "Verdict: no",
            choices=("yes", "no"),
        )
        == "no"
    )
    # Markdown headings before verdict markers (both single-line and multiline)
    assert (
        vf.parse_judge_choice(
            "Answer: The candidate claims yes.\n### Final judgment: no",
            choices=("yes", "no"),
        )
        == "no"
    )
    assert (
        vf.parse_judge_choice(
            "Answer: The candidate claims yes.\n## **Verdict**:\nno",
            choices=("yes", "no"),
        )
        == "no"
    )
