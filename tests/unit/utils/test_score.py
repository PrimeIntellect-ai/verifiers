"""Scoring helpers: stdout comparison, pytest outcome parsing, judge-choice parsing, and boxed math verification."""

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


def test_verify_boxed_math_answer_normal_cases() -> None:
    matrix = r"\begin{pmatrix} -1 & 0 \\ 0 & -1 \end{pmatrix}"
    assert vf.verify_boxed_math_answer(r"\boxed{4}", "4") == 1.0
    assert vf.verify_boxed_math_answer(r"\boxed{4}", r"\boxed{4}") == 1.0
    assert vf.verify_boxed_math_answer(r"\boxed{\frac{1}{2}}", "0.5") == 1.0
    assert vf.verify_boxed_math_answer(r"\boxed{\frac{1}{2}}", r"\frac{2}{4}") == 1.0
    assert vf.verify_boxed_math_answer(r"\boxed{0.5}", r"\frac{1}{2}") == 1.0
    assert vf.verify_boxed_math_answer(r"\boxed{8.24 \text{ mph}}", "8.24") == 1.0
    assert vf.verify_boxed_math_answer(r"\boxed{2x + 4}", "2(x + 2)") == 1.0
    assert vf.verify_boxed_math_answer(rf"\boxed{{{matrix}}}", matrix) == 1.0
    assert vf.verify_boxed_math_answer(r"\boxed{5}", "4") == 0.0


def test_verify_boxed_math_answer_rejects_unreadable_latex_fallback() -> None:
    matrix = r"\begin{pmatrix} -1 & 0 \\ 0 & -1 \end{pmatrix}"

    # Regression cases from issue #3616: unreadable LaTeX must not fall back to
    # scraping a bare number out of the box and falsely scoring 1.0.
    assert (
        vf.verify_boxed_math_answer(
            r"\boxed{(a, b) = (7m^2, 7m) \text{ for some positive integer } m}",
            r"(11,1), (49,1), \left(7 k^{2}, 7 k\right) \text{ for any integer } k",
        )
        == 0.0
    )
    assert vf.verify_boxed_math_answer(r"\boxed{-1}", matrix + ".") == 0.0
    # A trailing full stop makes the reference matrix unreadable to latex2sympy;
    # keeping this 0.0 (matching math-verify's LaTeX-only gold guidance) avoids
    # ad-hoc normalization and lets a downstream judge handle it.
    assert vf.verify_boxed_math_answer(rf"\boxed{{{matrix}}}", matrix + ".") == 0.0

    # Unreadable predictions (or references with stray fractions) must not match
    # plain numbers or fractions via bare-number or sub-expression fallback either.
    assert vf.verify_boxed_math_answer(r"\boxed{\{x \mid x > 4\}}", "4") == 0.0
    assert (
        vf.verify_boxed_math_answer(
            r"\boxed{\begin{pmatrix} 0 & 0 \\ 0 & -1 \end{pmatrix}.}", "-1"
        )
        == 0.0
    )
    assert (
        vf.verify_boxed_math_answer(r"\boxed{\{x \mid x > \frac{1}{2}\}}", "0.5") == 0.0
    )
    assert (
        vf.verify_boxed_math_answer(r"\boxed{0.5}", r"\{x \mid x > \frac{1}{2}\}")
        == 0.0
    )
