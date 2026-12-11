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


def test_parse_pytest_outcomes_ignores_captured_logs_and_stdout() -> None:
    sep = "-" * 25
    banner = "=" * 25
    output = "\n".join(
        [
            f"{banner} FAILURES {banner}",
            f"{sep} Captured stdout call {sep}",
            "FAILED not_a_test",
            "PASSED tests/test_mod.py::test_fail",
            f"{sep} Captured log call {sep}",
            "ERROR    root:test_mod.py:12 connection refused",
            "ERROR    root:test_mod.py:13 tests/test_fake.py::test_phantom - boom",
            f"{banner} short test summary info {banner}",
            "PASSED tests/test_mod.py::test_ok",
            "FAILED tests/test_mod.py::test_fail - assert False",
            "ERROR tests/test_broken.py - SyntaxError: invalid syntax",
            "SKIPPED [1] tests/test_mod.py:24: not now",
            f"{banner} 1 failed, 1 passed, 1 skipped, 1 error in 0.03s {banner}",
        ]
    )

    assert vf.parse_pytest_outcomes(output) == {
        "tests/test_mod.py::test_ok": "PASSED",
        "tests/test_mod.py::test_fail": "FAILED",
        "tests/test_broken.py": "ERROR",
    }


def test_parse_pytest_outcomes_ignores_log_lines_without_summary_banner() -> None:
    output = (
        "ERROR    my_app.db:db.py:42 connection refused\n"
        "ERROR root:app.py:18 failed to connect\n"
        "ERROR std::runtime_error\n"
        "FAILED to parse config\n"
        "    FAILED tests/test_mod.py::test_indented\n"
        "PASSED tests/test_mod.py::test_ok\n"
        "ERROR tests/test_broken.py"
    )

    assert vf.parse_pytest_outcomes(output) == {
        "tests/test_mod.py::test_ok": "PASSED",
        "tests/test_broken.py": "ERROR",
    }


def test_parse_pytest_outcomes_collects_multiple_summary_sections() -> None:
    banner = "=" * 20
    output = "\n".join(
        [
            "ERROR    root:a.py:1 ignore me",
            f"{banner} short test summary info {banner}",
            "PASSED tests/test_a.py::test_one",
            f"{banner} 1 passed in 0.01s {banner}",
            "ERROR    root:b.py:2 ignore me too",
            f"{banner} short test summary info {banner}",
            "FAILED tests/test_b.py::test_two - assert 1 == 2",
            f"{banner} 1 failed in 0.01s {banner}",
        ]
    )

    assert vf.parse_pytest_outcomes(output) == {
        "tests/test_a.py::test_one": "PASSED",
        "tests/test_b.py::test_two": "FAILED",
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
