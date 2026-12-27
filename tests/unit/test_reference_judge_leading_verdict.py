import verifiers.v1 as vf
from verifiers.v1.judge import JudgeResponse


def test_reference_judge_keeps_leading_verdict_over_explanation():
    judge = vf.ReferenceJudge()
    correct_reply = (
        "Yes. The response gives 42, which matches the reference; "
        "no other value is stated."
    )
    incorrect_reply = (
        "No. The response gives 41, but the reference is 42. "
        "Yes, if rounded, they'd be close."
    )
    assert judge.parse(JudgeResponse(text=correct_reply)) == 1.0
    assert judge.parse(JudgeResponse(text=incorrect_reply)) == 0.0


def test_parse_judge_choice_keeps_last_set_off_verdict():
    assert vf.parse_judge_choice("No? It gives 42, so yes", choices=("yes", "no")) == (
        "yes"
    )
    assert vf.parse_judge_choice("Yes/no: no", choices=("yes", "no")) == "no"
    assert (
        vf.parse_judge_choice(
            "No-brainer: it matches the reference, so yes.", choices=("yes", "no")
        )
        == "yes"
    )
    assert (
        vf.parse_judge_choice(
            "The response gives 42, matching the reference, so yes.",
            choices=("yes", "no"),
        )
        == "yes"
    )
    assert (
        vf.parse_judge_choice(
            "A. Response A is terse.\nB. Response B is complete.\nSo B.",
            choices=("A", "B", "C"),
        )
        == "B"
    )


def test_parse_judge_choice_keeps_single_character_last_mention():
    assert (
        vf.parse_judge_choice(
            "1. The response gives 41.\n2. The reference is 42.\nScore: 0 (incorrect)",
            choices=("1", "0"),
        )
        == "0"
    )


def test_parse_judge_choice_ignores_prose_negation_without_verdict():
    assert (
        vf.parse_judge_choice(
            "The response gives 42; no other value is stated.", choices=("yes", "no")
        )
        is None
    )
    assert (
        vf.parse_judge_choice(
            "The response gives 42; no discrepancy with the reference.",
            choices=("yes", "no"),
        )
        is None
    )


def test_parse_judge_choice_keeps_marker_precedence_over_leading_label():
    assert (
        vf.parse_judge_choice(
            "Yes. Explanation follows.\nFinal Verdict: no", choices=("yes", "no")
        )
        == "no"
    )
