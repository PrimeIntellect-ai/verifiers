"""Unit tests for the `kuhn_poker` action parser."""

import pytest
from kuhn_poker.taskset import parse_action


@pytest.mark.parametrize(
    ("reply", "expected"),
    [
        ("I'll [bet] here.\n\nFinal answer: [bet]", "bet"),
        ("I'll [bet], though [check] would also work.", None),
        ("[call] [bet]", "bet"),
    ],
)
def test_parse_action(reply: str, expected: str | None) -> None:
    assert parse_action(reply, ("check", "bet")) == expected
