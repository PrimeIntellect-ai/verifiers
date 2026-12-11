import pytest

from verifiers.v1.tasksets.openenv.taskset import parse_action


def schema(field: str, field_schema: dict | bool) -> dict:
    return {"properties": {field: field_schema}, "required": [field]}


TEXT = schema("message", {"title": "Message", "type": "string"})


@pytest.mark.parametrize(
    "reply, action_schema, expected",
    [
        # a plain string field takes the reply as written
        ("[7]", TEXT, {"message": "[7]"}),
        ("12345", TEXT, {"message": "12345"}),
        ("true", TEXT, {"message": "true"}),
        ("```\n12345\n```", TEXT, {"message": "12345"}),
        # unchanged
        ("crane", TEXT, {"message": "crane"}),
        ('"crane"', TEXT, {"message": "crane"}),
        ('{"message": "12345"}', TEXT, {"message": "12345"}),
        ("7", schema("n", {"type": "integer"}), {"n": 7}),
        (
            "42",
            schema("delay", {"type": "string", "format": "duration"}),
            {"delay": 42},
        ),
        (
            "1e2",
            schema("amount", {"type": "string", "pattern": "^[0-9.]+$"}),
            {"amount": 100.0},
        ),
        ("12345", schema("value", True), {"value": 12345}),
    ],
)
def test_parse_action(reply: str, action_schema: dict, expected: dict) -> None:
    assert parse_action(reply, action_schema) == expected
