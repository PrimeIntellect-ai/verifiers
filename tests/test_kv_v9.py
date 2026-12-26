from types import SimpleNamespace

from verifiers.v1.kv.strict import parse
from verifiers.v1.kv.v9 import finalize


def test_finalize_leaves_non_v9_traces_untouched() -> None:
    trace = SimpleNamespace(info={}, rewards={"accuracy": 1.0}, record_reward=None)
    finalize(None, trace)
    assert trace.rewards == {"accuracy": 1.0}


def test_strict_parse_rejects_duplicate_keys_and_extra_answers() -> None:
    assert parse('<answer>{"a": 1}</answer>') == {"a": 1}
    assert parse('{"a": 1, "a": 2}') == {}
    assert parse('<answer>{"a": 1}</answer><answer>{"a": 2}</answer>') == {}
