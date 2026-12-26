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

def test_restricted_allows_kv_skill_and_home_cache_blocks_leaks():
    from verifiers.v1.kv.v9 import restricted

    h = "a" * 32
    # Allowed (false-positive cases from Job 1641)
    assert not restricted(f"open('/tmp/vf-rlm-state/{h}/home/skills/kv/SKILL.md').read()")
    assert not restricted(f'bash("cat /tmp/vf-rlm-state/{h}/home/skills/kv/SKILL.md")')
    assert not restricted(f'os.environ["XDG_CACHE_HOME"] = "/tmp/vf-rlm-state/{h}/home/.cache/pip"')
    assert not restricted(f'export HOME_LOCAL=/tmp/vf-rlm-state/{h}/home/.local/bin')

    # Strictly blocked (real leak / traversal / directory-listing cases)
    assert restricted(f'bash("ls /tmp/vf-rlm-state/{h}/home/skills")')
    assert restricted(f'bash("ls /tmp/vf-rlm-state/{h}")')
    assert restricted(f'cat /tmp/vf-rlm-state/{h}/home/.cache/../../messages.jsonl')
    assert restricted(f'cat /tmp/vf-rlm-state/{h}/home/.cache/../foo')
    assert restricted(f'open("/tmp/vf-rlm-state/{h}/messages.jsonl")')
    assert restricted('os.environ["RLM_SESSION_DIR"]')
    assert restricted('cat /logs/verifier/reward.txt')
    assert restricted('cat /r2e_tests/run.sh')
    assert restricted('bash /tests/test.sh')
