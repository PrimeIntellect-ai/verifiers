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


def test_fixed_budget_opt_out_honors_configured_kv_live_limit(monkeypatch):
    from types import SimpleNamespace
    from verifiers.v1.harnesses.rlm.harness import RLMHarness, RLMHarnessConfig
    from verifiers.v1.agent import Agent

    # Fake task whose v9.budget(task) differs from 10240
    class _DummyTask:
        key = "dummy-fixed-budget-check"
        data = SimpleNamespace(name="dummy-fixed-budget-check", skills=[])
        config = SimpleNamespace()
        def toolsets(self, cfg):
            return []

    task = _DummyTask()
    h_fixed = RLMHarness(RLMHarnessConfig(id="rlm", kv_programming=True, kv_live_limit_tokens=10240, kv_use_v9_budget=False))
    ag = object.__new__(Agent)
    ag.harness = h_fixed
    ag.runtime_config = None
    ag.config = SimpleNamespace()
    ag.limits = None
    ag._interception_for = lambda *a, **k: None
    ag.timeout = SimpleNamespace()
    ag._warned_resources = set()
    # Patch downstream pairing/timeout helpers to inspect resolved harness directly
    import verifiers.v1.agent as ag_mod
    monkeypatch.setattr(ag_mod, "resolve_runtime_config", lambda *a, **k: SimpleNamespace(type="prime"))
    monkeypatch.setattr(ag_mod, "runtime_is_local", lambda *a, **k: False)
    monkeypatch.setattr(ag_mod, "validate_pairing", lambda *a, **k: None)
    monkeypatch.setattr(ag_mod, "resolve_rollout_timeouts", lambda *a, **k: SimpleNamespace())
    # Check _rollout_params returns exact 10240 when kv_use_v9_budget=False
    params = ag._rollout_params(task, None, {}, None)
    assert params["harness"].config.kv_live_limit_tokens == 10240
    assert "10,240" in params["harness"].config.append_to_system_prompt

    # Also verify KV_EVAL_FIXED_BUDGET=1 overrides default kv_use_v9_budget=True
    ag.harness = RLMHarness(RLMHarnessConfig(id="rlm", kv_programming=True, kv_live_limit_tokens=20480))
    monkeypatch.setenv("KV_EVAL_FIXED_BUDGET", "1")
    params_env = ag._rollout_params(task, None, {}, None)
    assert params_env["harness"].config.kv_live_limit_tokens == 20480
