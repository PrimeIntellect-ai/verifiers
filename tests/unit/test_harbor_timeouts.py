"""Harbor timeout parsing: agent timeouts are ignored by default, verifier timeouts are kept."""

import pytest

pytest.importorskip("harbor")

from verifiers.v1.tasksets.harbor.taskset import HarborConfig, parse_task


def write_task(
    tmp_path,
    *,
    agent_timeout: float | None = None,
    verifier_timeout: float | None = None,
):
    (tmp_path / "instruction.md").write_text("Do nothing.")
    (tmp_path / "tests").mkdir(exist_ok=True)
    (tmp_path / "tests" / "test.sh").write_text("echo 1 > /logs/verifier/reward.txt\n")
    agent = (
        f"[agent]\ntimeout_sec = {agent_timeout}\n"
        if agent_timeout is not None
        else "[agent]\n"
    )
    verifier = (
        f"[verifier]\ntimeout_sec = {verifier_timeout}\n"
        if verifier_timeout is not None
        else "[verifier]\n"
    )
    (tmp_path / "task.toml").write_text(
        'version = "1.0"\n'
        '[environment]\ndocker_image = "python:3.11-slim"\n' + agent + verifier
    )


def test_default_config_ignores_agent_timeout_but_preserves_verifier_timeout(tmp_path):
    write_task(tmp_path, agent_timeout=5400.0, verifier_timeout=1800.0)
    data = parse_task(tmp_path, 0, HarborConfig())
    assert data.timeout.agent is None
    assert data.timeout.scoring == 1800.0


def test_ignore_timeouts_false_preserves_both_timeouts(tmp_path):
    write_task(tmp_path, agent_timeout=5400.0, verifier_timeout=1800.0)
    data = parse_task(tmp_path, 0, HarborConfig(ignore_timeouts=False))
    assert data.timeout.agent == 5400.0
    assert data.timeout.scoring == 1800.0


def test_timeout_multiplier_scales_verifier_timeout_by_default_and_both_when_enforced(
    tmp_path,
):
    write_task(tmp_path, agent_timeout=5400.0, verifier_timeout=1800.0)
    default_data = parse_task(tmp_path, 0, HarborConfig(timeout_multiplier=2.0))
    assert default_data.timeout.agent is None
    assert default_data.timeout.scoring == 3600.0

    enforced_data = parse_task(
        tmp_path, 0, HarborConfig(ignore_timeouts=False, timeout_multiplier=2.0)
    )
    assert enforced_data.timeout.agent == 10800.0
    assert enforced_data.timeout.scoring == 3600.0


def test_omitted_verifier_timeout_stays_none_instead_of_harbor_schema_default(tmp_path):
    write_task(tmp_path, agent_timeout=5400.0, verifier_timeout=None)
    data = parse_task(tmp_path, 0, HarborConfig())
    assert data.timeout.agent is None
    assert data.timeout.scoring is None
