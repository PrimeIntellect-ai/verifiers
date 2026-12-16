"""Unit tests for harness VM OOM protection and cgroup v2 confinement."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

from verifiers.v1.errors import HarnessError
from verifiers.v1.harnesses.null.harness import NullHarness, NullHarnessConfig
from verifiers.v1.runtimes.base import ProgramResult
from verifiers.v1.runtimes.oom import (
    AGENT_CGROUP_NAME,
    AGENT_OOM_SCORE_ADJ,
    DAEMON_OOM_SCORE_ADJ,
    agent_memory_limit_bytes,
    cgroup_oom_killed,
    confined_agent_command,
    read_cgroup_oom_kills,
    set_oom_score_adj,
    setup_agent_cgroup,
)


def test_agent_memory_limit_reserves_headroom_and_handles_small_vms() -> None:
    gib = 1024**3
    mib = 1024**2
    # Standard 4 GiB Prime harness VM (~3.90 GiB reported MemTotal) leaves 1 GiB headroom.
    assert agent_memory_limit_bytes(4 * gib) == 3 * gib
    assert agent_memory_limit_bytes(4089476 * 1024) == 4089476 * 1024 - gib
    # Smaller VMs keep at least half their RAM, never exceeding total memory.
    assert agent_memory_limit_bytes(1 * gib) == 512 * mib
    assert agent_memory_limit_bytes(512 * mib) == 256 * mib
    assert agent_memory_limit_bytes(128 * mib) == 128 * mib
    with pytest.raises(ValueError):
        agent_memory_limit_bytes(0)


def test_set_oom_score_adj_writes_score_and_ignores_errors(tmp_path: Path) -> None:
    target = tmp_path / "oom_score_adj"
    assert set_oom_score_adj(DAEMON_OOM_SCORE_ADJ, proc_path=target) is True
    assert target.read_text() == f"{DAEMON_OOM_SCORE_ADJ}\n"

    missing_parent = tmp_path / "missing" / "oom_score_adj"
    assert set_oom_score_adj(AGENT_OOM_SCORE_ADJ, proc_path=missing_parent) is False


def test_setup_agent_cgroup_configures_limits_and_degrades_cleanly(
    tmp_path: Path,
) -> None:
    root = tmp_path / "cgroup"
    root.mkdir()
    (root / "cgroup.controllers").write_text("cpuset cpu io memory pids\n")
    (root / "cgroup.subtree_control").write_text("")
    meminfo = tmp_path / "meminfo"
    meminfo.write_text("MemTotal:        4089476 kB\nMemFree: 100 kB\n")

    agent = setup_agent_cgroup(cgroup_root=root, meminfo_path=meminfo)
    assert agent == root / AGENT_CGROUP_NAME
    assert (root / "cgroup.subtree_control").read_text() == "+memory\n"
    expected_limit = 4089476 * 1024 - 1024**3
    assert (agent / "memory.max").read_text() == f"{expected_limit}\n"
    assert (agent / "memory.swap.max").read_text() == "0\n"
    assert (agent / "memory.oom.group").read_text() == "1\n"

    # Re-running when memory is already enabled in subtree_control stays idempotent
    # and does not overwrite subtree_control again.
    (root / "cgroup.subtree_control").write_text("cpu memory\n")
    assert setup_agent_cgroup(cgroup_root=root, meminfo_path=meminfo) == agent
    assert (root / "cgroup.subtree_control").read_text() == "cpu memory\n"

    # Missing memory controller degrades cleanly to None.
    no_mem = tmp_path / "no-mem"
    no_mem.mkdir()
    (no_mem / "cgroup.controllers").write_text("cpu pids\n")
    assert setup_agent_cgroup(cgroup_root=no_mem, meminfo_path=meminfo) is None

    # Unreadable / missing cgroup tree degrades cleanly to None.
    assert (
        setup_agent_cgroup(cgroup_root=tmp_path / "missing", meminfo_path=meminfo)
        is None
    )


def test_read_cgroup_oom_kills_and_delta(tmp_path: Path) -> None:
    assert read_cgroup_oom_kills(tmp_path) is None
    assert cgroup_oom_killed(None, cgroup_dir=tmp_path) is False

    events = tmp_path / "memory.events"
    events.write_text("low 0\nhigh 0\nmax 12\noom 0\noom_kill 0\noom_group_kill 0\n")
    before = read_cgroup_oom_kills(tmp_path)
    assert before == 0
    assert cgroup_oom_killed(before, cgroup_dir=tmp_path) is False

    events.write_text("low 0\nhigh 0\nmax 35\noom 1\noom_kill 2\noom_group_kill 1\n")
    assert read_cgroup_oom_kills(tmp_path) == 2
    assert cgroup_oom_killed(before, cgroup_dir=tmp_path) is True


def test_confined_agent_command_writes_cgroup_procs_and_preserves_argv(
    tmp_path: Path,
) -> None:
    cg = tmp_path / "vf-agent"
    cg.mkdir()
    procs = cg / "cgroup.procs"
    procs.write_text("")

    script = "import json, os, sys; print(json.dumps({'pid': os.getpid(), 'argv': sys.argv[1:]}))"
    args = ["a b", "c$d", "--flag='x'"]
    cmd = confined_agent_command(
        [sys.executable, "-c", script, *args],
        cgroup_dir=cg,
        oom_score_adj=AGENT_OOM_SCORE_ADJ,
    )
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    result = json.loads(proc.stdout)
    assert result["argv"] == args
    # `exec` keeps the shell's PID, so the PID written to cgroup.procs matches the child.
    assert procs.read_text().strip() == str(result["pid"])

    # Missing cgroup directory degrades cleanly without failing the command.
    fallback = confined_agent_command(
        [sys.executable, "-c", script, "ok"],
        cgroup_dir=tmp_path / "nonexistent",
    )
    proc2 = subprocess.run(fallback, capture_output=True, text=True, check=True)
    assert json.loads(proc2.stdout)["argv"] == ["ok"]

    with pytest.raises(ValueError):
        confined_agent_command([])


async def test_check_result_reports_harness_cgroup_oom(monkeypatch) -> None:
    import verifiers.v1 as vf
    from verifiers.v1.runtimes import runtime as runtime_mod

    harness = NullHarness(NullHarnessConfig(id="null"))
    trace = vf.Trace(
        agent=vf.AgentInfo(config=vf.AgentConfig()),
        task=vf.TraceTask(type="Task", data=vf.TaskData(idx=0, prompt="x")),
    )
    fake_runtime = AsyncMock()
    fake_runtime.alive.return_value = True

    monkeypatch.setattr(
        runtime_mod,
        "run_control",
        AsyncMock(
            return_value=ProgramResult(
                exit_code=0,
                stdout="low 0\nhigh 0\nmax 10\noom 1\noom_kill 1\noom_group_kill 1\n",
                stderr="",
            )
        ),
    )
    with pytest.raises(HarnessError, match="OOM-killed by harness memory limit"):
        await harness._check_result(
            trace, fake_runtime, ProgramResult(exit_code=137, stdout="", stderr="")
        )

    # Without an OOM event, exit 137 stays a plain exit error.
    monkeypatch.setattr(
        runtime_mod,
        "run_control",
        AsyncMock(
            return_value=ProgramResult(
                exit_code=0,
                stdout="low 0\noom 0\noom_kill 0\n",
                stderr="",
            )
        ),
    )
    with pytest.raises(HarnessError, match=r"exited 137:"):
        await harness._check_result(
            trace, fake_runtime, ProgramResult(exit_code=137, stdout="", stderr="")
        )
