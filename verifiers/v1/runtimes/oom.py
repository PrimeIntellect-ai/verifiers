"""Linux OOM-killer protection and cgroup v2 memory confinement for harness VMs.

Inside a dedicated Prime harness VM, framework daemons (`HarnessSessionServer`,
the workspace FUSE subprocess, and the ACP runner) must outlive a runaway agent
process (for example, a native file tool reading a huge workspace file over
FUSE). We combine two kernel mechanisms, each best-effort so non-Linux hosts
and unprivileged runtimes degrade cleanly to a no-op:

1. `oom_score_adj`: negative (`-500`) on framework daemons so the kernel spares
   them during VM-wide memory pressure, and positive (`+500`) on the agent tree.
2. Cgroup v2 (`vf-agent`): caps the agent process tree's `memory.max` below VM
   RAM (leaving headroom for the kernel, `sandboxd`, `HarnessSessionServer`,
   and FUSE) with `memory.oom.group = 1` so an agent OOM kills the agent tree
   without starving or killing the session daemon.
"""

from __future__ import annotations

import contextlib
import os
import re
import sys
from pathlib import Path

DAEMON_OOM_SCORE_ADJ = -500
AGENT_OOM_SCORE_ADJ = 500

CGROUP_ROOT = Path("/sys/fs/cgroup")
AGENT_CGROUP_NAME = "vf-agent"
AGENT_CGROUP = CGROUP_ROOT / AGENT_CGROUP_NAME

# Reserve 1 GiB for kernel, sandboxd, HarnessSessionServer, and FUSE, while
# never squeezing tiny VMs below half their RAM or 256 MiB.
_SYSTEM_HEADROOM_BYTES = 1024 * 1024 * 1024
_MIN_AGENT_MEMORY_BYTES = 256 * 1024 * 1024

_CONFINED_SH = (
    'printf "%s\\n" "$$" > "$1/cgroup.procs" 2>/dev/null || true; '
    'printf "%s\\n" "$2" > /proc/self/oom_score_adj 2>/dev/null || true; '
    'shift 2; exec "$@"'
)


def set_oom_score_adj(score: int, *, proc_path: Path | None = None) -> bool:
    """Adjust the current process's Linux OOM-killer priority. Returns True on success."""
    if proc_path is None:
        if sys.platform != "linux":
            return False
        proc_path = Path("/proc/self/oom_score_adj")
    with contextlib.suppress(OSError):
        proc_path.write_text(f"{score}\n")
        return True
    return False


def _kernel_counter(path: Path, pattern: str) -> int | None:
    with contextlib.suppress(OSError):
        for line in path.read_text().splitlines():
            if match := re.match(pattern, line):
                return int(match[1])
    return None


def agent_memory_limit_bytes(mem_total_bytes: int) -> int:
    """Compute the agent cgroup's `memory.max` from total VM memory."""
    if mem_total_bytes <= 0:
        raise ValueError(f"invalid total memory: {mem_total_bytes}")
    headroom = min(_SYSTEM_HEADROOM_BYTES, mem_total_bytes // 2)
    floor = min(_MIN_AGENT_MEMORY_BYTES, mem_total_bytes)
    return max(floor, mem_total_bytes - headroom)


def setup_agent_cgroup(
    *,
    cgroup_root: Path = CGROUP_ROOT,
    meminfo_path: Path = Path("/proc/meminfo"),
    limit_bytes: int | None = None,
) -> Path | None:
    """Create and configure the `vf-agent` cgroup v2 with `memory.max` and `memory.oom.group=1`.

    Returns the cgroup directory on success, or `None` when cgroup v2 memory
    delegation is unavailable (non-Linux, unprivileged container, etc.).
    """
    if cgroup_root == CGROUP_ROOT and sys.platform != "linux":
        return None
    if limit_bytes is None:
        mem_kib = _kernel_counter(meminfo_path, r"MemTotal:\s+(\d+)(?:\s|$)")
        if mem_kib is None:
            return None
        limit_bytes = agent_memory_limit_bytes(mem_kib * 1024)
    try:
        controllers = (cgroup_root / "cgroup.controllers").read_text().split()
        if "memory" not in controllers:
            return None
        subtree = cgroup_root / "cgroup.subtree_control"
        if "memory" not in subtree.read_text().split():
            subtree.write_text("+memory\n")
        agent = cgroup_root / AGENT_CGROUP_NAME
        agent.mkdir(exist_ok=True)
        (agent / "memory.max").write_text(f"{limit_bytes}\n")
        for setting, value in (("memory.swap.max", 0), ("memory.oom.group", 1)):
            with contextlib.suppress(OSError):
                (agent / setting).write_text(f"{value}\n")
        return agent
    except OSError:
        return None


def read_cgroup_oom_kills(cgroup_dir: Path = AGENT_CGROUP) -> int | None:
    """Read `oom_kill` from a cgroup v2 `memory.events` file, or `None` if unavailable."""
    return _kernel_counter(cgroup_dir / "memory.events", r"oom_kill \s*(\d+)\s*$")


def cgroup_oom_killed(before: int | None, *, cgroup_dir: Path = AGENT_CGROUP) -> bool:
    """Whether `oom_kill` in `cgroup_dir` increased since `before`."""
    if before is None:
        return False
    after = read_cgroup_oom_kills(cgroup_dir)
    return after is not None and after > before


def confined_agent_command(
    argv: list[str],
    *,
    cgroup_dir: Path = AGENT_CGROUP,
    oom_score_adj: int = AGENT_OOM_SCORE_ADJ,
) -> list[str]:
    """Wrap an agent command so it enters `vf-agent` and raises its `oom_score_adj` before exec.

    Because the wrapper `exec`s the target command, the agent keeps the same PID
    (preserving signal delivery and parent wait semantics) and degrades to a
    plain `exec` whenever the cgroup or `/proc` entry is absent or unwritable.
    """
    if not argv:
        raise ValueError("confined_agent_command requires a non-empty command")
    wrapper = ["sh", "-c", _CONFINED_SH, AGENT_CGROUP_NAME]
    return [*wrapper, os.fspath(cgroup_dir), str(oom_score_adj), *argv]


__all__ = [
    "AGENT_CGROUP",
    "AGENT_CGROUP_NAME",
    "AGENT_OOM_SCORE_ADJ",
    "CGROUP_ROOT",
    "DAEMON_OOM_SCORE_ADJ",
    "agent_memory_limit_bytes",
    "cgroup_oom_killed",
    "confined_agent_command",
    "read_cgroup_oom_kills",
    "set_oom_score_adj",
    "setup_agent_cgroup",
]
