"""Harbor staging replaces symlinked or non-directory log paths instead of following them."""

import asyncio
import re
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from verifiers.v1.configs.scoring import ScoringConfig
from verifiers.v1.tasksets.harbor.taskset import HarborData, HarborTask, VerifierConfig


class _ShellRuntime:
    def __init__(self, root, *, supports_user_switching=False):
        self.root = root
        self.backend = SimpleNamespace(SUPPORTS_USER_SWITCHING=supports_user_switching)

    def with_user(self, user):
        return self

    def _rewrite(self, command):
        mapping = {
            "/tmp/tests.tgz": str(self.root / "tests.tgz"),
            "/logs": str(self.root / "logs"),
            "/tests": str(self.root / "tests"),
        }
        return re.sub(
            r"/tmp/tests\.tgz|/logs(?=/|\s|$)|/tests(?=/|\s|$)",
            lambda m: mapping[m.group(0)],
            command,
        )

    async def write(self, path, data):
        target = Path(self._rewrite(path))
        await asyncio.to_thread(target.write_bytes, data)

    async def run(self, argv, env):
        del env
        assert argv[:2] == ["sh", "-c"]
        proc = await asyncio.to_thread(
            subprocess.run,
            ["sh", "-c", self._rewrite(argv[2])],
            capture_output=True,
            text=True,
            check=False,
        )
        return SimpleNamespace(
            exit_code=proc.returncode, stdout=proc.stdout, stderr=proc.stderr
        )


def _task(tmp_path, *, isolated=False):
    task_dir = tmp_path / "task"
    tests_dir = task_dir / "tests"
    tests_dir.mkdir(parents=True, exist_ok=True)
    (tests_dir / "test.sh").write_text("echo 1 > /logs/verifier/reward.txt\n")
    data = HarborData(
        idx=0,
        name="demo",
        prompt="demo",
        task_dir=str(task_dir),
        scoring=ScoringConfig(mode="isolated" if isolated else "shared"),
        verifier=VerifierConfig() if isolated else None,
        verifier_image="example/verifier:latest" if isolated else None,
    )
    return HarborTask(data)


def _stage(tmp_path, *, isolated=False):
    (tmp_path / "tests").mkdir(exist_ok=True)
    if isolated:
        (tmp_path / "tests" / "test.sh").write_text("echo 1\n")
    runtime = _ShellRuntime(tmp_path)
    asyncio.run(_task(tmp_path, isolated=isolated).stage_tests(runtime, wipe=isolated))


@pytest.mark.parametrize("name", ["verifier", "artifacts"])
def test_stage_tests_replaces_symlinked_log_subdir_without_chmodding_target(
    tmp_path, name
):
    victim = tmp_path / "victim"
    victim.mkdir(mode=0o700)
    logs = tmp_path / "logs"
    logs.mkdir()
    link = logs / name
    link.symlink_to(victim)

    _stage(tmp_path, isolated=False)

    assert not link.is_symlink()
    assert link.is_dir()
    assert (victim.stat().st_mode & 0o777) == 0o700


@pytest.mark.parametrize("isolated", [False, True])
def test_stage_tests_replaces_symlinked_logs_parent_without_touching_target(
    tmp_path, isolated
):
    victim = tmp_path / "victim"
    (victim / "verifier").mkdir(parents=True)
    keep = victim / "verifier" / "keep.txt"
    keep.write_text("do not delete")
    victim.chmod(0o700)
    logs = tmp_path / "logs"
    logs.symlink_to(victim)

    _stage(tmp_path, isolated=isolated)

    assert not logs.is_symlink()
    assert (logs / "verifier").is_dir()
    assert (logs / "artifacts").is_dir()
    assert keep.read_text() == "do not delete"
    assert (victim.stat().st_mode & 0o777) == 0o700


@pytest.mark.parametrize("name", ["verifier", "artifacts"])
def test_stage_tests_replaces_broken_symlink_and_regular_file(tmp_path, name):
    logs = tmp_path / "logs"
    logs.mkdir()
    path = logs / name
    path.symlink_to(tmp_path / "does-not-exist")

    _stage(tmp_path, isolated=False)
    assert not path.is_symlink() and path.is_dir()

    path.rmdir()
    path.write_text("not a directory")
    _stage(tmp_path, isolated=False)
    assert path.is_dir()


def test_stage_tests_keeps_existing_artifacts_dir_in_shared_mode(tmp_path):
    artifacts = tmp_path / "logs" / "artifacts"
    artifacts.mkdir(parents=True)
    saved = artifacts / "note.txt"
    saved.write_text("keep")

    _stage(tmp_path, isolated=False)

    assert artifacts.is_dir() and not artifacts.is_symlink()
    assert saved.read_text() == "keep"
