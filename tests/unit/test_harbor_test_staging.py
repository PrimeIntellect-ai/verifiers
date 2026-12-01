"""Staging a Harbor task's packaged tests leaves `/tests` holding exactly those tests.

In shared grading the agent's box is the grading box, so anything the agent left in
`/tests` (a `conftest.py`, a `pytest.ini`, dotfiles) or `/tmp/tests.tgz` would
otherwise interfere with staging or be loaded by `test.sh`. The staging commands run
for real under `sh`, with `/tests`, `/logs` and `/tmp` mapped into a temporary
directory."""

import asyncio
import os
import re
import shutil

import pytest

from verifiers.v1.errors import TaskError
from verifiers.v1.runtimes.base import ProgramResult
from verifiers.v1.tasksets.harbor.taskset import HarborData, HarborTask

pytestmark = pytest.mark.skipif(
    any(shutil.which(t) is None for t in ("sh", "tar", "chown", "id")),
    reason="needs sh, tar, chown and id",
)

ROOTS = re.compile(r"(?<![\w./-])/(tests|logs|tmp)\b")


class Box:
    """A runtime whose `/tests`, `/logs` and `/tmp` live under `root`."""

    def __init__(self, root, *, supports_user_switching=False):
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)
        self.commands: list[tuple[str | None, list[str]]] = []
        self.backend = type(
            "Backend", (), {"SUPPORTS_USER_SWITCHING": supports_user_switching}
        )()
        self._user: str | None = None

    def local(self, text):
        return ROOTS.sub(lambda m: f"{self.root}/{m.group(1)}", text)

    def with_user(self, user):
        view = Box(
            self.root, supports_user_switching=self.backend.SUPPORTS_USER_SWITCHING
        )
        view.commands = self.commands
        view._user = user
        return view

    async def write(self, path, data):
        target = self.root / path.lstrip("/")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)

    async def run(self, argv, env):
        self.commands.append((self._user, list(argv)))
        process = await asyncio.create_subprocess_exec(
            *(self.local(arg) for arg in argv),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout, stderr = await process.communicate()
        return ProgramResult(process.returncode, stdout.decode(), stderr.decode())


def leave_nothing(root):
    pass


def leave_a_conftest(root):
    tests = root / "tests"
    tests.mkdir(parents=True)
    (tests / "conftest.py").write_text("raise SystemExit\n")
    (tests / ".hidden").write_text("secret\n")
    (tests / "..double").write_text("double\n")
    (tests / "helpers").mkdir()
    outside = root / "outside"
    outside.mkdir(parents=True)
    (outside / "keep.txt").write_text("keep\n")
    (tests / "link_outside").symlink_to(outside, target_is_directory=True)
    (tests / ".dangling").symlink_to(root / "nonexistent")


def leave_a_file(root):
    tests = root / "tests"
    tests.parent.mkdir(parents=True, exist_ok=True)
    tests.write_text("not a directory\n")


def leave_a_symlink(root):
    tests = root / "tests"
    elsewhere = root / "elsewhere"
    elsewhere.mkdir(parents=True)
    (elsewhere / "conftest.py").write_text("raise SystemExit\n")
    tests.symlink_to(elsewhere, target_is_directory=True)


def leave_a_planted_archive_symlink(root):
    tmp = root / "tmp"
    tmp.mkdir(parents=True)
    victim = root / "victim.txt"
    victim.write_text("untouched\n")
    (tmp / "tests.tgz").symlink_to(victim)


def make_task(tmp_path) -> HarborTask:
    task_dir = tmp_path / "task"
    (task_dir / "tests").mkdir(parents=True)
    (task_dir / "tests" / "test.sh").write_text("echo 1 > /logs/verifier/reward.txt\n")
    data = HarborData(idx=0, prompt="Do nothing.", task_dir=str(task_dir))
    assert data.scoring.mode == "shared"
    return HarborTask(data)


@pytest.mark.parametrize(
    "left",
    [
        leave_nothing,
        leave_a_conftest,
        leave_a_file,
        leave_a_symlink,
        leave_a_planted_archive_symlink,
    ],
)
async def test_staged_tests_replace_whatever_was_in_tests(tmp_path, left):
    task = make_task(tmp_path)
    box = Box(tmp_path / "box")
    left(box.root)
    await task.stage_tests(box)
    tests = box.root / "tests"
    assert not tests.is_symlink()
    assert sorted(p.name for p in tests.iterdir()) == ["test.sh"]
    if (box.root / "outside" / "keep.txt").exists():
        assert (box.root / "outside" / "keep.txt").read_text() == "keep\n"
    if (box.root / "victim.txt").exists():
        assert (box.root / "victim.txt").read_text() == "untouched\n"


async def test_stage_tests_chowns_tests_to_staging_user_and_uses_no_gnu_tools(tmp_path):
    task = make_task(tmp_path)
    box = Box(tmp_path / "box", supports_user_switching=True)
    await task.stage_tests(box, wipe=True)

    tests = box.root / "tests"
    assert sorted(p.name for p in tests.iterdir()) == ["test.sh"]

    uid, gid = os.getuid(), os.getgid()
    setup_cmd = next(cmd[-1] for user, cmd in box.commands if user == "root")
    stage_cmd = box.commands[-1][1][-1]
    assert f"chown {uid}:{gid} /tests && chmod u+rwx /tests" in setup_cmd
    assert "rm -rf /tmp/tests.tgz" in setup_cmd
    assert "find " not in setup_cmd
    assert "stat " not in setup_cmd
    assert "rm -rf /tests" not in stage_cmd


@pytest.mark.skipif(
    os.geteuid() == 0, reason="root bypasses directory write permissions"
)
async def test_stage_tests_fails_closed_when_cleanup_cannot_remove_file(tmp_path):
    task = make_task(tmp_path)
    box = Box(tmp_path / "box")
    locked = box.root / "tests" / "locked"
    locked.mkdir(parents=True)
    (locked / "conftest.py").write_text("raise SystemExit\n")
    locked.chmod(0o500)
    try:
        with pytest.raises(TaskError, match="staging tests failed"):
            await task.stage_tests(box)
    finally:
        locked.chmod(0o700)
