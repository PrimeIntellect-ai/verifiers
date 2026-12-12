"""Host reads of a task folder: a link anywhere under it, a hard link, `..` and a FIFO are refused; a missing file
is None; a directory's files are read in path order."""

import os

import pytest

from verifiers.v1.tasksets.harbor import tasktree


@pytest.fixture
def task(tmp_path):
    root = tmp_path / "task"
    (root / "environment" / "site" / "assets").mkdir(parents=True)
    (root / "task.toml").write_text("[metadata]\n")
    (root / "environment" / "site" / "index.html").write_text("<h1>x</h1>")
    (root / "environment" / "site" / "assets" / "a.png").write_bytes(b"PNG")
    (tmp_path / "secret").write_text("host file")
    return root


def test_reads_the_tasks_own_files(task):
    assert tasktree.read(task, "task.toml") == b"[metadata]\n"
    assert tasktree.read(task, "missing.toml") is None
    assert tasktree.read(task.parent / "no-task", "task.toml") is None
    assert tasktree.files(task, "environment/site/") == {
        "environment/site/assets/a.png": b"PNG",
        "environment/site/index.html": b"<h1>x</h1>",
    }
    assert tasktree.files(task, "task.toml") == {"task.toml": b"[metadata]\n"}
    assert tasktree.files(task, "nothing") == {}


def test_nothing_leads_out_of_the_task(task):
    secret = task.parent / "secret"
    (task / "linked.toml").symlink_to(secret)
    (task / "linked-dir").symlink_to(task.parent)
    os.link(secret, task / "hard.toml")
    os.mkfifo(task / "pipe")
    (task / "environment" / "site" / "leak").symlink_to(secret)
    for rel in (
        "linked.toml",
        "linked-dir/secret",
        "hard.toml",
        "../secret",
        "/etc/passwd",
        "pipe",
        "environment",
    ):
        with pytest.raises(ValueError):
            tasktree.read(task, rel)
    with pytest.raises(ValueError):
        tasktree.files(task, "environment/site")
