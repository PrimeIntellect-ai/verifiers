import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from verifiers.v1.tasksets.harbor import HarborData, HarborTask, tasktree


@pytest.mark.parametrize("failure", [False, True])
async def test_verifier_hooks_surround_scoring(failure: bool) -> None:
    events = []

    class Task(HarborTask):
        async def prepare_verifier(self, runtime, trace):
            events.append("stage")

        async def finalize_verifier(self, runtime, trace):
            events.append("collect")

        async def read_reward_json(self, runtime):
            events.append("score")
            if failure:
                raise OSError("read failed")
            return {"reward": 0.5, "extra": 1.0}

    task = Task(HarborData())
    runtime = SimpleNamespace(
        env={},
        run=AsyncMock(return_value=SimpleNamespace(exit_code=1, stdout="", stderr="")),
    )
    trace = SimpleNamespace(info={}, record_metrics=Mock())
    if failure:
        with pytest.raises(OSError, match="read failed"):
            await task.run_verifier(runtime, trace)
    else:
        assert await task.run_verifier(runtime, trace) == {"reward": 0.5}
        trace.record_metrics.assert_called_once_with({"extra": 1.0})
    assert events == ["stage", "score", "collect"]
    assert trace.info["scoring_diagnostics"]["harbor"]["exit_code"] == 1


def test_task_files_are_relative_and_sorted(tmp_path: Path) -> None:
    site = tmp_path / "site"
    (site / "assets").mkdir(parents=True)
    (site / "index.html").write_bytes(b"html")
    (site / "assets" / "a.png").write_bytes(b"png")

    assert tasktree.read(tmp_path, "site/index.html") == b"html"
    assert tasktree.read(tmp_path, "missing") is None
    assert tasktree.read(tmp_path / "missing", "task.toml") is None
    assert tasktree.files(tmp_path, "missing") == {}
    assert tasktree.files(tmp_path, "site/index.html") == {"site/index.html": b"html"}
    assert list(tasktree.files(tmp_path, "site/").items()) == [
        ("site/assets/a.png", b"png"),
        ("site/index.html", b"html"),
    ]


def test_task_files_reject_links_and_nonregular_paths(tmp_path: Path) -> None:
    task = tmp_path / "task"
    (task / "site").mkdir(parents=True)
    secret = tmp_path / "secret"
    secret.write_bytes(b"private")
    (task / "site" / "link").symlink_to(secret)
    (task / "dir").symlink_to(tmp_path)
    (task / "hard").hardlink_to(secret)
    os.mkfifo(task / "pipe")

    links = ("site/link", "dir/secret", "hard")
    for path in (*links, "../secret", str(secret), "pipe", "site"):
        with pytest.raises(ValueError):
            tasktree.read(task, path)
    with pytest.raises(ValueError):
        tasktree.files(task, "site")
