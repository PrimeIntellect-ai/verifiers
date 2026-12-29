"""Unit tests for `vf-validate` pre-flight taskset checks."""

from pathlib import Path

import pytest

import verifiers.v1 as vf
from verifiers.v1.cli.validate import _check_unique_task_keys, run_validate
from verifiers.v1.configs.cli.validate import ValidateConfig


class SimpleTask(vf.Task[vf.TaskData]):
    pass


class DuplicateTaskset(vf.Taskset[SimpleTask, vf.TasksetConfig]):
    def load(self):
        return [
            SimpleTask(vf.TaskData(prompt="same question")),
            SimpleTask(vf.TaskData(prompt="different question")),
            SimpleTask(vf.TaskData(prompt="same question")),
        ]


class DistinctIdTaskset(vf.Taskset[SimpleTask, vf.TasksetConfig]):
    def load(self):
        return [
            SimpleTask(vf.TaskData(id="a", prompt="same question")),
            SimpleTask(vf.TaskData(id="b", prompt="same question")),
        ]


def test_unique_task_keys_accepts_distinct_ids() -> None:
    tasks = list(DistinctIdTaskset(vf.TasksetConfig()))
    _check_unique_task_keys(tasks)


def test_unique_task_keys_rejects_duplicate_rows() -> None:
    tasks = list(DuplicateTaskset(vf.TasksetConfig()))
    with pytest.raises(
        ValueError,
        match=r"Task keys must be unique within a taskset.*idx=\[0, 2\].*TaskData\.id",
    ):
        _check_unique_task_keys(tasks)


def test_unique_task_keys_truncates_many_duplicates() -> None:
    class ManyDuplicatesTaskset(vf.Taskset[SimpleTask, vf.TasksetConfig]):
        def load(self):
            return [
                SimpleTask(vf.TaskData(prompt=f"q-{i}"))
                for i in range(7)
                for _ in range(2)
            ]

    tasks = list(ManyDuplicatesTaskset(vf.TasksetConfig()))
    with pytest.raises(ValueError, match=r"\(\+2 more\)"):
        _check_unique_task_keys(tasks)


async def test_run_validate_fails_before_running_checks_on_duplicate_keys(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(
        vf,
        "load_taskset",
        lambda _cfg: DuplicateTaskset(vf.TasksetConfig()),
    )
    config = ValidateConfig(output_dir=tmp_path)
    with pytest.raises(ValueError, match="Task keys must be unique within a taskset"):
        await run_validate(config)
    assert list(tmp_path.iterdir()) == []
