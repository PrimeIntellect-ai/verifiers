"""Incremental validation results and resuming a partially completed run."""

import json

import verifiers.v1 as vf
from verifiers.v1.cli import validate
from verifiers.v1.configs.cli.validate import ValidateConfig


def test_combined_summary_counts_each_check():
    rows = [
        {"reason": "valid", "gold": {"reason": "valid"}, "noop": {"reason": "valid"}},
        {
            "reason": "timeout",
            "gold": {"reason": "timeout"},
            "noop": {"reason": "invalid"},
        },
        {
            "reason": "unchecked",
            "gold": {"reason": "unchecked"},
            "noop": {"reason": "valid"},
        },
    ]
    summary = validate.summarize(rows, 4, "all")
    assert summary["recorded"] == 3
    assert summary["terminal"] == 2
    assert summary["owed"] == 2
    assert summary["valid_rate"] == 0.333333
    assert summary["checks"]["gold"]["timeout"] == 1
    assert summary["checks"]["noop"]["valid"] == 2
    assert summary["checks"]["noop"]["missing"] == 1


async def test_resume_keeps_one_result_per_occurrence(tmp_path, monkeypatch):
    class RepeatedTask(vf.Task):
        @property
        def hash(self):
            return self.key

    class RepeatedTasks(vf.Taskset):
        def load(self):
            for prompt in ("same", "other", "same"):
                yield RepeatedTask(vf.TaskData(prompt=prompt))

    tasks = RepeatedTasks(vf.TasksetConfig())
    monkeypatch.setattr(vf, "load_taskset", lambda config: tasks)
    config = ValidateConfig(
        output_dir=tmp_path, only_setup=True, runtime={"type": "subprocess"}
    )
    out = validate.output_path(config)
    out.mkdir()
    repeated = next(iter(tasks)).hash
    saved = {"mode": "setup", "task_key": repeated, "reason": "valid", "valid": True}
    validate.append_result(out, saved)
    validate.append_result(out, {**saved, "reason": "error", "valid": False})
    config.resume = True
    seen = []

    async def check(task, config):
        seen.append(task.data.idx)
        return {
            "mode": "setup",
            "index": task.data.idx,
            "reason": "invalid",
            "valid": False,
            "elapsed": 0.1,
            "error": None,
        }

    monkeypatch.setattr(validate, "_validate_task", check)
    snapshots = []
    write = validate.write_summary

    def capture(path, summary):
        write(path, summary)
        snapshots.append(json.loads((path / validate.SUMMARY_FILE).read_text()))

    monkeypatch.setattr(validate, "write_summary", capture)
    rows = await validate.run_validate(config)
    assert sorted(seen) == [0, 1]
    assert [row["task_position"] for row in rows] == [0, 1, 2]
    assert rows[2] == {**saved, "task_position": 2}
    assert [summary["owed"] for summary in snapshots] == [2, 1, 0]
    assert snapshots[-1]["valid_rate"] == 0.333333
    assert "checks" not in snapshots[-1]
    resumed = await validate.run_validate(config)
    assert [row["task_position"] for row in resumed] == [0, 1, 2]
    assert snapshots[-1] == snapshots[-2]
    assert len(seen) == 2
