"""A Harbor taskset read from a local folder, with nothing downloaded."""

import pytest

pytest.importorskip("harbor")

from verifiers.v1.tasksets.harbor import HarborConfig, HarborTaskset
from verifiers.v1.tasksets.harbor import taskset as harbor

IMAGE = "python:3.11-slim"


def write_task(root, name):
    folder = root / name
    (folder / "tests").mkdir(parents=True)
    (folder / "instruction.md").write_text(f"Do {name}.")
    (folder / "tests" / "test.sh").write_text("echo 1 > /logs/verifier/reward.txt\n")
    (folder / "task.toml").write_text(
        f'version = "1.0"\n[environment]\ndocker_image = "{IMAGE}"\n'
    )
    return folder


@pytest.fixture
def folder(tmp_path, monkeypatch):
    def no_download(config):
        raise AssertionError("a local folder is read in place")

    monkeypatch.setattr(harbor, "dataset_dir", no_download)
    write_task(tmp_path / "set", "b")
    write_task(tmp_path / "set" / "group", "a")
    return tmp_path / "set"


def test_every_task_under_the_folder_is_loaded(folder):
    tasks = list(HarborTaskset(HarborConfig(path=folder)))
    assert [task.data.task_dir for task in tasks] == [
        str(folder / "b"),
        str(folder / "group" / "a"),
    ]
    assert {task.data.image for task in tasks} == {IMAGE}


def test_tasks_are_chosen_by_folder_name(folder):
    tasks = list(HarborTaskset(HarborConfig(path=folder, tasks=["a"])))
    assert [task.data.task_dir for task in tasks] == [str(folder / "group" / "a")]


def test_a_path_that_is_not_a_folder_is_refused(folder):
    with pytest.raises(ValueError, match="is not a folder"):
        list(HarborTaskset(HarborConfig(path=folder / "missing")))


def test_a_folder_with_no_tasks_is_refused(tmp_path):
    with pytest.raises(ValueError, match="no harbor tasks found"):
        list(HarborTaskset(HarborConfig(path=tmp_path)))


@pytest.mark.parametrize(
    "selector",
    [
        {"dataset": "org/name"},
        {"repo": "org/repo"},
        {"registry_path": "registry.json"},
        {"registry_url": "https://example.com/registry.json"},
    ],
)
def test_a_path_is_the_only_source(folder, selector):
    with pytest.raises(ValueError, match="can't be combined"):
        HarborConfig(path=folder, **selector)


def test_a_saved_config_loads_again(folder):
    """A run writes its config with every field, defaults and nulls too."""
    saved = HarborConfig(path=folder).model_dump(mode="json")
    again = HarborConfig.model_validate(saved)
    assert again.path == folder
    assert len(list(HarborTaskset(again))) == 2
