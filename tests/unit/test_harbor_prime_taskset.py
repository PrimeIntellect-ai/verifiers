"""A Harbor taskset downloaded from the Prime Hub with the `prime-hub` package."""

import sys
import types
from typing import ClassVar

import pytest

pytest.importorskip("harbor")

from verifiers.v1.tasksets.harbor import HarborConfig, HarborTaskset
from verifiers.v1.tasksets.harbor import taskset as harbor

RELEASE = "my-team/my-set@3"


class PrimeHubError(Exception):
    pass


class Report:
    def __init__(self, failed):
        self.failed = failed

    def raise_for_failures(self):
        if self.failed:
            raise PrimeHubError("1 of 2 tasks failed")


class Tasksets:
    """A stand-in for `HubClient().tasksets`: a download writes a release the way the
    package does, a folder per task under tasks/."""

    def __init__(self, hub):
        self.hub = hub

    def download(self, owner, name, destination, *, release):
        self.hub.calls.append((owner, name, release))
        if self.hub.refuses:
            raise PrimeHubError("There is no such release")
        for task in ("group--a", "b"):
            folder = destination / "tasks" / task
            (folder / "tests").mkdir(parents=True)
            (folder / "instruction.md").write_text(f"Do {task}.")
            (folder / "tests" / "test.sh").write_text(
                "echo 1 > /logs/verifier/reward.txt\n"
            )
            (folder / "task.toml").write_text(
                'version = "1.0"\n[environment]\ndocker_image = "python:3.11-slim"\n'
            )
        (destination / "manifest.json").write_text("{}")
        return Report(self.hub.fails)


class Hub:
    calls: ClassVar[list] = []
    refuses = False
    fails = False

    def __init__(self):
        self.tasksets = Tasksets(type(self))

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return None


@pytest.fixture
def hub(tmp_path, monkeypatch):
    """The `prime-hub` package, installed, and the downloads it was asked for."""
    Hub.calls, Hub.refuses, Hub.fails = [], False, False
    package = types.ModuleType("prime_hub")
    package.HubClient, package.PrimeHubError = Hub, PrimeHubError
    monkeypatch.setitem(sys.modules, "prime_hub", package)
    monkeypatch.setattr(harbor, "CACHE", tmp_path / "cache")
    return Hub


def test_a_release_is_downloaded_once_and_read_from_the_cache(hub, tmp_path):
    config = HarborConfig(prime_taskset=RELEASE)
    tasks = list(HarborTaskset(config))
    root = harbor.cache_dir(config)
    assert root.is_relative_to(tmp_path / "cache")
    assert [task.data.task_dir for task in tasks] == [
        str(root / "tasks" / "b"),
        str(root / "tasks" / "group--a"),
    ]
    assert hub.calls == [("my-team", "my-set", 3)]
    # Run again, the cached release is read and nothing is downloaded.
    assert len(list(HarborTaskset(config))) == 2
    assert len(hub.calls) == 1


def test_another_release_has_a_cache_of_its_own(hub):
    one = harbor.cache_dir(HarborConfig(prime_taskset="my-team/my-set@3"))
    assert one != harbor.cache_dir(HarborConfig(prime_taskset="my-team/my-set@4"))
    assert one != harbor.cache_dir(HarborConfig(prime_taskset="my-team_my/set@3"))
    # The same name on Harbor's own hub is another dataset.
    assert one != harbor.cache_dir(HarborConfig(dataset="my-team/my-set@3"))


@pytest.mark.parametrize("how", ["refuses", "fails"])
def test_a_download_that_fails_says_why_and_caches_nothing(hub, how):
    setattr(hub, how, True)
    config = HarborConfig(prime_taskset=RELEASE)
    why = "no such release" if how == "refuses" else "1 of 2 tasks failed"
    with pytest.raises(RuntimeError, match=f"Prime Hub download failed.*{why}"):
        list(HarborTaskset(config))
    assert not harbor.cache_dir(config).exists()


def test_a_missing_package_says_how_to_install_it(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "prime_hub", None)
    monkeypatch.setattr(harbor, "CACHE", tmp_path / "cache")
    with pytest.raises(RuntimeError, match="uv add prime-hub"):
        list(HarborTaskset(HarborConfig(prime_taskset=RELEASE)))


@pytest.mark.parametrize(
    "release",
    [
        "my-set@3",
        "my-team/my-set",
        "my-team/my-set@latest",
        "my-team/my-set@0",
        "my-team/group/my-set@3",
    ],
)
def test_a_release_has_to_be_pinned(release):
    with pytest.raises(ValueError, match="must pin a release"):
        HarborConfig(prime_taskset=release)


@pytest.mark.parametrize(
    "other",
    [
        {"repo": "org/repo"},
        {"dataset": "org/name"},
        {"registry_url": "https://example.com/r.json"},
    ],
)
def test_a_release_is_the_only_source(other):
    with pytest.raises(ValueError, match="can't be combined"):
        HarborConfig(prime_taskset=RELEASE, **other)


def test_a_saved_config_loads_again():
    """A run writes its config with every field, defaults and nulls too."""
    saved = HarborConfig(prime_taskset=RELEASE).model_dump(mode="json")
    assert HarborConfig.model_validate(saved).prime_taskset == RELEASE
