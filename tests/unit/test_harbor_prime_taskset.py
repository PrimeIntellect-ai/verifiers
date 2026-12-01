"""A Harbor taskset downloaded from the Prime Hub with the `prime` CLI."""

import os
import stat

import pytest

pytest.importorskip("harbor")

from verifiers.v1.tasksets.harbor import HarborConfig, HarborTaskset
from verifiers.v1.tasksets.harbor import taskset as harbor

RELEASE = "my-team/my-set@3"

# A stand-in for `prime tasksets pull NAME DESTINATION --plain`: it writes a release the
# way the CLI does (a folder per task under tasks/), and notes each call it gets.
PRIME = """#!/bin/sh
echo "$@" >> "$PRIME_CALLS"
[ -n "$PRIME_FAILS" ] && { echo "no such release" >&2; exit 3; }
for name in group--a b; do
  mkdir -p "$4/tasks/$name/tests"
  echo "Do $name." > "$4/tasks/$name/instruction.md"
  echo "echo 1 > /logs/verifier/reward.txt" > "$4/tasks/$name/tests/test.sh"
  printf 'version = "1.0"\\n[environment]\\ndocker_image = "python:3.11-slim"\\n' \\
    > "$4/tasks/$name/task.toml"
done
echo '{}' > "$4/manifest.json"
"""


@pytest.fixture
def prime(tmp_path, monkeypatch):
    """The `prime` CLI on PATH, and the calls it got."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    script = bin_dir / "prime"
    script.write_text(PRIME.replace("$4", "$4"))
    script.chmod(script.stat().st_mode | stat.S_IXUSR)
    calls = tmp_path / "calls"
    calls.write_text("")
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("PRIME_CALLS", str(calls))
    monkeypatch.setattr(harbor, "CACHE", tmp_path / "cache")
    return lambda: calls.read_text().splitlines()


def test_a_release_is_pulled_once_and_read_from_the_cache(prime, tmp_path):
    config = HarborConfig(prime_taskset=RELEASE)
    tasks = list(HarborTaskset(config))
    root = harbor.cache_dir(config)
    assert root.parent == tmp_path / "cache"
    assert [task.data.task_dir for task in tasks] == [
        str(root / "tasks" / "b"),
        str(root / "tasks" / "group--a"),
    ]
    (call,) = prime()
    assert call.startswith(f"tasksets pull {RELEASE} ") and call.endswith(" --plain")
    # Run again, the cached release is read and the CLI isn't called.
    assert len(list(HarborTaskset(config))) == 2
    assert len(prime()) == 1


def test_another_release_has_a_cache_of_its_own(prime):
    one = harbor.cache_dir(HarborConfig(prime_taskset="my-team/my-set@3"))
    assert one != harbor.cache_dir(HarborConfig(prime_taskset="my-team/my-set@4"))
    assert one != harbor.cache_dir(HarborConfig(prime_taskset="my-team_my/set@3"))


def test_a_pull_that_fails_says_why_and_caches_nothing(prime, monkeypatch):
    monkeypatch.setenv("PRIME_FAILS", "1")
    config = HarborConfig(prime_taskset=RELEASE)
    with pytest.raises(
        RuntimeError, match="(?s)Prime Hub download failed.*no such release"
    ):
        list(HarborTaskset(config))
    assert not harbor.cache_dir(config).exists()


def test_a_missing_cli_says_how_to_install_it(tmp_path, monkeypatch):
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.setattr(harbor, "CACHE", tmp_path / "cache")
    with pytest.raises(RuntimeError, match="uv tool install prime"):
        list(HarborTaskset(HarborConfig(prime_taskset=RELEASE)))


@pytest.mark.parametrize(
    "release",
    ["my-set@3", "my-team/my-set", "my-team/my-set@latest", "my-team/my-set@0"],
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
