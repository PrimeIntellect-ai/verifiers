"""Shared Harbor grading stages a task's hidden tests in the box the agent used, while
programs the agent started may still run there as its user. Staging must keep the tests
out of that user's reach until they run. Each test provisions a real Docker box, stages
the tests as grading does, and checks what the agent's user can reach. They need a
reachable Docker daemon; otherwise they skip."""

import asyncio
import shutil
import subprocess
from collections.abc import AsyncIterator
from functools import cache
from pathlib import Path, PurePosixPath

import pytest

from verifiers.v1.errors import TaskError
from verifiers.v1.runtimes import (
    DockerConfig,
    ProgramResult,
    Runtime,
    provision_runtime,
)
from verifiers.v1.tasksets.harbor import taskset as harbor
from verifiers.v1.tasksets.harbor.taskset import HarborData, HarborTask

AGENT = "nobody"
TEST_SH = "echo 1 > /logs/verifier/reward.txt\n"
STAGED = [".", "./helpers", "./helpers/check.py", "./test.sh"]


@cache
def docker_available() -> bool:
    if shutil.which("docker") is None:
        return False
    return (
        subprocess.run(["docker", "info"], capture_output=True, check=False).returncode
        == 0
    )


# Staging runs shell commands in the task's image: check BusyBox and GNU userlands.
@pytest.fixture(
    params=["python:3.12-alpine", "python:3.11-slim"], ids=["busybox", "gnu"]
)
async def box(request) -> AsyncIterator[Runtime]:
    if not docker_available():
        pytest.skip("needs a reachable Docker daemon")
    async with (
        asyncio.timeout(600),
        provision_runtime(DockerConfig(image=request.param)) as runtime,
    ):
        yield runtime


def harbor_task(tmp_path: Path) -> HarborTask:
    tests = tmp_path / "tests"
    (tests / "helpers").mkdir(parents=True)
    (tests / "test.sh").write_text(TEST_SH)
    (tests / "helpers" / "check.py").write_text("print('ok')\n")
    return HarborTask(HarborData(idx=0, prompt="Do nothing.", task_dir=str(tmp_path)))


async def sh(runtime: Runtime, script: str, *args: str) -> ProgramResult:
    return await runtime.run(["sh", "-c", script, "sh", *args], {})


async def staged_tree(runtime: Runtime) -> list[str]:
    return (await sh(runtime, "cd /tests && find . | sort")).stdout.split()


async def test_the_archive_stays_out_of_the_agent_users_reach(
    box, tmp_path, monkeypatch
):
    agent = box.with_user(AGENT)
    write = box.backend.write
    seen: dict[str, object] = {}

    async def write_then_look(runtime: Runtime, path: str, data: bytes) -> None:
        await write(runtime, path, data)
        # Between this write and the unpack, the agent's programs are still running.
        folder = str(PurePosixPath(path).parent)
        seen["folder"] = folder
        seen["owner and mode"] = (await sh(box, 'stat -c "%u %a" "$1"', folder)).stdout
        seen["agent can list it"] = (await sh(agent, 'ls -- "$1"', folder)).exit_code
        seen["agent can write in it"] = (
            await sh(agent, 'test -w "$1"', folder)
        ).exit_code

    monkeypatch.setattr(box.backend, "write", write_then_look)
    await harbor_task(tmp_path).stage_tests(box)

    assert seen["agent can list it"] != 0, seen
    assert seen["agent can write in it"] != 0, seen
    assert seen["owner and mode"] == "0 700\n", seen
    assert (await sh(box, 'test -e "$1"', str(seen["folder"]))).exit_code != 0, (
        "the archive's folder must be gone once the tests are unpacked"
    )
    assert await staged_tree(box) == STAGED
    assert await box.read("/tests/test.sh") == TEST_SH.encode()


async def test_a_broken_archive_leaves_nothing_behind(box, tmp_path, monkeypatch):
    monkeypatch.setattr(harbor, "make_tar", lambda directory: b"not an archive")
    before = (await sh(box, "ls -A /tmp")).stdout

    with pytest.raises(TaskError, match="staging tests failed"):
        await harbor_task(tmp_path).stage_tests(box)

    assert (await sh(box, "ls -A /tmp")).stdout == before


async def test_tests_arrive_complete_in_a_tests_folder_the_agent_owns(box, tmp_path):
    planted = await sh(
        box,
        "mkdir -p /tests/old && touch /tests/conftest.py /tests/.hidden /tests/old/x"
        ' && chown -R "$1" /tests && chmod 777 /tests',
        AGENT,
    )
    assert planted.exit_code == 0, planted

    await harbor_task(tmp_path).stage_tests(box)

    assert await staged_tree(box) == STAGED


async def test_the_agent_user_cannot_add_to_tests_once_they_are_staged(box, tmp_path):
    planted = await sh(
        box, 'mkdir /tests && chown "$1" /tests && chmod 777 /tests', AGENT
    )
    assert planted.exit_code == 0, planted

    await harbor_task(tmp_path).stage_tests(box)

    added = await sh(box.with_user(AGENT), "test -w /tests")
    assert added.exit_code != 0, "the agent's user can still write to /tests"
