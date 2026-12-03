"""NativeRemoteTools execution against a real subprocess runtime."""

import json
import re
from contextlib import asynccontextmanager

import pytest

from verifiers.v1.harnesses.utils.remote import NativeRemoteTools
from verifiers.v1.runtimes import SubprocessConfig, provision_runtime
from verifiers.v1.types import ToolCall


@asynccontextmanager
async def make_tools(harness: str, *, disabled_tools: tuple[str, ...] = ()):
    async with provision_runtime(SubprocessConfig(), name=f"test-{harness}") as runtime:
        tools = NativeRemoteTools(
            runtime=runtime, harness=harness, disabled_tools=disabled_tools
        )
        try:
            yield tools
        finally:
            await tools.aclose()


def call(name: str, args: dict, call_id: str = "c1") -> ToolCall:
    return ToolCall(id=call_id, name=name, arguments=json.dumps(args))


@pytest.mark.parametrize(
    ("harness", "tool_name", "expected_snippet"),
    [
        ("bash", "bash", "boom\n"),
        ("claude_code", "Bash", "[Command finished with exit code 7]"),
        ("stirrup", "code_exec", "exit_code: 7\nboom\n"),
    ],
)
async def test_bash_execution_and_exit_code_format_per_harness(
    harness, tool_name, expected_snippet
):
    async with make_tools(harness) as tools:
        ok = await tools(call(tool_name, {"command": "echo hello"}))
        assert ok.content == "hello\n"

        failed = await tools(call(tool_name, {"command": "echo boom; exit 7"}))
        assert isinstance(failed.content, str)
        if harness == "bash":
            assert failed.content == expected_snippet
            assert "exit code" not in failed.content
        else:
            assert expected_snippet in failed.content


async def test_bash_timeout_units_and_noun_per_harness():
    async with make_tools("claude_code") as claude:
        # Claude Code passes milliseconds when `timeout` is explicitly provided.
        msg = await claude(call("Bash", {"command": "sleep 5", "timeout": 150}))
        assert msg.content == "error: command timed out after 0.15 seconds"

    async with make_tools("pi") as pi:
        # Pi passes seconds.
        msg = await pi(call("bash", {"command": "sleep 5", "timeout": 0.15}))
        assert msg.content == "error: command timed out after 0.15 seconds"


async def test_bash_ignores_cwd_and_background_while_other_harnesses_honor_them():
    async with make_tools("bash") as tools:
        await tools.runtime.run(["mkdir", "-p", "sub"], {})
        msg = await tools(
            call(
                "bash",
                {"command": "pwd", "cwd": "sub", "run_in_background": True},
            )
        )
        assert isinstance(msg.content, str)
        assert "task_id:" not in msg.content
        assert not msg.content.strip().endswith("/sub")

    async with make_tools("pi") as tools:
        await tools.runtime.run(["mkdir", "-p", "sub"], {})
        msg = await tools(call("bash", {"command": "pwd", "cwd": "sub"}))
        assert isinstance(msg.content, str)
        assert msg.content.strip().endswith("/sub")


async def test_persistent_shell_keeps_state_and_recovers_after_timeout():
    async with make_tools("deepseek") as tools:
        first = await tools(call("bash", {"command": "export VF_MARK=kept"}))
        assert "[Command finished with exit code 0]" in str(first.content)

        second = await tools(call("bash", {"command": "printf '%s' \"$VF_MARK\""}))
        assert str(second.content).startswith(
            "kept\n[Command finished with exit code 0]"
        )

        timed_out = await tools(call("bash", {"command": "sleep 5", "timeout": 0.15}))
        assert "persistent shell stopped or timed out" in str(timed_out.content)

        fresh = await tools(
            call("bash", {"command": "printf 'val=%s' \"${VF_MARK:-empty}\""})
        )
        assert str(fresh.content).startswith(
            "val=empty\n[Command finished with exit code 0]"
        )


async def test_background_jobs_output_and_stop():
    async with make_tools("claude_code") as tools:
        started = await tools(
            call(
                "Bash",
                {"command": "echo bg-ready; sleep 10", "run_in_background": True},
            )
        )
        match = re.search(r"task_id: ([0-9a-f]+)", str(started.content))
        assert match is not None
        task_id = match.group(1)

        out = await tools(
            call("TaskOutput", {"task_id": task_id, "block": False, "timeout": 1000})
        )
        assert f"task_id: {task_id}" in str(out.content)

        stopped = await tools(call("TaskStop", {"task_id": task_id, "timeout": 5000}))
        assert "status: completed" in str(stopped.content)

        done_bg = await tools(
            call("Bash", {"command": "echo finished-bg", "run_in_background": True})
        )
        done_id = re.search(r"task_id: ([0-9a-f]+)", str(done_bg.content))
        assert done_id is not None
        waited = await tools(
            call(
                "TaskOutput",
                {"task_id": done_id.group(1), "block": True, "timeout": 5000},
            )
        )
        assert "status: completed" in str(waited.content)
        assert "exit_code: 0" in str(waited.content)
        assert "finished-bg" in str(waited.content)


async def test_file_write_read_edit_glob_and_patch():
    async with make_tools("opencode") as tools:
        wrote = await tools(
            call("write", {"path": "dir/hello.txt", "content": "alpha\nbeta\ngamma\n"})
        )
        assert "Wrote" in str(wrote.content)

        read = await tools(
            call("read", {"path": "dir/hello.txt", "offset": 2, "limit": 1})
        )
        assert read.content == "2\tbeta\n"

        edited = await tools(
            call(
                "edit",
                {"path": "dir/hello.txt", "old_string": "beta", "new_string": "BETA"},
            )
        )
        assert edited.content == "Edited dir/hello.txt"

        globbed = await tools(call("glob", {"pattern": "**/*.txt"}))
        assert globbed.content == "dir/hello.txt"

        patch_text = (
            "*** Begin Patch\n"
            "*** Update File: dir/hello.txt\n"
            "@@\n"
            " alpha\n"
            "-BETA\n"
            "+beta-patched\n"
            " gamma\n"
            "*** End Patch"
        )
        patched = await tools(call("patch", {"patchText": patch_text}))
        assert "M dir/hello.txt" in str(patched.content)

        final = await tools(call("read", {"path": "dir/hello.txt"}))
        assert final.content == "1\talpha\n2\tbeta-patched\n3\tgamma\n"


async def test_opencode_disabled_permission_aliases():
    async with make_tools("opencode", disabled_tools=("edit",)) as tools:
        write_res = await tools(call("write", {"path": "a.txt", "content": "x"}))
        patch_res = await tools(
            call("patch", {"patchText": "*** Begin Patch\n*** End Patch"})
        )
        read_res = await tools(call("read", {"path": "missing.txt"}))
        assert "is disabled" in str(write_res.content)
        assert "is disabled" in str(patch_res.content)
        assert "is disabled" not in str(read_res.content)
