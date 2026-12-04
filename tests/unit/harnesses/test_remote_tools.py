"""NativeRemoteTools execution against a real subprocess runtime."""

import asyncio
import json
import os
import re
import signal
import time
from contextlib import asynccontextmanager

import pytest

from verifiers.v1.errors import SandboxError
from verifiers.v1.harnesses.utils.compaction import (
    TOOL_OUTPUT_MAX_BYTES,
    bound_tool_message,
)
from verifiers.v1.harnesses.utils.remote import NativeRemoteTools
from verifiers.v1.runtimes import SubprocessConfig, provision_runtime
from verifiers.v1.types import ToolCall


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    try:
        with open(f"/proc/{pid}/stat") as f:
            status = f.read().split(")", 1)[1].split()[0]
        return status != "Z"
    except OSError:
        return False


async def _pid_gone(pid: int, *, within: float = 3.0) -> bool:
    deadline = time.monotonic() + within
    while _pid_alive(pid):
        if time.monotonic() > deadline:
            return False
        await asyncio.sleep(0.05)
    return True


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


async def test_bash_background_job_with_closed_pipes_does_not_hang():
    async with make_tools("bash") as tools:
        pid: int | None = None
        try:
            start = time.monotonic()
            res = await tools(
                call(
                    "bash", {"command": "sleep 30 >/dev/null 2>&1 & echo $!; echo done"}
                )
            )
            elapsed = time.monotonic() - start
            lines = str(res.content).splitlines()
            pid = int(lines[0])
            assert lines[1:] == ["done"]
            assert elapsed < 2.0
            assert _pid_alive(pid)
        finally:
            if pid is not None:
                try:
                    os.kill(pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass


async def test_bash_wait_for_background_child_captures_output():
    async with make_tools("bash") as tools:
        start = time.monotonic()
        res = await tools(
            call("bash", {"command": "(sleep 0.25; echo late) & wait; echo done"})
        )
        elapsed = time.monotonic() - start
        assert res.content == "late\ndone\n"
        assert elapsed >= 0.2


async def test_bash_output_truncation_and_persistent_shell_cap():
    async with make_tools("bash") as tools:
        size = TOOL_OUTPUT_MAX_BYTES * 2
        res = await tools(
            call(
                "bash",
                {
                    "command": (
                        f"head -c {size} /dev/zero | tr '\\0' a; "
                        f"head -c {size} /dev/zero | tr '\\0' b >&2"
                    )
                },
            )
        )
        assert isinstance(res.content, str)
        bounded = bound_tool_message({"role": "tool", "content": res.content})
        text = bounded["content"]
        assert "Warning: truncated output" in text
        assert "bytes truncated" in text
        assert text.endswith("b" * 10)
        assert "a" * 10 in text
        assert len(text.encode("utf-8")) < len(res.content.encode("utf-8"))

    async with make_tools("deepseek") as tools:
        # Persistent shell caps its rolling buffer at 1 MiB.
        res = await tools(
            call(
                "bash",
                {"command": "head -c 1200000 /dev/zero | tr '\\0' x; echo TAIL_MARK"},
            )
        )
        text = str(res.content)
        assert text.startswith("[Earlier output truncated]\n")
        assert "TAIL_MARK" in text
        assert "[Command finished with exit code 0]" in text


async def test_timeout_kills_process_tree_and_closes_pipes():
    async with make_tools("pi") as tools:
        # Start a subshell and child writer; timeout must kill the whole group.
        cmd = (
            "sh -c 'echo $$ > child.pid; "
            'python3 -c "import time\nwhile True: print(1, flush=True); time.sleep(0.05)" '
            "'; true"
        )
        start = time.monotonic()
        res = await tools(call("bash", {"command": cmd, "timeout": 0.3}))
        elapsed = time.monotonic() - start
        assert res.content == "error: command timed out after 0.3 seconds"
        assert elapsed < 2.0
        child_pid = int((await tools.runtime.read("child.pid")).decode().strip())
        assert await _pid_gone(child_pid)


async def test_aclose_reaps_background_jobs_and_persistent_shell():
    async with provision_runtime(SubprocessConfig(), name="test-aclose-bg") as runtime:
        tools = NativeRemoteTools(runtime=runtime, harness="claude_code")
        started = await tools(
            call(
                "Bash",
                {
                    "command": "echo $$ > bg.pid; exec sleep 30",
                    "run_in_background": True,
                },
            )
        )
        assert "task_id:" in str(started.content)
        deadline = time.monotonic() + 3.0
        bg_pid: int | None = None
        while time.monotonic() < deadline:
            try:
                raw = (await runtime.read("bg.pid")).decode().strip()
                if raw:
                    bg_pid = int(raw)
                    break
            except (OSError, SandboxError, ValueError):
                pass
            await asyncio.sleep(0.05)
        assert bg_pid is not None and _pid_alive(bg_pid)
        await tools.aclose()
        assert await _pid_gone(bg_pid)

    async with provision_runtime(
        SubprocessConfig(), name="test-aclose-shell"
    ) as runtime:
        tools = NativeRemoteTools(runtime=runtime, harness="deepseek")
        res = await tools(call("bash", {"command": "echo $$"}))
        shell_pid = int(str(res.content).splitlines()[0])
        assert _pid_alive(shell_pid)
        await tools.aclose()
        assert await _pid_gone(shell_pid)


async def test_multibyte_utf8_and_truncated_utf8_decode_cleanly():
    async with make_tools("bash") as tools:
        # Emit >64 KiB of 2-byte UTF-8 characters plus an intentionally split sequence.
        script = (
            "import sys; "
            "data = ('\\u00e9' * 40000).encode('utf-8'); "
            "sys.stdout.buffer.write(data[:65535]); "
            "sys.stdout.buffer.flush()"
        )
        res = await tools(call("bash", {"command": f'python3 -c "{script}"'}))
        text = str(res.content)
        assert text.startswith("\u00e9" * 100)
        assert text.endswith("\ufffd")
        assert len(text) == 32768


def test_read_only_tools_classification():
    from verifiers.v1.harness import RemoteToolHandler
    from verifiers.v1.harnesses.browser_use.harness import _BrowserRemoteTools
    from verifiers.v1.harnesses.openclaw.remote import OpenClawRemoteTools
    from verifiers.v1.harnesses.utils.remote_runtime import _RemoteShellTools

    dummy = object()
    claude = NativeRemoteTools(runtime=dummy, harness="claude_code")  # type: ignore[arg-type]
    assert isinstance(claude, RemoteToolHandler)
    assert claude.read_only_tools == frozenset(
        {"Read", "Glob", "Grep", "TaskOutput", "TaskList"}
    )

    deepseek = NativeRemoteTools(runtime=dummy, harness="deepseek")  # type: ignore[arg-type]
    assert deepseek.read_only_tools == frozenset({"read_image"})
    assert "working_directory" not in deepseek.read_only_tools

    hermes = NativeRemoteTools(runtime=dummy, harness="hermes_agent")  # type: ignore[arg-type]
    assert hermes.read_only_tools == frozenset(
        {"read_file", "search_files", "read_image"}
    )
    assert "todo_read" not in hermes.read_only_tools

    openclaw = OpenClawRemoteTools(runtime=dummy)  # type: ignore[arg-type]
    assert isinstance(openclaw, RemoteToolHandler)
    assert openclaw.read_only_tools == frozenset({"read"})

    shell = _RemoteShellTools(runtime=dummy)  # type: ignore[arg-type]
    assert isinstance(shell, RemoteToolHandler)
    assert shell.read_only_tools == frozenset()

    browser = _BrowserRemoteTools(runtime=dummy, program=["python"], env={})  # type: ignore[arg-type]
    assert isinstance(browser, RemoteToolHandler)
    assert browser.read_only_tools == frozenset()
