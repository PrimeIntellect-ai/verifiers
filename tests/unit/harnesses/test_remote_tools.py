"""NativeRemoteTools execution against a real subprocess runtime."""

import json
import re
from contextlib import asynccontextmanager
from types import SimpleNamespace

import httpx
import pytest

import verifiers.v1 as vf
from verifiers.v1.clients import EvalClientConfig, ModelContext
from verifiers.v1.configs.runtime import DockerConfig
from verifiers.v1.harnesses.bash.harness import (
    SEARCH_PROMPT,
    SERPER_URL,
    BashHarness,
    BashHarnessConfig,
)
from verifiers.v1.harnesses.utils.remote import NativeRemoteTools
from verifiers.v1.runtimes import ProgramResult, SubprocessConfig, provision_runtime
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


async def test_bash_search_requires_key_and_honors_empty_mask(monkeypatch):
    monkeypatch.delenv("SERPER_API_KEY", raising=False)
    async with provision_runtime(SubprocessConfig(), name="test-bash-key") as runtime:
        harness = BashHarness(BashHarnessConfig(search=True))
        with pytest.raises(ValueError, match="SERPER_API_KEY"):
            await harness.remote_tools(runtime, vf.TaskData(idx=0, prompt="hi"))

        # Explicit empty string in harness env masks a non-empty host key.
        monkeypatch.setenv("SERPER_API_KEY", "host-secret")
        masked = BashHarness(BashHarnessConfig(search=True, env={"SERPER_API_KEY": ""}))
        with pytest.raises(ValueError, match="SERPER_API_KEY"):
            await masked.remote_tools(runtime, vf.TaskData(idx=0, prompt="hi"))


async def test_bash_search_runs_on_host_filters_blocklist_and_keeps_key_off_sandbox(
    monkeypatch,
):
    monkeypatch.delenv("SERPER_API_KEY", raising=False)
    requests: list[httpx.Request] = []

    async def respond(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            200,
            json={
                "organic": [
                    {
                        "title": "Blocked Root",
                        "link": "https://blocked.example/page",
                        "snippet": "should be filtered",
                    },
                    {
                        "title": "Blocked Subdomain",
                        "link": "https://sub.blocked.example/page",
                        "snippet": "subdomain should be filtered",
                    },
                    {
                        "title": "Malformed",
                        "link": "not-a-url",
                        "snippet": "skipped",
                    },
                    {
                        "title": "Allowed One",
                        "link": "https://docs.python.org/3/",
                        "snippet": "Python docs",
                    },
                    {
                        "title": "Allowed Two",
                        "link": "https://example.org/info",
                        "snippet": "Extra result",
                    },
                ]
            },
            request=request,
        )

    workspace = SimpleNamespace(
        config=DockerConfig(block=["blocked.example"]),
    )
    harness = BashHarness(
        BashHarnessConfig(
            search=True, env={"SERPER_API_KEY": "secret-serper", "KEEP": "1"}
        )
    )
    tools = await harness.remote_tools(workspace, vf.TaskData(idx=0, prompt="hi"))  # type: ignore[arg-type]
    tools._http = httpx.AsyncClient(transport=httpx.MockTransport(respond))
    try:
        assert "search" in tools.native_tools
        assert "secret-serper" not in repr(tools)
        res = await tools(call("search", {"query": "python docs", "num_results": 1}))
        assert len(requests) == 1
        assert str(requests[0].url) == SERPER_URL
        assert requests[0].headers["x-api-key"] == "secret-serper"
        assert json.loads(requests[0].content) == {"q": "python docs"}
        assert "Allowed One" in str(res.content)
        assert "https://docs.python.org/3/" in str(res.content)
        assert "Blocked" not in str(res.content)
        assert "Malformed" not in str(res.content)
        assert "Allowed Two" not in str(res.content)

        # Non-int / bool num_results fall back cleanly instead of crashing.
        res_bad_num = await tools(
            call("search", {"query": "python docs", "num_results": "ten"})
        )
        assert "Allowed One" in str(res_bad_num.content)
        assert "Allowed Two" in str(res_bad_num.content)
    finally:
        await tools.aclose()

    # Neither setup nor launch leaks SERPER_API_KEY into the harness sandbox env or argv.
    recorded_envs: list[dict[str, str]] = []
    recorded_argvs: list[list[str]] = []
    written_files: dict[str, bytes] = {}

    class FakeRuntime:
        def __init__(self) -> None:
            self.config = SimpleNamespace(type="docker", workdir="/app")
            self.info = SimpleNamespace(type="docker", workdir="/app", id="r1")
            self.env: dict[str, str] = {}
            self.user = None

        temp_path = vf.Runtime.temp_path

        async def prepare_uv_script(self, script, env=None, *, activate=True):
            recorded_envs.append(dict(env or {}))
            return ["python", "/scripts/chat.py"]

        async def write(self, path: str, data: bytes) -> None:
            written_files[path] = data

        async def run(self, argv, env, *, program=None):
            recorded_argvs.append(list(argv))
            recorded_envs.append(dict(env))
            return ProgramResult(exit_code=0, stdout="", stderr="")

    fake_harness_rt = FakeRuntime()
    await harness.setup(fake_harness_rt)  # type: ignore[arg-type]
    exec_env = vf.ExecutionEnv(
        harness=fake_harness_rt,  # type: ignore[arg-type]
        workspace=workspace,  # type: ignore[arg-type]
        bridge=SimpleNamespace(runtime=workspace),  # type: ignore[arg-type]
        gate_url="http://127.0.0.1:1/tool",
    )
    data = vf.TaskData(idx=0, prompt="hi")
    trace = vf.Trace(
        agent=vf.AgentInfo(config=vf.AgentConfig()),
        task=vf.TraceTask(type="Task", data=data),
    )
    ctx = ModelContext(model="openai/test-model", client=EvalClientConfig())
    await harness.launch(ctx, trace, exec_env, "http://127.0.0.1:1/v1", "s", data)

    assert any("--search" in argv for argv in recorded_argvs)
    assert all("secret-serper" not in arg for argv in recorded_argvs for arg in argv)
    assert all("SERPER_API_KEY" not in env for env in recorded_envs)
    assert any(env.get("KEEP") == "1" for env in recorded_envs)
    assert any(SEARCH_PROMPT.encode() in content for content in written_files.values())


async def test_bash_search_disabled_by_default():
    async with provision_runtime(SubprocessConfig(), name="test-bash-nosearch") as rt:
        harness = BashHarness(BashHarnessConfig())
        tools = await harness.remote_tools(rt, vf.TaskData(idx=0, prompt="hi"))
        try:
            assert "search" not in tools.native_tools
            res = await tools(call("search", {"query": "test"}))
            assert "no remote implementation for tool 'search'" in str(res.content)
        finally:
            await tools.aclose()
