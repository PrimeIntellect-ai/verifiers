"""Prompt text never reaches a process command line. An agent's `pkill -f <word>`
matches every process whose argv holds the word, so a harness that passes the task or
system prompt on argv can be killed by the task it runs. Each harness delivers the
text by file (`runtime.write`) or over its ACP channel instead."""

import json
from types import SimpleNamespace

import pytest

import verifiers.v1 as vf
from verifiers.v1.acp import ACPHarness, ACPHarnessSession
from verifiers.v1.clients import EvalClientConfig, ModelContext
from verifiers.v1.runtimes import ProgramResult
from verifiers.v1.utils.loaders import (
    builtin_harness_ids,
    harness_config_type,
    load_harness,
)

TASK = "VF_SENTINEL_TASK_7f3a"
SYSTEM = "VF_SENTINEL_SYS_7f3a"


class RecordingRuntime:
    """Accepts every command and records each argv and written file."""

    def __init__(self) -> None:
        self.config = SimpleNamespace(type="docker", workdir="/app")
        self.info = SimpleNamespace(type="docker", workdir="/app", id=str(id(self)))
        self.backend = self
        self.type = "docker"
        self.env: dict[str, str] = {}
        self.user = None
        self.argvs: list[list[str]] = []
        self.files: dict[str, bytes] = {}

    temp_path = vf.Runtime.temp_path

    def host_url(self, url: str) -> str:
        return url

    async def run(self, argv, env, *, program=None):
        self.argvs.append(list(argv))
        return ProgramResult(exit_code=0, stdout="/app\n", stderr="")

    async def run_background(self, argv, env, log):
        self.argvs.append(list(argv))

    async def write(self, path: str, data: bytes) -> None:
        self.files[path] = data

    async def read(self, path: str, max_bytes: int | None = None) -> bytes:
        return self.files.get(path, b"")


def make_exec_env(
    runtime: RecordingRuntime,
    *,
    model: str = "openai/test-model",
    data: vf.TaskData | None = None,
    workspace: RecordingRuntime | None = None,
) -> vf.ExecutionEnv:
    data = data or vf.TaskData(idx=0, prompt="task")
    return vf.ExecutionEnv(
        harness=runtime,  # type: ignore[arg-type]
        bridge=vf.ExecutionConnection(workspace or RecordingRuntime()),  # type: ignore[arg-type]
        base_url="http://127.0.0.1:9999",
        secret="secret",
        ctx=ModelContext(model=model, client=EvalClientConfig()),
        trace=vf.Trace(
            agent=vf.AgentInfo(config=vf.AgentConfig()),
            task=vf.TraceTask(type="Task", data=data),
        ),
        data=data,
    )


def test_launch_refuses_the_workspace_as_the_harness():
    runtime = RecordingRuntime()
    with pytest.raises(ValueError, match="requires its own runtime"):
        make_exec_env(runtime, workspace=runtime)


@pytest.mark.parametrize("name", builtin_harness_ids())
async def test_prompt_text_stays_off_argv(name):
    harness = load_harness(harness_config_type(name)(id=name))
    runtime = RecordingRuntime()
    data = vf.TaskData(idx=0, prompt=TASK, system_prompt=SYSTEM)
    session = await harness.session(make_exec_env(runtime, data=data))
    protocol = ""
    if isinstance(harness, ACPHarness):
        assert isinstance(session, ACPHarnessSession)
        prompt = session._prompt(None)
        assert set(prompt) == {"user_contents"}
        protocol = str(prompt["user_contents"])
        await session._start()
        argvs = [*runtime.argvs, session.config.command]
    else:
        await session.turn()
        argvs = runtime.argvs

    # A script the harness writes is exec'd with its contents as argv.
    scripts = [data for data in runtime.files.values() if data.startswith(b"#!")]
    for sentinel in (TASK, SYSTEM):
        assert not any(sentinel in arg for argv in argvs for arg in argv)
        assert not any(sentinel.encode() in script for script in scripts)
        written = any(sentinel.encode() in data for data in runtime.files.values())
        assert written or sentinel in protocol, f"{sentinel} never reached the program"


async def test_claude_ignores_workspace_settings_and_restored_acp_accepts_user_turns():
    runtime = RecordingRuntime()
    env = make_exec_env(runtime)
    harness = load_harness(harness_config_type("claude-code")(id="claude-code"))
    session = await harness.session(env)
    options = session.config.session_meta["claudeCode"]["options"]
    assert options["settingSources"] == ["user"]
    assert json.loads(runtime.files[f"{env.agent_dir}/settings.json"])[
        "disableAllHooks"
    ]
    restored = ACPHarnessSession(harness, env, None)
    assert restored._prompt([vf.UserMessage(content="again")]) == {
        "user_contents": ["again"]
    }
    with pytest.raises(ValueError, match="user messages"):
        restored._prompt([vf.SystemMessage(content="no")])
