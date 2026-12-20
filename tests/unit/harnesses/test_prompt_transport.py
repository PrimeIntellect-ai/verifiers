"""Prompt text never reaches a process command line. An agent's `pkill -f <word>`
matches every process whose argv holds the word, so a harness that passes the task or
system prompt on argv can be killed by the task it runs. Each harness delivers the
text by file (`runtime.write`) or over its ACP channel instead."""

from types import SimpleNamespace

import pytest

import verifiers.v1 as vf
from verifiers.v1.acp import ACPHarness, ACPHarnessSession
from verifiers.v1.clients import EvalClientConfig, ModelContext
from verifiers.v1.harnesses import (
    AntigravityHarness,
    AntigravityHarnessConfig,
    BashHarness,
    BashHarnessConfig,
    BrowserUseHarness,
    BrowserUseHarnessConfig,
    ClaudeCodeHarness,
    ClaudeCodeHarnessConfig,
    CodexHarness,
    CodexHarnessConfig,
    DeepSeekHarness,
    DeepSeekHarnessConfig,
    HermesAgentHarness,
    HermesAgentHarnessConfig,
    KimiCodeHarness,
    KimiCodeHarnessConfig,
    MiniSWEAgentHarness,
    MiniSWEAgentHarnessConfig,
    NullHarness,
    NullHarnessConfig,
    OpenClawHarness,
    OpenClawHarnessConfig,
    OpenCodeHarness,
    OpenCodeHarnessConfig,
    PiHarness,
    PiHarnessConfig,
    PrimeAgentHarness,
    PrimeAgentHarnessConfig,
    RLMHarness,
    RLMHarnessConfig,
    StirrupHarness,
    StirrupHarnessConfig,
)
from verifiers.v1.runtimes import ProgramResult

TASK = "VF_SENTINEL_TASK_7f3a"
SYSTEM = "VF_SENTINEL_SYS_7f3a"

HARNESSES = {
    "antigravity": (AntigravityHarness, AntigravityHarnessConfig),
    "null": (NullHarness, NullHarnessConfig),
    "bash": (BashHarness, BashHarnessConfig),
    "browser_use": (BrowserUseHarness, BrowserUseHarnessConfig),
    "mini_swe_agent": (MiniSWEAgentHarness, MiniSWEAgentHarnessConfig),
    "stirrup": (StirrupHarness, StirrupHarnessConfig),
    "pi": (PiHarness, PiHarnessConfig),
    "prime_agent": (PrimeAgentHarness, PrimeAgentHarnessConfig),
    "claude_code": (ClaudeCodeHarness, ClaudeCodeHarnessConfig),
    "codex": (CodexHarness, CodexHarnessConfig),
    "deepseek": (DeepSeekHarness, DeepSeekHarnessConfig),
    "hermes_agent": (HermesAgentHarness, HermesAgentHarnessConfig),
    "kimi_code": (KimiCodeHarness, KimiCodeHarnessConfig),
    "openclaw": (OpenClawHarness, OpenClawHarnessConfig),
    "opencode": (OpenCodeHarness, OpenCodeHarnessConfig),
    "rlm": (RLMHarness, RLMHarnessConfig),
}


class RecordingRuntime:
    """Accepts every command and records each argv and written file."""

    def __init__(self) -> None:
        self.config = SimpleNamespace(type="docker", workdir="/app")
        self.env: dict[str, str] = {}
        self.user = None
        self.argvs: list[list[str]] = []
        self.envs: list[dict[str, str]] = []
        self.files: dict[str, bytes] = {}

    temp_path = vf.Runtime.temp_path

    def host_url(self, url: str) -> str:
        return url

    async def prepare_uv_script(self, script, env=None, *, activate=True):
        return ["python", "/scripts/program.py"]

    async def run(self, argv, env, *, program=None):
        self.argvs.append(list(argv))
        self.envs.append(dict(env))
        return ProgramResult(exit_code=0, stdout="/app\n", stderr="")

    async def write(self, path: str, data: bytes) -> None:
        self.files[path] = data

    async def read(self, path: str, max_bytes: int | None = None) -> bytes:
        return self.files.get(path, b"")


@pytest.mark.parametrize("name", HARNESSES)
async def test_prompt_text_stays_off_argv(name):
    harness_cls, config_cls = HARNESSES[name]
    harness = harness_cls(config_cls())
    runtime = RecordingRuntime()
    data = vf.TaskData(idx=0, prompt=TASK, system_prompt=SYSTEM)
    trace = vf.Trace(
        agent=vf.AgentInfo(config=vf.AgentConfig()),
        task=vf.TraceTask(type="Task", data=data),
    )
    ctx = ModelContext(model="openai/test-model", client=EvalClientConfig())
    session = await harness.session(
        ctx,
        trace,
        runtime,
        "http://127.0.0.1:1/v1",
        "secret",
        {},
        data,
        tool_interception_url="http://127.0.0.1:1/tool",
    )
    protocol = ""
    if isinstance(harness, ACPHarness):
        assert isinstance(session, ACPHarnessSession)
        config = session.config
        argvs = [*runtime.argvs, config.command]
        protocol = f"{config.prompt} {config.system_prompt} {config.session_meta}"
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


async def test_bash_serper_key_stays_off_argv_and_env(monkeypatch):
    serper_key = "VF_SENTINEL_SERPER_KEY_9b2e"
    monkeypatch.setenv("SERPER_API_KEY", "HOST_SHOULD_NOT_WIN")
    harness = BashHarness(
        BashHarnessConfig(search=True, env={"SERPER_API_KEY": serper_key})
    )
    runtime = RecordingRuntime()
    data = vf.TaskData(idx=0, prompt=TASK, system_prompt=SYSTEM)
    trace = vf.Trace(
        agent=vf.AgentInfo(config=vf.AgentConfig()),
        task=vf.TraceTask(type="Task", data=data),
    )
    ctx = ModelContext(model="openai/test-model", client=EvalClientConfig())

    await harness.launch(
        ctx, trace, runtime, "http://127.0.0.1:1/v1", "secret", {}, data
    )

    # Never on argv or in the launched process environment.
    assert not any(serper_key in arg for argv in runtime.argvs for arg in argv)
    assert not any(
        "SERPER_API_KEY" in env or serper_key in env.values() for env in runtime.envs
    )

    program_argv = next(
        argv for argv in runtime.argvs if argv[:2] == ["python", "/scripts/program.py"]
    )
    key_flags = [arg for arg in program_argv if arg.startswith("--serper-key-file=")]
    assert len(key_flags) == 1
    key_path = key_flags[0].split("=", 1)[1]
    assert runtime.files[key_path] == serper_key.encode()
    assert ["chmod", "600", key_path] in runtime.argvs
    assert ["rm", "-rf", key_path] in runtime.argvs


async def test_bash_serper_key_cleaned_up_on_prepare_failure():
    serper_key = "VF_SENTINEL_SERPER_FAIL_3c1a"
    harness = BashHarness(
        BashHarnessConfig(search=True, env={"SERPER_API_KEY": serper_key})
    )

    class FailingPrepareRuntime(RecordingRuntime):
        async def prepare_uv_script(self, script, env=None, *, activate=True):
            raise RuntimeError("uv prepare failed")

    runtime = FailingPrepareRuntime()
    data = vf.TaskData(idx=0, prompt=TASK)
    trace = vf.Trace(
        agent=vf.AgentInfo(config=vf.AgentConfig()),
        task=vf.TraceTask(type="Task", data=data),
    )
    ctx = ModelContext(model="openai/test-model", client=EvalClientConfig())

    with pytest.raises(RuntimeError, match="uv prepare failed"):
        await harness.launch(
            ctx, trace, runtime, "http://127.0.0.1:1/v1", "secret", {}, data
        )

    key_paths = [
        path
        for path, content in runtime.files.items()
        if content == serper_key.encode()
    ]
    assert len(key_paths) == 1
    assert ["chmod", "600", key_paths[0]] in runtime.argvs
    assert ["rm", "-rf", key_paths[0]] in runtime.argvs


async def test_bash_serper_key_cleaned_up_on_chmod_failure():
    serper_key = "VF_SENTINEL_SERPER_CHMOD_8d4f"
    harness = BashHarness(
        BashHarnessConfig(search=True, env={"SERPER_API_KEY": serper_key})
    )

    class FailingChmodRuntime(RecordingRuntime):
        async def run(self, argv, env, *, program=None):
            self.argvs.append(list(argv))
            self.envs.append(dict(env))
            if argv[:1] == ["chmod"]:
                return ProgramResult(
                    exit_code=1, stdout="", stderr="operation not permitted"
                )
            return ProgramResult(exit_code=0, stdout="", stderr="")

    runtime = FailingChmodRuntime()
    data = vf.TaskData(idx=0, prompt=TASK)
    trace = vf.Trace(
        agent=vf.AgentInfo(config=vf.AgentConfig()),
        task=vf.TraceTask(type="Task", data=data),
    )
    ctx = ModelContext(model="openai/test-model", client=EvalClientConfig())

    with pytest.raises(RuntimeError, match="failed to chmod staged file"):
        await harness.launch(
            ctx, trace, runtime, "http://127.0.0.1:1/v1", "secret", {}, data
        )

    key_paths = [
        path
        for path, content in runtime.files.items()
        if content == serper_key.encode()
    ]
    assert len(key_paths) == 1
    assert ["rm", "-rf", key_paths[0]] in runtime.argvs


async def test_bash_serper_key_restaged_across_resume():
    serper_key = "VF_SENTINEL_SERPER_RESUME_5e2b"
    harness = BashHarness(
        BashHarnessConfig(search=True, env={"SERPER_API_KEY": serper_key})
    )
    runtime = RecordingRuntime()
    data = vf.TaskData(idx=0, prompt=TASK)
    trace = vf.Trace(
        agent=vf.AgentInfo(config=vf.AgentConfig()),
        task=vf.TraceTask(type="Task", data=data),
    )
    ctx = ModelContext(model="openai/test-model", client=EvalClientConfig())

    await harness.launch(
        ctx, trace, runtime, "http://127.0.0.1:1/v1", "secret", {}, data
    )
    await harness.resume(
        ctx,
        trace,
        runtime,
        "http://127.0.0.1:1/v1",
        "secret",
        {},
        data,
        [vf.UserMessage(content="follow up")],
    )

    program_argvs = [
        argv for argv in runtime.argvs if argv[:2] == ["python", "/scripts/program.py"]
    ]
    assert len(program_argvs) == 2
    staged_paths = [
        next(
            arg.split("=", 1)[1] for arg in argv if arg.startswith("--serper-key-file=")
        )
        for argv in program_argvs
    ]
    assert staged_paths[0] != staged_paths[1]
    assert all(runtime.files[path] == serper_key.encode() for path in staged_paths)
    assert not any(serper_key in arg for argv in runtime.argvs for arg in argv)
