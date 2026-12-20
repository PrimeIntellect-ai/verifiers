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


async def test_bash_serper_key_stays_off_argv_and_disk(monkeypatch):
    from verifiers.v1.harnesses.utils.launch import _SERPER_KEY_BOOTSTRAP_ENV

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

    # Never on argv, never written to any file in runtime, never left in SERPER_API_KEY.
    assert not any(serper_key in arg for argv in runtime.argvs for arg in argv)
    assert not any(serper_key.encode() in content for content in runtime.files.values())

    launch_runs = [
        (argv, env)
        for argv, env in zip(runtime.argvs, runtime.envs, strict=True)
        if argv[:3] == ["python", "-S", "-c"]
    ]
    assert len(launch_runs) == 1
    launch_argv, launch_env = launch_runs[0]
    assert "SERPER_API_KEY" not in launch_env
    assert launch_env[_SERPER_KEY_BOOTSTRAP_ENV] == serper_key
    assert launch_argv[4:7] == [
        _SERPER_KEY_BOOTSTRAP_ENV,
        "python",
        "/scripts/program.py",
    ]
    assert "--search" in launch_argv


async def test_bash_serper_key_delivered_across_resume():
    from verifiers.v1.harnesses.utils.launch import _SERPER_KEY_BOOTSTRAP_ENV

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

    launch_runs = [
        (argv, env)
        for argv, env in zip(runtime.argvs, runtime.envs, strict=True)
        if argv[:3] == ["python", "-S", "-c"]
    ]
    assert len(launch_runs) == 2
    assert all(
        env.get(_SERPER_KEY_BOOTSTRAP_ENV) == serper_key and "SERPER_API_KEY" not in env
        for _, env in launch_runs
    )
    assert not any(serper_key in arg for argv in runtime.argvs for arg in argv)
    assert not any(serper_key.encode() in content for content in runtime.files.values())
