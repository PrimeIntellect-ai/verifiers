"""Wire arguments (base URL, API key, model) reach standalone chat programs via a staged
file rather than argv or process env, so an agent's `pkill -f api` or `pkill -f <model>`
cannot kill its own chat program and secrets stay off `/proc/<pid>/cmdline`."""

import json
from types import SimpleNamespace

import pytest

import verifiers.v1 as vf
from verifiers.v1.clients import EvalClientConfig, ModelContext
from verifiers.v1.errors import HarnessError
from verifiers.v1.harnesses import (
    BashHarness,
    BashHarnessConfig,
    BrowserUseHarness,
    BrowserUseHarnessConfig,
    NullHarness,
    NullHarnessConfig,
)
from verifiers.v1.harnesses.browser_use.harness import (
    PROGRAM_SOURCE as BROWSER_PROGRAM_SOURCE,
)
from verifiers.v1.harnesses.utils.launch import CHAT_PROGRAM_SOURCE
from verifiers.v1.runtimes import ProgramResult

CHAT_HARNESSES = {
    "bash": (BashHarness, BashHarnessConfig),
    "null": (NullHarness, NullHarnessConfig),
    "browser_use": (BrowserUseHarness, BrowserUseHarnessConfig),
}

ENDPOINT = "http://127.0.0.1:4242/api/v1"
SECRET = "sk-secret-sentinel-9f2c"
MODEL = "qwen3-9b-sentinel-model"


def _load_program(source: str, filename: str) -> dict:
    namespace = {"__name__": filename.removesuffix(".py")}
    exec(  # noqa: S102 - bundled chat program from this repo
        compile(source, filename, "exec"), namespace
    )
    return namespace


CORE_PROGRAM = _load_program(CHAT_PROGRAM_SOURCE, "chat_program.py")
BROWSER_PROGRAM = _load_program(BROWSER_PROGRAM_SOURCE, "browser_program.py")


class RecordingRuntime:
    """Records argv, env, written files, and cleanup commands."""

    def __init__(self, *, fail_run: bool = False) -> None:
        self.config = SimpleNamespace(type="docker", workdir="/app")
        self.env: dict[str, str] = {}
        self.user = None
        self.fail_run = fail_run
        self.argvs: list[list[str]] = []
        self.envs: list[dict[str, str]] = []
        self.files: dict[str, bytes] = {}
        self.removed_cmds: list[list[str]] = []

    temp_path = vf.Runtime.temp_path

    def host_url(self, url: str) -> str:
        return url

    async def prepare_uv_script(self, script, env=None, *, activate=True):
        return ["python", "/scripts/program.py"]

    async def run(self, argv, env, *, program=None):
        argv_list = list(argv)
        if argv_list[:2] == ["rm", "-rf"]:
            self.removed_cmds.append(argv_list)
            return ProgramResult(exit_code=0, stdout="", stderr="")
        self.argvs.append(argv_list)
        self.envs.append(dict(env))
        if self.fail_run:
            raise RuntimeError("simulated runtime failure")
        return ProgramResult(exit_code=0, stdout="", stderr="")

    async def write(self, path: str, data: bytes) -> None:
        self.files[path] = data

    async def read(self, path: str, max_bytes: int | None = None) -> bytes:
        return self.files.get(path, b"")


@pytest.mark.parametrize("name", CHAT_HARNESSES)
async def test_chat_wire_arguments_stay_off_argv_and_env(name):
    harness_cls, config_cls = CHAT_HARNESSES[name]
    harness = harness_cls(config_cls())
    runtime = RecordingRuntime()
    data = vf.TaskData(idx=0, prompt="Say hi.", system_prompt="Be concise.")
    trace = vf.Trace(
        agent=vf.AgentInfo(config=vf.AgentConfig()),
        task=vf.TraceTask(type="Task", data=data),
    )
    ctx = ModelContext(model=MODEL, client=EvalClientConfig())
    session = await harness.session(ctx, trace, runtime, ENDPOINT, SECRET, {}, data)
    await session.turn()

    assert len(runtime.argvs) == 1
    argv = runtime.argvs[0]
    env = runtime.envs[0]

    # Neither the flag names nor values match `pkill -f api` / `pkill -f <model>` or leak secrets.
    for forbidden in (
        "--base-url",
        "--api-key",
        "--model",
        "api",
        ENDPOINT,
        SECRET,
        MODEL,
    ):
        assert not any(forbidden in arg for arg in argv), (
            f"{forbidden!r} leaked onto argv: {argv}"
        )
    for secret_val in (ENDPOINT, SECRET, MODEL):
        assert secret_val not in env.values()

    wire_flags = [arg for arg in argv if arg.startswith("--wire-file=")]
    assert len(wire_flags) == 1
    wire_path = wire_flags[0].split("=", 1)[1]
    assert wire_path in runtime.files
    assert json.loads(runtime.files[wire_path]) == {
        "base_url": ENDPOINT,
        "api_key": SECRET,
        "model": MODEL,
    }
    # Teardown backstop removes the staged wire file after launch completes.
    assert any(wire_path in cmd for cmd in runtime.removed_cmds)


async def test_wire_file_is_cleaned_up_when_runtime_run_fails():
    harness = BashHarness(BashHarnessConfig())
    runtime = RecordingRuntime(fail_run=True)
    data = vf.TaskData(idx=0, prompt="Say hi.")
    trace = vf.Trace(
        agent=vf.AgentInfo(config=vf.AgentConfig()),
        task=vf.TraceTask(type="Task", data=data),
    )
    ctx = ModelContext(model=MODEL, client=EvalClientConfig())
    session = await harness.session(ctx, trace, runtime, ENDPOINT, SECRET, {}, data)
    with pytest.raises(HarnessError, match="simulated runtime failure"):
        await session.turn()

    wire_paths = [p for p in runtime.files if "wire-" in p]
    assert len(wire_paths) == 1
    assert any(wire_paths[0] in cmd for cmd in runtime.removed_cmds)


@pytest.mark.parametrize(
    ("program", "required_extra"),
    [
        (CORE_PROGRAM, []),
        (BROWSER_PROGRAM, ["--state-dir=/tmp/state"]),
    ],
)
def test_chat_program_reads_and_unlinks_wire_file(tmp_path, program, required_extra):
    wire_file = tmp_path / "wire-test.json"
    wire_file.write_text(
        json.dumps({"base_url": ENDPOINT, "api_key": SECRET, "model": MODEL})
    )

    args = program["parse_args"]([f"--wire-file={wire_file}", *required_extra])
    # parse_args must not delete the file prematurely.
    assert wire_file.exists()

    program["resolve_wire"](args)
    assert not wire_file.exists()
    assert (args.base_url, args.api_key, args.model) == (ENDPOINT, SECRET, MODEL)


@pytest.mark.parametrize(
    ("program", "required_extra"),
    [
        (CORE_PROGRAM, []),
        (BROWSER_PROGRAM, ["--state-dir=/tmp/state"]),
    ],
)
def test_chat_program_legacy_cli_flags_still_work_and_missing_args_fail(
    tmp_path, program, required_extra
):
    args = program["parse_args"](
        [
            f"--base-url={ENDPOINT}",
            f"--api-key={SECRET}",
            f"--model={MODEL}",
            *required_extra,
        ]
    )
    program["resolve_wire"](args)
    assert (args.base_url, args.api_key, args.model) == (ENDPOINT, SECRET, MODEL)

    with pytest.raises(SystemExit) as exc:
        program["parse_args"](required_extra)
    assert exc.value.code == 2

    bad_wire = tmp_path / "bad-wire.json"
    bad_wire.write_text(json.dumps({"base_url": ENDPOINT, "api_key": ""}))
    bad_args = program["parse_args"]([f"--wire-file={bad_wire}", *required_extra])
    with pytest.raises(ValueError, match="missing required wire fields"):
        program["resolve_wire"](bad_args)
    # File is still deleted even on validation failure.
    assert not bad_wire.exists()

    non_dict = tmp_path / "non-dict.json"
    non_dict.write_text(json.dumps(["not", "a", "dict"]))
    non_dict_args = program["parse_args"]([f"--wire-file={non_dict}", *required_extra])
    with pytest.raises(ValueError, match="JSON object"):
        program["resolve_wire"](non_dict_args)
    assert not non_dict.exists()

    non_str = tmp_path / "non-str.json"
    non_str.write_text(
        json.dumps({"base_url": ENDPOINT, "api_key": 123, "model": MODEL})
    )
    non_str_args = program["parse_args"]([f"--wire-file={non_str}", *required_extra])
    with pytest.raises(ValueError, match="must be a string"):
        program["resolve_wire"](non_str_args)
    assert not non_str.exists()
