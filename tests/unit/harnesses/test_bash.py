"""The bash tool returns when bash exits, even if a background job holds its pipes."""

import asyncio
import os
import resource
import subprocess
import time
import uuid

import pytest

import verifiers.v1 as vf
from verifiers.v1.clients import EvalClientConfig
from verifiers.v1.harnesses.utils.compaction import bound_tool_message
from verifiers.v1.harnesses.utils.core import run_bash
from verifiers.v1.interception import InterceptionServer
from verifiers.v1.runtimes import SubprocessConfig, provision_runtime
from verifiers.v1.runtimes.execution import ExecutionConnection
from verifiers.v1.runtimes.session_client import SessionClient
from verifiers.v1.session import ModelContext, ModelRoute, RolloutSession

NOTE = "[A background process is still running. Later output is omitted.]\n"


@pytest.fixture
def new_length():
    """Sleep lengths unique to the test, to find and stop its processes."""
    made = []

    def make() -> str:
        made.append(f"{300 + uuid.uuid4().int % 10**6 / 10**6:.6f}")
        return made[-1]

    yield make
    for value in made:
        subprocess.run(["pkill", "-f", value], check=False)


@pytest.fixture
def length(new_length):
    return new_length()


def running(pattern: str) -> bool:
    found = subprocess.run(["pgrep", "-f", pattern], capture_output=True, check=False)
    return found.returncode == 0


def gone(pattern: str, within: float = 3) -> bool:
    deadline = time.monotonic() + within
    while running(pattern):
        if time.monotonic() > deadline:
            return False
        time.sleep(0.05)
    return True


@pytest.fixture
async def bridge():
    async with provision_runtime(SubprocessConfig()) as workspace:
        connection = ExecutionConnection(workspace)
        await connection.register_process_worker()
        yield connection
        await connection.aclose()


@pytest.fixture
async def timed(bridge):
    session = RolloutSession(
        ModelRoute(ModelContext(model="unused", client=EvalClientConfig())),
        vf.Trace(
            agent=vf.AgentInfo(config=vf.AgentConfig()),
            task=vf.TraceTask(type="Task", data=vf.TaskData(prompt="x")),
        ),
        execution_bridge=bridge,
    )
    async with InterceptionServer() as server:
        slot = server.register(session)
        async with SessionClient(server.base_url, slot.model_secret) as client:

            async def run(command: str, **options) -> tuple[float, str]:
                start = time.monotonic()
                workdir = str(bridge.runtime.backend.workdir)
                out = await run_bash(client, command, workdir, **options)
                return time.monotonic() - start, out

            yield run
        server.unregister(slot)


@pytest.mark.parametrize(
    "command",
    [
        # bash forks a subshell for the backgrounded && list, which keeps the pipes.
        "cd /tmp && nohup sleep {s} >/dev/null 2>&1 &",
        "sleep {s} &",
        "nohup sleep {s} &",
        "sleep {s} >/dev/null &",
    ],
)
async def test_background_job_does_not_hold_the_call_open(command, length, timed):
    elapsed, out = await timed(command.format(s=length))
    assert 0.5 <= elapsed < 2
    assert out == NOTE
    assert running(f"sleep {length}")


@pytest.mark.parametrize(
    "command, expected",
    [
        ("echo hello > >(sleep 0.2; cat)", "hello\n"),
        ("exec > >(sleep 0.2; cat) 2>&1; echo ok", "ok\n"),
        ("echo now; (sleep 0.2; echo later) &", "now\nlater\n"),
    ],
)
async def test_output_of_processes_bash_does_not_wait_for_is_kept(
    command, expected, timed
):
    elapsed, out = await timed(command)
    assert out == expected
    assert elapsed < 0.5


async def test_output_bounded_with_the_note(length, timed):
    size = 300_000
    _, out = await timed(
        f"head -c {size} /dev/zero | tr '\\0' a; head -c {size} /dev/zero | tr '\\0' b >&2;"
        f" sleep {length} &"
    )
    assert f"[... output truncated from {size} bytes ...]" in out
    assert out.startswith("a") and out.endswith("b" + NOTE)
    message = {"role": "tool", "content": out}
    assert bound_tool_message(message)["content"].endswith("b" + NOTE)


async def test_job_writing_after_the_call_runs_to_completion(tmp_path, timed):
    rc = tmp_path / "rc"
    go = tmp_path / "go"
    try:
        async with asyncio.timeout(3):
            _, out = await timed(
                f"echo fg; (while [ ! -e {go} ]; do sleep .02; done; "
                f"head -c 3000000 /dev/zero; echo $? > {rc}) &"
            )
    finally:
        go.touch()
    assert out == "fg\n" + NOTE
    async with asyncio.timeout(3):
        while not rc.exists() or not rc.read_text():
            await asyncio.sleep(0.02)
    assert rc.read_text() == "0\n"


async def test_timeout_closes_the_pipes(length, timed):
    # `; true` keeps bash from exec'ing the writer.
    ticker = f"import time\nwhile True: print({length}, flush=True); time.sleep(0.05)"
    elapsed, out = await timed(f'python3 -c "{ticker}"; true', timeout=1)
    assert out.endswith("timed out after 1 seconds")
    assert elapsed < 2
    assert gone(length)


async def test_runtime_reaping_the_program_stops_its_jobs(timed, new_length):
    # The subprocess runtime kills the workspace shell's process group on cancel.
    job, in_flight = new_length(), new_length()
    task = asyncio.create_task(timed(f"sleep {job} & sleep {in_flight}; echo done"))
    try:
        for _ in range(100):
            if running(f"^sleep {job}$") and running(f"^sleep {in_flight}$"):
                break
            await asyncio.sleep(0.05)
        assert running(f"^sleep {job}$") and running(f"^sleep {in_flight}$")
    finally:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    assert gone(f"sleep {job}") and gone(f"sleep {in_flight}")


async def test_job_holding_fds_above_1024(length, timed):
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    resource.setrlimit(resource.RLIMIT_NOFILE, (min(4096, hard), hard))
    held = [os.open(os.devnull, os.O_RDONLY) for _ in range(1100)]
    try:
        _, out = await timed(f"echo hi; sleep {length} &")
        assert out == "hi\n" + NOTE
    finally:
        for fd in held:
            os.close(fd)
        resource.setrlimit(resource.RLIMIT_NOFILE, (soft, hard))


async def test_character_cut_at_the_hand_off_is_replaced(length, timed):
    writer = (
        "import os, time; os.write(1, ('\u00e9' * 3000).encode()[:4095]);"
        f" time.sleep({length})"
    )
    _, out = await timed(f'echo start; python3 -c "{writer}" &')
    assert out == "start\n" + "\u00e9" * 2047 + "\ufffd" + NOTE


async def test_wait_still_waits_for_background_jobs(timed):
    elapsed, out = await timed("(sleep 1; echo late) & wait; echo done")
    assert out == "late\ndone\n"
    assert elapsed >= 1


async def test_foreground_output_and_order_are_unchanged(timed):
    elapsed, out = await timed("echo a; echo b >&2; echo c")
    assert out == "a\nc\nb\n"
    assert elapsed < 0.4


async def test_stdin_is_not_a_pipe(timed):
    # rg and similar tools search stdin instead of the directory if it is a pipe.
    _, out = await timed("readlink /proc/self/fd/0")
    assert out == "/dev/null\n"


async def test_script_larger_than_one_argument(timed):
    _, out = await timed(f"x={'a' * 200_000}; echo ${{#x}}; cat; exit 3")
    assert out == "200000\n\n[Command finished with exit code 3]"


async def test_session_end_keeps_services_and_stops_attached_commands(
    bridge, timed, new_length
):
    # The grader can check a service the agent left running.
    service, in_flight = new_length(), new_length()
    await timed(f"nohup sleep {service} >/dev/null 2>&1 &")
    task = asyncio.create_task(timed(f"sleep {in_flight}; echo done"))
    while not running(f"^sleep {in_flight}$"):
        await asyncio.sleep(0.05)
    await bridge.aclose()
    assert gone(f"sleep {in_flight}")
    assert running(f"^sleep {service}$")
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)
