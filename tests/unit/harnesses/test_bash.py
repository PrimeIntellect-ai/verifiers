"""The bash tool returns when bash exits, even if a background job holds its pipes."""

import asyncio
import contextlib
import json
import os
import resource
import signal
import subprocess
import time
import uuid

import pytest

import verifiers.v1 as vf
from verifiers.v1.clients import EvalClientConfig
from verifiers.v1.dialects import chat_stream
from verifiers.v1.harness import ExecutionEnv
from verifiers.v1.harnesses.utils import compaction, core, mcp
from verifiers.v1.harnesses.utils.compaction import bound_tool_message
from verifiers.v1.harnesses.utils.launch import stage_supervisor
from verifiers.v1.interception import InterceptionServer
from verifiers.v1.runtimes import SubprocessConfig, provision_runtime, session_client
from verifiers.v1.runtimes.execution import ExecutionConnection
from verifiers.v1.runtimes.runtime import python_program, stage_program
from verifiers.v1.session import ModelContext, ModelRoute, RolloutSession

NOTE = "[A background process is still running. Later output is omitted.]\n"

_RUNNER = """
import asyncio, json, os, sys
from pathlib import Path
from verifiers.v1.harnesses.utils.core import run_bash

async def handle(reader, writer):
    req = json.loads(await reader.readline())
    task = asyncio.create_task(
        run_bash(req["command"], req["workdir"], **req["options"])
    )
    disconnect = asyncio.create_task(reader.read(1))
    done, _ = await asyncio.wait(
        {task, disconnect}, return_when=asyncio.FIRST_COMPLETED
    )
    if task not in done:
        task.cancel()
        try:
            await task
        finally:
            writer.close()
        return
    disconnect.cancel()
    try:
        payload = {"ok": True, "out": task.result()}
    except Exception as exc:
        payload = {"ok": False, "err": f"{type(exc).__name__}: {exc}"}
    writer.write(json.dumps(payload).encode() + b"\\n")
    await writer.drain()
    writer.close()

async def main():
    cfg = json.loads(Path(sys.argv[1]).read_bytes())
    server = await asyncio.start_unix_server(
        handle, cfg["sock"], limit=10 * 1024 * 1024
    )
    sys.stdout.buffer.write(b"1")
    sys.stdout.buffer.flush()
    async with server:
        await server.serve_forever()

if __name__ == "__main__":
    asyncio.run(main())
"""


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
        await connection.enable()
        yield connection
        await connection.aclose()


@pytest.fixture
async def timed(bridge, tmp_path):
    ctx = ModelContext(model="unused", client=EvalClientConfig())
    trace = vf.Trace(
        agent=vf.AgentInfo(config=vf.AgentConfig()),
        task=vf.TraceTask(type="Task", data=vf.TaskData(prompt="x")),
    )
    session = RolloutSession(ModelRoute(ctx), trace, execution_bridge=bridge)
    runner_src = tmp_path / "bash_runner.py"
    runner_src.write_text(_RUNNER)
    sock_path = str(tmp_path / "runner.sock")
    program = python_program(
        runner_src, core, compaction, mcp, session_client, vf.errors, chat_stream
    )
    async with (
        provision_runtime(SubprocessConfig()) as harness,
        InterceptionServer() as server,
    ):
        slot = server.register(session)
        env = ExecutionEnv(
            harness=harness,
            bridge=bridge,
            ctx=ctx,
            trace=trace,
            data=trace.task.data,
            base_url=f"http://127.0.0.1:{server.port}",
            secret=slot.model_secret,
        )
        os.makedirs(env.agent_dir, exist_ok=True)
        script = await stage_program(
            harness, program, {"sock": sock_path}, prefix=f"{env.agent_dir}/runner"
        )
        supervised = await stage_supervisor(env, script)
        daemon = await asyncio.create_subprocess_exec(
            *supervised,
            stdout=asyncio.subprocess.PIPE,
        )
        assert daemon.stdout is not None
        assert await daemon.stdout.read(1) == b"1"

        async def run(command: str, **options) -> tuple[float, str]:
            start = time.monotonic()
            workdir = str(bridge.runtime.backend.workdir)
            reader, writer = await asyncio.open_unix_connection(
                sock_path, limit=10 * 1024 * 1024
            )
            reply = None
            try:
                req = {"command": command, "workdir": workdir, "options": options}
                writer.write(json.dumps(req).encode() + b"\n")
                await writer.drain()
                reply = json.loads(await reader.readline())
            finally:
                if reply is None and writer.can_write_eof():
                    with contextlib.suppress(OSError):
                        writer.write_eof()
                    with contextlib.suppress(OSError):
                        await asyncio.shield(reader.read())
                writer.close()
            if not reply["ok"]:
                raise RuntimeError(reply["err"])
            return time.monotonic() - start, reply["out"]

        try:
            yield run
        finally:
            if daemon.returncode is None:
                daemon.send_signal(signal.SIGTERM)
                await daemon.wait()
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
    # The grader can check services (both same-group and setsid-daemonized) left running,
    # even when a finished worker exited before its stdout stream was ever read.
    service, daemon_service, unread_service, in_flight = (
        new_length(),
        new_length(),
        new_length(),
        new_length(),
    )
    await timed(f"nohup sleep {service} >/dev/null 2>&1 &")
    await timed(f"setsid sleep {daemon_service} >/dev/null 2>&1 </dev/null &")
    await bridge.handle({"operation": "open", "process_id": "unread-svc"})
    unread_launch = (
        json.dumps(
            {
                "argv": [
                    "sh",
                    "-c",
                    f"nohup sleep {unread_service} >/dev/null 2>&1 &",
                ],
                "cwd": str(bridge.runtime.backend.workdir),
                "null_stdin": True,
            }
        )
        + "\n"
    ).encode()
    await bridge.handle(
        {
            "operation": "write",
            "process_id": "unread-svc",
            "seq": 1,
            "data": __import__("base64").b64encode(unread_launch).decode(),
        }
    )
    while await bridge.workers["unread-svc"].process.poll() is None:
        await asyncio.sleep(0.02)
    task = asyncio.create_task(timed(f"sleep {in_flight}; echo done"))
    while not running(f"^sleep {in_flight}$"):
        await asyncio.sleep(0.05)
    # Simulate an ungraceful worker crash (SIGKILL of `vf-worker exec` itself):
    # `_STOP` must still reap the attached `setsid()` command group while keeping
    # finished commands' background and daemonized services alive.
    # Waiting for a killed worker can let its client release it from the bridge.
    for pid_key, w in list(bridge.workers.items()):
        if w.name == "process" and pid_key != "unread-svc":
            await w.process.kill()
            await w.process.wait()
    await bridge.aclose()
    await asyncio.gather(task, return_exceptions=True)
    assert gone(f"sleep {in_flight}")
    assert running(f"^sleep {service}$")
    assert running(f"^sleep {daemon_service}$")
    assert running(f"^sleep {unread_service}$")


async def test_login_hook_launch_preserves_stdin_and_mismatched_launch_relays(
    bridge, tmp_path
):
    """A matched `-lc` hook launch runs locally without login profile subshells
    draining stdin, while an unlisted hook launch is routed to the workspace."""
    ctx = ModelContext(model="unused", client=EvalClientConfig())
    trace = vf.Trace(
        agent=vf.AgentInfo(config=vf.AgentConfig()),
        task=vf.TraceTask(type="Task", data=vf.TaskData(prompt="x")),
    )
    session = RolloutSession(ModelRoute(ctx), trace, execution_bridge=bridge)
    local_only = tmp_path / "harness_only.txt"
    local_only.write_text("local-gate-ok:")
    out_file = tmp_path / "result.json"
    async with (
        provision_runtime(SubprocessConfig()) as harness,
        InterceptionServer() as server,
    ):
        slot = server.register(session)
        try:
            env = ExecutionEnv(
                harness=harness,
                bridge=bridge,
                ctx=ctx,
                trace=trace,
                data=trace.task.data,
                base_url=f"http://127.0.0.1:{server.port}",
                secret=slot.model_secret,
            )
            os.makedirs(env.agent_dir, exist_ok=True)
            gate_py = f"{env.agent_dir}/gate.py"
            await harness.write(
                gate_py,
                f"import pathlib, sys; sys.stdout.write(pathlib.Path({str(local_only)!r}).read_text() + sys.stdin.read().upper())".encode(),
            )
            hook = f'python3 "{gate_py}"'
            driver = tmp_path / "driver.py"
            driver.write_text(
                f"""
import json, subprocess, sys
from pathlib import Path
cfg = json.loads(Path(sys.argv[1]).read_bytes())
matched = subprocess.run(
    ["/bin/bash", "-lc", {hook!r}],
    input=b'{{"call":"probe"}}',
    capture_output=True,
)
mismatched = subprocess.run(
    ["/bin/bash", "-lc", "pwd && cat {local_only}"],
    cwd={str(bridge.runtime.backend.workdir)!r},
    input=b'{{"call":"probe"}}',
    capture_output=True,
)
Path(cfg["out"]).write_text(json.dumps({{
    "matched_rc": matched.returncode,
    "matched_out": matched.stdout.decode(),
    "mismatched_out": mismatched.stdout.decode(),
}}))
"""
            )
            cmd = await stage_program(
                harness,
                python_program(driver),
                {"out": str(out_file)},
                prefix=f"{env.agent_dir}/hook-drv",
            )
            sup = await stage_supervisor(env, cmd, ["/bin/bash", "-lc", hook])
            proc = await asyncio.create_subprocess_exec(*sup)
            assert await proc.wait() == 0
            result = json.loads(out_file.read_text())
            assert result["matched_rc"] == 0
            assert result["matched_out"] == 'local-gate-ok:{"CALL":"PROBE"}'
            assert str(bridge.runtime.backend.workdir) in result["mismatched_out"]
        finally:
            server.unregister(slot)


async def test_worker_exec_rejects_disallowed_terminal_settings(bridge):
    """`vf-worker exec` enforces the `TTY_ENV` allowlist at the workspace boundary."""
    assert bridge.worker is not None
    bad = (
        json.dumps(
            {
                "argv": ["sh", "-c", "echo should_not_run"],
                "cwd": "/tmp",
                "pty": [24, 80],
                "terminal_settings": {"LD_PRELOAD": "/tmp/evil.so"},
            }
        )
        + "\n"
    ).encode()
    res = await bridge.runtime.run(
        ["sh", "-c", f'printf %s "$1" | "{bridge.worker}" exec', "sh", bad.decode()],
        {},
    )
    assert res.exit_code == 1
    assert json.loads(res.stdout.strip()) == {
        "error": "disallowed terminal setting: LD_PRELOAD"
    }


async def test_relay_streams_external_file_stdin_passes_workspace_fds_and_releases_on_broken_pipe(
    bridge, tmp_path, new_length
):
    """Regular-file stdin outside the workspace streams instead of becoming `/dev/null`,
    inherited readable workspace FDs survive without `/proc/self/fd` in `argv`, full
    16 MiB stdin windows drain when a child closes stdin early, and broken local pipes
    release the remote worker instead of hanging."""
    ctx = ModelContext(model="unused", client=EvalClientConfig())
    trace = vf.Trace(
        agent=vf.AgentInfo(config=vf.AgentConfig()),
        task=vf.TraceTask(type="Task", data=vf.TaskData(prompt="x")),
    )
    session = RolloutSession(ModelRoute(ctx), trace, execution_bridge=bridge)
    ws_dir = bridge.runtime.backend.workdir
    await bridge.runtime.write("ws_inherited.txt", b"inherited-ws-ok")
    external_in = tmp_path / "external_stdin.txt"
    external_in.write_bytes(b"abcEXTERNAL_STDIN")
    sleep_len = new_length()
    out_file = tmp_path / "relay_cases.json"

    driver = tmp_path / "relay_cases.py"
    driver.write_text(
        f"""
import json, os, subprocess, sys
from pathlib import Path

cfg = json.loads(Path(sys.argv[1]).read_bytes())

# 1. Non-workspace regular-file stdin from a non-zero offset.
with open({str(external_in)!r}, "rb") as ext:
    ext.seek(3)
    r_ext = subprocess.run(["cat"], stdin=ext, capture_output=True, timeout=15, check=True)

# 2. Inherited readable workspace FD >= 3 (including dup'd descriptors sharing one
#    cursor and advancing the parent's offset) + unreferenced >64 MiB open workspace file.
huge_path = Path({str(ws_dir / "huge_unreferenced.bin")!r})
with huge_path.open("wb") as hf:
    hf.truncate(70 * 1024 * 1024)
with (
    huge_path.open("rb") as huge_ro,
    open({str(ws_dir / "ws_inherited.txt")!r}, "rb") as ws_f,
):
    os.set_inheritable(huge_ro.fileno(), True)
    fd = ws_f.fileno()
    dup_fd = os.dup(fd)
    try:
        r_fd = subprocess.run(
            [
                "python3",
                "-c",
                f"import os; a = os.read({{fd}}, 9).decode(); b = os.read({{dup_fd}}, 3).decode(); print(a + b)",
            ],
            pass_fds=(fd, dup_fd, huge_ro.fileno()),
            capture_output=True,
            text=True,
            timeout=15,
            check=True,
        )
    finally:
        os.close(dup_fd)
    r_fd2 = subprocess.run(
        ["python3", "-c", f"import os; print(os.read({{fd}}, 64).decode())"],
        pass_fds=(fd,),
        capture_output=True,
        text=True,
        timeout=15,
        check=True,
    )
huge_path.unlink(missing_ok=True)

# 3. Full >16 MiB stdin window when child closes stdin immediately and stays alive briefly.
r_drain = subprocess.run(
    ["sh", "-c", "dd bs=1 count=4 2>/dev/null; exec 0<&-; sleep 0.2; printf ':done'"],
    input=b"ABCD" + (b"x" * (17 * 1024 * 1024)),
    capture_output=True,
    timeout=20,
    check=True,
)

# 4. Broken local stdout pipe while remote process and stderr stay open.
r_pipe, w_pipe = os.pipe()
proc = subprocess.Popen(
    ["sh", "-c", "yes x | head -c 131072; sleep {sleep_len}"],
    stdout=w_pipe,
    stderr=subprocess.DEVNULL,
)
os.close(w_pipe)
first = os.read(r_pipe, 16)
os.close(r_pipe)
pipe_rc = proc.wait(timeout=10)

Path(cfg["out"]).write_text(json.dumps({{
    "ext": r_ext.stdout.decode(),
    "fd": r_fd.stdout.strip() + r_fd2.stdout.strip(),
    "drain": r_drain.stdout.decode(),
    "first_len": len(first),
    "pipe_rc": pipe_rc,
}}))
"""
    )

    async with (
        provision_runtime(SubprocessConfig()) as harness,
        InterceptionServer() as server,
    ):
        slot = server.register(session)
        try:
            env = ExecutionEnv(
                harness=harness,
                bridge=bridge,
                ctx=ctx,
                trace=trace,
                data=trace.task.data,
                base_url=f"http://127.0.0.1:{server.port}",
                secret=slot.model_secret,
            )
            os.makedirs(env.agent_dir, exist_ok=True)
            cmd = await stage_program(
                harness,
                python_program(driver),
                {"out": str(out_file)},
                prefix=f"{env.agent_dir}/relay-drv",
            )
            sup = await stage_supervisor(env, cmd, keep_detached=False)
            proc = await asyncio.create_subprocess_exec(*sup)
            assert await asyncio.wait_for(proc.wait(), 30) == 0
            res = json.loads(out_file.read_text())
            assert res["ext"] == "EXTERNAL_STDIN"
            assert res["fd"] == "inherited-ws-ok"
            assert res["drain"] == "ABCD:done"
            assert res["first_len"] > 0
            assert gone(f"sleep {sleep_len}")
        finally:
            server.unregister(slot)


async def test_runtime_skills_preserve_empty_dirs_and_bound_file_size(tmp_path):
    """`vf-worker skills` preserves empty directories and rejects files above 16 MiB."""
    from verifiers.v1.harness import _skill_files

    async with provision_runtime(SubprocessConfig()) as ws:
        src = ws.backend.workdir / "my-skill"
        (src / "cache").mkdir(parents=True)
        run_sh = src / "bin" / "run.sh"
        run_sh.parent.mkdir(parents=True)
        run_sh.write_text("#!/bin/sh\necho ok\n")
        run_sh.chmod(0o755)

        uploads, scripts, empty_dirs, same_dir = await _skill_files(
            ws, {"runtime": str(src)}, "/dest/skills"
        )
        assert not same_dir
        assert empty_dirs == ["/dest/skills/cache"]
        assert scripts == ["/dest/skills/bin/run.sh"]
        assert dict(uploads) == {"/dest/skills/bin/run.sh": b"#!/bin/sh\necho ok\n"}

        # A lexical alias pointing at the same workspace directory reports same_dir=True.
        alias = ws.backend.workdir / "alias-skill"
        alias.symlink_to(src)
        _, _, _, alias_same = await _skill_files(ws, {"runtime": str(alias)}, str(src))
        assert alias_same

        # A FIFO inside the skill directory is skipped without blocking.
        os.mkfifo(src / "pipe.fifo")
        uploads2, _, _, _ = await _skill_files(
            ws, {"runtime": str(src)}, "/dest/skills"
        )
        assert dict(uploads2) == {"/dest/skills/bin/run.sh": b"#!/bin/sh\necho ok\n"}

        big = src / "huge.bin"
        with big.open("wb") as f:
            f.truncate(16 * 1024 * 1024 + 1)
        with pytest.raises(RuntimeError, match="exceeds 16 MiB"):
            await _skill_files(ws, {"runtime": str(src)}, "/dest/skills")


async def test_execution_kill_with_full_pipe_and_shielded_aclose_do_not_hang(
    monkeypatch,
):
    """Killing a worker whose stdout pipe filled `StreamReader`'s high-water mark returns
    promptly, and `aclose()` bounds waiting on shielded launches."""
    async with provision_runtime(SubprocessConfig()) as ws:
        conn = ExecutionConnection(ws)
        await conn.enable()
        await conn.handle({"operation": "open", "process_id": "full-pipe"})
        launch = (
            json.dumps(
                {
                    "argv": [
                        "python3",
                        "-c",
                        "import os, time; os.write(1, b'x' * 262144); time.sleep(30)",
                    ],
                    "cwd": str(ws.backend.workdir),
                }
            )
            + "\n"
        ).encode()
        await conn.handle(
            {
                "operation": "write",
                "process_id": "full-pipe",
                "seq": 1,
                "data": __import__("base64").b64encode(launch).decode(),
            }
        )
        await asyncio.sleep(0.3)
        killed = await asyncio.wait_for(
            conn.handle({"operation": "kill", "process_id": "full-pipe"}), 3
        )
        assert killed["exit_code"] != 0
        chunks = [chunk async for _, chunk in conn.iter_stream("full-pipe", "stdout")]
        assert b"".join(chunks) != b""

        blocked = asyncio.Event()
        late_proc = None

        async def hung_spawn(_argv, **_kw):
            nonlocal late_proc
            await blocked.wait()
            late_proc = await ws.exec(["sleep", "30"], {})
            return late_proc

        monkeypatch.setattr(conn, "_spawn", hung_spawn)
        monkeypatch.setattr(asyncio, "wait", orig_wait := asyncio.wait)

        async def fast_wait(fs, *, timeout=None, **kw):
            return await orig_wait(fs, timeout=0.1 if timeout == 10 else timeout, **kw)

        monkeypatch.setattr(asyncio, "wait", fast_wait)
        late_open = conn.open_process("hung-open")
        await asyncio.sleep(0.02)
        await asyncio.wait_for(conn.aclose(), 3)
        blocked.set()
        with pytest.raises(asyncio.CancelledError) as exc_info:
            await asyncio.wait_for(late_open, 5)
        assert isinstance(exc_info.value.__cause__, vf.errors.HarnessError)
        assert not conn.workers
        assert late_proc is not None and await late_proc.poll() is not None


async def test_fuse_handoff_isolates_child_o_append_even_on_mode_0400_files():
    """A child setting `O_APPEND` on a handed-off FUSE descriptor (even on a `0400`
    file where `/proc/self/fd/N` needs temporary owner bits to reopen) cannot force
    subsequent `vf-worker fs` `pwrite` calls at explicit offsets to append."""
    import base64
    import os
    import time

    async with provision_runtime(SubprocessConfig()) as ws:
        conn = ExecutionConnection(ws)
        await conn.enable()
        try:
            assert conn.worker is not None
            await conn.open_daemon(
                "fs", [conn.worker, "fs", str(ws.backend.workdir), "1024", "8388608"]
            )
            fs_proc = conn.workers["fs"].process
            fs_buf = b""
            fs_out = conn.workers["fs"].process.stdout
            while not fs_buf:
                fs_buf += await anext(fs_out)
            assert fs_buf.startswith(b"1")
            fs_buf = fs_buf[1:]

            async def fs_rpc(op: str, **kw) -> dict:
                nonlocal fs_buf
                req = {"op": op, "expires": time.time() + 30, **kw}
                await fs_proc.write(b"k1 " + json.dumps(req).encode() + b"\n")
                while b"\n" not in fs_buf:
                    fs_buf += await anext(fs_out)
                line, fs_buf = fs_buf.split(b"\n", 1)
                prefix, payload = line.split(b" ", 1)
                assert prefix == b"k1"
                res = json.loads(payload)
                assert res["ok"], res
                return res

            # Open a writable file created with mode 0400 (no owner write bit on inode).
            await fs_rpc(
                "open",
                path="/readonly_mode.txt",
                fh=7,
                flags=os.O_CREAT | os.O_TRUNC | os.O_RDWR,
                mode=0o400,
            )
            await fs_rpc(
                "write",
                fh=7,
                offset=0,
                data=base64.b64encode(b"hello world").decode(),
            )

            # Launch a `vf-worker exec` child receiving fd 3 via SCM_RIGHTS handoff.
            token_32 = "ab" * 32
            handoff_36 = token_32 + (3).to_bytes(4, "big").hex()
            await conn.handle({"operation": "open", "process_id": "child"})
            launch = (
                json.dumps(
                    {
                        "argv": [
                            "python3",
                            "-c",
                            (
                                "import fcntl, os; "
                                "fl = fcntl.fcntl(3, fcntl.F_GETFL); "
                                "fcntl.fcntl(3, fcntl.F_SETFL, fl | os.O_APPEND); "
                                "os.write(3, b'!')"
                            ),
                        ],
                        "cwd": str(ws.backend.workdir),
                        "token": token_32,
                        "handles": [{"fd": 3, "offset": 11, "flags": os.O_RDWR}],
                    }
                )
                + "\n"
            ).encode()
            await conn.handle(
                {
                    "operation": "write",
                    "process_id": "child",
                    "seq": 1,
                    "data": base64.b64encode(launch).decode(),
                }
            )
            ready_chunk = b""
            async for _, chunk in conn.iter_stream("child", "stdout"):
                ready_chunk += chunk
                if b"\n" in ready_chunk:
                    break
            assert json.loads(ready_chunk.splitlines()[0]) == {"handoff": True}

            await fs_rpc("handoff", fh=7, token=handoff_36)
            exited = await conn.handle({"operation": "wait", "process_id": "child"})
            assert exited["exit_code"] == 0

            # Inode permissions stay 0400 and subsequent fs write at offset 0 overwrites
            # in place rather than appending at the end.
            target = ws.backend.workdir / "readonly_mode.txt"
            assert (target.stat().st_mode & 0o777) == 0o400
            await fs_rpc(
                "write",
                fh=7,
                offset=0,
                data=base64.b64encode(b"HELLO").decode(),
            )
            assert target.read_bytes() == b"HELLO world!"
        finally:
            await conn.aclose()
