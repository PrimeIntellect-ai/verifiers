"""Unit tests for workspace FUSE gating, bounds, error mapping, and POSIX semantics."""

from __future__ import annotations

import asyncio
import base64
import concurrent.futures
import errno
import os
import sys
import types
from typing import Any

import pytest

from verifiers.v1.configs.deployment import DeploymentConfig
from verifiers.v1.configs.harness import HarnessConfig
from verifiers.v1.configs.runtime import DockerConfig, PrimeConfig
from verifiers.v1.errors import SandboxError
from verifiers.v1.harness import Harness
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
from verifiers.v1.runtimes.backends.docker import DockerBackend
from verifiers.v1.runtimes.deployment import Deployment, HarnessSpec
from verifiers.v1.runtimes.strategies import _prepare_harness_backend


def test_harness_needs_workspace_fs_classification() -> None:
    """Only harnesses that execute local file tools in the harness sandbox mount workspace FS."""

    class BareHarness(Harness[HarnessConfig]):
        async def launch(self, ctx, trace, env, endpoint, secret, data):
            raise NotImplementedError

    assert not BareHarness(HarnessConfig()).needs_workspace_fs
    assert not NullHarness(NullHarnessConfig()).needs_workspace_fs
    assert not CodexHarness(CodexHarnessConfig()).needs_workspace_fs
    assert not RLMHarness(RLMHarnessConfig()).needs_workspace_fs
    assert not PrimeAgentHarness(PrimeAgentHarnessConfig()).needs_workspace_fs
    assert not MiniSWEAgentHarness(MiniSWEAgentHarnessConfig()).needs_workspace_fs
    assert not BrowserUseHarness(BrowserUseHarnessConfig()).needs_workspace_fs
    assert not BashHarness(BashHarnessConfig(edit=False)).needs_workspace_fs
    assert not BashHarness(BashHarnessConfig(edit=True)).needs_workspace_fs
    assert not StirrupHarness(StirrupHarnessConfig()).needs_workspace_fs

    assert ClaudeCodeHarness(ClaudeCodeHarnessConfig()).needs_workspace_fs
    assert OpenCodeHarness(OpenCodeHarnessConfig()).needs_workspace_fs
    assert OpenClawHarness(OpenClawHarnessConfig()).needs_workspace_fs
    assert KimiCodeHarness(KimiCodeHarnessConfig()).needs_workspace_fs
    assert DeepSeekHarness(DeepSeekHarnessConfig()).needs_workspace_fs
    assert PiHarness(PiHarnessConfig()).needs_workspace_fs
    assert AntigravityHarness(AntigravityHarnessConfig()).needs_workspace_fs
    assert HermesAgentHarness(HermesAgentHarnessConfig()).needs_workspace_fs


def test_docker_skips_shared_volume_when_harness_does_not_need_workspace_fs() -> None:
    ws = DockerBackend(DockerConfig(image="python:3.13-slim", workdir="/workspace"))
    d_no_fs = Deployment(
        ws,
        config=DeploymentConfig(),
        harness=HarnessSpec(needs_workspace_fs=False),
    )
    d_no_fs.execution_backend = ws
    harness_no_fs = _prepare_harness_backend(d_no_fs)
    assert isinstance(harness_no_fs, DockerBackend)
    assert ws._workspace_volume is None
    assert harness_no_fs._workspace_volume is None

    ws_with_fs = DockerBackend(
        DockerConfig(image="python:3.13-slim", workdir="/workspace")
    )
    d_with_fs = Deployment(
        ws_with_fs,
        config=DeploymentConfig(),
        harness=HarnessSpec(needs_workspace_fs=True),
    )
    d_with_fs.execution_backend = ws_with_fs
    harness_with_fs = _prepare_harness_backend(d_with_fs)
    assert isinstance(harness_with_fs, DockerBackend)
    assert ws_with_fs._workspace_volume is not None
    assert harness_with_fs._workspace_volume == ws_with_fs._workspace_volume


async def test_root_workdir_rejected_for_workspace_fs_harness() -> None:
    from verifiers.v1.clients import EvalClientConfig, ModelContext, ModelRoute
    from verifiers.v1.configs.agent import AgentConfig
    from verifiers.v1.rollout import Rollout, RolloutTimeouts
    from verifiers.v1.session import RolloutLimits
    from verifiers.v1.task import Task, TaskData

    harness = ClaudeCodeHarness(ClaudeCodeHarnessConfig())
    cfg = PrimeConfig(workdir="/")
    rollout = Rollout(
        task=Task(TaskData(prompt="hi")),
        agent_config=AgentConfig(model="test", runtime=cfg),
        harness=harness,
        route=ModelRoute(ModelContext(model="test", client=EvalClientConfig())),
        runtime_config=cfg,
        timeouts=RolloutTimeouts(),
        limits=RolloutLimits(),
    )
    ws_backend = DockerBackend(DockerConfig(image="python:3.13-slim", workdir="/"))
    harness_backend = DockerBackend(DockerConfig(image="python:3.13-slim", workdir="/"))
    rollout.deployment = Deployment(
        ws_backend,
        harness=HarnessSpec(needs_workspace_fs=True),
    )
    rollout.deployment.execution_backend = ws_backend
    rollout.deployment.harness_backend = harness_backend
    rollout._agent_runtime = ws_backend.bind()

    with pytest.raises(SandboxError, match="non-root workspace workdir"):
        await rollout._setup_harness()


def _install_fuse_stub() -> type[OSError]:
    if "fuse" in sys.modules:
        return sys.modules["fuse"].FuseOSError

    class FuseOSError(OSError):
        def __init__(self, err: int) -> None:
            super().__init__(err, os.strerror(err))
            self.errno = err

    class Operations:
        pass

    mod = types.ModuleType("fuse")
    mod.FuseOSError = FuseOSError  # type: ignore[attr-defined]
    mod.Operations = Operations  # type: ignore[attr-defined]
    sys.modules["fuse"] = mod
    return FuseOSError


class _LoopRPC:
    """Test bridge calling async `WorkspaceFSClient.call` from synchronous FUSE test threads."""

    def __init__(
        self, fs_client: Any, loop: asyncio.AbstractEventLoop, *, timeout: float = 5.0
    ) -> None:
        self._fs = fs_client
        self._loop = loop
        self._timeout = timeout

    def call(self, op: str, path: str = "", **kwargs: Any) -> dict[str, Any]:
        fut = asyncio.run_coroutine_threadsafe(
            self._fs.call(op, path, **kwargs), self._loop
        )
        try:
            return fut.result(timeout=self._timeout)
        except (TimeoutError, concurrent.futures.TimeoutError) as exc:
            self._loop.call_soon_threadsafe(fut.cancel)
            raise OSError(errno.ETIMEDOUT, f"workspace-fs {op} timed out") from exc


async def test_lost_workspace_reply_retries_reads_but_never_appends_twice():
    from aiohttp import web
    from aiohttp.test_utils import TestServer

    from verifiers.v1.runtimes.fuse_mount import _HttpFSClient

    calls = []

    async def handle(request):
        op = (await request.json())["op"]
        calls.append(op)
        if calls.count(op) == 1:
            request.transport.close()
        return web.json_response({"ok": True})

    app = web.Application()
    app.router.add_post("/workspace-fs", handle)
    async with TestServer(app) as server:
        client = _HttpFSClient(str(server.make_url("/workspace-fs")), "test")
        with pytest.raises(OSError) as exc:
            await asyncio.to_thread(client.call, "write", fh=1, offset=0, data="WA==")
        assert exc.value.errno == errno.EIO
        assert await asyncio.to_thread(client.call, "stat", "file") == {"ok": True}
    assert calls == ["write", "stat", "stat"]


def test_fuse_bounds_stat_cache_and_does_not_cache_absence() -> None:
    _install_fuse_stub()
    from verifiers.v1.runtimes.fuse_mount import _MAX_STAT_CACHE_ENTRIES, _make_fuse_ops

    class Directory:
        created = False

        def call(self, op, path):
            if op == "readdir":
                return {
                    "entries": [
                        {"name": str(i), "st": {"mode": 0o100644}}
                        for i in range(_MAX_STAT_CACHE_ENTRIES + 500)
                    ]
                }
            assert op == "stat" and path == "output"
            if not self.created:
                raise FileNotFoundError(errno.ENOENT, path)
            return {"st": {"mode": 0o100644, "size": 42}}

    directory = Directory()
    ops = _make_fuse_ops(directory)
    assert len(ops.readdir("/", 0)) == _MAX_STAT_CACHE_ENTRIES + 502
    assert len(ops._stat_cache) == _MAX_STAT_CACHE_ENTRIES
    with pytest.raises(OSError) as exc:
        ops.getattr("/output")
    assert exc.value.errno == errno.ENOENT
    directory.created = True
    assert ops.getattr("/output")["st_size"] == 42


async def test_fuse_cancels_hung_tasks_maps_sandbox_error_and_opens_circuit() -> None:
    FuseOSError = _install_fuse_stub()
    from verifiers.v1.runtimes.fuse_mount import (
        WorkspaceFSClient,
        _make_fuse_ops,
    )

    loop = asyncio.get_running_loop()

    class HangingRuntime:
        def __init__(self) -> None:
            self.started = 0
            self.cancelled = 0

        async def run(self, argv: list[str], env: dict[str, str]) -> Any:
            self.started += 1
            try:
                await asyncio.sleep(60)
            except asyncio.CancelledError:
                self.cancelled += 1
                raise

    hung = HangingRuntime()
    # Keep fs op_timeout > rpc timeout so _LoopRPC exercises fut.cancel()
    fs_hung = WorkspaceFSClient(hung, "/workspace", op_timeout=5.0)  # type: ignore[arg-type]
    rpc_hung = _LoopRPC(fs_hung, loop, timeout=0.1)
    ops_hung = _make_fuse_ops(rpc_hung, ready_path="/tmp/r", pid_path="/tmp/p")

    def probe_hung() -> int:
        with pytest.raises(FuseOSError) as exc_info:
            ops_hung.getattr("/top_level.txt")
        return exc_info.value.errno

    err = await asyncio.to_thread(probe_hung)
    await asyncio.sleep(0.05)
    leaked = [t for t in asyncio.all_tasks() if t is not asyncio.current_task()]
    assert err == errno.ETIMEDOUT
    # Root prefetch failure is NOT swallowed into a second hung stat RPC!
    assert hung.started == 1
    assert hung.cancelled == 1
    assert leaked == []

    class DeadRuntime:
        def __init__(self) -> None:
            self.calls = 0

        async def run(self, argv: list[str], env: dict[str, str]) -> Any:
            self.calls += 1
            raise SandboxError("workspace sandbox terminated (OOM)")

    dead = DeadRuntime()
    fs_dead = WorkspaceFSClient(dead, "/workspace")  # type: ignore[arg-type]
    rpc_dead = _LoopRPC(fs_dead, loop, timeout=1.0)
    ops_dead = _make_fuse_ops(rpc_dead, ready_path="/tmp/r", pid_path="/tmp/p")

    def probe_circuit() -> None:
        # 3 consecutive SandboxErrors map cleanly to FuseOSError(EIO) and trip the circuit breaker
        for i in range(5):
            with pytest.raises(FuseOSError) as exc_info:
                ops_dead.getattr(f"/sub/file_{i}.txt")
            assert exc_info.value.errno == errno.EIO

    await asyncio.to_thread(probe_circuit)
    # Calls 4 and 5 were short-circuited without hitting DeadRuntime
    assert dead.calls == 3


async def test_fuse_confines_symlinks_and_unlinks_boot_config(tmp_path) -> None:
    FuseOSError = _install_fuse_stub()
    from verifiers.v1.runtimes.backends.subprocess import (
        SubprocessBackend,
        SubprocessConfig,
    )
    from verifiers.v1.runtimes.fuse_mount import (
        WorkspaceFSClient,
        _make_fuse_ops,
    )

    outside_secret = tmp_path / "harness_secret.txt"
    outside_secret.write_text("TOP_SECRET_TOKEN")

    backend = SubprocessBackend(SubprocessConfig())
    await backend.start()
    try:
        assert backend.workdir is not None
        ws_dir = backend.workdir
        inside_file = ws_dir / "safe.txt"
        inside_file.write_text("hello safe")

        # Workspace process creates symlinks pointing outside /workspace and to /dev/zero
        (ws_dir / "escape_abs").symlink_to(outside_secret)
        (ws_dir / "escape_rel").symlink_to("../../../../harness_secret.txt")
        (ws_dir / "dev_zero").symlink_to("/dev/zero")
        (ws_dir / "safe_rel").symlink_to("safe.txt")

        rt = backend.bind()
        fs = WorkspaceFSClient(rt, str(ws_dir))
        loop = asyncio.get_running_loop()
        rpc = _LoopRPC(fs, loop, timeout=5.0)
        ops = _make_fuse_ops(
            rpc,
            ready_path=str(tmp_path / "ready"),
            pid_path=str(tmp_path / "pid"),
            mountpoint=str(ws_dir),
        )

        def check_symlinks() -> None:
            # 1. FUSE readlink blocks both absolute and relative escapes out of mountpoint
            with pytest.raises(FuseOSError) as e1:
                ops.readlink("/escape_abs")
            assert e1.value.errno == errno.EACCES

            with pytest.raises(FuseOSError) as e2:
                ops.readlink("/escape_rel")
            assert e2.value.errno == errno.EACCES

            # 2. FUSE symlink() creation outside mountpoint is rejected
            with pytest.raises(FuseOSError) as e3:
                ops.symlink("/new_escape", "/tmp/vf-session/boot.json")
            assert e3.value.errno == errno.EACCES

            # 3. Safe intra-workspace symlink works
            assert ops.readlink("/safe_rel") == "safe.txt"

        await asyncio.to_thread(check_symlinks)

        # 4. WorkspaceFSClient blocks reading through workspace-side symlinks that escape root or hit /dev/zero
        with pytest.raises(OSError) as e4:
            await fs.call("open", "escape_abs", flags=os.O_RDONLY, mode=0)
        assert e4.value.errno == errno.EACCES

        with pytest.raises(OSError) as e5:
            await fs.call("open", "dev_zero", flags=os.O_RDONLY, mode=0)
        assert e5.value.errno in (errno.EACCES, errno.EINVAL)

        handle = await fs.call("open", "safe_rel", flags=os.O_RDONLY, mode=0)
        ok = await fs.call("read", **handle, size=32, offset=0)
        assert base64.b64decode(ok["data"]) == b"hello safe"
        await fs.call("release", **handle)
    finally:
        await backend.stop()

    # 5. _run_daemon unlinks boot.json immediately after parsing so secrets don't persist on disk
    import verifiers.v1.interception.harness_session as hs_mod

    cfg_path = tmp_path / "boot.json"
    cfg_path.write_text(
        '{"gateway_url": "http://127.0.0.1:9", "gateway_token": "secret"}'
    )
    orig_build = hs_mod._build_daemon_session

    async def stop_after_parse(boot: dict, gateway: Any) -> Any:
        assert not cfg_path.exists(), "boot.json must be unlinked before session starts"
        raise RuntimeError("stop-test")

    hs_mod._build_daemon_session = stop_after_parse  # type: ignore[assignment]
    try:
        with pytest.raises(RuntimeError, match="stop-test"):
            await hs_mod._run_daemon(
                str(cfg_path), str(tmp_path / "r"), str(tmp_path / "p")
            )
    finally:
        hs_mod._build_daemon_session = orig_build  # type: ignore[assignment]


async def test_fuse_posix_nul_readdir_excl_append_and_subtree_rename(tmp_path) -> None:
    FuseOSError = _install_fuse_stub()
    from verifiers.v1.runtimes.backends.subprocess import (
        SubprocessBackend,
        SubprocessConfig,
    )
    from verifiers.v1.runtimes.fuse_mount import (
        WorkspaceFSClient,
        _make_fuse_ops,
    )

    backend = SubprocessBackend(SubprocessConfig())
    await backend.start()
    try:
        assert backend.workdir is not None
        ws_dir = backend.workdir
        # Create filenames containing tabs and newlines
        tricky_tab = "has\ttab.txt"
        tricky_nl = "has\nnewline.txt"
        (ws_dir / tricky_tab).write_text("t")
        (ws_dir / tricky_nl).write_text("n")
        (ws_dir / "old_dir").mkdir()
        (ws_dir / "old_dir" / "nested.txt").write_text("initial")

        rt = backend.bind()
        fs = WorkspaceFSClient(rt, str(ws_dir))
        loop = asyncio.get_running_loop()
        rpc = _LoopRPC(fs, loop, timeout=5.0)
        ops = _make_fuse_ops(
            rpc,
            ready_path=str(tmp_path / "ready"),
            pid_path=str(tmp_path / "pid"),
            mountpoint=str(ws_dir),
        )

        def exercise_posix() -> None:
            # 1. NUL-delimited readdir preserves filenames with tabs and newlines intact
            names = ops.readdir("/", 0)
            assert tricky_tab in names
            assert tricky_nl in names

            # 2. O_CREAT | O_EXCL succeeds once and fails with EEXIST on existing file
            fh_excl = types.SimpleNamespace(flags=os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            ops.create("/lockfile", 0o644, fh_excl)
            assert (ws_dir / "lockfile").is_file()
            ops.release("/lockfile", fh_excl)
            with pytest.raises(FuseOSError) as e_excl:
                ops.create("/lockfile", 0o644, fh_excl)
            assert e_excl.value.errno == errno.EEXIST

            # 3. O_APPEND appends to end even if caller passes offset=0
            fh_init = types.SimpleNamespace(flags=os.O_WRONLY)
            ops.create("/log.txt", 0o644, fh_init)
            ops.write("/log.txt", b"line1\n", 0, fh_init)
            ops.release("/log.txt", fh_init)

            fh_app = types.SimpleNamespace(flags=os.O_WRONLY | os.O_APPEND)
            ops.open("/log.txt", fh_app)
            ops.write("/log.txt", b"line2\n", 0, fh_app)
            ops.release("/log.txt", fh_app)

            fh_rd = types.SimpleNamespace(flags=os.O_RDONLY)
            ops.open("/log.txt", fh_rd)
            assert ops.read("/log.txt", 64, 0, fh_rd) == b"line1\nline2\n"
            ops.release("/log.txt", fh_rd)

            # 4. Directory rename invalidates cached subtree paths
            st_before = ops.getattr("/old_dir/nested.txt")
            assert st_before["st_size"] == 7
            assert "old_dir/nested.txt" in ops._stat_cache

            ops.rename("/old_dir", "/new_dir")
            assert "old_dir/nested.txt" not in ops._stat_cache
            with pytest.raises(FuseOSError) as e_gone:
                ops.getattr("/old_dir/nested.txt")
            assert e_gone.value.errno == errno.ENOENT
            assert ops.getattr("/new_dir/nested.txt")["st_size"] == 7

        await asyncio.to_thread(exercise_posix)
    finally:
        await backend.stop()


async def test_persistent_fs_worker_over_execution_bridge_and_fallback() -> None:
    _install_fuse_stub()
    from verifiers.v1.runtimes.backends.subprocess import (
        SubprocessBackend,
        SubprocessConfig,
    )
    from verifiers.v1.runtimes.execution import ExecutionConnection
    from verifiers.v1.runtimes.fuse_mount import WorkspaceFSClient, WorkspaceFuseMount

    with pytest.raises(ValueError, match="loopback /workspace-fs url"):
        await WorkspaceFuseMount(mountpoint="/tmp/unused").mount()

    backend = SubprocessBackend(SubprocessConfig())
    await backend.start()
    try:
        assert backend.workdir is not None
        ws_dir = backend.workdir
        (ws_dir / "hello.txt").write_text("from worker")

        rt = backend.bind()
        bridge = ExecutionConnection(rt)
        try:
            fs = WorkspaceFSClient(rt, str(ws_dir), bridge=bridge)
            # Multiple calls execute over one persistent stdio worker (0 per-op process spawns)
            st = await fs.call("stat", "hello.txt")
            assert st["st"]["size"] == 11
            entries = await fs.call("readdir", "")
            assert any(e["name"] == "hello.txt" for e in entries["entries"])
            handle = await fs.call(
                "open", "out.bin", flags=os.O_CREAT | os.O_RDWR, mode=0o600
            )
            await fs.call(
                "write",
                **handle,
                offset=0,
                data=base64.b64encode(b"0123456789").decode("ascii"),
            )
            ranged = await fs.call("read", **handle, offset=3, size=4)
            assert base64.b64decode(ranged["data"]) == b"3456"
            await fs.call("release", **handle)
            assert fs.worker_calls == 6
            assert fs.shell_calls == 0
            assert not bridge.receipts

            # When persistent worker is unavailable, POSIX sh fallback handles the same ops
            fs_sh = WorkspaceFSClient(rt, str(ws_dir), bridge=None)
            handle = await fs_sh.call("open", "out.bin", flags=os.O_RDWR, mode=0)
            await fs_sh.call(
                "write",
                **handle,
                offset=5,
                data=base64.b64encode(b"XYZ").decode("ascii"),
            )
            sh_ranged = await fs_sh.call("read", **handle, offset=3, size=6)
            assert base64.b64decode(sh_ranged["data"]) == b"34XYZ8"
            await fs_sh.call("release", **handle)
            assert fs_sh.worker_calls == 0
            assert fs_sh.shell_calls == 4

            # Symlinks escaping the workspace root must be blocked on readdir/mkdir/unlink/rename
            outside_dir = ws_dir.parent / f"outside-{ws_dir.name}"
            outside_dir.mkdir(exist_ok=True)
            (outside_dir / "secret.txt").write_text("do-not-delete")
            os.symlink(outside_dir, ws_dir / "escape_link")
            for client_under_test in (fs, fs_sh):
                with pytest.raises(OSError) as exc_info:
                    await client_under_test.call("readdir", "escape_link")
                assert exc_info.value.errno == errno.EACCES
                with pytest.raises(OSError) as exc_info:
                    await client_under_test.call("mkdir", "escape_link/newdir")
                assert exc_info.value.errno == errno.EACCES
                with pytest.raises(OSError) as exc_info:
                    await client_under_test.call("unlink", "escape_link/secret.txt")
                assert exc_info.value.errno == errno.EACCES
                with pytest.raises(OSError) as exc_info:
                    await client_under_test.call(
                        "rename", "hello.txt", dst="escape_link/pwned.txt"
                    )
                assert exc_info.value.errno == errno.EACCES
            assert (outside_dir / "secret.txt").read_text() == "do-not-delete"
        finally:
            await fs.close_reader()
            await bridge.aclose()
    finally:
        await backend.stop()


@pytest.mark.parametrize("worker", [True, False], ids=["worker", "sh"])
async def test_fuse_ops_dir_cache_eviction_rename_and_sparse_io(worker) -> None:
    _install_fuse_stub()
    from verifiers.v1.runtimes.backends.subprocess import (
        SubprocessBackend,
        SubprocessConfig,
    )
    from verifiers.v1.runtimes.execution import ExecutionConnection
    from verifiers.v1.runtimes.fuse_mount import (
        WorkspaceFSClient,
        _make_fuse_ops,
    )

    backend = SubprocessBackend(SubprocessConfig())
    await backend.start()
    bridge = ExecutionConnection(backend.bind())
    assert backend.workdir is not None
    ws_dir = backend.workdir
    fs = WorkspaceFSClient(
        backend.bind(), str(ws_dir), bridge=bridge if worker else None
    )
    try:
        (ws_dir / "present.txt").write_text("abc")
        os.mkfifo(ws_dir / "fifo")
        rpc = _LoopRPC(fs, asyncio.get_running_loop())
        ops = _make_fuse_ops(rpc, mountpoint=str(ws_dir), cache_ttl=30.0)

        def check_ops() -> None:
            # 1. Evicting _stat_cache while _dir_cache is warm still finds existing child
            assert "present.txt" in ops.readdir("/", 0)
            ops._stat_cache.clear()
            assert ops.getattr("/present.txt")["st_size"] == 3

            with pytest.raises(OSError) as exc:
                ops.open("/fifo", types.SimpleNamespace(flags=os.O_RDONLY))
            assert exc.value.errno == errno.EINVAL
            with pytest.raises(OSError) as exc:
                ops.create(
                    "/fifo", 0o600, types.SimpleNamespace(flags=os.O_EXCL | os.O_WRONLY)
                )
            assert exc.value.errno == errno.EEXIST

            # 2. Writes after a rename still reach the original file.
            fh = types.SimpleNamespace(flags=os.O_RDWR)
            ops.create("/old.txt", 0o600, fh)
            ops.write("/old.txt", b"first", 0, fh)
            ops.fsync("/old.txt", 0, fh)
            ops.rename("/old.txt", "/new.txt")
            ops.write("/old.txt", b"-second", 5, fh)
            ops.release("/new.txt", fh)
            assert not (ws_dir / "old.txt").exists()
            assert (ws_dir / "new.txt").read_bytes() == b"first-second"
            assert (ws_dir / "new.txt").stat().st_mode & 0o777 == 0o600

            # 3. A stale cached size must not limit a read or cause whole-file I/O.
            offset = 10 * 1024 * 1024
            ops.open("/present.txt", fh)
            with (ws_dir / "present.txt").open("r+b") as f:
                f.seek(offset)
                f.write(b"xyz")
            assert ops.read("/present.txt", 3, offset, fh) == b"xyz"
            ops.write("/present.txt", b"Z", offset + 1, fh)
            assert ops.getattr("/present.txt", fh)["st_size"] == offset + 3
            ops.truncate("/present.txt", 3, fh)
            ops.release("/present.txt", fh)
            assert (ws_dir / "present.txt").read_bytes() == b"abc"

        await asyncio.to_thread(check_ops)
    finally:
        await fs.close_reader()
        await bridge.aclose()
        await backend.stop()
