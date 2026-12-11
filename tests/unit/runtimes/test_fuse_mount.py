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

    assert BashHarness(BashHarnessConfig(edit=True)).needs_workspace_fs
    assert ClaudeCodeHarness(ClaudeCodeHarnessConfig()).needs_workspace_fs
    assert OpenCodeHarness(OpenCodeHarnessConfig()).needs_workspace_fs
    assert OpenClawHarness(OpenClawHarnessConfig()).needs_workspace_fs
    assert KimiCodeHarness(KimiCodeHarnessConfig()).needs_workspace_fs
    assert DeepSeekHarness(DeepSeekHarnessConfig()).needs_workspace_fs
    assert PiHarness(PiHarnessConfig()).needs_workspace_fs
    assert AntigravityHarness(AntigravityHarnessConfig()).needs_workspace_fs
    assert HermesAgentHarness(HermesAgentHarnessConfig()).needs_workspace_fs
    assert StirrupHarness(StirrupHarnessConfig()).needs_workspace_fs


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


async def test_fuse_bounds_stale_stat_unknown_size_fifos_and_caches() -> None:
    FuseOSError = _install_fuse_stub()
    from verifiers.v1.runtimes.fuse_mount import (
        _LARGE_FILE_THRESHOLD,
        _MAX_STAT_CACHE_ENTRIES,
        WorkspaceFSClient,
        _make_fuse_ops,
    )

    loop = asyncio.get_running_loop()
    big_payload = b"A" * (10 * 1024 * 1024)  # 10 MiB

    class StaleGrowingRuntime:
        def __init__(self) -> None:
            self.read_max_bytes: list[int | None] = []
            self.range_reads = 0

        async def run(self, argv: list[str], env: dict[str, str]) -> Any:
            cmd = argv[-1]
            if "fifo" in cmd:
                # S_IFIFO (0o010644 = 0x11a4)
                return types.SimpleNamespace(
                    exit_code=0, stdout="11a4 0 1 0 0 0 0 0\n", stderr=""
                )
            if "missing_stat" in cmd:
                if "realpath" in cmd:
                    return types.SimpleNamespace(
                        exit_code=0, stdout="/workspace/sub/missing_stat.bin", stderr=""
                    )
                return types.SimpleNamespace(exit_code=1, stdout="", stderr="enoent")
            if "realpath" in cmd:
                return types.SimpleNamespace(
                    exit_code=0, stdout="/workspace/sub/stale_big.bin", stderr=""
                )
            if "find ." in cmd:
                lines = "\n".join(
                    [
                        "11a4 0 1 0 0 0 0 0\t./my_fifo",
                        "81a4 100 1 0 0 0 0 0\t./stale_big.bin",
                        *(
                            f"81a4 64 1 0 0 0 0 0\t./f_{i:05d}.txt"
                            for i in range(_MAX_STAT_CACHE_ENTRIES + 500)
                        ),
                    ]
                )
                return types.SimpleNamespace(exit_code=0, stdout=lines, stderr="")
            # Stale small size (100 bytes) while real file is 10 MiB
            return types.SimpleNamespace(
                exit_code=0, stdout="81a4 100 1 0 0 0 0 0\n", stderr=""
            )

        async def read(self, path: str, max_bytes: int | None = None) -> bytes:
            self.read_max_bytes.append(max_bytes)
            if max_bytes is not None and len(big_payload) > max_bytes:
                raise SandboxError(f"read {path!r}: over the {max_bytes} byte limit")
            return big_payload

        async def exec(self, argv: list[str], env: dict[str, str]) -> Any:
            self.range_reads += 1
            chunk = big_payload[: 1024 * 1024]

            async def _gen(data: bytes):
                yield data

            async def _wait() -> int:
                return 0

            async def _abandon() -> None:
                return None

            return types.SimpleNamespace(
                stdout=_gen(chunk),
                stderr=_gen(b""),
                wait=_wait,
                abandon=_abandon,
            )

    rt = StaleGrowingRuntime()
    fs = WorkspaceFSClient(rt, "/workspace")  # type: ignore[arg-type]
    rpc = _LoopRPC(fs, loop, timeout=5.0)
    ops = _make_fuse_ops(rpc, ready_path="/tmp/r", pid_path="/tmp/p")

    def exercise() -> None:
        # 1. Unknown stat size -> immediately ranged without unbounded read()
        fh2 = ops.open("/sub/missing_stat.bin", os.O_RDONLY)
        assert ops._handles[fh2].ranged is True
        out2 = ops.read("/sub/missing_stat.bin", 1024, 0, fh2)
        assert out2 == b"A" * 1024
        ops.release("/sub/missing_stat.bin", fh2)

        # 2. Stale small stat -> bounded read -> EFBIG -> automatic promotion to ranged!
        ops._stat_cache.clear()
        ops._dir_cache.clear()
        fh = ops.open("/sub/stale_big.bin", os.O_RDONLY)
        assert ops._handles[fh].ranged is False
        out = ops.read("/sub/stale_big.bin", 4096, 0, fh)
        assert out == b"A" * 4096
        assert rt.read_max_bytes == [_LARGE_FILE_THRESHOLD]
        assert ops._handles[fh].ranged is True
        assert ops._handles[fh].buf is None
        ops.release("/sub/stale_big.bin", fh)

        # 3. Special file (FIFO) rejected on open()
        with pytest.raises(FuseOSError) as exc_info:
            ops.open("/sub/my_fifo", os.O_RDONLY)
        assert exc_info.value.errno == errno.EINVAL

        # 4. Huge readdir is bounded by _MAX_STAT_CACHE_ENTRIES LRU
        entries = ops.readdir("/huge", 0)
        assert len(entries) == _MAX_STAT_CACHE_ENTRIES + 502 + 2
        assert len(ops._stat_cache) == _MAX_STAT_CACHE_ENTRIES

    await asyncio.to_thread(exercise)
    assert rt.range_reads >= 2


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
            await fs.call("read_all", "escape_abs")
        assert e4.value.errno == errno.EACCES

        with pytest.raises(OSError) as e5:
            await fs.call("read_all", "dev_zero")
        assert e5.value.errno in (errno.EACCES, errno.EINVAL)

        ok = await fs.call("read_all", "safe_rel")
        assert base64.b64decode(ok["data"]) == b"hello safe"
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
            fh_excl = ops.open("/lockfile", os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            ops.release("/lockfile", fh_excl)
            with pytest.raises(FuseOSError) as e_excl:
                ops.open("/lockfile", os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            assert e_excl.value.errno == errno.EEXIST

            # 3. O_APPEND appends to end even if caller passes offset=0
            fh_init = ops.create("/log.txt", 0o644)
            ops.write("/log.txt", b"line1\n", 0, fh_init)
            ops.release("/log.txt", fh_init)

            fh_app = ops.open("/log.txt", os.O_WRONLY | os.O_APPEND)
            ops.write("/log.txt", b"line2\n", 0, fh_app)
            ops.release("/log.txt", fh_app)

            fh_rd = ops.open("/log.txt", os.O_RDONLY)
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
            await fs.call(
                "write_all",
                "sub/out.bin",
                data=base64.b64encode(b"0123456789").decode("ascii"),
            )
            ranged = await fs.call("read_range", "sub/out.bin", offset=3, size=4)
            assert base64.b64decode(ranged["data"]) == b"3456"
            assert fs.worker_calls == 4
            assert fs.shell_calls == 0

            # When persistent worker is unavailable, POSIX sh fallback handles the same ops
            fs_sh = WorkspaceFSClient(rt, str(ws_dir), bridge=None)
            await fs_sh.call(
                "write_range",
                "sub/out.bin",
                offset=5,
                data=base64.b64encode(b"XYZ").decode("ascii"),
            )
            sh_ranged = await fs_sh.call("read_range", "sub/out.bin", offset=3, size=6)
            assert base64.b64decode(sh_ranged["data"]) == b"34XYZ8"
            assert fs_sh.worker_calls == 0
            assert fs_sh.shell_calls == 2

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


async def test_fuse_ops_dir_cache_eviction_rename_and_ranged_mode() -> None:
    _install_fuse_stub()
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
        (ws_dir / "present.txt").write_text("abc")
        fs = WorkspaceFSClient(backend.bind(), str(ws_dir))
        rpc = _LoopRPC(fs, asyncio.get_running_loop())
        ops = _make_fuse_ops(rpc, mountpoint=str(ws_dir), cache_ttl=30.0)

        def check_ops() -> None:
            # 1. Evicting _stat_cache while _dir_cache is warm still finds existing child
            assert "present.txt" in ops.readdir("/", 0)
            ops._stat_cache.clear()
            assert ops.getattr("/present.txt")["st_size"] == 3

            # 2. Renaming a flushed open handle retargets subsequent writes to the new path
            fh = ops.create("/old.txt", 0o600)
            ops.write("/old.txt", b"first", 0, fh)
            ops.flush("/old.txt", fh)
            ops.rename("/old.txt", "/new.txt")
            ops.write("/old.txt", b"-second", 5, fh)
            ops.release("/new.txt", fh)
            assert not (ws_dir / "old.txt").exists()
            assert (ws_dir / "new.txt").read_bytes() == b"first-second"
            assert (ws_dir / "new.txt").stat().st_mode & 0o777 == 0o600

            # 3. Promoting an inline handle with an even mode (0o600) preserves mode & updates stat size
            fh_big = ops.create("/big.bin", 0o600)
            ops._promote_to_ranged(ops._handles[fh_big])
            assert ops._handles[fh_big].mode_dirty is True
            ops.write("/big.bin", b"xyz", 0, fh_big)
            ops._flush_dirty_range(ops._handles[fh_big])
            assert ops.getattr("/big.bin")["st_size"] == 3
            ops.release("/big.bin", fh_big)
            assert (ws_dir / "big.bin").stat().st_mode & 0o777 == 0o600

        await asyncio.to_thread(check_ops)
    finally:
        await backend.stop()
