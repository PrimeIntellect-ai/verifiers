"""Unit tests for workspace FUSE gating, bounds, error mapping, and POSIX semantics."""

from __future__ import annotations

import asyncio
import base64
import errno
import json
import os
import stat
import sys
import types
from typing import Any

import pytest

from verifiers.v1.configs.harness import HarnessConfig
from verifiers.v1.configs.runtime import DockerConfig, PrimeConfig
from verifiers.v1.errors import SandboxError
from verifiers.v1.harness import Harness
from verifiers.v1.harnesses import (
    BashHarness,
    BashHarnessConfig,
    ClaudeCodeHarness,
    ClaudeCodeHarnessConfig,
)
from verifiers.v1.runtimes import SubprocessConfig, fuse_mount, provision_runtime
from verifiers.v1.runtimes.backends.docker import DockerBackend
from verifiers.v1.runtimes.deployment import Deployment, HarnessSpec
from verifiers.v1.runtimes.execution import ExecutionConnection
from verifiers.v1.runtimes.fuse_mount import (
    _MAX_STAT_CACHE_ENTRIES,
    WorkspaceFSClient,
    WorkspaceFuseMount,
    _make_fuse_ops,
)
from verifiers.v1.utils.loaders import (
    builtin_harness_ids,
    harness_config_type,
    load_harness,
)


def test_harness_needs_workspace_fs_classification() -> None:
    """Only harnesses that execute local file tools in the harness sandbox mount workspace FS."""

    class BareHarness(Harness[HarnessConfig]):
        async def launch(self, ctx, trace, env, endpoint, secret, data):
            raise NotImplementedError

    assert not BareHarness(HarnessConfig()).needs_workspace_fs
    assert not BashHarness(BashHarnessConfig(edit=False)).needs_workspace_fs
    assert not BashHarness(BashHarnessConfig(edit=True)).needs_workspace_fs
    mounted = {
        name
        for name in builtin_harness_ids()
        if load_harness(harness_config_type(name)(id=name)).needs_workspace_fs
    }
    assert mounted == {
        "antigravity",
        "claude-code",
        "deepseek",
        "hermes-agent",
        "kimi-code",
        "openclaw",
        "opencode",
        "pi",
    }


@pytest.mark.parametrize("needs_fs", [True, False])
async def test_docker_shares_only_the_requested_workspace_volume(monkeypatch, needs_fs):
    ws = DockerBackend(DockerConfig(image="task", gpu="1"))
    started = []

    async def start(backend):
        if backend is ws:
            backend.config = backend.config.model_copy(
                update={"workdir": "/from-image"}
            )
        elif needs_fs:
            assert started == [ws]
            assert backend.config.workdir == "/from-image"
        started.append(backend)

    monkeypatch.setattr(DockerBackend, "start", start)
    stopped = []
    monkeypatch.setattr(DockerBackend, "cleanup", lambda self: stopped.append(self))
    d = (
        ws.deploy(harness=HarnessSpec(needs_workspace_fs=True))
        if needs_fs
        else ws.deploy()
    )
    try:
        await d.start()
        harness = d.harness_backend
        assert isinstance(harness, DockerBackend) and harness is not ws
        assert set(started) == {ws, harness}
        cfg = harness.config
        assert cfg.gpu is None
        assert cfg.image == "ghcr.io/primeintellect-ai/verifiers-harness-base:v1"
        assert (cfg.cpu, cfg.memory, cfg.disk) == (1, 4, 4)
        assert (ws._workspace_volume is not None) == needs_fs
        assert harness._workspace_volume == ws._workspace_volume
    finally:
        await d.close()
    if needs_fs:
        assert stopped == [harness, ws]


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
    rollout.deployment.harness_backend = harness_backend
    rollout._harness_runtime = harness_backend.bind()

    with pytest.raises(SandboxError, match="non-root workspace workdir"):
        await rollout._setup_harness(ws_backend.bind())


class FuseOSError(OSError):
    def __init__(self, err: int) -> None:
        super().__init__(err, os.strerror(err))


@pytest.fixture(autouse=True)
def fuse_stub(monkeypatch):
    # Keep the stub local to each test, even when fusepy isn't installed.
    monkeypatch.setitem(
        sys.modules,
        "fuse",
        types.SimpleNamespace(FuseOSError=FuseOSError, Operations=object),
    )


@pytest.fixture
async def workspace():
    async with provision_runtime(SubprocessConfig()) as runtime:
        yield runtime, runtime.backend.workdir


@pytest.fixture
async def mounted_workspace(workspace):
    runtime, root = workspace
    fs = WorkspaceFSClient(runtime, str(root))
    rpc = _LoopRPC(fs, asyncio.get_running_loop())
    return root, fs, _make_fuse_ops(rpc, mountpoint=str(root))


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
        except TimeoutError as exc:
            self._loop.call_soon_threadsafe(fut.cancel)
            raise OSError(errno.ETIMEDOUT, f"workspace-fs {op} timed out") from exc


async def test_lost_workspace_reply_retries_reads_but_never_appends_twice():
    from concurrent.futures import ThreadPoolExecutor

    from aiohttp import web
    from aiohttp.test_utils import TestServer

    from verifiers.v1.runtimes.fuse_mount import _HttpFSClient

    calls = []
    deadlines = []
    transports = []

    async def handle(request):
        transports.append(request.transport)
        body = await request.json()
        op = body["op"]
        calls.append(op)
        deadlines.append(body["expires"])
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
        # ctypes callbacks may arrive on a fresh Python thread on each syscall.
        with ThreadPoolExecutor(1) as pool:
            await asyncio.get_running_loop().run_in_executor(pool, client.call, "stat")
        assert transports[-1] is transports[-2]
        # If the server has expired the idle socket, reconnect *before*
        # sending a write that cannot safely be retried.
        transports[-1].close()
        await asyncio.sleep(0)
        await asyncio.to_thread(client.call, "write", fh=1, offset=0, data="WA==")
    assert calls == ["write", "stat", "stat", "stat", "write"]
    assert deadlines[1] == deadlines[2]


def _file_stat(size=0):
    # Compact stat fields follow _STAT_FMT.
    return [0o100644, size, 1, 0, 0, 0, 0, 0]


def test_fuse_bounds_stat_cache_and_does_not_cache_absence(monkeypatch) -> None:

    class Directory:
        created = False

        def call(self, op, path):
            if op == "readdir":
                return {
                    "entries": {
                        str(i): _file_stat()
                        for i in range(_MAX_STAT_CACHE_ENTRIES + 500)
                    }
                }
            assert op == "stat" and path == "output"
            if not self.created:
                raise FileNotFoundError(errno.ENOENT, path)
            return {"st": _file_stat(42)}

    monkeypatch.setattr(
        fuse_mount, "_MAX_CACHED_CHILDREN", _MAX_STAT_CACHE_ENTRIES + 500
    )
    directory = Directory()
    ops = _make_fuse_ops(directory)
    assert len(ops.readdir("/", 0)) == _MAX_STAT_CACHE_ENTRIES + 502
    # A directory is indexed once, including children beyond the individual stat limit.
    assert not ops._stat_cache
    assert ops.getattr("/0")["st_mode"] == 0o100644
    with pytest.raises(OSError) as exc:
        ops.getattr("/output")
    assert exc.value.errno == errno.ENOENT
    directory.created = True
    assert ops.getattr("/output")["st_size"] == 42
    ops.readdir("/other", 0)
    assert list(ops._dir_cache) == ["other"]


def test_fuse_limits_individual_stats_and_rechecks_after_invalidation(
    tmp_path, monkeypatch
):

    size = 1

    def stat(op, path):
        assert op == "stat"  # A lookup must not enumerate the entire root.
        return {"st": _file_stat(size)}

    marker = tmp_path / "invalidate"
    monkeypatch.setattr(fuse_mount, "_MAX_STAT_CACHE_ENTRIES", 2)
    ops = fuse_mount._make_fuse_ops(
        types.SimpleNamespace(call=stat), invalidate_file=str(marker)
    )
    for name in ("/a", "/sub/b", "/sub/c"):
        assert ops.getattr(name)["st_size"] == 1
    assert list(ops._stat_cache) == ["sub/b", "sub/c"]
    size = 9
    marker.touch()
    assert ops.getattr("/sub/c")["st_size"] == 9


async def test_fuse_cancels_hung_tasks_maps_sandbox_error_and_opens_circuit() -> None:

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
    fs_hung = WorkspaceFSClient(hung, "/workspace")  # type: ignore[arg-type]
    rpc_hung = _LoopRPC(fs_hung, loop, timeout=0.1)
    ops_hung = _make_fuse_ops(rpc_hung)

    def probe_hung() -> int:
        with pytest.raises(FuseOSError) as exc_info:
            ops_hung.getattr("/top_level.txt")
        return exc_info.value.errno

    err = await asyncio.to_thread(probe_hung)
    await asyncio.sleep(0.05)
    leaked = [t for t in asyncio.all_tasks() if t is not asyncio.current_task()]
    assert err == errno.ETIMEDOUT
    # A single timeout trips the circuit without a second hung request.
    assert await asyncio.to_thread(probe_hung) == errno.EIO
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
    ops_dead = _make_fuse_ops(rpc_dead)

    def probe_circuit() -> None:
        # 3 consecutive SandboxErrors map cleanly to FuseOSError(EIO) and trip the circuit breaker
        for i in range(5):
            with pytest.raises(FuseOSError) as exc_info:
                ops_dead.getattr(f"/sub/file_{i}.txt")
            assert exc_info.value.errno == errno.EIO

    await asyncio.to_thread(probe_circuit)
    # Calls 4 and 5 were short-circuited without hitting DeadRuntime
    assert dead.calls == 3


def test_circuit_allows_one_recovery_probe_and_still_closes_files(monkeypatch):
    now = 0.0
    monkeypatch.setattr(
        fuse_mount, "time", types.SimpleNamespace(monotonic=lambda: now)
    )
    calls = []

    def call(op, path, **kwargs):
        calls.append(op)
        if op == "release":
            return {}
        if now == 0:
            raise TimeoutError(errno.ETIMEDOUT, "stalled")
        if len(calls) > 3:
            return {"st": _file_stat()}
        # A parallel lookup while the recovery probe is in flight fails fast.
        with pytest.raises(FuseOSError) as busy:
            ops.getattr("/sub/b")
        assert busy.value.errno == errno.EIO
        return {"st": _file_stat()}

    ops = _make_fuse_ops(types.SimpleNamespace(call=call))
    with pytest.raises(FuseOSError):
        ops.getattr("/sub/a")
    ops.release("/sub/a", types.SimpleNamespace(fh=1))
    with pytest.raises(FuseOSError):
        ops.getattr("/sub/a")
    assert calls == ["stat", "release"]
    now += fuse_mount._CIRCUIT_BREAKER_COOLDOWN
    assert ops.getattr("/sub/a")["st_mode"] == 0o100644
    assert ops.getattr("/sub/c")["st_mode"] == 0o100644
    assert calls == ["stat", "release", "stat", "stat"]


def test_lost_write_reply_forces_a_fresh_lookup():
    size = 0

    def call(op, path, **kwargs):
        nonlocal size
        if op == "write":
            size += 1
            raise OSError(errno.EIO, "lost acknowledgement")
        assert op == "stat"
        return {"st": _file_stat(size)}

    ops = _make_fuse_ops(types.SimpleNamespace(call=call))
    assert ops.getattr("/data")["st_size"] == 0
    with pytest.raises(FuseOSError):
        ops.write("/data", b"x", 0, types.SimpleNamespace(fh=1))
    assert ops.getattr("/data")["st_size"] == 1


def test_workspace_recovery_reaches_an_already_open_descriptor(tmp_path):
    marker = tmp_path / "invalidate"

    def read(op, path, **kwargs):
        assert op == "read" and kwargs["fh"] == 1
        if not marker.exists():
            raise TimeoutError(errno.ETIMEDOUT, "stalled")
        return {"data": "YQ=="}

    ops = _make_fuse_ops(types.SimpleNamespace(call=read), invalidate_file=str(marker))
    fi = types.SimpleNamespace(fh=1)
    with pytest.raises(FuseOSError):
        ops.read("/file", 1, 0, fi)
    marker.touch()  # Workspace command restored the worker, with no intervening getattr.
    assert ops.read("/file", 1, 0, fi) == b"a"


async def test_fuse_confines_symlinks(tmp_path, mounted_workspace) -> None:

    outside_secret = tmp_path / "harness_secret.txt"
    outside_secret.write_text("TOP_SECRET_TOKEN")

    ws_dir, fs, ops = mounted_workspace
    inside_file = ws_dir / "safe.txt"
    inside_file.write_text("hello safe")

    # Workspace process creates symlinks pointing outside /workspace and to /dev/zero
    (ws_dir / "escape_abs").symlink_to(outside_secret)
    (ws_dir / "escape_rel").symlink_to("../../../../harness_secret.txt")
    (ws_dir / "dev_zero").symlink_to("/dev/zero")
    (ws_dir / "safe_rel").symlink_to("safe.txt")

    def check_symlinks() -> None:
        # 1. FUSE readlink blocks both absolute and relative escapes out of mountpoint
        for path in ("/escape_abs", "/escape_rel"):
            with pytest.raises(FuseOSError) as error:
                ops.readlink(path)
            assert error.value.errno == errno.EACCES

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


async def test_daemon_unlinks_boot_config_before_loading_hooks(tmp_path, monkeypatch):
    import verifiers.v1.interception.harness_session as hs_mod

    cfg_path = tmp_path / "boot.json"
    cfg_path.write_text(
        '{"gateway_url": "http://127.0.0.1:9", "gateway_token": "secret"}'
    )

    async def stop_after_parse(boot: dict, gateway: Any) -> Any:
        assert not cfg_path.exists(), "boot.json must be unlinked before session starts"
        raise RuntimeError("stop-test")

    monkeypatch.setattr(hs_mod, "_build_daemon_session", stop_after_parse)
    with pytest.raises(RuntimeError, match="stop-test"):
        await hs_mod._run_daemon(
            str(cfg_path), str(tmp_path / "r"), str(tmp_path / "p")
        )


async def test_fuse_posix_nul_readdir_excl_append_and_subtree_rename(
    mounted_workspace,
) -> None:

    ws_dir, _, ops = mounted_workspace
    # Create filenames containing tabs and newlines
    tricky_tab = "has\ttab.txt"
    tricky_nl = "has\nnewline.txt\n"
    (ws_dir / tricky_tab).write_text("t")
    (ws_dir / tricky_nl).write_text("n")
    (ws_dir / "old_dir").mkdir()
    (ws_dir / "old_dir" / "nested.txt").write_text("initial")

    def exercise_posix() -> None:
        # 1. NUL-delimited readdir preserves filenames with tabs and newlines intact
        names = ops.readdir("/", 0)
        assert tricky_tab in names
        assert tricky_nl in names
        ops.symlink("/link", tricky_nl)
        assert ops.readlink("/link") == tricky_nl
        reader = types.SimpleNamespace(flags=os.O_RDONLY)
        ops.open("/link", reader)
        assert ops.read("/link", 1, 0, reader) == b"n"
        ops.release("/link", reader)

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


@pytest.fixture
async def fs_worker(workspace):
    runtime, root = workspace
    bridge = ExecutionConnection(runtime)
    fs = WorkspaceFSClient(runtime, str(root), bridge=bridge)
    try:
        yield root, fs, bridge
    finally:
        await fs.close_reader()
        await bridge.aclose()


@pytest.mark.parametrize("limit", [3, 100])
async def test_stat_read_ahead_is_bounded_positive_and_short_lived(
    fs_worker, monkeypatch, limit
):
    root, fs, _ = fs_worker
    monkeypatch.setattr(fuse_mount, "_MAX_CACHED_CHILDREN", limit)
    for name in "abcdef":
        (root / name).touch()
    for name in "aabc":
        assert "peers" not in await fs.call("stat", name)
    now = 10.0
    monkeypatch.setattr(
        fuse_mount,
        "time",
        types.SimpleNamespace(monotonic=lambda: now, time=fuse_mount.time.time),
    )
    ops = _make_fuse_ops(_LoopRPC(fs, asyncio.get_running_loop()))

    def lookup():
        nonlocal now
        assert ops.getattr("/d")["st_size"] == 0
        assert bool(ops._peers) == (limit >= 6)
        assert not ops._dir_cache
        assert ops.getattr("/e")["st_size"] == 0
        assert ("e" in ops._stat_cache) == (limit < 6)
        if limit >= 6:
            (root / "e").write_bytes(b"changed")
            now += 1
            assert ops.getattr("/e")["st_size"] == 7
        (root / "new").touch()
        assert ops.getattr("/new")["st_size"] == 0
        assert "new" in ops.readdir("/", 0)

    await asyncio.to_thread(lookup)


@pytest.mark.parametrize("mode", ["worker", "wide", "shell", "clipped"])
async def test_large_directory_keeps_all_names_without_caching_stats(
    fs_worker, monkeypatch, mode
):
    root, fs, _ = fs_worker
    if mode in ("shell", "clipped"):
        fs = WorkspaceFSClient(fs.runtime, str(root))
    if mode == "wide":
        monkeypatch.setattr(fuse_mount, "_MAX_FS_REPLY_BYTES", 160)
    elif mode == "clipped":
        # Only the filenames fit in a single Prime process output tail.
        monkeypatch.setattr("verifiers.v1.runtimes.base.OUTPUT_TAIL_BYTES", 64)
    else:
        monkeypatch.setattr(fuse_mount, "_MAX_CACHED_CHILDREN", 2)
    names = {"a", "b", "c", "tab\tline\n"}
    for name in names:
        (root / name).write_text("hello")
    ops = _make_fuse_ops(_LoopRPC(fs, asyncio.get_running_loop()))
    assert set(await asyncio.to_thread(ops.readdir, "/", 0)) == names | {".", ".."}
    assert not ops._dir_cache
    assert (await asyncio.to_thread(ops.getattr, "/b"))["st_size"] == 5
    if mode == "clipped":
        monkeypatch.setattr("verifiers.v1.runtimes.base.OUTPUT_TAIL_BYTES", 8)
        with pytest.raises(OSError) as clipped:
            await fs.call("readdir")
        assert clipped.value.errno == errno.EOVERFLOW


async def test_request_delayed_at_loopback_cannot_get_a_fresh_timeout(fs_worker):
    root, fs, _ = fs_worker
    with pytest.raises(OSError) as expired:
        await fs.call("mkdir", "late", mode=0o755, expires=1.0)
    assert expired.value.errno == errno.ETIMEDOUT
    assert fs._opening is None and not (root / "late").exists()


async def test_repeated_timeouts_share_one_worker_start(fs_worker, monkeypatch):
    root, fs, bridge = fs_worker
    (root / "ready").touch()
    async with bridge._open_lock:
        with monkeypatch.context() as patch:
            patch.setattr(fuse_mount, "FUSE_OP_TIMEOUT", 0.1)
            for _ in range(3):
                with pytest.raises(OSError) as exc:
                    await fs.call("stat", "ready")
                assert exc.value.errno == errno.ETIMEDOUT
            assert len(bridge._active_mutations) == 1
    await fs.call("stat", "ready")
    assert len(bridge.workers) == 1


async def test_timed_out_write_does_not_run_when_worker_input_unblocks(
    fs_worker, monkeypatch
):
    root, fs, bridge = fs_worker
    (root / "ready").touch()
    await fs.call("stat", "ready")
    (worker,) = bridge.workers.values()
    async with worker.stdin_lock:
        with monkeypatch.context() as patch:
            patch.setattr(fuse_mount, "FUSE_OP_TIMEOUT", 0.05)
            with pytest.raises(OSError) as exc:
                await fs.call("mkdir", "late", mode=0o755)
        assert exc.value.errno == errno.ETIMEDOUT
        assert not fs._pending
        assert not bridge._active_mutations
    await fs.call("stat", "ready")
    assert not (root / "late").exists()


async def test_worker_rejects_a_write_delivered_after_timeout(fs_worker, monkeypatch):
    root, fs, bridge = fs_worker
    target = root / "data"
    target.write_bytes(b"abc")
    handle = await fs.call("open", target.name, flags=os.O_WRONLY | os.O_APPEND, mode=0)
    (worker,) = bridge.workers.values()
    sent = []

    async def delay(data, **kwargs):
        sent.append((data, kwargs))

    with monkeypatch.context() as patch:
        patch.setattr(fuse_mount, "FUSE_OP_TIMEOUT", 0.05)
        patch.setattr(worker.process, "write", delay)
        with pytest.raises(OSError) as exc:
            await fs.call("write", **handle, offset=0, data="WA==")
    assert exc.value.errno == errno.ETIMEDOUT
    # Transport accepted the input, but the workspace worker was suspended.
    [(data, kwargs)] = sent
    await worker.process.write(data, **kwargs)
    await fs.call("write", **handle, offset=0, data="WQ==")
    await fs.call("release", **handle)
    assert target.read_bytes() == b"abcY"


@pytest.mark.parametrize("failure", ["error", "timeout", "cancel"])
async def test_open_reply_before_lost_send_acknowledgement(
    fs_worker, monkeypatch, failure
):
    root, fs, bridge = fs_worker
    (root / "ready").touch()
    await fs.call("stat", "ready")
    (worker,) = bridge.workers.values()
    send = worker.process.write

    async def lose_ack(data, **options):
        await send(data, **options)
        # The workspace has already sent back the new descriptor.
        while fs._pending:
            await asyncio.sleep(0)
        if failure == "cancel":
            raise asyncio.CancelledError
        if failure == "timeout":
            await asyncio.Event().wait()
        raise SandboxError("lost acknowledgement")

    with monkeypatch.context() as patch:
        patch.setattr(fuse_mount, "FUSE_OP_TIMEOUT", 0.25)
        patch.setattr(worker.process, "write", lose_ack)
        opened = fs.call("open", "ready", mode=0, flags=os.O_RDONLY)
        if failure != "cancel":
            handle = await opened
        else:
            with pytest.raises(asyncio.CancelledError):
                await opened
    if failure == "cancel":
        with pytest.raises(OSError) as closed:
            await fs.call("fstat", fh=1)
        assert closed.value.errno == errno.EBADF
    else:
        await fs.call("fstat", **handle)
        await fs.call("release", **handle)


async def test_lost_opens_and_closes_are_reaped_on_next_request(fs_worker, monkeypatch):
    root, fs, bridge = fs_worker
    (root / "held").touch()
    keep = await fs.call("open", "held", flags=os.O_RDONLY, mode=0)
    closing = await fs.call("open", "held", flags=os.O_RDONLY, mode=0)
    (worker,) = bridge.workers.values()
    with monkeypatch.context() as patch:
        patch.setattr(fuse_mount, "FUSE_OP_TIMEOUT", 0.1)
        async with worker.stdin_lock:
            with pytest.raises(OSError, match="timed out"):
                await fs.call("release", **closing)
        frames = []
        patch.setattr(fs, "_deliver", frames.append)
        with pytest.raises(OSError, match="timed out"):
            await fs.call("open", "held", flags=os.O_RDONLY, mode=0)
    [late] = frames
    fs._deliver(late)
    for fh in (closing["fh"], json.loads(late.partition(b" ")[2])["fh"]):
        with pytest.raises(OSError) as closed:
            await fs.call("fstat", fh=fh)
        assert closed.value.errno == errno.EBADF
    await fs.call("fstat", **keep)
    await fs.call("release", **keep)
    assert not fs._releases


async def test_release_does_not_wait_for_the_worker_to_run(fs_worker, monkeypatch):
    root, fs, bridge = fs_worker
    (root / "held").touch()
    handle = await fs.call("open", "held", flags=os.O_RDONLY, mode=0)
    (worker,) = bridge.workers.values()
    queued = []

    async def accept(data, **options):
        queued.append((data, options))

    with monkeypatch.context() as patch:
        patch.setattr(fuse_mount, "FUSE_OP_TIMEOUT", 0.1)
        patch.setattr(worker.process, "write", accept)
        assert await fs.call("release", **handle) == {}
    assert not fs._pending
    [(data, options)] = queued
    await worker.process.write(data, **options)
    with pytest.raises(OSError) as closed:
        await fs.call("fstat", **handle)
    assert closed.value.errno == errno.EBADF


async def test_worker_batches_queued_reads_in_order_around_a_write(
    fs_worker, monkeypatch
):
    root, fs, bridge = fs_worker
    (root / "file").write_bytes(b"A")
    handle = await fs.call("open", "file", flags=os.O_RDWR, mode=0)
    (worker,) = bridge.workers.values()
    send = worker.process.write
    sizes = []
    gate = asyncio.Event()

    async def delayed(data, **kwargs):
        sizes.append(data.count(b"\n"))
        await gate.wait()
        await send(data, **kwargs)

    async def read():
        result = await fs.call("read", **handle, offset=0, size=1)
        return base64.b64decode(result["data"])

    monkeypatch.setattr(worker.process, "write", delayed)
    async with asyncio.timeout(3):
        calls = asyncio.gather(
            read(),
            read(),
            read(),
            fs.call("write", **handle, offset=0, data="Qg=="),
            read(),
            read(),
        )
        while len(fs._pending) < 6:
            await asyncio.sleep(0)
        gate.set()
        assert await calls == [b"A", b"A", b"A", {"written": 1}, b"B", b"B"]
    assert sizes == [1, 2, 1, 2]
    await fs.call("release", **handle)


async def test_oversized_reply_resynchronizes_before_next_read(fs_worker, monkeypatch):
    root, fs, _ = fs_worker
    (root / "large").write_bytes(b"x" * 262144)
    handle = await fs.call("open", "large", flags=os.O_RDONLY, mode=0)
    monkeypatch.setattr(fuse_mount, "_MAX_FS_REPLY_BYTES", 512)
    with pytest.raises(OSError) as exc:
        await fs.call("read", **handle, offset=0, size=262144)
    assert exc.value.errno == errno.EOVERFLOW
    small = await fs.call("read", **handle, offset=0, size=3)
    assert base64.b64decode(small["data"]) == b"xxx"
    await fs.call("release", **handle)
    assert fs._worker_state == "ready" and not fs._pending


async def test_persistent_fs_worker_over_execution_bridge_and_fallback(
    workspace, tmp_path
) -> None:
    with pytest.raises(ValueError, match="loopback /workspace-fs url"):
        await WorkspaceFuseMount(mountpoint="/tmp/unused", url="", secret="").mount()

    rt, ws_dir = workspace
    (ws_dir / "hello.txt").write_text("from worker")

    bridge = ExecutionConnection(rt)
    try:
        fs = WorkspaceFSClient(rt, str(ws_dir), bridge=bridge)
        # Multiple calls execute over one persistent stdio worker (0 per-op process spawns)
        st = await fs.call("stat", "hello.txt")
        assert fuse_mount._to_fuse_stat(st["st"])["st_size"] == 11
        entries = await fs.call("readdir", "")
        assert entries["entries"]["hello.txt"] == st["st"]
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
        assert fs._worker_state == "ready"
        assert not bridge.receipts
        (worker,) = bridge.workers.values()
        assert not worker.streams["stdout"].chunks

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
        # A large write to a replaced file must report ESTALE even if
        # the child detects the mismatch before all input has arrived.
        (ws_dir / "other").write_bytes(b"unmodified")
        (ws_dir / "other").replace(ws_dir / "out.bin")
        with pytest.raises(OSError) as stale:
            await fs_sh.call(
                "write",
                **handle,
                offset=0,
                data=base64.b64encode(bytes(1 << 20)).decode(),
            )
        assert stale.value.errno == errno.ESTALE
        assert (ws_dir / "out.bin").read_bytes() == b"unmodified"
        await fs_sh.call("release", **handle)
        assert not fs_sh._shell_files

        # Symlinks escaping the workspace root must be blocked on readdir/mkdir/unlink/rename
        outside_dir = tmp_path / "outside"
        outside_dir.mkdir(exist_ok=True)
        (outside_dir / "secret.txt").write_text("do-not-delete")
        os.symlink(outside_dir, ws_dir / "escape_link")
        for client in (fs, fs_sh):
            for op, path, options in (
                ("readdir", "escape_link", {}),
                ("mkdir", "escape_link/newdir", {}),
                ("unlink", "escape_link/secret.txt", {}),
                ("rename", "hello.txt", {"dst": "escape_link/pwned.txt"}),
            ):
                with pytest.raises(OSError) as exc_info:
                    await client.call(op, path, **options)
                assert exc_info.value.errno == errno.EACCES
        assert (outside_dir / "secret.txt").read_text() == "do-not-delete"
    finally:
        await fs.close_reader()
        await bridge.aclose()


@pytest.mark.parametrize("worker", [True, False], ids=["worker", "sh"])
async def test_fuse_ops_dir_cache_eviction_rename_and_sparse_io(
    worker, workspace
) -> None:
    runtime, ws_dir = workspace
    bridge = ExecutionConnection(runtime)
    fs = WorkspaceFSClient(runtime, str(ws_dir), bridge=bridge if worker else None)
    try:
        (ws_dir / "present.txt").write_text("abc")
        os.mkfifo(ws_dir / "fifo")
        (ws_dir / "broken").symlink_to("missing")
        rpc = _LoopRPC(fs, asyncio.get_running_loop())
        ops = _make_fuse_ops(rpc, mountpoint=str(ws_dir))

        def check_ops() -> None:
            # 1. Evicting _stat_cache while _dir_cache is warm still finds existing child
            assert "present.txt" in ops.readdir("/", 0)
            ops._stat_cache.clear()
            assert ops.getattr("/present.txt")["st_size"] == 3

            # Linux bypasses FUSE.open entirely for a FIFO inode.
            assert not stat.S_ISFIFO(ops.getattr("/fifo")["st_mode"])
            with pytest.raises(OSError) as exc:
                ops.open("/fifo", types.SimpleNamespace(flags=os.O_RDONLY))
            assert exc.value.errno == errno.EINVAL
            for path in ("/fifo", "/broken"):
                with pytest.raises(OSError) as exc:
                    ops.create(
                        path,
                        0o600,
                        types.SimpleNamespace(flags=os.O_EXCL | os.O_WRONLY),
                    )
                assert exc.value.errno == errno.EEXIST
            with pytest.raises(OSError) as exc:
                ops.unlink("/missing")
            assert exc.value.errno == errno.ENOENT

            if os.geteuid() != 0:
                target = ws_dir / "present.txt"
                target.chmod(0o200)
                with pytest.raises(OSError) as exc:
                    ops.open(
                        "/present.txt",
                        types.SimpleNamespace(flags=os.O_RDWR | os.O_TRUNC),
                    )
                target.chmod(0o600)
                assert exc.value.errno == errno.EACCES and target.read_bytes() == b"abc"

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
            # One write spanning multiple stdin frames, including arbitrary bytes.
            payload = bytes(range(256)) * 257
            assert ops.write("/present.txt", payload, offset, fh) == len(payload)
            assert ops.read("/present.txt", len(payload), offset, fh) == payload
            ops.truncate("/present.txt", 3, fh)
            ops.release("/present.txt", fh)
            assert (ws_dir / "present.txt").read_bytes() == b"abc"

        await asyncio.to_thread(check_ops)
    finally:
        await fs.close_reader()
        await bridge.aclose()
