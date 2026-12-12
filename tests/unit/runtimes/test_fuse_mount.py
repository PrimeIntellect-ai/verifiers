"""Unit tests for workspace FUSE gating, bounds, error mapping, and POSIX semantics."""

from __future__ import annotations

import asyncio
import base64
import errno
import os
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
        assert harness.config.gpu is None
        assert (
            harness.config.image
            == "ghcr.io/primeintellect-ai/verifiers-harness-base:v1"
        )
        assert (harness.config.cpu, harness.config.memory) == (2, 4)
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
    # A directory is indexed once, including children beyond the individual stat limit.
    assert not ops._stat_cache
    assert ops.getattr("/0")["st_mode"] == 0o100644
    with pytest.raises(OSError) as exc:
        ops.getattr("/output")
    assert exc.value.errno == errno.ENOENT
    directory.created = True
    assert ops.getattr("/output")["st_size"] == 42


def test_fuse_limits_individual_stats_and_rechecks_after_invalidation(
    tmp_path, monkeypatch
):

    size = 1

    def stat(*args):
        return {"st": {"mode": 0o100644, "size": size}}

    marker = tmp_path / "invalidate"
    monkeypatch.setattr(fuse_mount, "_MAX_STAT_CACHE_ENTRIES", 2)
    ops = fuse_mount._make_fuse_ops(
        types.SimpleNamespace(call=stat), invalidate_file=str(marker)
    )
    for name in ("a", "b", "c"):
        assert ops.getattr("/sub/" + name)["st_size"] == 1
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
    tricky_nl = "has\nnewline.txt"
    (ws_dir / tricky_tab).write_text("t")
    (ws_dir / tricky_nl).write_text("n")
    (ws_dir / "old_dir").mkdir()
    (ws_dir / "old_dir" / "nested.txt").write_text("initial")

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


async def test_persistent_fs_worker_over_execution_bridge_and_fallback(
    workspace, tmp_path
) -> None:
    from verifiers.v1.runtimes.execution import ExecutionConnection

    with pytest.raises(ValueError, match="loopback /workspace-fs url"):
        await WorkspaceFuseMount(mountpoint="/tmp/unused", url="", secret="").mount()

    rt, ws_dir = workspace
    (ws_dir / "hello.txt").write_text("from worker")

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
    from verifiers.v1.runtimes.execution import ExecutionConnection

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
            ops.truncate("/present.txt", 3, fh)
            ops.release("/present.txt", fh)
            assert (ws_dir / "present.txt").read_bytes() == b"abc"

        await asyncio.to_thread(check_ops)
    finally:
        await fs.close_reader()
        await bridge.aclose()
