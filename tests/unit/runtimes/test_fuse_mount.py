"""Unit tests for workspace FUSE gating, bounds, error mapping, and POSIX semantics."""

from __future__ import annotations

import asyncio
import base64
import ctypes
import errno
import json
import os
import socket
import stat
import sys
import types
from typing import Any
from unittest.mock import MagicMock

import pytest

from verifiers.v1.configs.harness import HarnessConfig
from verifiers.v1.configs.runtime import DockerConfig
from verifiers.v1.errors import SandboxError
from verifiers.v1.harness import Harness
from verifiers.v1.harnesses import (
    BashHarness,
    BashHarnessConfig,
)
from verifiers.v1.runtimes import SubprocessConfig, fuse_mount, provision_runtime
from verifiers.v1.runtimes.backends.docker import DockerBackend
from verifiers.v1.runtimes.deployment import HarnessSpec
from verifiers.v1.runtimes.execution import ExecutionConnection
from verifiers.v1.runtimes.fuse_mount import (
    _MAX_STAT_CACHE_ENTRIES,
    WorkspaceFSClient,
    WorkspaceFuseMount,
    _FuseClient,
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
        async def launch(self, env):
            raise NotImplementedError

    assert not BareHarness(HarnessConfig()).needs_workspace_fs
    assert not BashHarness(BashHarnessConfig(edit=False)).needs_workspace_fs
    assert BashHarness(BashHarnessConfig()).needs_workspace_fs
    mounted = {
        name
        for name in builtin_harness_ids()
        if load_harness(harness_config_type(name)(id=name)).needs_workspace_fs
    }
    assert mounted == {
        "antigravity",
        "bash",
        "claude-code",
        "deepseek",
        "hermes-agent",
        "kimi-code",
        "openclaw",
        "opencode",
        "pi",
        "stirrup",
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
    d = ws.deploy()
    try:
        await d.start(HarnessSpec(needs_workspace_fs=needs_fs))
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


@pytest.mark.parametrize(
    "workdir",
    [
        "/",
        "//",
        "/app/..",
        "app",
        "/tmp",
        "/var",
        "/var/tmp/vf",
        "/root",
        "/root/.config",
        "/root/.local/bin",
        "/usr/local/bin",
        "/proc/self",
    ],
)
async def test_workspace_cannot_cover_private_harness_files(monkeypatch, workdir):
    workspace = DockerBackend(DockerConfig(workdir=workdir))

    async def start(backend):
        assert backend is workspace  # Fail before starting the trusted container.

    monkeypatch.setattr(DockerBackend, "start", start)
    monkeypatch.setattr(DockerBackend, "cleanup", lambda self: None)
    deployment = workspace.deploy()
    with pytest.raises(SandboxError, match="workspace mount"):
        await deployment.start(HarnessSpec(needs_workspace_fs=True))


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
async def fs_worker():
    async with provision_runtime(SubprocessConfig()) as runtime:
        root = runtime.backend.workdir
        bridge = ExecutionConnection(runtime)
        fs = WorkspaceFSClient(bridge, str(root))
        try:
            yield root, fs, bridge
        finally:
            await fs.close_reader()
            await bridge.aclose()


async def _call(fs, op, *args, **kwargs):
    return fuse_mount._fs_result(op, json.loads(await fs.request(op, *args, **kwargs)))


@pytest.fixture
async def mounted_workspace(fs_worker):
    root, fs, _ = fs_worker
    mount = WorkspaceFuseMount(MagicMock(), fs, mountpoint=str(root))
    client = _FuseClient(await mount.listen())
    try:
        yield root, fs, _make_fuse_ops(client, mountpoint=str(root))
    finally:
        client.close()
        await mount.unmount()


@pytest.mark.skipif(sys.platform != "linux", reason="Linux abstract sockets")
async def test_handoff_pins_open_file_until_receiver_takes_ownership(mounted_workspace):
    root, _, ops = mounted_workspace
    path = root / "original"
    path.write_bytes(b"initial")
    token = os.urandom(36)
    fi = types.SimpleNamespace(flags=os.O_WRONLY | os.O_APPEND)

    def handoff():
        ops.open("/original", fi)
        path.rename(root / "moved")
        path.write_bytes(b"replacement")
        data = ctypes.create_string_buffer(token)
        with pytest.raises(FuseOSError) as exc:
            ops.ioctl("/original", 0, None, fi, 0, data)
        assert exc.value.errno == errno.ENOTTY
        ops.ioctl("/original", 0x40245601, None, fi, 0, data)
        ops.release("/original", fi)
        with pytest.raises(FuseOSError) as exc:
            ops.ioctl("/original", 0x40245601, None, fi, 0, data)
        assert exc.value.errno == errno.EBADF

    with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as receiver:
        receiver.bind(b"\0vf-" + token[:16].hex().encode())
        receiver.settimeout(2)
        await asyncio.to_thread(handoff)
        data, (fd,), _, _ = socket.recv_fds(receiver, 20, 1)
        try:
            assert data == token[16:]
            with pytest.raises(OSError) as exc:
                os.read(fd, 1)
            assert exc.value.errno == errno.EBADF
            os.write(fd, b"!")
        finally:
            os.close(fd)
    assert (root / "moved").read_bytes() == b"initial!"
    assert path.read_bytes() == b"replacement"


async def test_lost_workspace_reply_retries_reads_but_never_appends_twice(tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    calls = []
    deadlines = []
    transports = []

    async def handle(reader, writer):
        try:
            while line := await reader.readline():
                transports.append(writer)
                body = json.loads(line)
                op = body["op"]
                calls.append(op)
                deadlines.append(body["expires"])
                if calls.count(op) == 1:
                    return
                writer.write(b'{"ok":true}\n')
                await writer.drain()
        finally:
            writer.close()

    path = str(tmp_path / "fs.sock")
    async with await asyncio.start_unix_server(handle, path):
        client = _FuseClient(path)
        with pytest.raises(OSError) as exc:
            await asyncio.to_thread(client.call, "write", fh=1, offset=0, data="WA==")
        assert exc.value.errno == errno.EIO
        assert await asyncio.to_thread(client.call, "stat", "file") == {}
        # ctypes callbacks may arrive on a fresh Python thread on each syscall.
        with ThreadPoolExecutor(1) as pool:
            await asyncio.get_running_loop().run_in_executor(pool, client.call, "stat")
        assert transports[-1] is transports[-2]
        # If the server has expired the idle socket, reconnect *before*
        # sending a write that cannot safely be retried.
        transports[-1].close()
        await asyncio.sleep(0)
        await asyncio.to_thread(client.call, "write", fh=1, offset=0, data="WA==")
        client.close()
    assert calls == ["write", "stat", "stat", "stat", "write"]
    assert deadlines[1] == deadlines[2]


def _file_stat(size=0):
    # Compact stat fields follow the worker metadata order.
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


@pytest.mark.parametrize("timeout", [True, False])
async def test_worker_failure_trips_circuit(mounted_workspace, monkeypatch, timeout):
    _, fs, ops = mounted_workspace
    await fs.start_worker()
    # Time out the active worker, independently of thread and socket scheduling.
    monkeypatch.setattr(fuse_mount, "_time_left", lambda _: 0.05)
    started = cancelled = 0

    async def fail(*args, **kwargs):
        nonlocal started, cancelled
        started += 1
        if not timeout:
            raise SandboxError("workspace sandbox terminated (OOM)")
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            cancelled += 1
            raise

    monkeypatch.setattr(fs, "_call_worker", fail)
    for i in range(5):
        with pytest.raises(FuseOSError) as error:
            await asyncio.to_thread(ops.getattr, f"/file{i}")
        assert error.value.errno == (
            errno.ETIMEDOUT if timeout and i == 0 else errno.EIO
        )
    assert started == (1 if timeout else 3)
    assert cancelled == int(timeout)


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

    (ws_dir / "sub").mkdir()
    (ws_dir / "alias").symlink_to(".")
    (ws_dir / "indirect").symlink_to("alias/../harness_secret.txt")
    (ws_dir / "escape_abs").symlink_to(outside_secret)
    (ws_dir / "escape_rel").symlink_to("../../../../harness_secret.txt")
    (ws_dir / "dev_zero").symlink_to("/dev/zero")
    (ws_dir / "safe_rel").symlink_to("safe.txt")

    def check_symlinks() -> None:
        for path in ("/escape_abs", "/escape_rel", "/indirect"):
            with pytest.raises(FuseOSError) as error:
                ops.readlink(path)
            assert error.value.errno == errno.EACCES

        for target in (str(outside_secret), "alias/../file", f"{ws_dir}/alias/../file"):
            with pytest.raises(FuseOSError) as error:
                ops.symlink("/new_escape", target)
            assert error.value.errno == errno.EACCES

        assert ops.readlink("/safe_rel") == "safe.txt"
        ops.symlink("/sub/sibling", "../safe.txt")
        assert ops.readlink("/sub/sibling") == "../safe.txt"
        ops.symlink("/safe_abs", str(inside_file))
        assert ops.readlink("/safe_abs") == str(inside_file)

    await asyncio.to_thread(check_symlinks)

    # WorkspaceFSClient independently guards files opened by the worker.
    with pytest.raises(OSError) as e4:
        await _call(fs, "open", "escape_abs", flags=os.O_RDONLY, mode=0)
    assert e4.value.errno == errno.EACCES

    with pytest.raises(OSError) as e5:
        await _call(fs, "open", "dev_zero", flags=os.O_RDONLY, mode=0)
    assert e5.value.errno in (errno.EACCES, errno.EINVAL)

    handle = await _call(fs, "open", "safe_rel", flags=os.O_RDONLY, mode=0)
    ok = await _call(fs, "read", **handle, size=32, offset=0)
    assert base64.b64decode(ok["data"]) == b"hello safe"
    await _call(fs, "release", **handle)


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
        await hs_mod._run_daemon(tmp_path)


async def test_root_metadata_does_not_require_access_to_its_parent(mounted_workspace):
    root, _, ops = mounted_workspace
    await asyncio.to_thread(ops.chown, "/", os.getuid(), os.getgid())
    await asyncio.to_thread(ops.utimens, "/", (111, 222))
    assert root.stat().st_mtime == 222
    with pytest.raises(FuseOSError) as exc:
        await asyncio.to_thread(ops.rmdir, "/")
    assert exc.value.errno == errno.EACCES


async def test_unlinked_open_file_is_removed_and_stays_usable(
    mounted_workspace, monkeypatch
):
    import resource

    root, _, ops = mounted_workspace
    mounted = {}

    def fake_fuse(operations, mountpoint, **kwargs):
        mounted.update(kwargs, nullpath=getattr(operations, "flag_nullpath_ok", 0))

    monkeypatch.setattr(sys.modules["fuse"], "FUSE", fake_fuse, raising=False)
    monkeypatch.setattr(resource, "setrlimit", lambda *_: None)
    monkeypatch.setenv("FUSE_THREAD_STACK", "")
    monkeypatch.setattr(sys, "argv", ["fuse_mount", str(root), str(root / "sock")])
    fuse_mount._main()
    # libfuse would otherwise rename the file to .fuse_hidden* in the workspace.
    assert mounted.get("hard_remove") and mounted["nullpath"]

    def exercise() -> None:
        fi = types.SimpleNamespace(flags=os.O_RDWR)
        ops.create("/log", 0o644, fi)
        ops.unlink("/log")
        assert os.listdir(root) == []
        # libfuse passes no path for descriptor calls on an unlinked file.
        assert ops.write(None, b"kept", 0, fi) == 4
        ops.truncate(None, 3, fi)
        ops.fsync(None, 0, fi)
        assert ops.getattr(None, fi)["st_size"] == 3
        assert ops.read(None, 8, 0, fi) == b"kep"
        ops.release(None, fi)

    await asyncio.to_thread(exercise)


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


@pytest.mark.parametrize("limit", [3, 100])
async def test_stat_read_ahead_is_bounded_positive_and_short_lived(
    mounted_workspace, monkeypatch, limit
):
    root, fs, ops = mounted_workspace
    monkeypatch.setattr(fuse_mount, "_MAX_CACHED_CHILDREN", limit)
    for name in "abcdef":
        (root / name).touch()
    for name in "aabc":
        assert "peers" not in await _call(fs, "stat", name)
    now = 10.0
    monkeypatch.setattr(
        fuse_mount,
        "time",
        types.SimpleNamespace(
            monotonic=lambda: now,
            time=fuse_mount.time.time,
            perf_counter=fuse_mount.time.perf_counter,
        ),
    )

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


@pytest.mark.parametrize("mode", ["worker", "wide"])
async def test_large_directory_keeps_all_names_without_caching_stats(
    mounted_workspace, monkeypatch, mode
):
    root, _, ops = mounted_workspace
    if mode == "wide":
        monkeypatch.setattr(fuse_mount, "_MAX_FS_REPLY_BYTES", 160)
    else:
        monkeypatch.setattr(fuse_mount, "_MAX_CACHED_CHILDREN", 2)
    names = {"a", "b", "c", "tab\tline\n"}
    for name in names:
        (root / name).write_text("hello")
    assert set(await asyncio.to_thread(ops.readdir, "/", 0)) == names | {".", ".."}
    assert not ops._dir_cache
    assert (await asyncio.to_thread(ops.getattr, "/b"))["st_size"] == 5


async def test_request_delayed_at_loopback_cannot_get_a_fresh_timeout(fs_worker):
    root, fs, _ = fs_worker
    with pytest.raises(OSError) as expired:
        await _call(fs, "mkdir", "late", mode=0o755, expires=1.0)
    assert expired.value.errno == errno.ETIMEDOUT
    assert fs._opening is None and not (root / "late").exists()


async def test_worker_start_failure_prevents_workspace_mutation(fs_worker):
    root, fs, _ = fs_worker
    fs.python = "/bin/false"
    with pytest.raises(OSError, match="worker failed to start"):
        await _call(fs, "mkdir", "unexpected", mode=0o755)
    assert not (root / "unexpected").exists()


async def test_repeated_timeouts_share_one_worker_start(fs_worker, monkeypatch):
    root, fs, bridge = fs_worker
    (root / "ready").touch()
    async with bridge._open_lock:
        with monkeypatch.context() as patch:
            patch.setattr(fuse_mount, "FUSE_OP_TIMEOUT", 0.1)
            for _ in range(3):
                with pytest.raises(OSError) as exc:
                    await _call(fs, "stat", "ready")
                assert exc.value.errno == errno.ETIMEDOUT
            assert len(bridge._active_mutations) == 1
    await _call(fs, "stat", "ready")
    assert len(bridge.workers) == 1


async def test_timed_out_write_does_not_run_when_worker_input_unblocks(
    fs_worker, monkeypatch
):
    root, fs, bridge = fs_worker
    (root / "ready").touch()
    await _call(fs, "stat", "ready")
    async with fs._sending:
        with monkeypatch.context() as patch:
            patch.setattr(fuse_mount, "FUSE_OP_TIMEOUT", 0.05)
            with pytest.raises(OSError) as exc:
                await _call(fs, "mkdir", "late", mode=0o755)
        assert exc.value.errno == errno.ETIMEDOUT
        assert not fs._pending
        assert not bridge._active_mutations
    await _call(fs, "stat", "ready")
    assert not (root / "late").exists()


async def test_worker_rejects_a_write_delivered_after_timeout(fs_worker, monkeypatch):
    root, fs, bridge = fs_worker
    target = root / "data"
    target.write_bytes(b"abc")
    handle = await _call(
        fs, "open", target.name, flags=os.O_WRONLY | os.O_APPEND, mode=0
    )
    (worker,) = bridge.workers.values()
    sent = []

    async def delay(data, **kwargs):
        sent.append((data, kwargs))

    with monkeypatch.context() as patch:
        patch.setattr(fuse_mount, "FUSE_OP_TIMEOUT", 0.05)
        patch.setattr(worker.process, "write", delay)
        with pytest.raises(OSError) as exc:
            await _call(fs, "write", **handle, offset=0, data="WA==")
    assert exc.value.errno == errno.ETIMEDOUT
    # Transport accepted the input, but the workspace worker was suspended.
    [(data, kwargs)] = sent
    await worker.process.write(data, **kwargs)
    await _call(fs, "write", **handle, offset=0, data="WQ==")
    await _call(fs, "release", **handle)
    assert target.read_bytes() == b"abcY"


@pytest.mark.parametrize("failure", ["error", "timeout", "cancel"])
async def test_open_reply_before_lost_send_acknowledgement(
    fs_worker, monkeypatch, failure
):
    root, fs, bridge = fs_worker
    (root / "ready").touch()
    await _call(fs, "stat", "ready")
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
        opened = _call(fs, "open", "ready", mode=0, flags=os.O_RDONLY)
        if failure != "cancel":
            handle = await opened
        else:
            with pytest.raises(asyncio.CancelledError):
                await opened
    if failure == "cancel":
        with pytest.raises(OSError) as closed:
            await _call(fs, "fstat", fh=1)
        assert closed.value.errno == errno.EBADF
    else:
        await _call(fs, "fstat", **handle)
        await _call(fs, "release", **handle)


async def test_lost_opens_and_closes_are_reaped_on_next_request(fs_worker, monkeypatch):
    root, fs, _ = fs_worker
    (root / "held").touch()
    keep = await _call(fs, "open", "held", flags=os.O_RDONLY, mode=0)
    closing = await _call(fs, "open", "held", flags=os.O_RDONLY, mode=0)
    with monkeypatch.context() as patch:
        patch.setattr(fuse_mount, "FUSE_OP_TIMEOUT", 0.1)
        async with fs._sending:
            with pytest.raises(OSError, match="timed out"):
                await _call(fs, "release", **closing)
    # Lose the reply after the open succeeds, even on a busy test runner.
    with monkeypatch.context() as patch:
        frame = asyncio.get_running_loop().create_future()
        patch.setattr(fs, "_deliver", frame.set_result)
        opening = asyncio.create_task(
            _call(fs, "open", "held", flags=os.O_RDONLY, mode=0)
        )
        late = await asyncio.wait_for(frame, 5)
        opening.cancel()
        with pytest.raises(asyncio.CancelledError):
            await opening
    fs._deliver(late)
    for fh in (closing["fh"], json.loads(late.partition(b" ")[2])["fh"]):
        with pytest.raises(OSError) as closed:
            await _call(fs, "fstat", fh=fh)
        assert closed.value.errno == errno.EBADF
    await _call(fs, "fstat", **keep)
    await _call(fs, "release", **keep)
    assert not fs._releases


async def test_release_does_not_wait_for_the_worker_to_run(fs_worker, monkeypatch):
    root, fs, bridge = fs_worker
    (root / "held").touch()
    handle = await _call(fs, "open", "held", flags=os.O_RDONLY, mode=0)
    (worker,) = bridge.workers.values()
    queued = []

    async def accept(data, **options):
        queued.append((data, options))

    with monkeypatch.context() as patch:
        patch.setattr(fuse_mount, "FUSE_OP_TIMEOUT", 0.1)
        patch.setattr(worker.process, "write", accept)
        assert await _call(fs, "release", **handle) == {}
    assert not fs._pending
    [(data, options)] = queued
    await worker.process.write(data, **options)
    with pytest.raises(OSError) as closed:
        await _call(fs, "fstat", **handle)
    assert closed.value.errno == errno.EBADF


async def test_worker_batches_queued_reads_in_order_around_a_write(
    fs_worker, monkeypatch
):
    root, fs, bridge = fs_worker
    (root / "file").write_bytes(b"A")
    handle = await _call(fs, "open", "file", flags=os.O_RDWR, mode=0)
    (worker,) = bridge.workers.values()
    send = worker.process.write
    sizes = []
    gate = asyncio.Event()

    async def delayed(data, **kwargs):
        sizes.append(data.count(b"\n"))
        await gate.wait()
        await send(data, **kwargs)

    async def read():
        result = await _call(fs, "read", **handle, offset=0, size=1)
        return base64.b64decode(result["data"])

    monkeypatch.setattr(worker.process, "write", delayed)
    async with asyncio.timeout(3):
        calls = asyncio.gather(
            read(),
            read(),
            read(),
            _call(fs, "write", **handle, offset=0, data="Qg=="),
            read(),
            read(),
        )
        while len(fs._pending) < 6:
            await asyncio.sleep(0)
        gate.set()
        assert await calls == [b"A", b"A", b"A", {"written": 1}, b"B", b"B"]
    assert sizes == [1, 2, 1, 2]
    await _call(fs, "release", **handle)


async def test_oversized_reply_resynchronizes_before_next_read(fs_worker, monkeypatch):
    root, fs, _ = fs_worker
    (root / "large").write_bytes(b"x" * 262144)
    handle = await _call(fs, "open", "large", flags=os.O_RDONLY, mode=0)
    monkeypatch.setattr(fuse_mount, "_MAX_FS_REPLY_BYTES", 512)
    with pytest.raises(OSError) as exc:
        await _call(fs, "read", **handle, offset=0, size=262144)
    assert exc.value.errno == errno.EOVERFLOW
    small = await _call(fs, "read", **handle, offset=0, size=3)
    assert base64.b64decode(small["data"]) == b"xxx"
    await _call(fs, "release", **handle)
    assert not fs._pending


async def test_persistent_fs_worker_over_execution_bridge(fs_worker, tmp_path) -> None:
    ws_dir, fs, bridge = fs_worker
    (ws_dir / "hello.txt").write_text("from worker")

    # Multiple calls execute over one persistent stdio worker (0 per-op process spawns)
    st = await _call(fs, "stat", "hello.txt")
    assert fuse_mount._to_fuse_stat(st["st"])["st_size"] == 11
    entries = await _call(fs, "readdir", "")
    assert entries["entries"]["hello.txt"] == st["st"]
    handle = await _call(
        fs, "open", "out.bin", flags=os.O_CREAT | os.O_RDWR, mode=0o600
    )
    await _call(
        fs,
        "write",
        **handle,
        offset=0,
        data=base64.b64encode(b"0123456789").decode("ascii"),
    )
    ranged = await _call(fs, "read", **handle, offset=3, size=4)
    assert base64.b64decode(ranged["data"]) == b"3456"
    await _call(fs, "release", **handle)
    (worker,) = bridge.workers.values()
    assert not worker.streams  # No HTTP replay queues for the local FUSE reader.

    # Symlinks escaping the workspace root must be blocked on readdir/mkdir/unlink/rename
    outside_dir = tmp_path / "outside"
    outside_dir.mkdir(exist_ok=True)
    (outside_dir / "secret.txt").write_text("do-not-delete")
    os.symlink(outside_dir, ws_dir / "escape_link")
    for op, path, options in (
        ("readdir", "escape_link", {}),
        ("mkdir", "escape_link/newdir", {}),
        ("unlink", "escape_link/secret.txt", {}),
        ("rename", "hello.txt", {"dst": "escape_link/pwned.txt"}),
    ):
        with pytest.raises(OSError) as exc_info:
            await _call(fs, op, path, **options)
        assert exc_info.value.errno == errno.EACCES
    assert (outside_dir / "secret.txt").read_text() == "do-not-delete"


async def test_fuse_ops_dir_cache_eviction_rename_and_sparse_io(
    mounted_workspace,
) -> None:
    ws_dir, _, ops = mounted_workspace
    (ws_dir / "present.txt").write_text("abc")
    os.mkfifo(ws_dir / "fifo")
    (ws_dir / "broken").symlink_to("missing")

    def check_ops() -> None:
        assert ops.getattr("/")["st_mode"] == ws_dir.stat().st_mode
        assert ops.statfs("/")["f_blocks"] == os.statvfs(ws_dir).f_blocks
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
        assert ops.getattr("/new.txt")["st_size"] == 5
        ops.write("/old.txt", b"-second", 5, fh)
        assert ops.getattr("/new.txt")["st_size"] == 12
        ops.release("/new.txt", fh)
        assert not (ws_dir / "old.txt").exists()
        assert (ws_dir / "new.txt").read_bytes() == b"first-second"
        assert (ws_dir / "new.txt").stat().st_mode & 0o777 == 0o600

        # 3. A stale cached size must not limit a read or cause whole-file I/O.
        offset = 10 * 1024 * 1024
        (ws_dir / "alias.txt").hardlink_to(ws_dir / "present.txt")
        assert ops.getattr("/alias.txt")["st_size"] == 3
        ops.open("/present.txt", fh)
        with (ws_dir / "present.txt").open("r+b") as f:
            f.seek(offset)
            f.write(b"xyz")
        assert ops.read("/present.txt", 3, offset, fh) == b"xyz"
        ops.write("/present.txt", b"Z", offset + 1, fh)
        assert ops.getattr("/present.txt", fh)["st_size"] == offset + 3
        assert ops.getattr("/alias.txt")["st_size"] == offset + 3
        # One write spanning multiple stdin frames, including arbitrary bytes.
        payload = bytes(range(256)) * 257
        assert ops.write("/present.txt", payload, offset, fh) == len(payload)
        assert ops.read("/present.txt", len(payload), offset, fh) == payload
        ops.truncate("/present.txt", 3, fh)
        ops.release("/present.txt", fh)
        assert (ws_dir / "present.txt").read_bytes() == b"abc"

    await asyncio.to_thread(check_ops)
