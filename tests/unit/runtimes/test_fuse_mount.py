"""Unit tests for `WorkspaceFuseMount`, `WorkspaceFSClient`, and FUSE tool gating."""

from __future__ import annotations

import asyncio
import errno
import os
import tempfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from verifiers.v1.harnesses.openclaw.remote import OpenClawRemoteTools
from verifiers.v1.harnesses.utils.remote_shell import (
    WorkspaceShellTools,
    shell_tool_names,
    validate_workspace_tool_paths,
)
from verifiers.v1.runtimes import SubprocessConfig, provision_runtime
from verifiers.v1.runtimes.fuse_mount import WorkspaceFSClient, WorkspaceFuseMount


async def test_workspace_fs_client_python_helper_full_crud():
    async with provision_runtime(SubprocessConfig(), name="fs-client-py") as ws:
        await ws.write("hello.txt", b"hello world\n")
        client = WorkspaceFSClient(ws, str(ws.backend.workdir))
        await client.start()
        try:
            assert not client._use_shell_fallback

            st = (await client.call("stat", "hello.txt"))["st"]
            assert st["size"] == len(b"hello world\n")

            read_resp = await client.call("read", "hello.txt", offset=6, size=5)
            import base64

            assert base64.b64decode(read_resp["data"]) == b"world"

            await client.call("mkdir", "sub", mode=0o755)
            await client.call("create", "sub/a.txt", mode=0o644, trunc=True)
            await client.call(
                "write",
                "sub/a.txt",
                offset=0,
                data=base64.b64encode(b"alpha-beta").decode("ascii"),
            )
            await client.call("truncate", "sub/a.txt", size=5)
            r2 = await client.call("read", "sub/a.txt", offset=0, size=100)
            assert base64.b64decode(r2["data"]) == b"alpha"

            await client.call("rename", "sub/a.txt", dst="sub/b.txt")
            entries = (await client.call("readdir", "sub"))["entries"]
            assert [e["name"] for e in entries] == ["b.txt"]

            await client.call("symlink", "link.txt", target="hello.txt")
            assert (await client.call("readlink", "link.txt"))["target"] == "hello.txt"

            await client.call("unlink", "sub/b.txt")
            await client.call("rmdir", "sub")

            with pytest.raises(OSError) as exc:
                await client.call("stat", "../etc/passwd")
            assert exc.value.errno == errno.EACCES
        finally:
            await client.stop()


async def test_workspace_fs_client_shell_fallback_crud():
    async with provision_runtime(SubprocessConfig(), name="fs-client-sh") as ws:
        await ws.write("hello.txt", b"hello sh\n")
        client = WorkspaceFSClient(ws, str(ws.backend.workdir))
        client._use_shell_fallback = True
        client._started = True
        import base64

        st = (await client.call("stat", "hello.txt"))["st"]
        assert st["size"] == len(b"hello sh\n")

        read_resp = await client.call("read", "hello.txt", offset=0, size=64)
        assert base64.b64decode(read_resp["data"]) == b"hello sh\n"

        await client.call("mkdir", "dir1")
        await client.call("create", "dir1/x.txt")
        await client.call(
            "write",
            "dir1/x.txt",
            offset=0,
            data=base64.b64encode(b"payload").decode("ascii"),
        )
        entries = (await client.call("readdir", "dir1"))["entries"]
        assert [e["name"] for e in entries] == ["x.txt"]

        await client.call("rename", "dir1/x.txt", dst="dir1/y.txt")
        assert await ws.read("dir1/y.txt") == b"payload"
        await client.call("unlink", "dir1/y.txt")
        await client.call("rmdir", "dir1")


async def test_fuse_mount_metadata_cache_and_invalidation():
    async with provision_runtime(SubprocessConfig(), name="fuse-cache") as ws:
        await ws.write("a.txt", b"v1")
        fuse = WorkspaceFuseMount(
            ws, remote_root=str(ws.backend.workdir), mountpoint="/tmp/unused-mnt"
        )
        await fuse.fs.start()
        try:
            st1 = await fuse._cached_stat("a.txt")
            assert st1["size"] == 2
            # Mutate directly in workspace (simulating a remote Bash command)
            await ws.write("a.txt", b"version-2")
            # Still cached until invalidated
            assert (await fuse._cached_stat("a.txt"))["size"] == 2
            fuse.invalidate_cache()
            assert (await fuse._cached_stat("a.txt"))["size"] == 9
        finally:
            await fuse.fs.stop()


def test_fuse_tool_delegation_and_path_guard():
    dummy = SimpleNamespace()
    # Claude Code delegates Read/Write/Edit/Glob/Grep/Todos/Plan to FUSE, keeps Bash/Task*
    claude = WorkspaceShellTools(runtime=dummy, harness="claude_code")  # type: ignore[arg-type]
    assert "Read" not in claude.native_tools
    assert "Edit" not in claude.native_tools
    assert "Glob" not in claude.native_tools
    assert "Grep" not in claude.native_tools
    assert "Bash" in claude.native_tools
    assert "TaskOutput" in claude.native_tools
    assert claude.native_tools == shell_tool_names("claude_code")

    # OpenClaw delegates read/write/edit/apply_patch to mounted workspace, keeps exec/process
    oc = OpenClawRemoteTools(runtime=dummy)  # type: ignore[arg-type]
    assert oc.native_tools == frozenset({"exec", "process"})

    # Bash harness delegates edit to mounted workspace, keeps bash remote
    bash = WorkspaceShellTools(runtime=dummy, harness="bash")  # type: ignore[arg-type]
    assert bash.native_tools == frozenset({"bash"})

    # Path escape guard allows workspace paths & blocks harness-secret paths
    assert (
        validate_workspace_tool_paths(
            {"file_path": "/workspace/src/a.py"}, "/workspace"
        )
        is None
    )
    assert (
        validate_workspace_tool_paths({"path": "relative/file.pdf"}, "/workspace")
        is None
    )
    assert (
        validate_workspace_tool_paths({"file_path": "/workspace"}, "/workspace") is None
    )
    assert (
        validate_workspace_tool_paths({"file_path": "/proc/self/environ"}, "/workspace")
        is not None
    )
    assert (
        validate_workspace_tool_paths(
            {"path": "/workspace/../tmp/vf-session/boot.json"}, "/workspace"
        )
        is not None
    )
    assert validate_workspace_tool_paths({"cwd": "/etc"}, "/workspace") is not None
    assert (
        validate_workspace_tool_paths(
            {"patch": "*** Begin Patch\n*** Update File: /etc/passwd\n*** End Patch"},
            "/workspace",
        )
        is not None
    )


def test_docker_split_shares_named_workspace_volume(monkeypatch):
    """Split Docker deployments attach one named volume at `workdir` across both
    workspace and harness containers and start the workspace first to seed it."""
    from verifiers.v1.configs.runtime import DockerConfig
    from verifiers.v1.runtimes import DockerBackend, strategies
    from verifiers.v1.runtimes.deployment import Deployment, HarnessSpec

    started: list[tuple[str, str | None, bool]] = []

    async def fake_ensure_image(image: str) -> str:
        return image

    async def fake_start(self: DockerBackend) -> None:
        started.append((self.name, self._workspace_volume, self._owns_workspace_volume))

    async def fake_stop(self: DockerBackend) -> None:
        return

    monkeypatch.setattr(strategies, "_ensure_docker_harness_image", fake_ensure_image)
    monkeypatch.setattr(DockerBackend, "start", fake_start)
    monkeypatch.setattr(DockerBackend, "stop", fake_stop)

    async def run() -> None:
        ws = DockerBackend(DockerConfig(workdir="/workspace"), name="ws")
        dep = Deployment(ws, harness=HarnessSpec())
        await dep.start()
        try:
            assert isinstance(dep.harness_backend, DockerBackend)
            assert ws._workspace_volume is not None
            assert ws._owns_workspace_volume is True
            assert dep.harness_backend._workspace_volume == ws._workspace_volume
            assert dep.harness_backend._owns_workspace_volume is False
            # Workspace starts first to populate the volume from the task image.
            assert [name for name, _, _ in started] == ["ws", "ws-harness"]
        finally:
            await dep.close()

    asyncio.run(run())


async def test_fuse_kernel_mount_end_to_end():
    """Run a real kernel FUSE mount when the process has CAP_SYS_ADMIN and /dev/fuse."""
    if os.geteuid() != 0 or not os.path.exists("/dev/fuse"):
        pytest.skip("real kernel FUSE mount test requires root and /dev/fuse")
    async with provision_runtime(SubprocessConfig(), name="fuse-e2e") as ws:
        await ws.write("doc.txt", b"hello fuse\n")
        mount_dir = tempfile.mkdtemp(prefix="vf-fuse-unit-")
        fuse = WorkspaceFuseMount(
            ws, remote_root=str(ws.backend.workdir), mountpoint=mount_dir
        )
        await fuse.mount()
        try:
            proc = await asyncio.create_subprocess_exec(
                os.sys.executable,
                "-c",
                f"""
from pathlib import Path
p = Path({mount_dir!r})
assert (p / "doc.txt").read_text() == "hello fuse\\n"
(p / "written.txt").write_text("from harness\\n")
assert (p / "written.txt").read_text() == "from harness\\n"
""",
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            _, err = await asyncio.wait_for(proc.communicate(), timeout=15)
            assert proc.returncode == 0, err.decode()
            assert await ws.read("written.txt") == b"from harness\n"

            # Verify immediate read-after-write consistency when the workspace VM
            # modifies a file directly (simulating a remote Bash call) followed by
            # `invalidate_cache()` — kernel entry/attr TTL must be 0 so no stale
            # dentry or size is served.
            await ws.write("doc.txt", b"updated-from-remote-bash-longer\n")
            fuse.invalidate_cache()
            proc2 = await asyncio.create_subprocess_exec(
                os.sys.executable,
                "-c",
                f"""
from pathlib import Path
p = Path({mount_dir!r})
assert (p / "doc.txt").read_text() == "updated-from-remote-bash-longer\\n"
""",
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            _, err2 = await asyncio.wait_for(proc2.communicate(), timeout=15)
            assert proc2.returncode == 0, err2.decode()
        finally:
            await fuse.unmount()
            Path(mount_dir).rmdir()
