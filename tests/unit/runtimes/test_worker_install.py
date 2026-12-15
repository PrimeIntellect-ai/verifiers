import io
import shutil
import sys
import tarfile

import pytest

from verifiers.v1.runtimes import (
    Runtime,
    SubprocessConfig,
    provision_runtime,
    worker_install,
)


def test_bootstrap_includes_dynamic_stdlib_modules(tmp_path, monkeypatch):
    monkeypatch.setattr(worker_install, "standalone_python", lambda *_: tmp_path)
    python = tmp_path / "bin/python3.14"
    python.parent.mkdir()
    python.touch()
    lib = tmp_path / "lib/python3.14/lib-dynload"
    lib.mkdir(parents=True)
    needed = {"zlib", "_struct", "binascii", "_json"}
    for name in needed | {"_tkinter"}:
        (lib / f"{name}.cpython-314-x86_64-linux-gnu.so").write_bytes(name.encode())
    files = worker_install.bootstrap_files.__wrapped__(
        worker_install.WorkerPlatform("x86_64", "gnu")
    )
    assert {
        data.decode() for path, data in files.items() if path.endswith(".so")
    } == needed


@pytest.mark.parametrize("mode", ["direct", "offline", "minimal"])
async def test_worker_archive_install(monkeypatch, tmp_path, mode):
    """Direct tar downloads and offline uploads work without guest Python."""
    files = {"bin/worker": b"A" * 1024 + b"B" * 2048, "res/helper": b"echo ok\n"}
    prefix = "package/vendor/x86_64/"
    archive = tmp_path / "package.tgz"
    with tarfile.open(archive, "w:gz") as tar:
        for name, content in {**files, "bin/unrelated": b"unused"}.items():
            info = tarfile.TarInfo(prefix + name)
            info.size = len(content)
            tar.addfile(info, io.BytesIO(content))

    tools = tmp_path / "bin"
    tools.mkdir()
    for tool in (
        "sh",
        "uname",
        "mkdir",
        "rm",
        "mv",
        "chmod",
        "cat",
        "dirname",
        "gzip",
        "tar",
    ):
        if mode == "minimal" and tool in {"tar", "gzip"}:
            continue
        (tools / tool).symlink_to(shutil.which(tool))
    if mode == "direct":
        curl = tools / "curl"
        curl.write_text('#!/bin/sh\ncat "$ARCHIVE"\n')
        curl.chmod(0o755)

    downloads = []

    def fetch(url, **kwargs):
        downloads.append(url)
        return archive.read_bytes()

    monkeypatch.setattr(worker_install, "download", fetch)
    # Substitute the local interpreter so this test never downloads Python.
    monkeypatch.setattr(
        worker_install,
        "bootstrap_files",
        lambda _: {"bin/python": f'#!/bin/sh\nexec "{sys.executable}" "$@"\n'.encode()},
    )
    monkeypatch.setattr(worker_install, "_CACHE", tmp_path / "cache")
    monkeypatch.setattr(worker_install, "_MIN_CHUNK", 8)
    writes = []
    upload = Runtime.write

    async def record(runtime, path, data):
        writes.append(path)
        await upload(runtime, path, data)

    monkeypatch.setattr(Runtime, "write", record)
    url = archive.as_uri()
    async with provision_runtime(
        SubprocessConfig(), env={"PATH": str(tools), "ARCHIVE": str(archive)}
    ) as rt:
        # One executable alone must not make a partial install look complete.
        partial = tmp_path / "second/bin/worker"
        partial.parent.mkdir(parents=True)
        partial.touch(mode=0o755)
        for target in (tmp_path / "first", tmp_path / "second"):
            await worker_install.install_worker(
                rt,
                directory=str(target),
                url=url,
                prefix=prefix,
                files=tuple(files),
            )
            for name, content in files.items():
                assert (target / name).read_bytes() == content
                assert (target / name).stat().st_mode & 0o111
            assert not (target / "bin/unrelated").exists()
            worker_install._chunks.cache_clear()  # force a disk cache hit
    if mode == "direct":
        assert not downloads and not writes
    else:
        assert downloads == [url]
        assert len(writes) > 2 * len(files)
    assert not list(tmp_path.glob(".vf-worker-*"))


async def test_interrupted_upload_preserves_existing_install(monkeypatch, tmp_path):
    target = tmp_path / "worker"
    target.mkdir()
    (target / "original").write_bytes(b"old")
    monkeypatch.setattr(worker_install, "_CACHE", tmp_path / "cache")
    write = Runtime.write

    async def fail_after_write(runtime, path, data):
        await write(runtime, path, data)
        raise OSError("upload interrupted")

    monkeypatch.setattr(Runtime, "write", fail_after_write)
    async with provision_runtime(SubprocessConfig()) as runtime:
        with pytest.raises(OSError, match="interrupted"):
            await worker_install.install_worker(
                runtime,
                directory=str(target),
                files=("bin/worker",),
                build=lambda path, platform: path.write_bytes(b"part"),
            )
    assert (target / "original").read_bytes() == b"old"
    assert not list(tmp_path.glob(".vf-worker-*"))


@pytest.mark.parametrize("version", [(3, 6), (3, 7)])
async def test_workspace_python_rejects_interpreters_older_than_the_worker(
    monkeypatch, tmp_path, version
):
    tools = tmp_path / "bin"
    tools.mkdir()
    for tool in ("sh", "uname"):
        (tools / tool).symlink_to(shutil.which(tool))
    old = tools / "python3"
    old.write_text(
        f'#!/bin/sh\nexec "{sys.executable}" -I -S -c "import sys; '
        f"sys.version_info = {version}; sys.executable = '/old/python3'; "
        f'exec(sys.argv.pop(1))" "$4"\n'
    )
    old.chmod(0o755)

    class Bootstrapped(Exception):
        pass

    def bootstrap(platform):
        raise Bootstrapped

    monkeypatch.setattr(worker_install, "bootstrap_files", bootstrap)
    async with provision_runtime(SubprocessConfig(), env={"PATH": str(tools)}) as rt:
        try:
            found = await worker_install.workspace_python(rt)
        except Bootstrapped:
            found = None
    # A rejected interpreter falls through to the next candidate or the bundle.
    assert (found == "/old/python3") == (version >= (3, 7))
