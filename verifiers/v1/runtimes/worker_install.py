"""Stage native workers in Linux workspaces, including offline and minimal images."""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import io
import subprocess
import tempfile
import uuid
import zipfile
from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path, PurePosixPath
from weakref import WeakValueDictionary

import httpx

from verifiers.v1.errors import HarnessError
from verifiers.v1.runtimes.runtime import Runtime
from verifiers.v1.utils.aio import run_concurrently, run_shielded
from verifiers.v1.utils.paths import CACHE_DIR

# Detect the workspace ABI, independently of the evaluator's OS and architecture.
PLATFORM_PROBE = """
arch=$(uname -m)
libc=gnu
for loader in /lib/ld-musl-*.so*; do
    if [ -e "$loader" ]; then libc=musl; fi
done
printf '%s %s\\n' "$arch" "$libc"
"""


@dataclass(frozen=True)
class WorkerPlatform:
    arch: str
    libc: str

    @classmethod
    def parse(cls, line: str) -> WorkerPlatform:
        arch, _, libc = line.partition(" ")
        arch = {"amd64": "x86_64", "arm64": "aarch64"}.get(arch, arch)
        if arch not in {"x86_64", "aarch64"} or libc not in {"gnu", "musl"}:
            raise HarnessError(f"unsupported Linux worker platform: {line!r}")
        return cls(arch, libc)


def run_uv(*args: str) -> None:
    try:
        result = subprocess.run(
            ["uv", *args], capture_output=True, text=True, check=False
        )
    except FileNotFoundError as e:
        raise HarnessError(
            "Building workspace workers requires uv on the evaluator"
        ) from e
    if result.returncode:
        raise HarnessError(f"uv {args[0]} failed: {result.stderr.strip()[-1000:]}")


@lru_cache
def standalone_python(platform: WorkerPlatform, version: str) -> Path:
    directory = CACHE_DIR / "worker-python"
    spec = f"cpython-{version}-linux-{platform.arch}-{platform.libc}"
    run_uv("python", "install", "--no-bin", "--install-dir", str(directory), spec)
    return (directory / spec).resolve(strict=True)


@lru_cache(maxsize=2)
def bootstrap_files(platform: WorkerPlatform) -> dict[str, bytes]:
    """An isolated interpreter for tar extraction and the workspace filesystem."""
    root = standalone_python(platform, "3.14")
    lib = root / "lib/python3.14"
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in lib.rglob("*.py"):
            rel = path.relative_to(lib)
            if rel.parts[0] not in {
                "ensurepip",
                "site-packages",
                "test",
                "tkinter",
                "idlelib",
            }:
                archive.write(path, rel.as_posix())
    return {
        "bin/python": (root / "bin/python3.14").read_bytes(),
        "lib/python314.zip": data.getvalue(),
        # CPython probes this directory even on fully static builds. Without
        # it a startup warning leaks into every proxied command's stderr.
        "lib/python3.14/lib-dynload/.keep": b"",
        # Standalone builds can ship these as extensions instead of built-ins.
        # zipimport needs zlib before it can read even the first Python module.
        **{
            str(path.relative_to(root)): path.read_bytes()
            for path in (lib / "lib-dynload").glob("*.so")
            if path.name.split(".")[0]
            in {
                "zlib",
                "_struct",
                "_socket",
                "array",
                "binascii",
                "_json",
                "fcntl",
                "termios",
                "select",
                "_posixsubprocess",
                "math",
                "_locale",
            }
        },
    }


async def workspace_python(runtime: Runtime, *, process: bool = False) -> str:
    """Find an isolated interpreter for the workspace worker or supply one offline."""
    root = "/var/tmp/agent-tools/vf-fs-python"
    check = "import base64,json,socket,struct,sys; "
    if process:
        check += "import fcntl,termios,select,shutil,subprocess; from os import memfd_create; from socket import recv_fds; "
    probe = await runtime.run(
        [
            "sh",
            "-ec",
            """
            for py in python3 /usr/bin/python3 /usr/local/bin/python3 "$1/bin/python"; do
                if "$py" -I -S -c "$2" 2>/dev/null; then exit; fi
            done
            """
            + PLATFORM_PROBE,
            "vf-fs",
            root,
            check + "print(sys.executable)",
        ],
        {},
    )
    if probe.exit_code:
        raise HarnessError(f"workspace Python check failed: {probe.stderr[-500:]}")
    result = probe.stdout.strip().rpartition("\n")[-1]
    if result.startswith("/"):
        return result
    files = await asyncio.to_thread(bootstrap_files, WorkerPlatform.parse(result))
    setup = runtime.with_user(None)
    await run_concurrently(
        *(setup.write(f"{root}/{name}", data) for name, data in files.items())
    )
    installed = await setup.run(["chmod", "-R", "755", root], {})
    if installed.exit_code:
        raise HarnessError(
            f"filesystem worker install failed: {installed.stderr[-500:]}"
        )
    return f"{root}/bin/python"


# Both direct downloads and uploads extract into a private tree. Only publish
# complete workers, even if two agents share a borrowed workspace.
_STAGE = r"""
target=$1; scratch=$2; prefix=$3; url=$4; shift 4
trap 'rm -rf "$scratch"' EXIT
ready() {
    for file do [ -x "$target/$file" ] || return 1; done
}
unpack() {
    if [ -n "$prefix" ]; then
        for file do set -- "$@" "$prefix$file"; shift; done
    else
        set --
    fi
    tar -xz -C "$scratch/unpack" "$@"
}
publish() {
    stage="$scratch/${target##*/}"
    mv "$scratch/unpack/$prefix" "$stage"
    for file do chmod 755 "$stage/$file"; done
    chmod -R a+rX "$stage"
    if ! ready "$@"; then
        if [ -e "$target" ]; then mv "$target" "$scratch/stale"; fi
        mv "$stage" "$(dirname "$target")/" || ready "$@"
    fi
}
"""

# A workspace with network access can fetch a static tool directly. Offline
# workspaces and all Python bundles use the evaluator's cached archive.
_PROBE = (
    _STAGE
    + r"""
if ready "$@"; then exit 0; fi
mode=python
if command -v tar >/dev/null && command -v gzip >/dev/null; then
    mode=tar
    if [ -n "$url" ]; then
        mkdir -p "$scratch/unpack"
        fetch() {
            if command -v curl >/dev/null; then
                curl -fsSL --connect-timeout 15 --max-time 60 "$url"
            else
                wget -qO- -T 15 "$url"
            fi
        }
        if fetch | unpack "$@"; then
            publish "$@"
            exit 0
        fi
    fi
fi
printf '%s ' "$mode"
"""
    + PLATFORM_PROBE
)

_PUBLISH = (
    _STAGE
    + r"""
mkdir -p "$scratch/unpack"
if [ -f "$scratch/bin/python" ]; then
    chmod 755 "$scratch/bin/python"
    cat "$scratch"/part-* | "$scratch/bin/python" -I -S -c '
import sys, tarfile
dest, prefix, *files = sys.argv[1:]
wanted = {prefix + f for f in files}
with tarfile.open(fileobj=sys.stdin.buffer, mode="r|gz") as tf:
    tf.extractall(dest, (m for m in tf if not prefix or m.name in wanted), filter="data")
' "$scratch/unpack" "$prefix" "$@"
else
    cat "$scratch"/part-* | unpack "$@"
fi
publish "$@"
"""
)

_CACHE = CACHE_DIR / "worker-bundles"
_LOCKS: WeakValueDictionary[tuple[asyncio.AbstractEventLoop, str], asyncio.Lock] = (
    WeakValueDictionary()
)
_UPLOADS: WeakValueDictionary[asyncio.AbstractEventLoop, asyncio.Semaphore] = (
    WeakValueDictionary()
)
_MIN_CHUNK = 2 * 1024 * 1024


@lru_cache(maxsize=2)
def _chunks(path: Path) -> tuple[bytes, ...]:
    """Share immutable chunks between concurrent rollouts, with up to 16 per worker."""
    size = max(_MIN_CHUNK, (path.stat().st_size + 15) // 16)
    with path.open("rb") as file:
        return tuple(iter(lambda: file.read(size), b""))


def download(url: str) -> bytes:
    response = httpx.get(
        url, follow_redirects=True, timeout=60, headers={"User-Agent": "verifiers"}
    )
    response.raise_for_status()
    return response.content


def _archive(
    path: Path,
    platform: WorkerPlatform,
    url: str,
    build: Callable[[Path, WorkerPlatform], None] | None,
) -> tuple[bytes, ...]:
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
            archive = Path(tmp) / "worker.tar.gz"
            if build is not None:
                build(archive, platform)
            else:
                archive.write_bytes(download(url))
            archive.replace(path)
    return _chunks(path)


async def install_worker(
    runtime: Runtime,
    *,
    directory: str,
    files: tuple[str, ...],
    url: str = "",
    prefix: str = "",
    build: Callable[[Path, WorkerPlatform], None] | None = None,
) -> None:
    """Install a versioned tool in the workspace, reusing complete installs."""
    target = PurePosixPath(directory)
    scratch = target.parent / f".vf-worker-{uuid.uuid4().hex}"
    args = ["vf-install", directory, str(scratch), prefix, url, *files]
    probe = await runtime.run(["sh", "-ec", _PROBE, *args], {})
    if probe.exit_code:
        raise HarnessError(f"{target.name} worker check failed: {probe.stderr[-500:]}")
    if not probe.stdout.strip():
        return
    mode, _, platform_line = probe.stdout.strip().rpartition("\n")[-1].partition(" ")
    platform = WorkerPlatform.parse(platform_line)
    if mode not in {"python", "tar"}:
        raise HarnessError(f"unexpected worker extraction mode: {mode!r}")
    digest = hashlib.sha256(f"v4:{url or target}:{platform}".encode()).hexdigest()[:24]
    loop = asyncio.get_running_loop()
    async with _LOCKS.setdefault((loop, digest), asyncio.Lock()):
        parts = await asyncio.to_thread(
            _archive, _CACHE / f"{digest}.tar.gz", platform, url, build
        )
        boot = (
            await asyncio.to_thread(bootstrap_files, platform)
            if mode == "python"
            else {}
        )

    slots = _UPLOADS.setdefault(loop, asyncio.Semaphore(64))

    async def upload(name: str, data: bytes) -> None:
        async with slots:
            await runtime.write(str(scratch / name), data)

    try:
        await run_concurrently(
            *(upload(f"part-{i:03d}", part) for i, part in enumerate(parts)),
            *(upload(name, data) for name, data in boot.items()),
        )
        result = await runtime.run(["sh", "-ec", _PUBLISH, *args], {})
        if result.exit_code:
            raise HarnessError(f"{target.name} install failed: {result.stderr[-500:]}")
    except BaseException:
        with contextlib.suppress(Exception):
            await run_shielded(runtime.run(["rm", "-rf", str(scratch)], {}))
        raise
