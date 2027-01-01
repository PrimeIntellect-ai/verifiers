"""Stage native workers in Linux workspaces, including offline and minimal images."""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import io
import platform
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

OMIT_STDLIB = {"ensurepip", "site-packages", "tkinter", "idlelib"}
_CACHE = CACHE_DIR / "worker-bundles"
_MIN_CHUNK = 2 * 1024 * 1024
_LOCKS = WeakValueDictionary[tuple[asyncio.AbstractEventLoop, str], asyncio.Lock]()
_UPLOADS = WeakValueDictionary[asyncio.AbstractEventLoop, asyncio.Semaphore]()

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
    """An isolated interpreter for extracting tool archives without tar."""
    root = standalone_python(platform, "3.14")
    lib = root / "lib/python3.14"
    omitted = OMIT_STDLIB | {"test"}
    # Standalone builds can ship these as extensions instead of built-ins.
    # zipimport needs zlib before it can read even the first Python module.
    extensions = {"zlib", "_struct", "_socket", "array", "binascii", "_json"}
    extensions |= {"fcntl", "termios", "select", "_posixsubprocess", "math", "_locale"}
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in lib.rglob("*.py"):
            rel = path.relative_to(lib)
            if rel.parts[0] not in omitted:
                archive.write(path, rel.as_posix())
    files = {
        "bin/python": (root / "bin/python3.14").read_bytes(),
        "lib/python314.zip": data.getvalue(),
        # CPython probes this directory even on fully static builds. Without
        # it a startup warning leaks into every proxied command's stderr.
        "lib/python3.14/lib-dynload/.keep": b"",
    }
    for path in (lib / "lib-dynload").glob("*.so"):
        if path.name.partition(".")[0] in extensions:
            files[str(path.relative_to(root))] = path.read_bytes()
    return files


async def _checked(runtime: Runtime, argv: list[str], action: str) -> str:
    result = await runtime.run(argv, {})
    if result.exit_code:
        raise HarnessError(f"{action} failed: {result.stderr[-500:]}")
    return result.stdout.strip().rpartition("\n")[-1]


async def _upload(
    runtime: Runtime, root: PurePosixPath, files: dict[str, bytes]
) -> None:
    slots = _UPLOADS.setdefault(asyncio.get_running_loop(), asyncio.Semaphore(64))

    async def write(name: str, data: bytes) -> None:
        async with slots:
            await runtime.write(str(root / name), data)

    await run_concurrently(*(write(name, data) for name, data in files.items()))


@lru_cache
def local_worker(machine: str | None = None) -> Path:
    arch = platform.machine() if machine is None else machine
    arch = {"amd64": "x86_64", "arm64": "aarch64"}.get(arch, arch)
    if arch not in {"x86_64", "aarch64"}:
        raise HarnessError(f"unsupported Linux worker architecture: {arch!r}")
    binary = Path(__file__).with_name(f"vf-worker-linux-{arch}")
    if binary.is_file():
        return binary
    crate = Path(__file__).resolve().parents[3] / "native/vf-worker"
    target = f"{arch}-unknown-linux-musl"
    try:
        subprocess.run(
            [
                "cargo",
                "build",
                "--release",
                "--locked",
                "--target",
                target,
                "--target-dir",
                "target",
            ],
            cwd=crate,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError) as exc:
        raise HarnessError(
            f"Install the verifiers wheel or build vf-worker with Rust and `rustup target add {target}`"
        ) from exc
    return crate / "target" / target / "release/vf-worker"


async def workspace_worker(runtime: Runtime, *, refresh: bool = False) -> str:
    """Share one static executable across filesystem, process and skill requests."""
    if runtime.type == "subprocess":
        return str(await asyncio.to_thread(local_worker))
    cache = getattr(runtime.backend, "cache", None)
    if cache is None:
        return "/var/tmp/agent-tools/vf-worker"
    async with cache.scripts.lock("vf-worker"):
        if refresh:
            cache.workspace_worker = None
        if cache.workspace_worker is None:
            setup = runtime.with_user("0" if runtime.type == "docker" else None)
            arch = await _checked(
                setup, ["uname", "-m"], "workspace architecture check"
            )
            data = await asyncio.to_thread(lambda: local_worker(arch).read_bytes())
            path = f"/var/tmp/agent-tools/vf-worker-{uuid.uuid4().hex}"
            await setup.write(path, data)
            await _checked(
                setup,
                ["sh", "-ec", 'chmod 755 "$1" && "$1" setup', "vf-setup", path],
                "workspace worker install",
            )
            cache.workspace_worker = path
        return cache.workspace_worker


async def harness_worker(runtime: Runtime) -> str:
    """Stage the static relay executable once per harness sandbox."""
    if runtime.type == "subprocess":
        return str(await asyncio.to_thread(local_worker))
    cache = getattr(runtime.backend, "cache", None)
    if cache is None:
        return "/var/tmp/vf-worker"
    async with cache.scripts.lock("vf-harness-worker"):
        if cache.harness_worker is None:
            setup = runtime.with_user(None)
            arch = await _checked(setup, ["uname", "-m"], "harness architecture check")
            data = await asyncio.to_thread(lambda: local_worker(arch).read_bytes())
            path = f"/var/tmp/vf-worker-{uuid.uuid4().hex}"
            await setup.write(path, data)
            await _checked(setup, ["chmod", "755", path], "harness worker install")
            cache.harness_worker = path
        return cache.harness_worker


# Both direct downloads and uploads extract into a private tree. Only publish
# complete workers, even if two agents share a borrowed workspace.
_STAGE = r"""
target=$1; scratch=$2; prefix=$3; url=$4; shift 4
own_lock=0
lock="${target}.lock"
trap '[ "$own_lock" = 1 ] && rmdir "$lock" 2>/dev/null || true; rm -rf "$scratch"' EXIT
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
    n=0
    while ! mkdir "$lock" 2>/dev/null; do
        ready "$@" && return 0
        n=$((n + 1))
        if [ "$n" -ge 1200 ]; then
            ready "$@" && return 0
            echo "timed out waiting for worker publish lock $lock" >&2
            exit 1
        fi
        sleep 0.1
    done
    own_lock=1
    if ! ready "$@"; then
        if [ -e "$target" ]; then mv "$target" "$scratch/stale"; fi
        mv "$stage" "$(dirname "$target")/" || ready "$@"
    fi
    rmdir "$lock" 2>/dev/null || true
    own_lock=0
}
"""

# A workspace with network access can fetch a static tool directly. Offline
# workspaces and all Python bundles use the evaluator's cached archive.
_PROBE = r"""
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

_PUBLISH = r"""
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

    async def stage(script: str, action: str) -> str:
        args = ["vf-install", directory, str(scratch), prefix, url, *files]
        argv = ["sh", "-ec", _STAGE + script, *args]
        return await _checked(runtime, argv, f"{target.name} {action}")

    probe = await stage(_PROBE + PLATFORM_PROBE, "worker check")
    if not probe:
        return
    mode, _, platform_line = probe.partition(" ")
    platform = WorkerPlatform.parse(platform_line)
    if mode not in {"python", "tar"}:
        raise HarnessError(f"unexpected worker extraction mode: {mode!r}")
    digest = hashlib.sha256(f"v4:{url or target}:{platform}".encode()).hexdigest()[:24]

    def archive_parts() -> dict[str, bytes]:
        cached = _CACHE / f"{digest}.tar.gz"
        if not cached.is_file():
            _CACHE.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=_CACHE) as tmp:
                archive = Path(tmp) / "worker.tar.gz"
                if build is not None:
                    build(archive, platform)
                else:
                    archive.write_bytes(download(url))
                archive.replace(cached)
        return {f"part-{i:03d}": part for i, part in enumerate(_chunks(cached))}

    loop = asyncio.get_running_loop()
    async with _LOCKS.setdefault((loop, digest), asyncio.Lock()):
        uploads = await asyncio.to_thread(archive_parts)
        if mode == "python":
            uploads.update(await asyncio.to_thread(bootstrap_files, platform))

    try:
        await _upload(runtime, scratch, uploads)
        await stage(_PUBLISH, "install")
    except BaseException:
        with contextlib.suppress(Exception):
            await run_shielded(runtime.run(["rm", "-rf", str(scratch)], {}))
        raise
