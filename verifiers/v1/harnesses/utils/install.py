"""Host-side helpers for installing harness programs and workspace binaries into a runtime."""

from __future__ import annotations

import asyncio
import contextlib
import gzip
import hashlib
import io
import os
import platform as host_platform
import shlex
import shutil
import subprocess
import tarfile
import tempfile
import uuid
import zipfile
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from weakref import WeakValueDictionary

import httpx

from verifiers.v1.errors import HarnessError
from verifiers.v1.runtimes import Runtime
from verifiers.v1.utils.aio import run_shielded

_ARCHIVE_DISK_CACHE = Path.home() / ".cache" / "verifiers" / "archives"
_BUNDLE_DISK_CACHE = Path.home() / ".cache" / "verifiers" / "worker-bundles"
_ARCHIVE_CACHE: dict[tuple[str, str, tuple[str, ...]], dict[str, bytes]] = {}
_BUNDLE_UPLOAD_CACHE: dict[str, _BundleUploadPayload] = {}
_BUNDLE_UPLOAD_SEMAPHORES: WeakValueDictionary[
    asyncio.AbstractEventLoop, asyncio.Semaphore
] = WeakValueDictionary()
_ARCHIVE_LOCKS: WeakValueDictionary[
    tuple[asyncio.AbstractEventLoop, str], asyncio.Lock
] = WeakValueDictionary()

_BUNDLE_UPLOAD_CHUNKS = 16
_BUNDLE_MIN_CHUNK_BYTES = 2 * 1024 * 1024
_BUNDLE_MAX_CONCURRENT_UPLOADS = 64

_PLATFORM_PROBE = r"""
os_name=$(uname -s)
arch=$(uname -m)
libc=gnu
if [ "$os_name" = "Linux" ]; then
    set -- /lib/ld-musl-*.so*
    if [ -e "$1" ] || (ldd --version 2>&1 | grep -qi musl); then
        libc=musl
    fi
elif [ "$os_name" = "Darwin" ]; then
    libc=none
fi
printf '%s %s %s\n' "$os_name" "$arch" "$libc"
"""

_BUNDLE_STDLIB_SKIP = frozenset(
    {
        "distutils",
        "ensurepip",
        "idlelib",
        "lib2to3",
        "pydoc_data",
        "site-packages",
        "test",
        "tests",
        "tkinter",
        "turtledemo",
        "unittest",
    }
)

_BUNDLE_PROBE = r"""
target=$1; check=$2; extra_check=$3
if [ -x "$target/$check" ] && { [ -z "$extra_check" ] || [ -x "$target/$extra_check" ]; }; then exit 0; fi
os_name=$(uname -s)
arch=$(uname -m)
libc=gnu
if [ "$os_name" = "Linux" ]; then
    set -- /lib/ld-musl-*.so*
    if [ -e "$1" ] || (ldd --version 2>&1 | grep -qi musl); then
        libc=musl
    fi
elif [ "$os_name" = "Darwin" ]; then
    libc=none
fi
if command -v tar >/dev/null 2>&1 && command -v gzip >/dev/null 2>&1; then
    mode=tar
else
    mode=python
fi
printf '%s %s %s %s\n' "$mode" "$os_name" "$arch" "$libc"
exit 42
"""

_BUNDLE_EXTRACT_TAR = r"""
stage=$1; target=$2; check=$3; extra_check=$4; scratch=$5; shift 5
mkdir -p "$stage"
cat "$@" | tar -xz -C "$stage"
chmod -R a+rX "$stage"
if [ -x "$target/$check" ] && { [ -z "$extra_check" ] || [ -x "$target/$extra_check" ]; }; then
    rm -rf "$scratch"
else
    rm -rf "$target"
    mv -n "$stage" "$target" 2>/dev/null || { test -x "$target/$check" && { [ -z "$extra_check" ] || test -x "$target/$extra_check"; }; }
    rm -rf "$scratch"
fi
"""

_BUNDLE_EXTRACT_PYTHON = r"""
stage=$1; target=$2; check=$3; extra_check=$4; scratch=$5; boot_py=$6; shift 6
chmod 755 "$boot_py"
mkdir -p "$stage"
cat "$@" | "$boot_py" -S -c '
import sys, tarfile
with tarfile.open(fileobj=sys.stdin.buffer, mode="r|gz") as tf:
    tf.extractall(sys.argv[1])
' "$stage"
chmod -R a+rX "$stage"
if [ -x "$target/$check" ] && { [ -z "$extra_check" ] || [ -x "$target/$extra_check" ]; }; then
    rm -rf "$scratch"
else
    rm -rf "$target"
    mv -n "$stage" "$target" 2>/dev/null || { test -x "$target/$check" && { [ -z "$extra_check" ] || test -x "$target/$extra_check"; }; }
    rm -rf "$scratch"
fi
"""


@dataclass(frozen=True)
class WorkerPlatform:
    """Target OS/architecture/libc detected in a workspace sandbox."""

    os_name: str
    arch: str
    libc: str

    @property
    def uv_python_spec(self) -> str:
        if self.os_name == "Linux":
            return f"linux-{self.arch}-{self.libc}"
        if self.os_name == "Darwin":
            return f"macos-{self.arch}-none"
        raise HarnessError(f"unsupported worker OS: {self.os_name!r}")

    @property
    def uv_pip_platform(self) -> str:
        if self.os_name == "Linux":
            return f"{self.arch}-unknown-linux-{self.libc}"
        if self.os_name == "Darwin":
            return f"{self.arch}-apple-darwin"
        raise HarnessError(f"unsupported worker OS: {self.os_name!r}")

    @property
    def key(self) -> str:
        return f"{self.os_name.lower()}-{self.arch}-{self.libc}"


def _normalize_arch(raw: str) -> str:
    return {
        "x86_64": "x86_64",
        "amd64": "x86_64",
        "aarch64": "aarch64",
        "arm64": "aarch64",
    }.get(raw, raw)


def _parse_worker_platform(os_name: str, raw_arch: str, libc: str) -> WorkerPlatform:
    arch = _normalize_arch(raw_arch)
    if arch not in ("x86_64", "aarch64") or os_name not in ("Linux", "Darwin"):
        raise HarnessError(
            f"unsupported worker platform: {os_name} {raw_arch} ({libc})"
        )
    return WorkerPlatform(os_name=os_name, arch=arch, libc=libc)


def _host_matches_platform(platform: WorkerPlatform) -> bool:
    if host_platform.system() != platform.os_name:
        return False
    if _normalize_arch(host_platform.machine()) != platform.arch:
        return False
    if platform.os_name == "Linux":
        is_musl = bool(list(Path("/lib").glob("ld-musl-*.so*")))
        return (platform.libc == "musl") == is_musl
    return True


async def detect_worker_platform(runtime: Runtime) -> WorkerPlatform:
    """Detect OS, normalized CPU arch, and libc inside `runtime` without extra tools."""
    result = await runtime.run(["sh", "-c", _PLATFORM_PROBE], {})
    if result.exit_code != 0:
        raise HarnessError(
            f"failed to detect worker platform: {(result.stderr or result.stdout).strip()[-500:]}"
        )
    parts = result.stdout.strip().split()
    if len(parts) != 3:
        raise HarnessError(
            f"unexpected worker platform probe output: {result.stdout!r}"
        )
    return _parse_worker_platform(*parts)


# Fast-path in-VM fetch using curl+tar or wget+tar; falls back (exit 42) to host upload
# on minimal or egress-restricted images.
_FETCH_ARCHIVE = r"""
target=$1; check=$2; url=$3; prefix=$4; strip=$5; shift 5
if [ -x "$target/$check" ]; then exit 0; fi
parent=$(dirname "$target")
mkdir -p "$parent"
stage="$parent/.vf-fetch-$$"
trap 'rm -rf "$stage"' EXIT
mkdir -p "$stage"
fetched=0
if command -v tar >/dev/null 2>&1; then
    if command -v curl >/dev/null 2>&1; then
        curl -fsSL --connect-timeout 15 --max-time 60 "$url" | tar -xz -C "$stage" --strip-components="$strip" "$@" && fetched=1
    elif command -v wget >/dev/null 2>&1; then
        wget -qO- -T 15 "$url" | tar -xz -C "$stage" --strip-components="$strip" "$@" && fetched=1
    fi
fi
if [ "$fetched" -ne 1 ]; then
    if command -v gzip >/dev/null 2>&1; then echo gzip; else echo raw; fi
    exit 42
fi
for entry do
    rel=${entry#"$prefix"}
    chmod 755 "$stage/$rel"
done
chmod -R a+rX "$stage"
if [ -x "$target/$check" ]; then
    rm -rf "$stage"
else
    mv -n "$stage" "$target" 2>/dev/null || test -x "$target/$check"
fi
"""

_PUBLISH_ARCHIVE = r"""
stage=$1; target=$2; check=$3; suffix=$4; shift 4
for rel do
    if [ -n "$suffix" ]; then gzip -d "$stage/$rel$suffix"; fi
    chmod 755 "$stage/$rel"
done
chmod -R a+rX "$stage"
if [ -x "$target/$check" ]; then
    rm -rf "$stage"
else
    mv -n "$stage" "$target" 2>/dev/null || test -x "$target/$check"
fi
"""


async def ensure_installed(
    runtime: Runtime,
    *,
    directory: str,
    install: str,
    env: dict[str, str],
    label: str,
    ready: str,
    shell: tuple[str, ...] = ("sh", "-c"),
) -> None:
    """Run `install` in `runtime` under a lock, so concurrent rollouts sharing the runtime
    install once and the rest wait. `ready` is a shell test that skips the install when it
    already holds."""
    cache = runtime.backend.cache
    install_key = (
        f"install:{directory}:"
        + hashlib.sha256(f"{ready}\0{install}".encode()).hexdigest()[:16]
    )
    if install_key in cache.installed:
        return
    lock_q = shlex.quote(f"{directory}/install.lock")
    script = f"({ready}) || ({install})"
    run = f"{shlex.join(shell)} {shlex.quote(script)}"
    guarded = (
        f'mkdir -p "$(dirname {lock_q})" && '
        f'if l=$(command -v flock || command -v lockf); then "$l" {lock_q} {run}; else {run}; fi'
    )
    async with cache.setup_lock:
        if install_key in cache.installed:
            return
        if runtime.user is None:
            result = await runtime.run(["sh", "-c", guarded], env)
        else:
            # Install as root, keeping uv's Python open to the agent user.
            python_dir = {
                "UV_PYTHON_INSTALL_DIR": f"{directory}/python",
                "UV_CACHE_DIR": f"{directory}/uv-cache",
            }
            shareable = f"{guarded} && chmod -R a+rX {shlex.quote(directory)}"
            result = await runtime.with_user(None).run(
                ["sh", "-c", shareable], {**python_dir, **env}
            )
        if result.exit_code == 0:
            cache.installed.add(install_key)
    if result.exit_code != 0:
        detail = (result.stderr.strip() or result.stdout.strip())[-500:]
        raise RuntimeError(f"{label} install failed: {detail}")


async def _fetch_archive_files(
    url: str,
    *,
    prefix: str,
    files: tuple[str, ...],
    label: str,
) -> dict[str, bytes]:
    """Download and extract gzipped archive members on the host, cached in memory and on disk."""
    cache_key = (url, prefix, files)
    if cache_key in _ARCHIVE_CACHE:
        return _ARCHIVE_CACHE[cache_key]
    digest = hashlib.sha256(f"{url}\0{prefix}\0{'|'.join(files)}".encode()).hexdigest()[
        :24
    ]
    lock = _ARCHIVE_LOCKS.setdefault(
        (asyncio.get_running_loop(), digest), asyncio.Lock()
    )
    async with lock:
        if cache_key in _ARCHIVE_CACHE:
            return _ARCHIVE_CACHE[cache_key]
        cache_dir = _ARCHIVE_DISK_CACHE / digest

        def load_cached() -> dict[str, bytes] | None:
            if not (cache_dir / ".ready").is_file():
                return None
            loaded: dict[str, bytes] = {}
            for rel in files:
                path = cache_dir / f"{rel}.gz"
                if not path.is_file():
                    return None
                loaded[rel] = path.read_bytes()
            return loaded

        cached = await asyncio.to_thread(load_cached)
        if cached is not None:
            _ARCHIVE_CACHE[cache_key] = cached
            return cached

        async with httpx.AsyncClient(timeout=60.0, follow_redirects=True) as client:
            response = await client.get(url)
            response.raise_for_status()

        wanted = set(files)

        def extract() -> dict[str, bytes]:
            extracted: dict[str, bytes] = {}
            with tarfile.open(
                fileobj=io.BytesIO(response.content), mode="r:gz"
            ) as archive:
                for member in archive:
                    rel = member.name.removeprefix(prefix)
                    if rel == member.name or rel not in wanted:
                        continue
                    source = archive.extractfile(member)
                    if source is None:
                        raise HarnessError(
                            f"{label}: missing content for {member.name}"
                        )
                    extracted[rel] = gzip.compress(source.read(), compresslevel=1)
            missing = wanted - set(extracted)
            if missing:
                raise HarnessError(
                    f"{label}: archive missing expected files {sorted(missing)}"
                )
            with contextlib.suppress(OSError):
                tmp = cache_dir.parent / f".tmp-{uuid.uuid4().hex}"
                for rel, data in extracted.items():
                    out = tmp / f"{rel}.gz"
                    out.parent.mkdir(parents=True, exist_ok=True)
                    out.write_bytes(data)
                (tmp / ".ready").write_bytes(b"")
                cache_dir.parent.mkdir(parents=True, exist_ok=True)
                if not cache_dir.exists():
                    tmp.rename(cache_dir)
                else:
                    shutil.rmtree(tmp, ignore_errors=True)
            return extracted

        extracted = await asyncio.to_thread(extract)
        _ARCHIVE_CACHE[cache_key] = extracted
        return extracted


async def install_archive_binaries(
    runtime: Runtime,
    *,
    directory: str,
    url: str,
    prefix: str,
    files: Sequence[str],
    check: str,
    label: str,
) -> None:
    """Install executable files from a remote `.tar.gz` into `directory`.

    Streams directly inside `runtime` when `curl`/`wget` + `tar` are available,
    falling back to a host-cached upload (gzipped when `gzip` exists in the
    image, raw otherwise) for minimal or offline images.
    """
    target = PurePosixPath(directory)
    prefix = prefix.rstrip("/") + "/" if prefix else ""
    wanted = tuple(files)
    strip = len([p for p in prefix.split("/") if p])
    cache = runtime.backend.cache
    key = f"archive:{target}:{hashlib.sha256(url.encode()).hexdigest()[:16]}"
    async with cache.setup_lock:
        if key in cache.installed:
            return
        fetch = await runtime.run(
            [
                "sh",
                "-c",
                _FETCH_ARCHIVE,
                "vf-archive",
                str(target),
                check,
                url,
                prefix,
                str(strip),
                *(f"{prefix}{rel}" for rel in wanted),
            ],
            {},
        )
        if fetch.exit_code == 0:
            cache.installed.add(key)
            return
        mode = fetch.stdout.strip().splitlines()[-1] if fetch.stdout.strip() else ""
        if fetch.exit_code != 42 or mode not in ("gzip", "raw"):
            raise HarnessError(
                f"{label} install failed: {(fetch.stderr or fetch.stdout).strip()[-500:]}"
            )

        extracted = await _fetch_archive_files(
            url, prefix=prefix, files=wanted, label=label
        )
        scratch = target.parent / f".vf-archive-{uuid.uuid4().hex}"
        staged = scratch / target.name
        suffix = ".gz" if mode == "gzip" else ""
        # Guard against concurrent raw uploads of large binaries exhausting host RAM.
        raw_lock = _ARCHIVE_LOCKS.setdefault(
            (asyncio.get_running_loop(), f"raw:{key}"), asyncio.Lock()
        )
        try:

            async def upload_one(rel: str, data: bytes) -> None:
                dest = str(staged / (rel + suffix))
                if suffix:
                    await runtime.write(dest, data)
                else:
                    async with raw_lock:
                        await runtime.write(
                            dest, await asyncio.to_thread(gzip.decompress, data)
                        )

            await asyncio.gather(
                *(upload_one(rel, data) for rel, data in extracted.items())
            )
            result = await runtime.run(
                [
                    "sh",
                    "-ec",
                    _PUBLISH_ARCHIVE,
                    "vf-archive",
                    str(staged),
                    str(target),
                    check,
                    suffix,
                    *extracted,
                ],
                {},
            )
            if result.exit_code:
                raise HarnessError(
                    f"{label} install failed: {(result.stderr or result.stdout).strip()[-500:]}"
                )
        finally:
            with contextlib.suppress(Exception):
                await run_shielded(runtime.run(["rm", "-rf", str(scratch)], {}))
        cache.installed.add(key)


@dataclass(frozen=True)
class _BuiltPythonBundle:
    """Host-cached relocatable Python venv tarball plus tar-less bootstrap files."""

    archive_path: Path
    boot_python_path: Path
    boot_stdlib_zip_path: Path
    python_version: str


@dataclass(frozen=True)
class _BundleUploadPayload:
    """Immutable in-memory chunk slices shared across concurrent rollouts."""

    chunks: tuple[bytes, ...]
    boot_python: bytes | None = None
    boot_stdlib_zip: bytes | None = None


def _split_archive_chunks(path: Path) -> tuple[bytes, ...]:
    size = path.stat().st_size
    if size <= _BUNDLE_MIN_CHUNK_BYTES:
        return (path.read_bytes(),)
    n = min(_BUNDLE_UPLOAD_CHUNKS, max(1, size // _BUNDLE_MIN_CHUNK_BYTES))
    chunk_size = (size + n - 1) // n
    chunks: list[bytes] = []
    with path.open("rb") as fh:
        while data := fh.read(chunk_size):
            chunks.append(data)
    return tuple(chunks)


async def _load_bundle_upload_payload(
    digest: str, built: _BuiltPythonBundle, *, need_boot: bool
) -> _BundleUploadPayload:
    cached = _BUNDLE_UPLOAD_CACHE.get(digest)
    if cached is not None and (not need_boot or cached.boot_python is not None):
        return cached
    lock = _ARCHIVE_LOCKS.setdefault(
        (asyncio.get_running_loop(), f"bundle-payload:{digest}"), asyncio.Lock()
    )
    async with lock:
        cached = _BUNDLE_UPLOAD_CACHE.get(digest)
        if cached is not None and (not need_boot or cached.boot_python is not None):
            return cached
        chunks = (
            cached.chunks
            if cached is not None
            else await asyncio.to_thread(_split_archive_chunks, built.archive_path)
        )
        boot_py = cached.boot_python if cached is not None else None
        boot_zip = cached.boot_stdlib_zip if cached is not None else None
        if need_boot and boot_py is None:
            boot_py, boot_zip = await asyncio.gather(
                asyncio.to_thread(built.boot_python_path.read_bytes),
                asyncio.to_thread(built.boot_stdlib_zip_path.read_bytes),
            )
        payload = _BundleUploadPayload(
            chunks=chunks,
            boot_python=boot_py,
            boot_stdlib_zip=boot_zip,
        )
        _BUNDLE_UPLOAD_CACHE[digest] = payload
        return payload


def _run_host_uv(args: Sequence[str], *, env: dict[str, str], label: str) -> None:
    uv = shutil.which("uv")
    if uv is None:
        raise HarnessError(
            f"{label}: host `uv` executable is required to build worker bundle"
        )
    result = subprocess.run(
        [uv, *args],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        detail = (result.stderr or result.stdout).strip()[-1000:]
        raise HarnessError(f"{label}: uv {args[0]} failed: {detail}")


def _rewrite_target_scripts(site: Path, venv_bin: Path, python_version: str) -> None:
    """Move `--target` console scripts into `venv/bin` with a relocatable shebang."""
    target_bin = site / "bin"
    if not target_bin.is_dir():
        return
    shebang = (
        "#!/bin/sh\n"
        f'\'\'\'exec\' "$(dirname -- "$0")/python{python_version}" "$0" "$@"\n'
        "' '''\n"
    )
    for script in sorted(target_bin.iterdir()):
        if not script.is_file():
            continue
        dest = venv_bin / script.name
        raw = script.read_bytes()
        if raw.startswith(b"#!"):
            text = raw.decode("utf-8", errors="surrogateescape")
            # `uv pip install --target` writes either a 1-line `#!...` shebang or
            # a 3-line `#!/bin/sh\n'''exec' ... "$0" "$@"\n' '''\n` trampoline.
            lines = text.splitlines(keepends=True)
            body_start = 1
            if (
                len(lines) >= 3
                and lines[0].startswith("#!/bin/sh")
                and lines[1].startswith("'''exec'")
                and lines[2].startswith("' '''")
            ):
                body_start = 3
            rewritten = (shebang + "".join(lines[body_start:])).encode(
                "utf-8", errors="surrogateescape"
            )
            dest.write_bytes(rewritten)
        else:
            dest.write_bytes(raw)
        dest.chmod(0o755)
    shutil.rmtree(target_bin)


def _strip_standalone_python(py_dir: Path, python_version: str) -> None:
    """Remove GUI, tests, headers, pip, and redundant shared libraries from standalone CPython."""
    major = python_version.split(".", 1)[0]
    for rel in (
        "include",
        "share",
        "lib/tcl9",
        "lib/tcl9.0",
        "lib/tk9.0",
        "lib/itcl4.3.8",
        "lib/thread3.0.6",
        "lib/libtcl9.0.so",
        "lib/libtcl9tk9.0.so",
        f"lib/libpython{python_version}.so",
        f"lib/libpython{python_version}.so.1.0",
        f"lib/libpython{major}.so",
        f"lib/python{python_version}/ensurepip",
        f"lib/python{python_version}/idlelib",
        f"lib/python{python_version}/tkinter",
        f"lib/python{python_version}/turtledemo",
        f"lib/python{python_version}/pydoc_data",
        f"lib/python{python_version}/site-packages",
    ):
        target = py_dir / rel
        if target.is_symlink() or target.is_file():
            target.unlink()
        elif target.is_dir():
            shutil.rmtree(target)


def _strip_site_packages(site: Path) -> None:
    """Drop test suites, IDE stubs, and vendored debugger binaries from `site-packages`."""
    for rel in (
        "jedi/third_party/typeshed",
        "jedi/third_party/django-stubs",
        "debugpy/_vendored",
    ):
        target = site / rel
        if target.is_dir():
            shutil.rmtree(target, ignore_errors=True)
    for tests_dir in list(site.rglob("tests")):
        if tests_dir.is_dir() and tests_dir.exists():
            shutil.rmtree(tests_dir, ignore_errors=True)
    for stub in list(site.rglob("*.pyi")):
        if stub.is_file():
            stub.unlink()


def _install_uv_binary(
    venv_bin: Path,
    tmp: Path,
    platform: WorkerPlatform,
    python_version: str,
    uv_env: dict[str, str],
    label: str,
) -> None:
    """Stage the target platform's `uv` binary into `venv/bin/uv` from the PyPI `uv` wheel."""
    uv_stage = tmp / "uv-stage"
    uv_stage.mkdir()
    _run_host_uv(
        [
            "pip",
            "install",
            "--target",
            str(uv_stage),
            "--python-platform",
            platform.uv_pip_platform,
            "--python-version",
            python_version,
            "uv",
        ],
        env=uv_env,
        label=label,
    )
    src_uv = uv_stage / "bin" / "uv"
    if not src_uv.is_file():
        raise HarnessError(
            f"{label}: uv wheel did not provide bin/uv for {platform.key}"
        )
    dst_uv = venv_bin / "uv"
    shutil.copy2(src_uv, dst_uv)
    dst_uv.chmod(0o755)


def _precompile_modules(
    venv_python: Path, site: Path, modules: Sequence[str], platform: WorkerPlatform
) -> None:
    """Precompile hot startup modules to `.pyc` when the target binary runs on the host."""
    if not modules or not _host_matches_platform(platform):
        return
    targets = [str(site / name) for name in modules if (site / name).exists()]
    if not targets:
        return
    subprocess.run(
        [str(venv_python), "-P", "-s", "-m", "compileall", "-q", *targets],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    )


def _write_bootstrap_stdlib_zip(stdlib_dir: Path, out_zip: Path) -> None:
    with zipfile.ZipFile(out_zip, "w", zipfile.ZIP_DEFLATED) as zf:
        for file in sorted(stdlib_dir.rglob("*.py")):
            rel = file.relative_to(stdlib_dir)
            if rel.parts[0] in _BUNDLE_STDLIB_SKIP:
                continue
            zf.write(file, rel.as_posix())


def _pack_tar_gz_fast(source_dir: Path, archive_path: Path) -> None:
    """Create a `.tar.gz` with fast compression (`gzip -1` when available)."""
    tar_bin = shutil.which("tar")
    gzip_bin = shutil.which("gzip")
    if tar_bin and gzip_bin:
        with archive_path.open("wb") as out:
            tar_proc = subprocess.Popen(
                [tar_bin, "-cf", "-", "-C", str(source_dir), "."],
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
            )
            assert tar_proc.stdout is not None
            try:
                gzip_proc = subprocess.Popen(
                    [gzip_bin, "-1"],
                    stdin=tar_proc.stdout,
                    stdout=out,
                    stderr=subprocess.DEVNULL,
                )
            except BaseException:
                tar_proc.stdout.close()
                tar_proc.kill()
                tar_proc.wait()
                raise
            tar_proc.stdout.close()
            gzip_rc = gzip_proc.wait()
            tar_rc = tar_proc.wait()
            if tar_rc == 0 and gzip_rc == 0:
                return
    with tarfile.open(archive_path, "w:gz", compresslevel=1) as tf:
        tf.add(source_dir, arcname=".")


def download_and_extract_tar_gz(
    url: str,
    dest: Path,
    *,
    strip_components: int = 0,
    expected_sha256: str | None = None,
    label: str = "archive",
) -> None:
    """Download a `.tar.gz` on the host, optionally verify sha256, and extract to `dest`."""
    with httpx.Client(
        timeout=60.0, follow_redirects=True, headers={"User-Agent": "verifiers"}
    ) as client:
        response = client.get(url)
        response.raise_for_status()
        data = response.content
    if expected_sha256 is not None:
        actual = hashlib.sha256(data).hexdigest()
        if actual != expected_sha256:
            raise HarnessError(
                f"{label}: checksum mismatch (expected {expected_sha256}, got {actual})"
            )
    dest.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as archive:
        if strip_components == 0:
            archive.extractall(dest, filter="data")
            return
        for member in archive:
            parts = PurePosixPath(member.name).parts
            if len(parts) <= strip_components:
                continue
            member.name = "/".join(parts[strip_components:])
            archive.extract(member, dest, filter="data")


def _build_python_worker_bundle_sync(
    *,
    cache_dir: Path,
    python_version: str,
    platform: WorkerPlatform,
    prepare_requirements: Callable[[Path], Sequence[str]],
    precompile: Sequence[str] = (),
    include_uv: bool = False,
    label: str,
) -> _BuiltPythonBundle:
    archive_path = cache_dir / "bundle.tar.gz"
    boot_python_path = cache_dir / f"python{python_version}"
    zip_name = f"python{python_version.replace('.', '')}.zip"
    boot_stdlib_zip_path = cache_dir / zip_name
    ready_path = cache_dir / ".ready"
    if (
        ready_path.is_file()
        and archive_path.is_file()
        and boot_python_path.is_file()
        and boot_stdlib_zip_path.is_file()
    ):
        return _BuiltPythonBundle(
            archive_path=archive_path,
            boot_python_path=boot_python_path,
            boot_stdlib_zip_path=boot_stdlib_zip_path,
            python_version=python_version,
        )

    cache_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix=".build-", dir=str(cache_dir.parent)
    ) as tmp_str:
        tmp = Path(tmp_str)
        py_install = tmp / "py-install"
        bundle_root = tmp / "bundle"
        stage_sources = tmp / "sources"
        stage_sources.mkdir()
        uv_env = {**os.environ, "UV_PYTHON_INSTALL_DIR": str(py_install)}

        _run_host_uv(
            [
                "python",
                "install",
                f"cpython-{python_version}-{platform.uv_python_spec}",
            ],
            env=uv_env,
            label=label,
        )
        py_real = next(
            (
                entry
                for entry in py_install.iterdir()
                if entry.is_dir()
                and not entry.is_symlink()
                and entry.name.startswith("cpython-")
            ),
            None,
        )
        if py_real is None:
            raise HarnessError(
                f"{label}: uv did not install standalone CPython {python_version} for {platform.key}"
            )
        py_dir = bundle_root / "py"
        py_dir.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(py_real), str(py_dir))
        _strip_standalone_python(py_dir, python_version)

        venv = bundle_root / "venv"
        venv_bin = venv / "bin"
        venv_bin.mkdir(parents=True)
        site = venv / "lib" / f"python{python_version}" / "site-packages"
        site.mkdir(parents=True)
        (venv / "pyvenv.cfg").write_text(
            "home = ../py/bin\n"
            "include-system-site-packages = false\n"
            f"version = {python_version}\n"
        )
        (venv_bin / "python").symlink_to(f"../../py/bin/python{python_version}")
        (venv_bin / "python3").symlink_to("python")
        (venv_bin / f"python{python_version}").symlink_to("python")

        requirements = list(prepare_requirements(stage_sources))
        if requirements:
            _run_host_uv(
                [
                    "pip",
                    "install",
                    "--target",
                    str(site),
                    "--python-platform",
                    platform.uv_pip_platform,
                    "--python-version",
                    python_version,
                    *requirements,
                ],
                env=uv_env,
                label=label,
            )
            _rewrite_target_scripts(site, venv_bin, python_version)
            _strip_site_packages(site)

        if include_uv:
            _install_uv_binary(venv_bin, tmp, platform, python_version, uv_env, label)

        for pycache in list(bundle_root.rglob("__pycache__")):
            shutil.rmtree(pycache, ignore_errors=True)
        _precompile_modules(venv_bin / "python", site, precompile, platform)

        out = tmp / "out"
        out.mkdir()
        _pack_tar_gz_fast(bundle_root, out / "bundle.tar.gz")
        shutil.copy2(
            py_dir / "bin" / f"python{python_version}", out / f"python{python_version}"
        )
        _write_bootstrap_stdlib_zip(
            py_dir / "lib" / f"python{python_version}", out / zip_name
        )
        (out / ".ready").write_bytes(b"")

        if not cache_dir.exists():
            try:
                out.rename(cache_dir)
            except OSError:
                if not ready_path.is_file():
                    raise
    return _BuiltPythonBundle(
        archive_path=archive_path,
        boot_python_path=boot_python_path,
        boot_stdlib_zip_path=boot_stdlib_zip_path,
        python_version=python_version,
    )


async def install_python_worker_bundle(
    runtime: Runtime,
    *,
    directory: str,
    cache_id: str,
    python_version: str,
    prepare_requirements: Callable[[Path], Sequence[str]],
    precompile: Sequence[str] = (),
    include_uv: bool = False,
    label: str,
) -> str:
    """Build a relocatable standalone Python worker bundle on the host and stage it into `runtime`.

    Zero dependency installation runs inside `runtime`: the workspace needs no `uv`,
    no Python, no `tar`, and no outbound internet access. Returns `<directory>/venv/bin/python`.
    """
    target = PurePosixPath(directory)
    check = "venv/bin/python"
    extra_check = "venv/bin/uv" if include_uv else ""
    precompile_key = ",".join(sorted(precompile))
    cache = runtime.backend.cache
    key = f"pybundle:{target}:{cache_id}:{python_version}:{precompile_key}:uv={int(include_uv)}"
    async with cache.setup_lock:
        if key in cache.installed:
            return str(target / check)
        probe = await runtime.run(
            ["sh", "-c", _BUNDLE_PROBE, "vf-bundle", str(target), check, extra_check],
            {},
        )
        if probe.exit_code == 0:
            cache.installed.add(key)
            return str(target / check)
        line = probe.stdout.strip().splitlines()[-1] if probe.stdout.strip() else ""
        parts = line.split()
        if (
            probe.exit_code != 42
            or len(parts) != 4
            or parts[0] not in ("tar", "python")
        ):
            raise HarnessError(
                f"{label} worker check failed: {(probe.stderr or probe.stdout).strip()[-500:]}"
            )
        mode, os_name, raw_arch, libc = parts
        platform = _parse_worker_platform(os_name, raw_arch, libc)
        digest = hashlib.sha256(
            f"v2\0{cache_id}\0{python_version}\0{platform.key}\0{precompile_key}\0uv={int(include_uv)}".encode()
        ).hexdigest()[:24]
        lock = _ARCHIVE_LOCKS.setdefault(
            (asyncio.get_running_loop(), f"bundle:{digest}"), asyncio.Lock()
        )
        async with lock:
            built = await asyncio.to_thread(
                _build_python_worker_bundle_sync,
                cache_dir=_BUNDLE_DISK_CACHE / digest,
                python_version=python_version,
                platform=platform,
                prepare_requirements=prepare_requirements,
                precompile=precompile,
                include_uv=include_uv,
                label=label,
            )

        scratch = target.parent / f".vf-bundle-{uuid.uuid4().hex}"
        staged = scratch / target.name
        need_boot = mode != "tar"
        payload = await _load_bundle_upload_payload(digest, built, need_boot=need_boot)
        upload_sem = _BUNDLE_UPLOAD_SEMAPHORES.setdefault(
            asyncio.get_running_loop(),
            asyncio.Semaphore(_BUNDLE_MAX_CONCURRENT_UPLOADS),
        )

        async def upload_file(dest: str, data: bytes) -> None:
            for attempt in range(3):
                try:
                    async with upload_sem:
                        await runtime.write(dest, data)
                    return
                except Exception:
                    if attempt == 2:
                        raise
                    await asyncio.sleep(0.25 * (attempt + 1))

        remote_parts = [
            str(scratch / f"part-{idx:03d}") for idx in range(len(payload.chunks))
        ]
        cleaned = False
        try:
            uploads = [
                upload_file(dest, chunk)
                for dest, chunk in zip(remote_parts, payload.chunks, strict=True)
            ]
            if need_boot:
                # Minimal image without `tar`+`gzip`: upload the standalone CPython binary
                # plus its stdlib zip (~2.5 MiB) alongside the archive chunks.
                assert (
                    payload.boot_python is not None
                    and payload.boot_stdlib_zip is not None
                )
                boot_dir = scratch / "_boot"
                boot_py = str(boot_dir / "bin" / f"python{built.python_version}")
                boot_zip = str(boot_dir / "lib" / built.boot_stdlib_zip_path.name)
                uploads.append(upload_file(boot_py, payload.boot_python))
                uploads.append(upload_file(boot_zip, payload.boot_stdlib_zip))
                await asyncio.gather(*uploads)
                result = await runtime.run(
                    [
                        "sh",
                        "-ec",
                        _BUNDLE_EXTRACT_PYTHON,
                        "vf-bundle",
                        str(staged),
                        str(target),
                        check,
                        extra_check,
                        str(scratch),
                        boot_py,
                        *remote_parts,
                    ],
                    {},
                )
            else:
                await asyncio.gather(*uploads)
                result = await runtime.run(
                    [
                        "sh",
                        "-ec",
                        _BUNDLE_EXTRACT_TAR,
                        "vf-bundle",
                        str(staged),
                        str(target),
                        check,
                        extra_check,
                        str(scratch),
                        *remote_parts,
                    ],
                    {},
                )
            if result.exit_code:
                raise HarnessError(
                    f"{label} worker bundle install failed: "
                    f"{(result.stderr or result.stdout).strip()[-500:]}"
                )
            cleaned = True
        finally:
            if not cleaned:
                with contextlib.suppress(Exception):
                    await run_shielded(runtime.run(["rm", "-rf", str(scratch)], {}))
        cache.installed.add(key)
    return str(target / check)
