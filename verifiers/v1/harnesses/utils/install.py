"""Host-side helpers for installing harness programs and workspace binaries into a runtime."""

from __future__ import annotations

import asyncio
import contextlib
import gzip
import hashlib
import io
import shlex
import shutil
import tarfile
import uuid
from collections.abc import Sequence
from pathlib import Path, PurePosixPath
from weakref import WeakValueDictionary

import httpx

from verifiers.v1.errors import HarnessError
from verifiers.v1.runtimes import Runtime
from verifiers.v1.utils.aio import run_shielded

_ARCHIVE_DISK_CACHE = Path.home() / ".cache" / "verifiers" / "archives"
_ARCHIVE_CACHE: dict[tuple[str, str, tuple[str, ...]], dict[str, bytes]] = {}
_ARCHIVE_LOCKS: WeakValueDictionary[
    tuple[asyncio.AbstractEventLoop, str], asyncio.Lock
] = WeakValueDictionary()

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
