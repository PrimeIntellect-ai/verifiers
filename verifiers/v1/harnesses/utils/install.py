"""Build a relocatable Python environment for a workspace kernel on the evaluator."""

from __future__ import annotations

import tarfile
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from verifiers.v1.runtimes.worker_install import (
    WorkerPlatform,
    install_worker,
    run_uv,
    standalone_python,
)

if TYPE_CHECKING:
    from verifiers.v1.runtimes import Runtime


def _console_scripts(site: Path, venv: Path) -> None:
    """Move uv's target scripts into bin and make them use their sibling Python."""
    scripts = venv / "bin"
    (site / "bin").rename(scripts)
    (scripts / "uvx").unlink(missing_ok=True)
    for path in scripts.iterdir():
        if not path.is_file():
            continue
        with path.open("rb") as f:
            if f.read(2) != b"#!":
                continue
            interpreter = f.readline()
            body = f.read()
        # Long paths get a three-line shell wrapper instead of a plain shebang.
        if interpreter.startswith(b"/bin/sh") and body.startswith(b"'''exec'"):
            body = body.split(b"\n", 2)[2]
        path.unlink()  # uv may have hardlinked files from its cache.
        path.write_bytes(
            b"#!/bin/sh\n"
            b'\'\'\'exec\' "$(dirname -- "$0")/python" "$0" "$@"\n'
            b"' '''\n" + body
        )
        path.chmod(0o755)


def _runtime_files(info: tarfile.TarInfo) -> tarfile.TarInfo | None:
    """Leave out tests, type stubs, GUI modules and vendored debugger binaries."""
    if info.name.startswith("py/lib/") and info.name.endswith(
        ("/idlelib", "/tkinter", "/ensurepip", "/site-packages")
    ):
        return None
    if info.name.endswith(
        ("/tests", "/__pycache__", ".pyi", "/debugpy/_vendored", "/jedi/third_party")
    ):
        return None
    return info


async def install_python_worker_bundle(
    runtime: Runtime,
    *,
    directory: str,
    python_version: str,
    requirements: Callable[[Path], Sequence[str]],
) -> list[str]:
    """Install a Linux kernel with its own Python and uv, without workspace egress."""

    def build(archive: Path, platform: WorkerPlatform) -> None:
        python = standalone_python(platform, python_version)
        name = f"python{python_version}"
        venv = archive.parent / "venv"
        site = venv / "lib" / name / "site-packages"
        run_uv(
            "pip",
            "install",
            "--target",
            str(site),
            "--python-platform",
            f"{platform.arch}-unknown-linux-{platform.libc}",
            "--python-version",
            python_version,
            "uv",
            *requirements(archive.parent),
        )
        _console_scripts(site, venv)
        (venv / "pyvenv.cfg").write_text(
            "home = ../py/bin\ninclude-system-site-packages = false\n"
            f"version = {python_version}\n"
        )
        (venv / "bin/python").symlink_to(f"../../py/bin/{name}")
        for alias in ("python3", name):
            (venv / "bin" / alias).symlink_to("python")

        with tarfile.open(archive, "w:gz", compresslevel=1) as tar:
            tar.add(python / "bin" / name, f"py/bin/{name}")
            tar.add(python / "lib" / name, f"py/lib/{name}", filter=_runtime_files)
            tar.add(venv, "venv", filter=_runtime_files)

    await install_worker(
        runtime,
        directory=directory,
        files=("venv/bin/python", "venv/bin/uv"),
        build=build,
    )
    # Preserve the task's PATH precedence while making kernel tools available.
    return [
        "sh",
        "-ec",
        'export VIRTUAL_ENV="$0" PATH="${PATH:+$PATH:}$0/bin"; exec "$0/bin/python" -I -u "$@"',
        f"{directory}/venv",
    ]
