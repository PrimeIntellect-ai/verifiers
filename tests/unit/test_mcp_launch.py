"""Unit tests for MCP tool-server packaging and sandbox installation (`verifiers/v1/mcp/launch.py`)."""

from __future__ import annotations

import asyncio
import os
import shutil
import subprocess
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

from verifiers.v1.errors import ToolsetError
from verifiers.v1.mcp import launch
from verifiers.v1.mcp.server import ServerBase
from verifiers.v1.runtimes.base import ProgramResult, RuntimeCache


class _FakeRuntime:
    """Minimal Runtime double executing shell commands in a local temp directory."""

    def __init__(
        self,
        workdir: Path,
        *,
        user: str | None = None,
        cache: RuntimeCache | None = None,
        env: dict[str, str] | None = None,
    ) -> None:
        self.workdir = workdir
        self.user = user
        self.backend = SimpleNamespace(cache=cache or RuntimeCache())
        self._env = dict(env or {})
        self.commands: list[list[str]] = []
        self.writes: list[str] = []

    def with_user(self, user: str | None) -> _FakeRuntime:
        return _FakeRuntime(
            self.workdir, user=user, cache=self.backend.cache, env=self._env
        )

    async def write(self, path: str, data: bytes) -> None:
        self.writes.append(path)
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)

    async def run(self, argv: list[str], env: dict[str, str]) -> ProgramResult:
        self.commands.append(list(argv))
        proc = await asyncio.create_subprocess_exec(
            *argv,
            cwd=str(self.workdir),
            env={**self._env, **env} if self._env else None,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout, stderr = await proc.communicate()
        return ProgramResult(
            proc.returncode or 0,
            stdout.decode(errors="replace"),
            stderr.decode(errors="replace"),
        )


def _make_pure_project(
    root: Path,
    name: str,
    *,
    version: str = "0.1.0",
    deps: list[str] | None = None,
    body: str = "VALUE = 1\n",
) -> Path:
    module_name = name.replace("-", "_")
    project = root / module_name
    pkg = project / module_name
    pkg.mkdir(parents=True, exist_ok=True)
    (project / "pyproject.toml").write_text(
        "[build-system]\n"
        'requires = ["hatchling"]\n'
        'build-backend = "hatchling.build"\n'
        "[project]\n"
        f'name = "{name}"\n'
        f'version = "{version}"\n'
        f"dependencies = {deps or []!r}\n"
    )
    (pkg / "__init__.py").write_text(body)
    return project


def _make_server(module_name: str, package_path: Path, server_name: str = "demo"):
    mod = types.ModuleType(module_name)
    mod.__file__ = str(package_path / module_name / "__init__.py")
    cls = type("DemoServer", (), {"__module__": module_name})
    return mod, SimpleNamespace(__class__=cls, server_name=server_name)


def test_build_package_prefers_pure_wheel_and_extracts_dist_name(
    tmp_path: Path,
) -> None:
    project = _make_pure_project(tmp_path, "demo-pure", version="1.2.3")
    name, data = launch._build_package(project)
    assert name.endswith(("-py3-none-any.whl", "-py2.py3-none-any.whl"))
    assert launch._dist_name(name, data) == "demo-pure"


def test_build_package_falls_back_to_sdist_for_non_pure_wheel(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = _make_pure_project(tmp_path, "demo-native", version="0.2.0")
    real_run = launch._run_package_build
    calls: list[list[str]] = []

    def fake_run(command: list[str], src: Path):
        calls.append(list(command))
        if "--wheel" in command:
            out_dir = Path(command[command.index("--out-dir") + 1])
            (
                out_dir / "demo_native-0.2.0-cp313-cp313-manylinux_2_17_x86_64.whl"
            ).write_bytes(b"fake")
            return subprocess.CompletedProcess(command, 0, "", "")
        return real_run(command, src)

    monkeypatch.setattr(launch, "_run_package_build", fake_run)
    launch._build_package.cache_clear()
    try:
        name, data = launch._build_package(project)
    finally:
        launch._build_package.cache_clear()

    assert name == "demo_native-0.2.0.tar.gz"
    assert launch._dist_name(name, data) == "demo-native"
    assert any("--wheel" in c for c in calls)
    assert any("--sdist" in c for c in calls)


async def _run_async(
    *argv: str, cwd: Path | None = None, check: bool = True
) -> ProgramResult:
    proc = await asyncio.create_subprocess_exec(
        *argv,
        cwd=str(cwd) if cwd is not None else None,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    stdout, stderr = await proc.communicate()
    result = ProgramResult(
        proc.returncode or 0,
        stdout.decode(errors="replace"),
        stderr.decode(errors="replace"),
    )
    if check and result.exit_code != 0:
        raise AssertionError(f"{argv} failed ({result.exit_code}): {result.stderr}")
    return result


async def test_install_combines_pending_packages_and_reuses_prebaked_venv(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A prebaked `.vf-venv` with all dependencies skips PyPI resolution while still
    reinstalling the updated local wheels in a single `uv pip install` call."""
    sources_dir = tmp_path / "src"
    base_pkg = _make_pure_project(
        sources_dir, "vf-base-pkg", version="1.0.0", body="V = 'new'\n"
    )
    task_pkg = _make_pure_project(
        sources_dir,
        "vf-task-pkg",
        version="0.1.0",
        deps=["vf-base-pkg>=1.0.0", "packaging>=20"],
        body="T = 'new'\n",
    )

    sandbox = tmp_path / "sandbox"
    sandbox.mkdir()
    prebaked_venv = sandbox / ".vf-venv"
    await _run_async("uv", "venv", str(prebaked_venv))
    # Prebake packaging (and an older copy of vf_base_pkg with the same version) into .vf-venv.
    old_dir = tmp_path / "old"
    old_base = _make_pure_project(
        old_dir, "vf-base-pkg", version="1.0.0", body="V = 'old'\n"
    )
    old_whl_dir = tmp_path / "old_whl"
    await _run_async(
        "uv",
        "build",
        "--wheel",
        "--no-create-gitignore",
        "--out-dir",
        str(old_whl_dir),
        ".",
        cwd=old_base,
    )
    old_whl = next(old_whl_dir.glob("*.whl"))
    await _run_async(
        "uv",
        "pip",
        "install",
        "--python",
        str(prebaked_venv),
        "packaging",
        str(old_whl),
    )

    mod, server = _make_server("vf_task_pkg", task_pkg, server_name="task")
    monkeypatch.setitem(sys.modules, "vf_task_pkg", mod)
    monkeypatch.setattr(
        launch,
        "_package_dir",
        lambda cls: str(base_pkg) if cls is ServerBase else str(task_pkg),
    )

    # Point UV_OFFLINE=1 so any accidental PyPI network resolution would fail loudly.
    offline_env = {**os.environ, "UV_OFFLINE": "1"}
    runtime = _FakeRuntime(sandbox, env=offline_env)
    python = await launch._install_in_sandbox(server, runtime)  # type: ignore[arg-type]

    assert python == str(prebaked_venv / "bin/python")
    # Only one install shell invocation (plus the initial `pwd`), with both wheels combined.
    sh_cmds = [cmd[2] for cmd in runtime.commands if cmd[:2] == ["sh", "-c"]]
    assert len(sh_cmds) == 1
    assert sh_cmds[0].count("--no-deps --reinstall") == 1
    assert "vf_base_pkg-1.0.0" in sh_cmds[0] and "vf_task_pkg-0.1.0" in sh_cmds[0]

    # Verify the freshly uploaded wheel replaced the prebaked copy and imports work.
    check = await _run_async(
        python,
        "-c",
        "import vf_base_pkg, vf_task_pkg, packaging; print(vf_base_pkg.V, vf_task_pkg.T)",
        cwd=tmp_path,
    )
    assert check.stdout.strip() == "new new"

    # A second call for the same sources reuses cache with zero extra remote commands (even `pwd`).
    before = len(runtime.commands)
    python2 = await launch._install_in_sandbox(server, runtime)  # type: ignore[arg-type]
    assert python2 == python
    assert len(runtime.commands) == before


async def test_install_falls_back_and_isolates_venv_when_deps_unsatisfied(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When preinstalled system/venv packages do not satisfy dependencies, `_install_in_sandbox`
    drops `--system-site-packages` on a newly created venv and resolves all pending packages in
    a single combined `uv pip install` call."""
    sources_dir = tmp_path / "src"
    base_pkg = _make_pure_project(sources_dir, "vf-iso-base", version="1.0.0")
    task_pkg = _make_pure_project(
        sources_dir,
        "vf-iso-task",
        version="0.1.0",
        deps=["vf-iso-base>=1.0.0", "vf-missing-dep>=1.0"],
    )
    # Build a local wheel for `vf-missing-dep` into a find-links directory so the fallback
    # resolves offline without hitting PyPI.
    dep_pkg = _make_pure_project(
        sources_dir, "vf-missing-dep", version="1.5.0", body="DEP = 99\n"
    )
    links = tmp_path / "links"
    await _run_async(
        "uv",
        "build",
        "--wheel",
        "--no-create-gitignore",
        "--out-dir",
        str(links),
        ".",
        cwd=dep_pkg,
    )

    sandbox = tmp_path / "sandbox"
    sandbox.mkdir()
    mod, server = _make_server("vf_iso_task", task_pkg, server_name="iso")
    monkeypatch.setitem(sys.modules, "vf_iso_task", mod)
    monkeypatch.setattr(
        launch,
        "_package_dir",
        lambda cls: str(base_pkg) if cls is ServerBase else str(task_pkg),
    )

    env = {
        **os.environ,
        "UV_NO_INDEX": "1",
        "UV_FIND_LINKS": str(links),
    }
    runtime = _FakeRuntime(sandbox, env=env)
    python = await launch._install_in_sandbox(server, runtime)  # type: ignore[arg-type]

    # Newly created venv must be isolated after fallback so system packages cannot leak in.
    pyvenv_cfg = (sandbox / ".vf-venv" / "pyvenv.cfg").read_text()
    assert "include-system-site-packages = false" in pyvenv_cfg

    check = await _run_async(
        python,
        "-c",
        "import vf_iso_base, vf_iso_task, vf_missing_dep; print(vf_missing_dep.DEP)",
        cwd=tmp_path,
    )
    assert check.stdout.strip() == "99"


async def test_install_reuses_system_site_packages_when_satisfied(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When a fresh venv created with `--system-site-packages` already satisfies all
    dependencies (via system site-packages), no PyPI lookup occurs and the venv keeps
    `include-system-site-packages = true`."""
    sources_dir = tmp_path / "src"
    base_pkg = _make_pure_project(sources_dir, "vf-sys-base", version="1.0.0")
    task_pkg = _make_pure_project(
        sources_dir,
        "vf-sys-task",
        version="0.1.0",
        deps=["vf-sys-base>=1.0.0"],
    )

    sandbox = tmp_path / "sandbox"
    sandbox.mkdir()
    probe_venv = tmp_path / "probe-venv"
    await _run_async("uv", "venv", "--system-site-packages", str(probe_venv))
    probe = await _run_async(
        str(probe_venv / "bin" / "python"),
        "-I",
        "-c",
        (
            "try:\n"
            "    import packaging\n"
            "except ImportError:\n"
            "    from pip._vendor import packaging\n"
        ),
        check=False,
    )
    if probe.exit_code != 0:
        pytest.skip("base interpreter lacks packaging and pip._vendor.packaging")

    mod, server = _make_server("vf_sys_task", task_pkg, server_name="sys")
    monkeypatch.setitem(sys.modules, "vf_sys_task", mod)
    monkeypatch.setattr(
        launch,
        "_package_dir",
        lambda cls: str(base_pkg) if cls is ServerBase else str(task_pkg),
    )

    # UV_OFFLINE=1 ensures the fallback cannot hit PyPI; test only succeeds if the fast path passes.
    env = {**os.environ, "UV_OFFLINE": "1", "UV_NO_INDEX": "1"}
    runtime = _FakeRuntime(sandbox, env=env)
    python = await launch._install_in_sandbox(server, runtime)  # type: ignore[arg-type]

    pyvenv_cfg = (sandbox / ".vf-venv" / "pyvenv.cfg").read_text()
    assert "include-system-site-packages = true" in pyvenv_cfg
    check = await _run_async(
        python,
        "-c",
        "import vf_sys_base, vf_sys_task; print(vf_sys_base.VALUE, vf_sys_task.VALUE)",
        cwd=tmp_path,
    )
    assert check.stdout.strip() == "1 1"


def test_deps_check_validates_extras_and_version_bounds(tmp_path: Path) -> None:
    """`_DEPS_CHECK` catches unsatisfied extras and outdated versions, and passes when met."""
    venv = tmp_path / "v"
    subprocess.run(["uv", "venv", str(venv)], check=True, capture_output=True)
    subprocess.run(
        ["uv", "pip", "install", "--python", str(venv), "packaging"],
        check=True,
        capture_output=True,
    )

    # Create pkg_root requiring pkg_mid[opt]>=1.0, where pkg_mid[opt] requires pkg_leaf>=2.0.
    src = tmp_path / "pkgs"
    leaf_old = _make_pure_project(src / "old", "vf-leaf", version="1.0.0")
    leaf_new = _make_pure_project(src / "new", "vf-leaf", version="2.1.0")
    mid = src / "mid"
    (mid / "vf_mid").mkdir(parents=True)
    (mid / "pyproject.toml").write_text(
        "[build-system]\n"
        'requires = ["hatchling"]\n'
        'build-backend = "hatchling.build"\n'
        "[project]\n"
        'name = "vf-mid"\n'
        'version = "1.0.0"\n'
        "[project.optional-dependencies]\n"
        'opt = ["vf-leaf>=2.0"]\n'
    )
    (mid / "vf_mid" / "__init__.py").write_text("")
    root = _make_pure_project(
        src, "vf-root", version="1.0.0", deps=["vf-mid[opt]>=1.0"]
    )

    whls = tmp_path / "whls"
    for proj, sub in [
        (leaf_old, "old"),
        (leaf_new, "new"),
        (mid, "mid"),
        (root, "root"),
    ]:
        out = whls / sub
        subprocess.run(
            [
                "uv",
                "build",
                "--wheel",
                "--no-create-gitignore",
                "--out-dir",
                str(out),
                ".",
            ],
            cwd=proj,
            check=True,
            capture_output=True,
        )

    py = str(venv / "bin/python")
    # Install root + mid + old leaf (1.0.0 < 2.0) -> _DEPS_CHECK must fail!
    subprocess.run(
        [
            "uv",
            "pip",
            "install",
            "--python",
            str(venv),
            "--no-deps",
            str(next((whls / "root").glob("*.whl"))),
            str(next((whls / "mid").glob("*.whl"))),
            str(next((whls / "old").glob("*.whl"))),
        ],
        check=True,
        capture_output=True,
    )
    assert (
        subprocess.run(
            [py, "-I", "-c", launch._DEPS_CHECK, "vf-root"],
            capture_output=True,
            check=False,
        ).returncode
        != 0
    )

    # Upgrade leaf to 2.1.0 -> _DEPS_CHECK must succeed!
    subprocess.run(
        [
            "uv",
            "pip",
            "install",
            "--python",
            str(venv),
            "--no-deps",
            "--reinstall",
            str(next((whls / "new").glob("*.whl"))),
        ],
        check=True,
        capture_output=True,
    )
    good = subprocess.run(
        [py, "-I", "-c", launch._DEPS_CHECK, "vf-root"],
        capture_output=True,
        check=False,
    )
    assert good.returncode == 0, good.stderr.decode()

    # A prerelease dependency does not satisfy a non-prerelease specifier unless it is one
    # of the uploaded root distributions being installed.
    leaf_pre = _make_pure_project(src / "pre", "vf-leaf", version="2.2.0a1")
    out_pre = whls / "pre"
    subprocess.run(
        [
            "uv",
            "build",
            "--wheel",
            "--no-create-gitignore",
            "--out-dir",
            str(out_pre),
            ".",
        ],
        cwd=leaf_pre,
        check=True,
        capture_output=True,
    )
    subprocess.run(
        [
            "uv",
            "pip",
            "install",
            "--python",
            str(venv),
            "--no-deps",
            "--reinstall",
            str(next(out_pre.glob("*.whl"))),
        ],
        check=True,
        capture_output=True,
    )
    pre_rejected = subprocess.run(
        [py, "-I", "-c", launch._DEPS_CHECK, "vf-root"],
        capture_output=True,
        check=False,
    )
    assert pre_rejected.returncode != 0
    pre_as_root = subprocess.run(
        [py, "-I", "-c", launch._DEPS_CHECK, "vf-root", "vf-leaf"],
        capture_output=True,
        check=False,
    )
    assert pre_as_root.returncode == 0, pre_as_root.stderr.decode()

    # Running with `-I` ignores both workspace `packaging.py` shadowing and user site-packages.
    hijack_dir = tmp_path / "hijack"
    hijack_dir.mkdir()
    (hijack_dir / "packaging.py").write_text(
        "raise RuntimeError('should not import')\n"
    )
    isolated = subprocess.run(
        [py, "-I", "-c", launch._DEPS_CHECK, "vf-root", "vf-leaf"],
        cwd=hijack_dir,
        capture_output=True,
        check=False,
    )
    assert isolated.returncode == 0, isolated.stderr.decode()


def test_build_package_falls_back_to_sdist_on_wheel_timeout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A timeout during the speculative `--wheel` build falls back to building an sdist."""
    proj = _make_pure_project(tmp_path / "src", "vf-timeout-pkg", version="0.1.0")
    real_run = launch._run_package_build
    calls: list[list[str]] = []

    def fake_run(command: list[str], src: Path) -> subprocess.CompletedProcess[str]:
        calls.append(command)
        if "--wheel" in command:
            raise ToolsetError("package build timed out")
        return real_run(command, src)

    monkeypatch.setattr(launch, "_run_package_build", fake_run)
    launch._build_package.cache_clear()
    try:
        name, data = launch._build_package(proj)
    finally:
        launch._build_package.cache_clear()

    assert name.endswith(".tar.gz")
    assert len(data) > 0
    assert any("--wheel" in cmd for cmd in calls)
    assert any("--sdist" in cmd for cmd in calls)


async def test_install_drains_sibling_writes_on_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """If one concurrent upload fails, `_install_in_sandbox` waits for sibling writes to finish
    before releasing `mcp_lock` and raising."""
    sources_dir = tmp_path / "src"
    base_pkg = _make_pure_project(sources_dir, "vf-drain-base", version="1.0.0")
    task_pkg = _make_pure_project(
        sources_dir, "vf-drain-task", version="0.1.0", deps=["vf-drain-base>=1.0.0"]
    )
    mod, server = _make_server("vf_drain_task", task_pkg, server_name="drain")
    monkeypatch.setitem(sys.modules, "vf_drain_task", mod)
    monkeypatch.setattr(
        launch,
        "_package_dir",
        lambda cls: str(base_pkg) if cls is ServerBase else str(task_pkg),
    )

    sandbox = tmp_path / "sandbox"
    sandbox.mkdir()
    sibling_finished = False
    write_count = 0

    class _FlakyWriteRuntime(_FakeRuntime):
        async def write(self, path: str, content: bytes) -> None:
            nonlocal sibling_finished, write_count
            write_count += 1
            if write_count == 1:
                await asyncio.sleep(0.01)
                raise RuntimeError("boom upload")
            await asyncio.sleep(0.05)
            await super().write(path, content)
            sibling_finished = True

    runtime = _FlakyWriteRuntime(sandbox)
    with pytest.raises(RuntimeError, match="boom upload"):
        await launch._install_in_sandbox(server, runtime)  # type: ignore[arg-type]

    assert sibling_finished
    assert not runtime.backend.cache.mcp_lock.locked()


async def test_install_retry_after_failed_probe_still_isolates_venv(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When a first install fails after creating `.vf-venv` with `--system-site-packages`,
    a subsequent retry does not treat `.vf-venv` as prebaked and isolates it on fallback."""
    sources_dir = tmp_path / "src"
    base_pkg = _make_pure_project(sources_dir, "vf-retry-base", version="1.0.0")
    task_pkg = _make_pure_project(
        sources_dir,
        "vf-retry-task",
        version="0.1.0",
        deps=["vf-retry-base>=1.0.0", "vf-retry-dep>=1.0"],
    )
    dep_pkg = _make_pure_project(sources_dir, "vf-retry-dep", version="1.2.0")
    links = tmp_path / "links"
    await _run_async(
        "uv",
        "build",
        "--wheel",
        "--no-create-gitignore",
        "--out-dir",
        str(links),
        ".",
        cwd=dep_pkg,
    )
    mod, server = _make_server("vf_retry_task", task_pkg, server_name="retry")
    monkeypatch.setitem(sys.modules, "vf_retry_task", mod)
    monkeypatch.setattr(
        launch,
        "_package_dir",
        lambda cls: str(base_pkg) if cls is ServerBase else str(task_pkg),
    )

    sandbox = tmp_path / "sandbox"
    sandbox.mkdir()
    # First attempt fails offline (cannot resolve vf-retry-dep) after creating the probe venv.
    offline_env = {**os.environ, "UV_OFFLINE": "1", "UV_NO_INDEX": "1"}
    runtime = _FakeRuntime(sandbox, env=offline_env)
    with pytest.raises(ToolsetError, match="install failed"):
        await launch._install_in_sandbox(server, runtime)  # type: ignore[arg-type]

    # Retry with links available: must still drop `--system-site-packages`.
    runtime._env = {**os.environ, "UV_NO_INDEX": "1", "UV_FIND_LINKS": str(links)}
    await launch._install_in_sandbox(server, runtime)  # type: ignore[arg-type]

    pyvenv_cfg = (sandbox / ".vf-venv" / "pyvenv.cfg").read_text()
    assert "include-system-site-packages = false" in pyvenv_cfg
    assert not (sandbox / ".vf-venv" / ".vf-system-probe").exists()


async def test_install_fallback_venv_failure_is_not_masked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failing `uv venv` inside the fallback branch must abort the install and keep
    `.vf-system-probe` rather than exiting 0 via a trailing `rm -f`."""
    sources_dir = tmp_path / "src"
    base_pkg = _make_pure_project(sources_dir, "vf-mask-base", version="1.0.0")
    task_pkg = _make_pure_project(
        sources_dir,
        "vf-mask-task",
        version="0.1.0",
        deps=["vf-mask-base>=1.0.0", "vf-nonexistent-dep>=1.0"],
    )
    mod, server = _make_server("vf_mask_task", task_pkg, server_name="mask")
    monkeypatch.setitem(sys.modules, "vf_mask_task", mod)
    monkeypatch.setattr(
        launch,
        "_package_dir",
        lambda cls: str(base_pkg) if cls is ServerBase else str(task_pkg),
    )

    real_uv = shutil.which("uv")
    assert real_uv is not None
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    wrapper = fake_bin / "uv"
    wrapper.write_text(
        "#!/bin/sh\n"
        'if [ "$1" = "venv" ] && [ "$2" = "--allow-existing" ] && [ "$3" != "--system-site-packages" ]; then\n'
        '  echo "simulated fallback venv failure" >&2\n'
        "  exit 23\n"
        "fi\n"
        f'exec "{real_uv}" "$@"\n'
    )
    wrapper.chmod(0o755)

    sandbox = tmp_path / "sandbox"
    sandbox.mkdir()
    env = {
        **os.environ,
        "PATH": f"{fake_bin}:{os.environ.get('PATH', '')}",
        "UV_OFFLINE": "1",
        "UV_NO_INDEX": "1",
    }
    runtime = _FakeRuntime(sandbox, env=env)
    with pytest.raises(ToolsetError, match="simulated fallback venv failure"):
        await launch._install_in_sandbox(server, runtime)  # type: ignore[arg-type]

    assert not runtime.backend.cache.mcp_sources
    assert (sandbox / ".vf-venv" / ".vf-system-probe").exists()
