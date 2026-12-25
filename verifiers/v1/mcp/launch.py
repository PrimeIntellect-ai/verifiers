from __future__ import annotations

import asyncio
import contextlib
import email
import io
import math
import secrets
import shlex
import shutil
import subprocess
import sys
import sysconfig
import tarfile
import tempfile
import uuid
import zipfile
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from importlib.metadata import PathDistribution, distribution, packages_distributions
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, TypeVar
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from verifiers.v1.errors import ToolsetError
from verifiers.v1.interception.relay import write_route
from verifiers.v1.interception.tunnel import PrimeTunnel
from verifiers.v1.mcp.server import (
    MCPURL,
    STATE_ROUTE_PARAM,
    STATE_SIGNATURE_PARAM,
    STATE_TOKEN,
    STATE_URL_PARAM,
    ServerBase,
    state_signature,
)
from verifiers.v1.mcp.toolset import BaseToolsetConfig, ToolsetTimeoutConfig
from verifiers.v1.runtimes import (
    PrimeConfig,
    Runtime,
    RuntimeBackend,
    backend_cls,
    provision_backend,
)
from verifiers.v1.runtimes.base import _ENSURE_UV
from verifiers.v1.runtimes.private_network import (
    join_shared_tool_network,
    lan_host,
    shared_tool_network,
)
from verifiers.v1.state import State
from verifiers.v1.utils.aio import run_shielded
from verifiers.v1.utils.logging import get_logger

if TYPE_CHECKING:
    from verifiers.v1.mcp.toolset import Toolset
    from verifiers.v1.session import MCPProxy

logger = get_logger(__name__)

_PACKAGE_BUILD_TIMEOUT_SECONDS = 300

_K = TypeVar("_K")
_V = TypeVar("_V")


def _cached_worker(fn: Callable[[_K], _V]) -> Callable[[_K], Awaitable[_V]]:
    """Cache successful package work per process and share in-flight work per loop."""
    results: dict[_K, _V] = {}
    pending: dict[tuple[asyncio.AbstractEventLoop, _K], asyncio.Task[_V]] = {}

    async def load(key: _K) -> _V:
        value = await asyncio.to_thread(fn, key)
        results[key] = value
        return value

    async def get(key: _K) -> _V:
        if key in results:
            return results[key]
        slot = (asyncio.get_running_loop(), key)
        task = pending.get(slot)
        if task is not None and not task.done():
            return await asyncio.shield(task)
        # A cancelled owner still drains its worker before a retry can start.
        task = asyncio.create_task(load(key))
        pending[slot] = task
        try:
            return await run_shielded(task)
        finally:
            # A retry can replace a failed task before its owner resumes.
            if pending.get(slot) is task:
                del pending[slot]

    return get


# Any HTTP response, including MCP's 406 to a bare GET, proves the server is listening.
_PROBE = """
import sys, time, urllib.error, urllib.request
deadline = time.monotonic() + float(sys.argv[2])
interval = 0.1
while True:
    try:
        urllib.request.urlopen(sys.argv[1], timeout=2); sys.exit(0)
    except urllib.error.HTTPError:
        sys.exit(0)
    except Exception:
        pass
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        sys.exit(1)
    time.sleep(min(interval, remaining))
    interval = min(interval * 1.5, 0.5)
"""

# Verify transitive dependency satisfaction for packages installed into `.vf-venv`
# (including packages visible through `--system-site-packages`) so prebaked images can
# skip PyPI resolution after a `--no-deps` install of the thin local wheels.
# Always invoked with `python -I` so neither cwd nor root's user-site can shadow imports
# or satisfy dependencies unavailable to an unprivileged server user.
_DEPS_CHECK = """
import importlib.metadata as im, sys
try:
    from packaging.requirements import Requirement
    from packaging.utils import canonicalize_name
    from packaging.version import Version
except ImportError:
    from pip._vendor.packaging.requirements import Requirement
    from pip._vendor.packaging.utils import canonicalize_name
    from pip._vendor.packaging.version import Version
dists = {}
for d in im.distributions():
    name = d.metadata["Name"]
    if name:
        dists.setdefault(canonicalize_name(name), d)
roots = {canonicalize_name(p) for p in sys.argv[1:]}
seen = set()
stack = [(p, "") for p in roots]
while stack:
    pkg, extra = stack.pop()
    if (pkg, extra) in seen:
        continue
    seen.add((pkg, extra))
    dist = dists.get(pkg)
    if dist is None:
        sys.exit(1)
    env = {"extra": extra}
    for req_s in dist.requires or []:
        req = Requirement(req_s)
        if req.marker and not req.marker.evaluate(env):
            continue
        if req.url:
            sys.exit(1)
        dep = canonicalize_name(req.name)
        dep_dist = dists.get(dep)
        allow_pre = True if dep in roots else bool(req.specifier.prereleases)
        if dep_dist is None or not req.specifier.contains(
            Version(dep_dist.version), prereleases=allow_pre
        ):
            sys.exit(1)
        if (dep, "") not in seen:
            stack.append((dep, ""))
        for req_extra in req.extras:
            norm = canonicalize_name(req_extra)
            if (dep, norm) not in seen:
                stack.append((dep, norm))
"""

_PURE_WHEEL_SUFFIXES = ("-py3-none-any.whl", "-py2.py3-none-any.whl")


_Module = tuple[str, str | None]


def _module(cls: type) -> _Module:
    name = cls.__module__
    return name, getattr(sys.modules.get(name), "__file__", None)


def _package_dir(module: _Module, packages: Mapping[str, list[str]]) -> str:
    module_name, filename = module
    if filename:
        path = Path(filename).resolve()
        # An installed wheel owns its recorded files, even when its venv lives
        # inside an unrelated source checkout with a pyproject.toml above it.
        for name in packages.get(module_name.partition(".")[0], []):
            files = distribution(name).files or []
            # A normal wheel records this exact path. Only resolve the rest of
            # RECORD when a symlink or a noncanonical path could be involved.
            if not any(
                file.name == path.name and file.locate() == path for file in files
            ) and not any(Path(file.locate()).resolve() == path for file in files):
                continue
            for file in files:
                if file.name == "WHEEL" and file.parent.suffix == ".dist-info":
                    return str(Path(file.locate()).parent.resolve())
        for parent in path.parents:
            if parent.name in {"site-packages", "dist-packages"}:
                break
            if (parent / "pyproject.toml").exists():
                return str(parent)
    raise ToolsetError(
        f"cannot package {module_name!r} for a sandbox: "
        "no installed wheel or source project found"
    )


@_cached_worker
def _package_sources(modules: tuple[_Module, ...]) -> tuple[str, ...]:
    # One metadata scan covers both the framework and the tool server. Key the
    # result by module and file so generated server classes can be collected.
    packages = packages_distributions()
    return tuple(dict.fromkeys(_package_dir(module, packages) for module in modules))


def _dist_name(filename: str, data: bytes) -> str | None:
    """Read the distribution Name from a built wheel or sdist archive."""
    if filename.endswith(".whl"):
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            for member in archive.infolist():
                if member.filename.endswith(".dist-info/METADATA"):
                    return email.message_from_bytes(archive.read(member.filename)).get(
                        "Name"
                    )
    elif filename.endswith(".tar.gz"):
        with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as archive:
            for member in archive.getmembers():
                if member.name.count("/") == 1 and member.name.endswith("/PKG-INFO"):
                    extracted = archive.extractfile(member)
                    if extracted is not None:
                        return email.message_from_bytes(extracted.read()).get("Name")
    return None


def _run_package_build(
    command: list[str], src: Path
) -> subprocess.CompletedProcess[str]:
    try:
        # Run from the source root so uv discovers this project's workspace,
        # uv.toml, indexes, constraints, and Python configuration rather than
        # inheriting configuration from the launcher's working directory.
        return subprocess.run(
            command,
            cwd=src,
            capture_output=True,
            text=True,
            check=False,
            timeout=_PACKAGE_BUILD_TIMEOUT_SECONDS,
        )
    except FileNotFoundError as e:
        raise ToolsetError(
            f"cannot build package for {src}: uv is not installed"
        ) from e
    except subprocess.TimeoutExpired as e:
        raise ToolsetError(
            f"package build timed out after {_PACKAGE_BUILD_TIMEOUT_SECONDS}s for {src}"
        ) from e


def _build_package(src: Path) -> tuple[str, bytes]:
    """Transfer installed wheel files or build a source project's pure wheel or sdist."""
    with tempfile.TemporaryDirectory(prefix="vf-package-") as directory:
        out = Path(directory)
        if src.suffix == ".dist-info":
            dist = PathDistribution(src)
            files = dist.files
            if not files:
                raise ToolsetError(f"cannot package {src}: missing RECORD")
            package = out / "package"
            scripts = {
                entry.name
                for entry in dist.entry_points
                if entry.group in {"console_scripts", "gui_scripts"}
            }
            script_dir = (
                Path(sysconfig.get_path("scripts")).resolve() if scripts else None
            )
            directories = set()
            for file in files:
                # Installers regenerate entry-point scripts for the target Python.
                if ".." in file.parts or file.is_absolute():
                    if (
                        file.name in scripts
                        and Path(file.locate()).parent.resolve() == script_dir
                    ):
                        continue
                    raise ToolsetError(
                        f"cannot package {src}: installed file outside site-packages: {file}"
                    )
                if file.suffix == ".pyc" or (
                    file.parent.name == src.name
                    and file.name
                    in {
                        "RECORD",
                        "RECORD.jws",
                        "RECORD.p7s",
                        "INSTALLER",
                        "REQUESTED",
                        "direct_url.json",
                        "uv_cache.json",
                    }
                ):
                    continue
                target = package / file
                parent = target.parent
                if parent not in directories:
                    parent.mkdir(parents=True, exist_ok=True)
                    directories.add(parent)
                shutil.copy2(file.locate(), target)
            command = [
                "uv",
                "tool",
                "run",
                "--from",
                "wheel==0.48.0",
                "wheel",
                "pack",
                "--dest-dir",
                str(out),
                str(package),
            ]
            result = _run_package_build(command, src)
        else:
            # Prefer a platform-independent pure-Python wheel so target VMs skip PEP 517
            # build-backend downloads; fall back to an sdist for platform-specific builds
            # or if the speculative wheel build fails or times out.
            def build(kind: str, directory: Path) -> subprocess.CompletedProcess[str]:
                return _run_package_build(
                    [
                        "uv",
                        "build",
                        kind,
                        "--no-create-gitignore",
                        "--color",
                        "never",
                        "--out-dir",
                        str(directory),
                        ".",
                    ],
                    src,
                )

            wheel_dir = out / "wheel"
            wheel_dir.mkdir()
            wheel_result: subprocess.CompletedProcess[str] | None = None
            try:
                wheel_result = build("--wheel", wheel_dir)
            except ToolsetError as e:
                if isinstance(e.__cause__, FileNotFoundError):
                    raise
                logger.debug(
                    "speculative wheel build for %s failed (%s); falling back to sdist",
                    src,
                    e,
                )
            if wheel_result is not None and wheel_result.returncode == 0:
                wheels = [path for path in wheel_dir.iterdir() if path.is_file()]
                if len(wheels) == 1 and wheels[0].name.endswith(_PURE_WHEEL_SUFFIXES):
                    return wheels[0].name, wheels[0].read_bytes()
            shutil.rmtree(wheel_dir)
            result = build("--sdist", out)
        if result.returncode != 0:
            detail = "\n".join(
                text[-2000:]
                for part in (result.stdout, result.stderr)
                if (text := part.strip())
            )
            raise ToolsetError(f"package build failed for {src}: {detail[-2000:]}")
        artifacts = [path for path in out.iterdir() if path.is_file()]
        if len(artifacts) != 1:
            names = ", ".join(sorted(path.name for path in artifacts)) or "none"
            raise ToolsetError(
                f"package build for {src} produced {len(artifacts)} distributions: {names}"
            )
        artifact = artifacts[0]
        return artifact.name, artifact.read_bytes()


@dataclass(frozen=True)
class _Package:
    name: str
    data: bytes
    distribution: str | None


@_cached_worker
def _cached_package(src: Path) -> _Package:
    name, data = _build_package(src)
    return _Package(name, data, _dist_name(name, data))


async def _install_in_sandbox(server: ServerBase, agent_runtime: Runtime) -> str:
    # Install as root; the agent user only runs the server.
    runtime = (
        agent_runtime if agent_runtime.user is None else agent_runtime.with_user(None)
    )
    # Prime VMs mount /tmp as a small tmpfs, while the runtime workdir lives on
    # the VM's root disk. Keep source, build scratch space, and uv's cache on the
    # durable runtime filesystem so ordinary dependency installs cannot exhaust
    # the tmpfs.
    # Every runtime runs commands in its working directory; not every config names it.
    runtime_cache = runtime.backend.cache
    sources = await _package_sources((_module(ServerBase), _module(type(server))))
    needs_share = agent_runtime.user is not None
    # Servers in the same service install into one physical environment.
    # Serialize its mutations and only remember sources after a successful install.
    async with runtime_cache.mcp_lock:
        workdir = runtime_cache.mcp_workdir
        if workdir is None:
            located = await runtime.run(["pwd"], {})
            workdir = located.stdout.strip()
            if located.exit_code or not workdir:
                raise ToolsetError(
                    f"server {server.server_name!r}: cannot locate the runtime's working "
                    f"directory: {located.stderr.strip()}"
                )
            runtime_cache.mcp_workdir = workdir
        directory = PurePosixPath(workdir)
        venv = str(directory / ".vf-venv")
        venv_q = shlex.quote(venv)
        python_q = shlex.quote(str(directory / ".vf-python"))
        pending = [
            source for source in sources if source not in runtime_cache.mcp_sources
        ]
        if pending:
            root = str(directory / ".vf-src")
            root_q = shlex.quote(root)
            temp_q = shlex.quote(str(directory / ".vf-tmp"))
            cache_q = shlex.quote(str(directory / ".vf-uv-cache"))
            first_install = not runtime_cache.mcp_sources
            packages = await asyncio.gather(
                *(_cached_package(Path(source)) for source in pending)
            )
            remotes = [f"{root}/{pkg.name}" for pkg in packages]
            # Drain all remote writes before cancellation or failure releases the lock.
            write_results = await run_shielded(
                asyncio.gather(
                    *(
                        runtime.write(remote, pkg.data)
                        for remote, pkg in zip(remotes, packages)
                    ),
                    return_exceptions=True,
                )
            )
            for write_result in write_results:
                if isinstance(write_result, BaseException):
                    raise write_result
            dist_names = [pkg.distribution for pkg in packages if pkg.distribution]
            remotes_q = " ".join(shlex.quote(remote) for remote in remotes)
            parts = [
                "set -e",
                f"mkdir -p {root_q} {temp_q} {cache_q}",
                f"export TMPDIR={temp_q} UV_CACHE_DIR={cache_q}",
                'export PATH="$HOME/.local/bin:$PATH"',
            ]
            if needs_share:
                parts.append(f"export UV_PYTHON_INSTALL_DIR={python_q}")
            fallback = f"uv pip install --python {venv_q} {remotes_q}"
            if first_install:
                parts.append(_ENSURE_UV)
                # Preserve a prebaked `.vf-venv` as-is; otherwise expose system site-packages
                # during the dependency probe so prebaked images skip PyPI downloads.
                # Mark installer-created `--system-site-packages` venvs so a retry after an
                # interrupted install does not mistake them for a prebaked image venv.
                parts.append(
                    f"if [ -x {venv_q}/bin/python ] && [ ! -e {venv_q}/.vf-system-probe ]; then vf_preexisting=1; "
                    f"else vf_preexisting=0; uv venv --allow-existing --system-site-packages {venv_q}; touch {venv_q}/.vf-system-probe; fi"
                )
                # Drop system packages before falling back to PyPI. Each required
                # step runs separately so `set -e` stops on the first failure.
                fallback = (
                    f'if [ "$vf_preexisting" != 1 ]; then '
                    f"uv venv --allow-existing {venv_q}; "
                    f"rm -f {venv_q}/.vf-system-probe; fi; "
                    f"{fallback}"
                )
            if len(dist_names) == len(packages):
                names_q = " ".join(shlex.quote(name) for name in dist_names)
                check_q = shlex.quote(_DEPS_CHECK)
                # Keep the thin install only if the environment already satisfies
                # every transitive dependency.
                on_fast_pass = (
                    f"rm -f {venv_q}/.vf-system-probe" if first_install else ":"
                )
                parts.append(
                    f"if ( uv pip install --python {venv_q} --no-deps --reinstall {remotes_q} "
                    f"&& {venv_q}/bin/python -I -c {check_q} {names_q} ); then "
                    f"{on_fast_pass}; else {fallback}; fi"
                )
            else:
                parts.append(fallback)
            setup = "; ".join(parts)
            # Mark unshared before mutating the venv so a failed partial install
            # still forces a re-chmod on the next non-root server launch.
            runtime_cache.mcp_shared = False
            result = await run_shielded(runtime.run(["sh", "-c", setup], {}))
            if result.exit_code != 0:
                raise ToolsetError(
                    f"server {server.server_name!r} install failed in runtime: "
                    f"{(result.stderr or result.stdout).strip()[-2000:]}"
                )
            runtime_cache.mcp_sources.update(pending)
        if needs_share and not runtime_cache.mcp_shared:
            # Root's uv lives in its home; copy it into the venv, open to the agent.
            share = (
                'set -e; export PATH="$HOME/.local/bin:$PATH"; '
                f'cp "$(command -v uv)" {venv_q}/bin/uv; chmod -R a+rX {venv_q}; '
                f"[ ! -d {python_q} ] || chmod -R a+rX {python_q}"
            )
            result = await run_shielded(runtime.run(["sh", "-c", share], {}))
            if result.exit_code != 0:
                raise ToolsetError(
                    f"server {server.server_name!r} could not be shared with "
                    f"{agent_runtime.user!r}: {(result.stderr or result.stdout).strip()[-2000:]}"
                )
            runtime_cache.mcp_shared = True
    return f"{venv}/bin/python"


async def log_tail(runtime: Runtime, log: str, limit: int = 2000) -> str:
    if limit <= 0:
        return ""
    with contextlib.suppress(Exception):
        # Tail in place so a large remote log never crosses into host memory in full.
        result = await runtime.run(["tail", "-c", str(limit), log], {})
        if result.exit_code == 0:
            return result.stdout
    return ""


async def _read_back_port(runtime: Runtime, path: str, deadline: float) -> int:
    """Poll the server's port file until the server writes it."""
    loop = asyncio.get_running_loop()
    interval = 0.2
    while True:
        with contextlib.suppress(Exception):
            data = (await runtime.read(path)).decode().strip()
            if data.isdigit():
                return int(data)
        remaining = deadline - loop.time()
        if remaining <= 0:
            raise ToolsetError(
                f"server did not report its port at {path} in its runtime"
            )
        await asyncio.sleep(min(interval, remaining))
        interval = min(interval * 1.5, 1.0)


def state_route_path(server: ServerBase) -> str:
    """Where a server on a VM of its own reads its state channel, as a route config."""
    return f"/tmp/vf-state-route-{server.server_name}.json"


async def serve_in_runtime(
    server: ServerBase,
    runtime: Runtime,
    *,
    exposed: bool,
    listen_all: bool = False,
    state_url: str | None = None,
    state_secret: str = "",
    mcp_secret: str = "",
    state_file: str | None = None,
) -> int:
    """Start a server and return its bound port.

    Exposed servers use the runtime's forwarded port when one is configured. Otherwise,
    the OS chooses a port and reports it through a file. With a state channel, the server
    fetches the current rollout task from the adjacent `/task` endpoint. With
    `state_file`, the server reads the channel from that file in its runtime, which a
    restore from a memory snapshot rewrites.
    """
    # A shared server has a private service secret but no fixed state URL. Set
    # both controls explicitly so a subprocess cannot inherit stale host values.
    env = {
        "VF_CONFIG": server.config.model_dump_json(),
        "VF_STATE_URL": state_url or "",
        "VF_STATE_SECRET": state_secret,
        "TOOL_SERVICE_MCP_SECRET": mcp_secret,
    }
    if state_file is not None:
        await write_route(
            runtime, state_file, state_url or "", {STATE_TOKEN: state_secret}
        )
        env["VF_STATE_FILE"] = state_file
    if runtime.type == "subprocess":
        # Keep provider temp files in the runtime workdir so cleanup removes them.
        assert runtime.info.id is not None
        env["TMPDIR"] = runtime.info.id
    if listen_all or (exposed and runtime.published_port is not None):
        env["MCP_HOST"] = "0.0.0.0"
    fixed = runtime.published_port if exposed else None
    port_file = None
    if fixed is not None:
        env["MCP_PORT"] = str(fixed)
    else:
        port_file = runtime.temp_path(f"tool-port-{uuid.uuid4().hex}", env=env)
        env["MCP_PORT_FILE"] = port_file
    python = sys.executable
    if runtime.type != "subprocess":
        python = await _install_in_sandbox(server, runtime)
    command = [python, "-m", type(server).__module__]
    if runtime.type != "subprocess":
        # Providers may invoke uv after the install shell exits, so preserve its PATH.
        path = "$HOME/.local/bin:$PATH"
        if runtime.user is not None:
            path = f"{PurePosixPath(python).parent}:{path}"
        command = [
            "sh",
            "-c",
            f'export PATH="{path}"; exec {shlex.join(command)}',
        ]
    log = f"vf_tool_{server.server_name}.log"
    if runtime.user is not None:
        # The agent user may not be able to write the workdir.
        log = f"/tmp/vf_tool_{server.server_name}-{uuid.uuid4().hex[:8]}.log"
    loop = asyncio.get_running_loop()
    # Servers without a toolset config, such as custom `ServerBase` subclasses, keep the default.
    timeouts = (
        server.config.timeout
        if isinstance(server.config, BaseToolsetConfig)
        else ToolsetTimeoutConfig()
    )
    timeout = timeouts.startup
    deadline = loop.time() + (math.inf if timeout is None else timeout)
    await runtime.run_background(command, env, log)
    if fixed is not None:
        port = fixed
    else:
        try:
            port = await _read_back_port(runtime, port_file, deadline)
        except ToolsetError as e:
            raise ToolsetError(f"{e}: {await log_tail(runtime, log)}") from e
    probe = await runtime.run(
        [
            python,
            "-c",
            _PROBE,
            f"http://127.0.0.1:{port}/mcp",
            str(max(deadline - loop.time(), 1)),
        ],
        {},
    )
    if probe.exit_code != 0:
        raise ToolsetError(
            f"tool server {server.server_name!r} not serving in runtime after "
            f"{timeout}s (raise its timeout.startup): {await log_tail(runtime, log)}"
        )
    return port


@contextlib.asynccontextmanager
async def reachable_url(
    service_runtime: Runtime,
    port: int,
    *,
    consumer_is_local: bool,
) -> AsyncIterator[str]:
    """Yield a host-local service URL, tunneling it for a remote consumer."""
    url = service_runtime.local_service_url(port)
    if not consumer_is_local:
        async with PrimeTunnel().expose(urlsplit(url).port or 80) as public:
            yield public
    else:
        yield url


@dataclass(frozen=True)
class _ServedServer:
    url: str
    runtime: Runtime
    mcp_secret: str = field(default="", repr=False)


@contextlib.asynccontextmanager
async def _serve(
    server: ServerBase,
    harness_runtime: Runtime | None = None,
    harness_is_local: bool = True,
    *,
    state_secret: str = "",
    state_base: str | None = None,
    proxy_mcp: MCPProxy | None = None,
    services: Mapping[str, Runtime] | None = None,
    hosts: Mapping[str, str] | None = None,
    placements: Mapping[str, Runtime] | None = None,
    restored: Mapping[str, str] | None = None,
):
    cfg = server.config
    service = getattr(cfg, "service", None)
    own_vm = (placements or {}).get(server.server_name)
    async with contextlib.AsyncExitStack() as stack:
        host = None
        owned_backend: RuntimeBackend | None = None
        if service is not None or own_vm is not None:
            if own_vm is not None:
                runtime = own_vm
                host = (hosts or {})[server.server_name]
            elif services is None or service not in services:
                raise ToolsetError(
                    f"server {server.server_name!r} runs in service {service!r}, "
                    "which needs a task whose services define it"
                )
            else:
                runtime = services[service]
                host = (hosts or {}).get(service, service)
            if runtime.is_local:
                raise ToolsetError(
                    f"server {server.server_name!r} runs in service {service!r}, "
                    "which needs a native Prime service VM"
                )
        else:
            if not backend_cls(cfg.runtime).is_local:
                raise ToolsetError(
                    f"server {server.server_name!r} runs in its own runtime, but the "
                    f"{cfg.runtime.type} runtime has no host-local service URL; use an "
                    "owned Prime workspace with a Prime tool VM, or a local tool runtime"
                )
            owned_backend = await stack.enter_async_context(
                provision_backend(cfg.runtime)
            )
            runtime = owned_backend.bind()

        raw_state_url = f"{state_base.rstrip('/')}/state" if state_base else None
        state_url = runtime.host_url(raw_state_url) if raw_state_url else None
        if own_vm is not None and server.server_name in (restored or {}):
            # The VM continues a memory snapshot and still runs the server, on its
            # first port: move it to this rollout's state channel.
            await write_route(
                runtime,
                state_route_path(server),
                state_url or "",
                {STATE_TOKEN: state_secret},
            )
            first = urlsplit(restored[server.server_name])
            url = first._replace(netloc=f"{host}:{first.port}").geturl()
            yield _ServedServer(url, runtime)
            return
        consumer_is_local = (
            harness_runtime.is_local
            if harness_runtime is not None
            else harness_is_local
        )
        # Direct host tunnels have no proxy capability in the path, so protect them
        # with a per-server bearer credential.
        tunneled = (
            host is None
            and runtime.is_local
            and not consumer_is_local
            and proxy_mcp is None
        )
        mcp_secret = secrets.token_urlsafe(32) if tunneled else ""
        port = await serve_in_runtime(
            server,
            runtime,
            exposed=host is None,
            listen_all=host is not None,
            state_url=state_url,
            state_secret=state_secret,
            mcp_secret=mcp_secret,
            state_file=state_route_path(server)
            if own_vm is not None and harness_runtime is not None
            else None,
        )
        if owned_backend is not None and owned_backend.network_restricted:
            # Setup and server startup ran online; enforce this runtime's policy now.
            # Loopback callbacks rewritten by `host_url` are already permitted by their
            # capability token; remote/tunnel state URLs stay in framework routes.
            routes = (
                [state_url]
                if state_url is not None and state_url == raw_state_url
                else []
            )
            await owned_backend.prepare_execution(routes)
        if host is not None:
            yield _ServedServer(f"http://{host}:{port}/mcp", runtime)
            return

        if proxy_mcp is not None and runtime.is_local and not consumer_is_local:
            backend_url = runtime.local_service_url(port)
            # Revoke and drain the proxy before releasing the runtime.
            url = await stack.enter_async_context(
                proxy_mcp(f"{backend_url.rstrip('/')}/mcp")
            )
            yield _ServedServer(url, runtime)
            return
        base = await stack.enter_async_context(
            reachable_url(runtime, port, consumer_is_local=consumer_is_local)
        )
        if harness_runtime is not None:
            base = harness_runtime.host_url(base)
        yield _ServedServer(f"{base.rstrip('/')}/mcp", runtime, mcp_secret)


@contextlib.asynccontextmanager
async def serve(
    server: ServerBase,
    harness_runtime: Runtime | None = None,
    harness_is_local: bool = True,
    *,
    state_secret: str = "",
    state_base: str | None = None,
    proxy_mcp: MCPProxy | None = None,
    services: Mapping[str, Runtime] | None = None,
    hosts: Mapping[str, str] | None = None,
    placements: Mapping[str, Runtime] | None = None,
    restored: Mapping[str, str] | None = None,
):
    """Serve one MCP server and yield the URL visible to its consumer."""
    async with _serve(
        server,
        harness_runtime,
        harness_is_local,
        state_secret=state_secret,
        state_base=state_base,
        proxy_mcp=proxy_mcp,
        services=services,
        hosts=hosts,
        placements=placements,
        restored=restored,
    ) as served:
        yield MCPURL(served.url, served.mcp_secret) if served.mcp_secret else served.url


@dataclass(frozen=True)
class SharedToolServer:
    """One live taskset-scoped (shared) server, as the rollouts see it: its eval-level
    `url` plus whether its runtime is `local` (host-reachable) — a remote one is an
    interception consumer, so the interception must be exposed for it to reach the
    `/state` channel (see `Env._requires_tunnel`). `runtime` is retained for translating
    that channel into the server's network. An `external` server (a
    config-`url` endpoint) was not launched by the framework and sits outside its state
    machinery entirely: rollouts get its URL bare — no state query parameters."""

    url: str
    local: bool
    external: bool = False
    runtime: Runtime | None = field(default=None, repr=False)
    state_secret: str = field(default="", repr=False)
    mcp_secret: str = field(default="", repr=False)
    network_id: str | None = field(default=None, repr=False)
    _route_lock: asyncio.Lock = field(
        default_factory=asyncio.Lock, repr=False, compare=False
    )
    _route_counts: dict[str, int] = field(
        default_factory=dict, repr=False, compare=False
    )
    _applied_routes: list[set[str] | None] = field(
        default_factory=lambda: [set()], repr=False, compare=False
    )

    @contextlib.asynccontextmanager
    async def allow_state_route(self, url: str) -> AsyncIterator[None]:
        """Keep `url`'s origin allowed on a restricted shared tool server while a
        rollout uses it for `/state`."""
        if self.runtime is None or not self.runtime.network_restricted:
            yield
            return
        origin = urlsplit(url)._replace(path="", query="", fragment="").geturl()
        backend = self.runtime.backend

        async def reconcile() -> None:
            if backend.stopped:
                return
            remaining = list(self._route_counts)
            try:
                await backend.prepare_execution(remaining)
            except Exception:
                self._applied_routes[0] = None
                logger.warning(
                    "Failed to reconcile egress routes on shared tool server %s",
                    self.url,
                    exc_info=True,
                )
                return
            self._applied_routes[0] = set(remaining)

        async with self._route_lock:
            self._route_counts[origin] = self._route_counts.get(origin, 0) + 1
            applied = self._applied_routes[0]
            if applied is None or origin not in applied:
                active = list(self._route_counts)
                try:
                    await backend.prepare_execution(active)
                except BaseException:
                    count = self._route_counts.get(origin, 0) - 1
                    if count > 0:
                        self._route_counts[origin] = count
                    else:
                        self._route_counts.pop(origin, None)
                    self._applied_routes[0] = None
                    await run_shielded(reconcile())
                    raise
                self._applied_routes[0] = set(active)
        try:
            yield
        finally:

            async def release() -> None:
                async with self._route_lock:
                    count = self._route_counts.get(origin, 0) - 1
                    if count > 0:
                        self._route_counts[origin] = count
                        return
                    self._route_counts.pop(origin, None)
                    applied = self._applied_routes[0]
                    if (
                        applied is not None and origin not in applied
                    ) or backend.stopped:
                        return
                    active = list(self._route_counts)
                    try:
                        await backend.prepare_execution(active)
                    except BaseException:
                        self._applied_routes[0] = None
                        raise
                    self._applied_routes[0] = set(active)

            await run_shielded(release())


@contextlib.asynccontextmanager
async def serve_shared(toolsets: list[Toolset], harness_is_local: bool = True):
    """Start the taskset-scoped (shared) tool servers ONCE for a whole eval, each in its OWN
    `runtime`, and yield `{name: SharedToolServer}` reachable by every rollout's harness.
    A local tool server is reached on host loopback or through a tunnel when the harness is
    remote; a Prime tool server runs on an eval-wide private LAN that Prime harnesses join.
    Torn down when the eval ends.
    A shared server is task-agnostic — the taskset carries no per-row data — so its `setup`
    gets no task (its `setup_task` is never called; the per-rollout servers fetch
    theirs over the `/task` channel)."""
    servers: dict[str, SharedToolServer] = {}
    async with contextlib.AsyncExitStack() as stack:
        for toolset in toolsets:
            cfg = toolset.config
            name = toolset.server_name
            if name in servers:
                raise ToolsetError(
                    f"duplicate shared tool server name '{name}' in Taskset.toolsets — "
                    f"give one a distinct TOOL_PREFIX"
                )
            if type(toolset).setup_task is not ServerBase.setup_task:
                logger.warning(
                    "shared server %r overrides `setup_task`, but `setup_task` is NEVER "
                    "called for a taskset-scoped server (it's built once, task-agnostic) — "
                    "its per-task logic will not run. Move task-agnostic work into `setup`, "
                    "or construct it in `Task.toolsets` to run it per-rollout.",
                    name,
                )
            if cfg.url:  # already running remotely; nothing launched, nothing to bridge
                servers[name] = SharedToolServer(
                    url=cfg.url, local=False, external=True
                )
            else:
                state_secret = (
                    secrets.token_urlsafe(24) if toolset._state_cls is not State else ""
                )
                network_id = None
                shared_backend: RuntimeBackend | None = None
                placements = {}
                hosts = {}
                if isinstance(cfg.runtime, PrimeConfig):
                    if harness_is_local:
                        raise ToolsetError(
                            f"shared Prime server {name!r} requires a Prime harness runtime"
                        )
                    shared_backend, network_id = await stack.enter_async_context(
                        shared_tool_network(cfg.runtime)
                    )
                    placements[name] = shared_backend.bind()
                    hosts[name] = lan_host(shared_backend)
                served = await stack.enter_async_context(
                    _serve(
                        toolset,
                        harness_is_local=harness_is_local,
                        state_secret=state_secret,
                        placements=placements,
                        hosts=hosts,
                    )
                )
                if shared_backend is not None and shared_backend.network_restricted:
                    await shared_backend.prepare_execution([])
                servers[name] = SharedToolServer(
                    url=served.url,
                    local=served.runtime.is_local,
                    runtime=served.runtime,
                    state_secret=state_secret,
                    mcp_secret=served.mcp_secret,
                    network_id=network_id,
                )
            logger.info("Started shared tool server %s url=%s", name, servers[name].url)
        yield servers


def _shared_url_for_rollout(
    server: SharedToolServer,
    visible_url: str,
    state_url: str | None,
    state_route: str,
) -> str:
    """Attach signed state coordinates; the shared server keeps its bearer private."""
    url = visible_url
    if state_url and server.state_secret:
        parts = urlsplit(visible_url)
        query = dict(parse_qsl(parts.query))
        query[STATE_URL_PARAM] = state_url
        query[STATE_ROUTE_PARAM] = state_route
        query[STATE_SIGNATURE_PARAM] = state_signature(
            server.state_secret, state_url, state_route
        )
        url = urlunsplit(parts._replace(query=urlencode(query)))
    return MCPURL(url, server.mcp_secret) if server.mcp_secret else url


@contextlib.asynccontextmanager
async def serve_tools(
    toolsets: list[Toolset],
    harness_runtime: Runtime,
    shared: dict[str, SharedToolServer] | None = None,
    *,
    state_secret: str = "",
    state_route: str = "",
    state_base: str | None = None,
    proxy_mcp: MCPProxy | None = None,
    services: Mapping[str, Runtime] | None = None,
    hosts: Mapping[str, str] | None = None,
    placements: Mapping[str, Runtime] | None = None,
    restored: Mapping[str, str] | None = None,
):
    """Bring up a rollout's tool servers and yield `{name: url}` the harness reaches: the
    task-scoped `toolsets` own their connections through `Toolset.serve`, and
    taskset-scoped `shared` servers, already running eval-level (see `serve_shared`),
    join under their per-rollout state tag.
    `state_secret` is private to task-scoped servers; shared servers keep an
    eval-level service secret and receive only signed `state_route` coordinates.
    `state_base` is universally reachable from either placement. `restored` maps the
    servers whose VMs continue a memory snapshot to the URL they were first served at:
    they still run, so they only move to this rollout's state channel, and are served
    at their new VM's name."""
    urls: dict[str, str] = {}
    async with contextlib.AsyncExitStack() as stack:
        for name, server in (shared or {}).items():
            if server.external:
                # Not ours: a pre-existing endpoint with no vf state channel. Pass the URL
                # through bare without attaching state query parameters.
                urls[name] = harness_runtime.host_url(server.url)
                logger.debug("Using external tool server %s url=%s", name, server.url)
                continue
            if server.network_id is not None:
                await join_shared_tool_network(
                    server.network_id, harness_runtime.backend
                )
            raw_state_url = (
                f"{state_base.rstrip('/')}/state"
                if state_base and server.state_secret
                else None
            )
            state_url = (
                server.runtime.host_url(raw_state_url)
                if raw_state_url is not None and server.runtime is not None
                else raw_state_url
            )
            if state_url is not None and state_url == raw_state_url:
                await stack.enter_async_context(server.allow_state_route(state_url))
            url = harness_runtime.host_url(server.url) if server.local else server.url
            urls[name] = _shared_url_for_rollout(server, url, state_url, state_route)
            logger.debug("Using shared tool server %s url=%s", name, server.url)
        for toolset in toolsets:
            name = toolset.server_name
            if name in urls:
                raise ToolsetError(
                    f"tool server name '{name}' is declared both taskset-scoped (shared) "
                    f"and task-scoped — pick one scope, or give one a distinct TOOL_PREFIX"
                )
            urls[name] = await stack.enter_async_context(
                toolset.serve(
                    harness_runtime,
                    state_secret=state_secret,
                    state_base=state_base,
                    proxy_mcp=proxy_mcp,
                    services=services,
                    hosts=hosts,
                    placements=placements,
                    restored=restored,
                )
            )
            logger.debug("Connected tool server %s", name)
        yield urls
