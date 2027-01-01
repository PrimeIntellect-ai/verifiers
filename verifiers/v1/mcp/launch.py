from __future__ import annotations

import asyncio
import contextlib
import secrets
import shutil
import subprocess
import sys
import sysconfig
import tempfile
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from importlib.metadata import PathDistribution, distribution, packages_distributions
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, TypeVar
from urllib.parse import parse_qsl, urlencode, urlsplit

from verifiers.v1.configs.runtime import NetworkPolicyConfig, PrimeConfig
from verifiers.v1.errors import ToolsetError
from verifiers.v1.mcp.auth import MCPEndpoint, write_route
from verifiers.v1.mcp.server import (
    STATE_ROUTE_PARAM,
    STATE_SIGNATURE_PARAM,
    STATE_TOKEN,
    STATE_URL_PARAM,
    ServerBase,
    state_signature,
)
from verifiers.v1.mcp.toolset import BaseToolsetConfig, ToolsetTimeoutConfig
from verifiers.v1.runtimes import Runtime, backend_cls, provision_backend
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
    from verifiers.v1.harness import ExecutionEnv
    from verifiers.v1.interception.base import Slot
    from verifiers.v1.mcp.toolset import Toolset
    from verifiers.v1.runtimes.deployment import Deployment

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


_PURE_WHEEL_SUFFIXES = ("-py3-none-any.whl", "-py2.py3-none-any.whl")
# A repacked wheel must not carry the old signatures or local install metadata.
_INSTALL_METADATA = {
    "RECORD",
    "RECORD.jws",
    "RECORD.p7s",
    "INSTALLER",
    "REQUESTED",
    "direct_url.json",
    "uv_cache.json",
}


_Module = tuple[str, str | None]


def _module(cls: Callable) -> _Module:
    name = cls.__module__
    return name, getattr(sys.modules.get(name), "__file__", None)


def _module_dir(module: _Module, packages: Mapping[str, list[str]]) -> str:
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
    return tuple(dict.fromkeys(_module_dir(module, packages) for module in modules))


def runtime_sources(cls: Callable) -> Awaitable[tuple[str, ...]]:
    return _package_sources((_module(ServerBase), _module(cls)))


def _distribution(src: Path, out: Path, *args: str) -> Path:
    """Run uv with the source project's configuration and require one artifact."""
    try:
        subprocess.run(
            ["uv", *args],
            # Installed wheels may live in uv's cache, which cannot be a project root.
            cwd=out if src.suffix == ".dist-info" else src,
            capture_output=True,
            text=True,
            check=True,
            timeout=_PACKAGE_BUILD_TIMEOUT_SECONDS,
        )
    except FileNotFoundError as error:
        raise ToolsetError(
            f"cannot build package for {src}: uv is not installed"
        ) from error
    except subprocess.TimeoutExpired as error:
        raise ToolsetError(
            f"package build timed out after {_PACKAGE_BUILD_TIMEOUT_SECONDS}s for {src}"
        ) from error
    except subprocess.CalledProcessError as error:
        detail = "\n".join(
            text[-2000:]
            for part in (error.stdout, error.stderr)
            if (text := part.strip())
        )
        raise ToolsetError(
            f"package build failed for {src}: {detail[-2000:]}"
        ) from error
    artifacts = [path for path in out.iterdir() if path.is_file()]
    if len(artifacts) != 1:
        names = ", ".join(sorted(path.name for path in artifacts)) or "none"
        raise ToolsetError(
            f"package build for {src} produced {len(artifacts)} distributions: {names}"
        )
    return artifacts[0]


def _source_distribution(src: Path, out: Path) -> Path:
    def build(kind: str) -> Path:
        args = ["build", f"--{kind}", "--no-create-gitignore", "--color", "never"]
        dest = out / kind
        return _distribution(src, dest, *args, "--out-dir", str(dest), ".")

    # A pure wheel avoids installing build tools on the target. Native
    # extensions must be built on the destination platform instead.
    try:
        wheel = build("wheel")
        if wheel.name.endswith(_PURE_WHEEL_SUFFIXES):
            return wheel
    except ToolsetError as error:
        if isinstance(error.__cause__, FileNotFoundError):
            raise
        logger.debug("Trying an sdist for %s after wheel build failed: %s", src, error)
    return build("sdist")


def _build_package(src: Path) -> tuple[str, bytes]:
    """Transfer installed wheel files or build a source project's pure wheel or sdist."""
    with tempfile.TemporaryDirectory(prefix="vf-package-") as directory:
        out = Path(directory)
        if src.suffix != ".dist-info":
            artifact = _source_distribution(src, out)
        else:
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
                    file.parent.name == src.name and file.name in _INSTALL_METADATA
                ):
                    continue
                target = package / file
                parent = target.parent
                if parent not in directories:
                    parent.mkdir(parents=True, exist_ok=True)
                    directories.add(parent)
                shutil.copy2(file.locate(), target)
            pack = ["tool", "run", "--from", "wheel==0.48.0", "wheel", "pack"]
            artifact = _distribution(
                src, out, *pack, "--dest-dir", str(out), str(package)
            )
        return artifact.name, artifact.read_bytes()


_cached_package = _cached_worker(_build_package)


# Check the image interpreter directly. uv deliberately ignores inherited
# system packages when inspecting a virtual environment. With no cache, index
# or builds a successful dry run requires every dependency in the image.
_INSTALL_PACKAGES = """
cd "$1"
shift
mkdir -p .vf-tmp .vf-uv-cache
export TMPDIR="$PWD/.vf-tmp" UV_CACHE_DIR="$PWD/.vf-uv-cache" UV_PYTHON_INSTALL_DIR="$PWD/.vf-python"
if [ ! -x .vf-venv/bin/python ] || grep -q '^include-system-site-packages = true' .vf-venv/pyvenv.cfg; then
    if base=$(uv python find --system --no-python-downloads) &&
       uv pip install --python "$base" --dry-run --offline --no-cache --no-index --no-build "$@"; then
        [ -x .vf-venv/bin/python ] || uv venv --python "$base" --system-site-packages --allow-existing .vf-venv
        uv pip install --python .vf-venv --no-deps --reinstall "$@" && exit 0
    fi
    uv venv --allow-existing --python '>=3.11,<3.15' .vf-venv
fi
exec uv pip install --python .vf-venv "$@"
"""

_SHARE_PACKAGES = """
cd "$1"
cp "$(command -v uv)" .vf-venv/bin/uv
chmod -R a+rX .vf-venv
[ ! -d .vf-python ] || chmod -R a+rX .vf-python
"""


async def install_in_runtime(
    cls: Callable, agent_runtime: Runtime, *, label: str
) -> str:
    """Install trusted code outside the task mount. Launch as the agent user later."""
    if agent_runtime.type == "subprocess":
        return sys.executable
    runtime = agent_runtime.backend.bind(env=agent_runtime.env).with_user(None)
    cache = runtime.backend.cache
    sources = await runtime_sources(cls)
    async with cache.mcp_lock:
        # Prime uses tmpfs for /tmp. Keep packages local to the VM and off FUSE.
        if cache.mcp_workdir is None:
            root = "/var/tmp/vf-mcp"
            if runtime.type not in ("prime", "docker"):
                root = getattr(runtime.info, "workdir", None)
                if not root or not PurePosixPath(root).is_absolute():
                    located = await runtime.run(["pwd"], {})
                    root = located.stdout.strip()
                    if located.exit_code or not root:
                        raise ToolsetError(f"{label}: could not locate runtime workdir")
            cache.mcp_workdir = root
        base = cache.mcp_workdir

        async def setup(script: str, *args: str) -> None:
            script = 'export PATH="$HOME/.local/bin:$PATH"; ' + script
            command = ["sh", "-ec", script, "vf-install", base, *args]
            result = await run_shielded(runtime.run(command, {}))
            if result.exit_code:
                detail = (result.stderr or result.stdout).strip()[-2000:]
                raise ToolsetError(f"{label} install failed in runtime: {detail}")

        pending = [src for src in sources if src not in cache.mcp_sources]
        if pending:
            packages = await asyncio.gather(
                *(_cached_package(Path(src)) for src in pending)
            )
            files = [f"{base}/.vf-src/{name}" for name, _ in packages]
            # Drain all remote writes before cancellation or failure releases the lock.
            write_results = await run_shielded(
                asyncio.gather(
                    *(
                        runtime.write(path, data)
                        for path, (_, data) in zip(files, packages)
                    ),
                    return_exceptions=True,
                )
            )
            for write_result in write_results:
                if isinstance(write_result, BaseException):
                    raise write_result
            # Recheck all local wheels together when adding a second toolset.
            cache.mcp_shared = False
            bootstrap = "" if cache.mcp_sources else _ENSURE_UV
            await setup(
                bootstrap + _INSTALL_PACKAGES, *cache.mcp_sources.values(), *files
            )
            cache.mcp_sources.update(zip(pending, files, strict=True))
        if agent_runtime.user is not None and not cache.mcp_shared:
            await setup(_SHARE_PACKAGES)
            cache.mcp_shared = True
    return f"{base}/.vf-venv/bin/python"


async def serve_in_runtime(
    server: ServerBase,
    runtime: Runtime,
    *,
    stack: contextlib.AsyncExitStack,
    exposed: bool,
    listen_all: bool = False,
    state_url: str | None = None,
    state_secret: str = "",
    mcp_secret: str,
    state_file: str | None = None,
) -> int:
    """Read the server's bound port from a dedicated pipe after setup.

    Restoring a snapshot rewrites state_file to point at the new evaluator.
    """
    fixed = runtime.published_port if exposed else None
    # A shared server has a private service secret but no fixed state URL. Set
    # both controls explicitly so a subprocess cannot inherit stale host values.
    env = {
        "VF_CONFIG": server.config.model_dump_json(),
        "VF_STATE_URL": state_url or "",
        "VF_STATE_SECRET": state_secret,
        "TOOL_SERVICE_MCP_SECRET": mcp_secret,
        "MCP_HOST": "0.0.0.0" if listen_all or fixed else "127.0.0.1",
        "MCP_PORT": str(fixed or 0),
        "MCP_READY_FD": "3",
    }
    if state_file is not None:
        env["VF_STATE_FILE"] = state_file
    if runtime.type == "subprocess":
        # Keep provider temp files in the runtime workdir so cleanup removes them.
        assert runtime.info.id is not None
        env["TMPDIR"] = runtime.info.id
    python = await install_in_runtime(
        type(server), runtime, label=f"server {server.server_name!r}"
    )
    # Use one shell for redirection and the provider's PATH. Keep paths off the script.
    script = 'log=$1; shift; exec 3>&1 >"$log" 2>&1; '
    if runtime.type != "subprocess":
        script += 'export PATH="$HOME/.local/bin:$PATH"; '
        if runtime.user is not None:
            script += 'export PATH="${1%/*}:$PATH"; '
    # The harness workdir may be a FUSE mount or a shared task volume.
    log = runtime.temp_path(f"vf-tool-{uuid.uuid4().hex}.log", env=env)
    # Servers without a toolset config, such as custom `ServerBase` subclasses, keep the default.
    timeouts = (
        server.config.timeout
        if isinstance(server.config, BaseToolsetConfig)
        else ToolsetTimeoutConfig()
    )
    timeout = timeouts.startup
    server_args = [python, "-m", type(server).__module__]
    command = ["sh", "-c", script + 'exec "$@"', "mcp", log, *server_args]
    process = await runtime.exec(command, env)

    async def stop_server() -> None:
        with contextlib.suppress(Exception):
            try:
                async with asyncio.timeout(5):
                    await process.terminate()
                    await process.wait()
            except TimeoutError:
                async with asyncio.timeout(5):
                    await process.kill()
                    await process.wait()

    stack.push_async_callback(stop_server)
    try:
        async with asyncio.timeout(timeout):
            data = bytearray()
            async for chunk in process.stdout:
                data.extend(chunk)
                if b"\n" in data or len(data) >= 6:
                    break
        if len(data) <= 6 and data.endswith(b"\n") and data[:-1].isdigit():
            port = int(data)
            if 0 < port <= 65535 and fixed in (None, port):
                return port
        reason = "did not report a valid listening port"
    except TimeoutError:
        reason = f"not serving after {timeout}s (raise its timeout.startup)"
    detail = ""
    with contextlib.suppress(Exception):
        detail = (await runtime.run(["tail", "-c", "2000", log], {})).stdout
    raise ToolsetError(f"tool server {server.server_name!r} {reason}: {detail}")


@dataclass(frozen=True)
class SharedToolServer:
    """A served endpoint and its runtime. External URLs have no runtime or state."""

    endpoint: MCPEndpoint
    runtime: Runtime | None = field(default=None, repr=False)
    state_secret: str = field(default="", repr=False)
    network_id: str | None = field(default=None, repr=False)

    @contextlib.asynccontextmanager
    async def connect(
        self, harness: Runtime, slot: Slot, route: str | None = None
    ) -> AsyncIterator[MCPEndpoint]:
        """Bind the endpoint and any signed state route to this rollout."""
        endpoint = self.endpoint
        if self.network_id is not None:
            await join_shared_tool_network(self.network_id, harness.backend)
        if self.runtime is not None and route and self.state_secret:
            state_url = f"{slot.url(self.runtime)}/state"
            parts = urlsplit(endpoint.url)
            query = dict(parse_qsl(parts.query))
            query[STATE_URL_PARAM] = state_url
            query[STATE_ROUTE_PARAM] = route
            query[STATE_SIGNATURE_PARAM] = state_signature(
                self.state_secret, state_url, route
            )
            endpoint = endpoint.with_url(
                parts._replace(query=urlencode(query)).geturl()
            )
        if self.runtime is not None and self.runtime.is_local and not harness.is_local:
            # Host tools share the evaluator tunnel. Revoke the route before teardown.
            async with slot.server.proxy_mcp(
                slot.model_secret, endpoint.url, endpoint.secret
            ) as url:
                yield endpoint.with_url(url)
        else:
            yield endpoint.with_url(harness.host_url(endpoint.url))


@contextlib.asynccontextmanager
async def _serve(
    server: ServerBase,
    *,
    shared: bool = False,
    slot: Slot | None = None,
    deployment: Deployment | None = None,
    restored: Mapping[str, MCPEndpoint] | None = None,
) -> AsyncIterator[SharedToolServer]:
    cfg = server.config
    name = server.server_name
    if cfg.url:
        yield SharedToolServer(MCPEndpoint(cfg.url))
        return

    own_vm = deployment is not None and name in deployment.tool_vms
    service = name if own_vm else getattr(cfg, "service", None)
    async with contextlib.AsyncExitStack() as stack:
        host = network_id = None
        if shared and isinstance(cfg.runtime, PrimeConfig):
            if cfg.runtime.network_restricted:
                raise ToolsetError(
                    f"shared Prime server {name!r} cannot enforce a per-rollout "
                    "network policy; use a task-scoped tool server"
                )
            backend, network_id = await stack.enter_async_context(
                shared_tool_network(cfg.runtime)
            )
            runtime = backend.bind()
            host = lan_host(backend)
        elif service is not None:
            if deployment is None or not (
                own_vm or service in deployment.service_names
            ):
                raise ToolsetError(
                    f"server {name!r} runs in service {service!r}, "
                    "which needs a task whose services define it"
                )
            runtime = deployment.target(service)
            host = deployment.hosts.get(service)
            if runtime.is_local or host is None:
                raise ToolsetError(
                    f"server {name!r} runs in service {service!r}, "
                    "which needs a native Prime service VM"
                )
        else:
            if (
                isinstance(cfg.runtime, NetworkPolicyConfig)
                and cfg.runtime.network_restricted
            ):
                raise ToolsetError(
                    f"server {name!r} restricts its runtime's network, "
                    "which needs a Prime runtime of its own beside an owned Prime "
                    "workspace (it then joins the rollout's private network)"
                )
            if not backend_cls(cfg.runtime).is_local:
                raise ToolsetError(
                    f"server {name!r} runs in its own runtime, but the "
                    f"{cfg.runtime.type} runtime has no host-local service URL; use an "
                    "owned Prime workspace with a Prime tool VM, or a local tool runtime"
                )
            label = (
                deployment.memory_label
                if deployment is not None and name in deployment.tool_containers
                else None
            )
            backend = await stack.enter_async_context(
                provision_backend(cfg.runtime, memory_label=label)
            )
            runtime = backend.bind()

        state_url = f"{slot.url(runtime)}/state" if slot else None
        state_secret = slot.state_secret if slot else ""
        if shared and server._state_cls is not State:
            state_secret = secrets.token_urlsafe(24)
        # Fresh and restored tool VMs read the evaluator's current state channel here.
        state_file = f"/tmp/vf-state-route-{name}.json" if own_vm else None
        if state_file:
            await write_route(
                runtime, state_file, state_url or "", {STATE_TOKEN: state_secret}
            )
        if own_vm and restored and name in restored:
            endpoint = restored[name]
            first = urlsplit(endpoint.url)
            url = first._replace(netloc=f"{host}:{first.port}").geturl()
            yield SharedToolServer(endpoint.with_url(url), runtime, state_secret)
            return

        secret = secrets.token_urlsafe(32)
        port = await serve_in_runtime(
            server,
            runtime,
            stack=stack,
            exposed=host is None,
            listen_all=host is not None,
            state_url=state_url,
            state_secret=state_secret,
            mcp_secret=secret,
            state_file=state_file,
        )
        base = f"http://{host}:{port}" if host else runtime.local_service_url(port)
        yield SharedToolServer(
            MCPEndpoint(f"{base.rstrip('/')}/mcp", secret),
            runtime,
            state_secret,
            network_id,
        )


@contextlib.asynccontextmanager
async def serve(
    server: ServerBase,
    harness_runtime: Runtime | None = None,
    *,
    slot: Slot | None = None,
    **options,
) -> AsyncIterator[MCPEndpoint]:
    """Serve a task-scoped MCP server and connect it to the rollout."""
    async with _serve(server, slot=slot, **options) as served:
        if harness_runtime is None:
            yield served.endpoint
            return
        assert slot is not None
        async with served.connect(harness_runtime, slot) as endpoint:
            yield endpoint


@contextlib.asynccontextmanager
async def serve_shared(toolsets: list[Toolset], harness_is_local: bool = True):
    """Serve taskset tools once for the evaluation. Shared tools have no per-row task."""
    servers: dict[str, SharedToolServer] = {}
    async with contextlib.AsyncExitStack() as stack:
        for toolset in toolsets:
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
            if (
                harness_is_local
                and not toolset.config.url
                and isinstance(toolset.config.runtime, PrimeConfig)
            ):
                raise ToolsetError(
                    f"shared Prime server {name!r} requires a Prime harness runtime"
                )
            servers[name] = await stack.enter_async_context(
                _serve(toolset, shared=True)
            )
            logger.info("Started shared tool server %s", name)
        yield servers


@contextlib.asynccontextmanager
async def serve_tools(
    toolsets: list[Toolset],
    env: ExecutionEnv,
    *,
    shared: Mapping[str, SharedToolServer],
    slot: Slot,
    deployment: Deployment,
    restored: Mapping[str, MCPEndpoint] | None = None,
) -> AsyncIterator[dict[str, MCPEndpoint]]:
    """Connect task and shared servers to a rollout, preserving live endpoints on restore."""
    async with contextlib.AsyncExitStack() as stack:
        endpoints = {
            name: await stack.enter_async_context(
                server.connect(env.harness, slot, env.trace.id)
            )
            for name, server in shared.items()
        }
        for toolset in toolsets:
            name = toolset.server_name
            if name in endpoints:
                raise ToolsetError(
                    f"duplicate tool server name '{name}' — pick one scope, "
                    "or give one a distinct TOOL_PREFIX"
                )
            if toolset.CHECKPOINTABLE and restored and name in restored:
                endpoints[name] = restored[name]
                continue
            endpoints[name] = await stack.enter_async_context(
                toolset.serve(env, deployment=deployment, slot=slot, restored=restored)
            )
            logger.debug("Connected tool server %s", name)
        yield endpoints
