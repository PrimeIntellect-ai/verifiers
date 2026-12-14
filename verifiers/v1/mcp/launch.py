from __future__ import annotations

import asyncio
import contextlib
import math
import secrets
import shlex
import shutil
import subprocess
import sys
import sysconfig
import tempfile
import uuid
from collections.abc import AsyncIterator, Callable, Mapping
from dataclasses import dataclass, field
from functools import cache
from importlib.metadata import PathDistribution, distribution, packages_distributions
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING
from urllib.parse import parse_qsl, urlencode, urlsplit

from verifiers.v1.configs.runtime import NetworkPolicyConfig
from verifiers.v1.errors import ToolsetError
from verifiers.v1.interception.tunnel import PrimeTunnel
from verifiers.v1.mcp.auth import MCPEndpoint, write_route
from verifiers.v1.mcp.server import (
    STATE_ROUTE_PARAM,
    STATE_SIGNATURE_PARAM,
    STATE_TOKEN,
    STATE_URL_PARAM,
    ServerBase,
    state_signature,
)
from verifiers.v1.mcp.toolset import (
    BaseToolsetConfig,
    ToolsetTimeoutConfig,
)
from verifiers.v1.runtimes import (
    Runtime,
    backend_cls,
    provision_backend,
)
from verifiers.v1.runtimes.base import _ENSURE_UV
from verifiers.v1.state import State
from verifiers.v1.utils.aio import run_concurrently, run_shielded
from verifiers.v1.utils.logging import get_logger

if TYPE_CHECKING:
    from verifiers.v1.harness import ExecutionEnv
    from verifiers.v1.mcp.toolset import Toolset
    from verifiers.v1.runtimes.deployment import Deployment
    from verifiers.v1.session import MCPProxy

logger = get_logger(__name__)

_PACKAGE_BUILD_TIMEOUT_SECONDS = 300


_PACKAGE_BUILDS: dict[
    tuple[Path, asyncio.AbstractEventLoop], asyncio.Task[tuple[str, bytes]]
] = {}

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

_PURE_WHEEL_SUFFIXES = ("-py3-none-any.whl", "-py2.py3-none-any.whl")


@cache
def _package_dir(cls: Callable) -> str:
    module = sys.modules.get(cls.__module__)
    path = getattr(module, "__file__", None)
    if path:
        path = Path(path).resolve()
        # An installed wheel owns its recorded files, even when its venv lives
        # inside an unrelated source checkout with a pyproject.toml above it.
        for name in packages_distributions().get(cls.__module__.split(".")[0], []):
            files = distribution(name).files or []
            if any(Path(file.locate()).resolve() == path for file in files):
                for file in files:
                    if file.name == "WHEEL" and file.parent.suffix == ".dist-info":
                        return str(Path(file.locate()).parent)
        for parent in path.parents:
            if parent.name in {"site-packages", "dist-packages"}:
                break
            if (parent / "pyproject.toml").exists():
                return str(parent)
    raise ToolsetError(
        f"cannot package {cls.__module__!r} for a sandbox: "
        "no installed wheel or source project found"
    )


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
        detail = (error.stdout + "\n" + error.stderr).strip()[-2000:]
        raise ToolsetError(f"package build failed for {src}: {detail}") from error
    artifacts = [path for path in out.iterdir() if path.is_file()]
    if len(artifacts) != 1:
        names = ", ".join(sorted(path.name for path in artifacts)) or "none"
        raise ToolsetError(
            f"package build for {src} produced {len(artifacts)} distributions: {names}"
        )
    return artifacts[0]


def _source_distribution(src: Path, out: Path) -> Path:
    def build(kind: str) -> Path:
        return _distribution(
            src,
            out / kind,
            "build",
            f"--{kind}",
            "--no-create-gitignore",
            "--color",
            "never",
            "--out-dir",
            str(out / kind),
            ".",
        )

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


@cache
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
            for file in files:
                # Installers regenerate entry-point scripts for the target Python.
                if ".." in file.parts or file.is_absolute():
                    if (
                        file.name in scripts
                        and Path(file.locate()).parent.resolve()
                        == Path(sysconfig.get_path("scripts")).resolve()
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
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(file.locate(), target)
            artifact = _distribution(
                src,
                out,
                "tool",
                "run",
                "--from",
                "wheel==0.48.0",
                "wheel",
                "pack",
                "--dest-dir",
                str(out),
                str(package),
            )
        return artifact.name, artifact.read_bytes()


async def _cached_package(src: Path) -> tuple[str, bytes]:
    """Share the in-flight build as well as the cached artifact."""
    key = (src.resolve(), asyncio.get_running_loop())
    if (build := _PACKAGE_BUILDS.get(key)) is None:
        build = _PACKAGE_BUILDS[key] = asyncio.create_task(
            asyncio.to_thread(_build_package, key[0])
        )
        build.add_done_callback(lambda _: _PACKAGE_BUILDS.pop(key))
    return await run_shielded(build)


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
        exec uv pip install --python .vf-venv --no-deps --reinstall "$@"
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
            command = [
                "sh",
                "-ec",
                'export PATH="$HOME/.local/bin:$PATH"; ' + script,
                "vf-install",
                base,
                *args,
            ]
            result = await run_shielded(runtime.run(command, {}))
            if result.exit_code:
                detail = (result.stderr or result.stdout).strip()[-2000:]
                raise ToolsetError(f"{label} install failed in runtime: {detail}")

        sources = dict.fromkeys((_package_dir(ServerBase), _package_dir(cls)))
        pending = [src for src in sources if src not in cache.mcp_sources]
        if pending:
            packages = await asyncio.gather(
                *(_cached_package(Path(src)) for src in pending)
            )
            files = [f"{base}/.vf-src/{name}" for name, _ in packages]
            await run_shielded(
                run_concurrently(
                    *(
                        runtime.write(path, data)
                        for path, (_, data) in zip(files, packages, strict=True)
                    )
                )
            )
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
    stack: contextlib.AsyncExitStack,
    exposed: bool,
    listen_all: bool = False,
    state_url: str | None = None,
    state_secret: str = "",
    mcp_secret: str,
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
    python = await install_in_runtime(
        type(server), runtime, label=f"server {server.server_name!r}"
    )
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
    # A rollout's tool server can run in a service or sandbox owned by its caller.
    # Keep a process handle so closing this server never stops its borrowed runtime.
    process = await runtime.exec(
        ["sh", "-c", 'log=$1; shift; exec "$@" > "$log" 2>&1', "mcp", log, *command],
        env,
    )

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


@dataclass(frozen=True)
class SharedToolServer:
    """A served endpoint and its runtime. External URLs have no runtime or state."""

    endpoint: MCPEndpoint
    runtime: Runtime | None = field(default=None, repr=False)
    state_secret: str = field(default="", repr=False)

    def for_rollout(self, env: ExecutionEnv, state_base: str) -> MCPEndpoint:
        """Sign this rollout's state route without handing out the service secret."""
        endpoint = self.endpoint
        if self.runtime is None or self.runtime.is_local:
            endpoint = endpoint.with_url(env.harness.host_url(endpoint.url))
        if not self.state_secret or self.runtime is None:
            return endpoint
        state_url = self.runtime.host_url(f"{state_base.rstrip('/')}/state")
        route = env.trace.id
        parts = urlsplit(endpoint.url)
        query = dict(parse_qsl(parts.query))
        query[STATE_URL_PARAM] = state_url
        query[STATE_ROUTE_PARAM] = route
        query[STATE_SIGNATURE_PARAM] = state_signature(
            self.state_secret, state_url, route
        )
        return endpoint.with_url(parts._replace(query=urlencode(query)).geturl())


@contextlib.asynccontextmanager
async def _serve(
    server: ServerBase,
    *,
    harness_is_local: bool = True,
    state_secret: str = "",
    state_base: str | None = None,
    proxy_mcp: MCPProxy | None = None,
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
        host = None
        if service is not None:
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
            if not backend_cls(cfg.runtime).SUPPORTS_PORT_EXPOSURE:
                raise ToolsetError(
                    f"server {name!r} runs in its own runtime, but the "
                    f"{cfg.runtime.type} runtime cannot expose a port; "
                    "use a runtime that supports port exposure"
                )
            backend = await stack.enter_async_context(provision_backend(cfg.runtime))
            runtime = backend.bind()

        state_url = (
            runtime.host_url(f"{state_base.rstrip('/')}/state") if state_base else None
        )
        if own_vm and restored and name in restored:
            # This server still runs at the saved port. Point it at the new evaluator.
            await write_route(
                runtime,
                state_route_path(server),
                state_url or "",
                {STATE_TOKEN: state_secret},
            )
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
            state_file=state_route_path(server) if own_vm else None,
        )
        if host is not None:
            url = f"http://{host}:{port}/mcp"
        else:
            base = await runtime.expose(port)
            url = f"{base.rstrip('/')}/mcp"
            if runtime.is_local and not harness_is_local:
                # Close the route before releasing its server.
                if proxy_mcp is not None:
                    url = await stack.enter_async_context(proxy_mcp(url, secret))
                else:
                    public = await stack.enter_async_context(
                        PrimeTunnel().expose(urlsplit(base).port or 80)
                    )
                    url = f"{public.rstrip('/')}/mcp"
        yield SharedToolServer(MCPEndpoint(url, secret), runtime, state_secret)


@contextlib.asynccontextmanager
async def serve(
    server: ServerBase, harness_runtime: Runtime | None = None, **options
) -> AsyncIterator[MCPEndpoint]:
    """Serve one MCP server and yield the URL visible to its consumer."""
    if harness_runtime is not None:
        options["harness_is_local"] = harness_runtime.is_local
    async with _serve(server, **options) as served:
        endpoint = served.endpoint
        if harness_runtime is not None:
            endpoint = endpoint.with_url(harness_runtime.host_url(endpoint.url))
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
            servers[name] = await stack.enter_async_context(
                _serve(
                    toolset,
                    harness_is_local=harness_is_local,
                    state_secret=secrets.token_urlsafe(24)
                    if toolset._state_cls is not State
                    else "",
                )
            )
            logger.info("Started shared tool server %s", name)
        yield servers


@contextlib.asynccontextmanager
async def serve_tools(
    toolsets: list[Toolset],
    env: ExecutionEnv,
    *,
    shared: Mapping[str, SharedToolServer],
    state_secret: str,
    state_base: str,
    proxy_mcp: MCPProxy | None,
    deployment: Deployment,
    restored: Mapping[str, MCPEndpoint] | None = None,
) -> AsyncIterator[dict[str, MCPEndpoint]]:
    """Connect task and shared servers to a rollout, preserving live endpoints on restore."""
    endpoints = {
        name: server.for_rollout(env, state_base) for name, server in shared.items()
    }
    async with contextlib.AsyncExitStack() as stack:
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
                toolset.serve(
                    env,
                    deployment=deployment,
                    state_secret=state_secret,
                    state_base=state_base,
                    proxy_mcp=proxy_mcp,
                    restored=restored,
                )
            )
            logger.debug("Connected tool server %s", name)
        yield endpoints
