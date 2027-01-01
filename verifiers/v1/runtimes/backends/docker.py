"""Local Docker runtime. A container runs on the bridge network and publishes one
service port. It reaches host-loopback services, such as the interception server,
through an in-process proxy: on Linux the proxy listens in the container's network
namespace, elsewhere on host loopback behind `host.docker.internal`.

For a container with a network policy, the same proxy also carries its egress and
enforces the policy by host name. Before the agent starts, an iptables rule in the
container's network namespace leaves the proxy as the only way out.

The same backend also execs into a task's local Docker Compose services."""

from __future__ import annotations

import asyncio
import contextlib
import csv
import io
import json
import os
import re
import shlex
import signal
import socket
import subprocess
import sys
import tempfile
import time
import uuid
from collections.abc import AsyncIterator, Iterable
from pathlib import PurePosixPath
from typing import ClassVar
from urllib.parse import urlsplit

from verifiers.v1.configs.runtime import DockerConfig, NetworkPolicyConfig
from verifiers.v1.errors import SandboxError
from verifiers.v1.runtimes.backends.subprocess import SubprocessProcess, spawn
from verifiers.v1.runtimes.base import (
    SERVICE_PORT,
    BaseRuntimeInfo,
    ProgramResult,
    RuntimeBackend,
    RuntimeLoss,
    RuntimeProcess,
    background_command,
    parse_gpu,
    read_argv,
)
from verifiers.v1.runtimes.egress import EgressProxy, NetworkPolicy, is_loopback_host
from verifiers.v1.runtimes.runtime import Runtime, run_control
from verifiers.v1.utils.aio import run_shielded
from verifiers.v1.utils.artifacts import validate_runtime_mounts
from verifiers.v1.utils.format import format_time
from verifiers.v1.utils.logging import get_logger
from verifiers.v1.utils.scope import run_scope

logger = get_logger(__name__)

_LINUX = sys.platform == "linux"
_HOST_ALIAS = "host.docker.internal"
_NETWORK_IMAGE = "localhost/verifiers-network:2"
_PASS_LISTENER = r"""
import socket
control = socket.socket(socket.AF_UNIX)
control.connect("/run/vf/control.sock")
listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM, socket.IPPROTO_TCP)
listener.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
listener.bind(("127.0.0.1", 0))
listener.listen()
socket.send_fds(control, [b"listener"], [listener.fileno()])
"""


class DockerRuntimeInfo(DockerConfig, BaseRuntimeInfo):
    pass


async def _communicate(
    *argv: str, input: bytes | None = None, env: dict[str, str] | None = None
) -> tuple[int, bytes, bytes]:
    """Run a host command; explicit env replaces inheritance, cancellation kills it."""
    proc = await spawn(*argv, env=env, stdin=input is not None)
    try:
        stdout, stderr = await proc.communicate(input)
    except BaseException:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(proc.pid, signal.SIGKILL)
        await run_shielded(proc.communicate())
        raise
    return proc.returncode or 0, stdout, stderr


async def cli(
    *argv: str, input: bytes | None = None, env: dict[str, str] | None = None
) -> ProgramResult:
    return ProgramResult.from_bytes(*await _communicate(*argv, input=input, env=env))


async def _checked(reason: str, *args: str, **kwargs) -> str:
    result = await cli("docker", *args, **kwargs)
    if result.exit_code:
        raise SandboxError(f"{reason}: {result.stderr.strip()}")
    return result.stdout.strip()


async def _run(action: str, *args: str) -> str:
    label = f"--label=verifiers.run={run_scope()}"
    return await _checked(f"docker {action} failed", "run", label, *args)


def _env_args(env: dict[str, str]) -> list[str]:
    return [f"--env={key}={value}" for key, value in env.items()]


def can_share_workdir(workdir: str, mounts: Iterable[str]) -> bool:
    root = PurePosixPath("/" + workdir.lstrip("/"))
    return root != PurePosixPath("/") and not any(
        path.is_relative_to(root) or root.is_relative_to(path)
        for path in map(PurePosixPath, mounts)
    )


_IMAGE_DIRS: dict[tuple[str, str], bool] = {}


async def image_workdir(image: str) -> str:
    """Find the directory a workspace volume must seed from the task image."""
    inspect = ("image", "inspect", "--format={{.Config.WorkingDir}}", image)
    result = await cli("docker", *inspect)
    if not result.exit_code:
        return result.stdout.strip() or "/app"
    reason = f"Cannot resolve WORKDIR for {image}"
    await _checked(reason, "pull", image)
    return await _checked(reason, *inspect) or "/app"


async def _image_has_dir(image: str, path: str, limits: list[str]) -> bool:
    """Check whether `path` already exists in `image` before a volume masks it."""
    inspect = ("image", "inspect", "--format={{.Id}}", image)
    result = await cli("docker", *inspect)
    if result.exit_code:
        await _checked(f"Cannot pull {image}", "pull", image)
        image_id = await _checked(f"Cannot inspect {image}", *inspect)
    else:
        image_id = result.stdout.strip()
    key = (image_id, path)
    if key not in _IMAGE_DIRS:
        out = await _run(
            f"inspect workdir {path} in {image}",
            "--rm",
            "--network=none",
            *limits,
            "--entrypoint=sh",
            image_id,
            "-c",
            'if [ -d "$1" ]; then echo present; else echo missing; fi',
            "image-dir",
            path,
        )
        if out not in ("present", "missing"):
            raise SandboxError(f"Unexpected workdir probe output for {image}: {out!r}")
        _IMAGE_DIRS[key] = out == "present"
    return _IMAGE_DIRS[key]


class ContainerProcess(RuntimeProcess):
    """A process attached through the CLI client. The client does not forward signals,
    so the container runtime delivers them directly to the inner process group."""

    stdout: AsyncIterator[bytes]
    stderr: AsyncIterator[bytes]

    def __init__(self, process: RuntimeProcess, runtime: Runtime, pid: int) -> None:
        self._process = process
        self._runtime = runtime.backend.bind(env={}).with_user(runtime.user)
        self._pid = pid
        self.stdout, self.stderr = process.stdout, process.stderr

    async def write(self, data: bytes) -> None:
        await self._process.write(data)

    async def wait(self) -> int:
        return await self._process.wait()

    async def poll(self) -> int | None:
        return await self._process.poll()

    async def terminate(self) -> None:
        await self._signal("TERM")

    async def kill(self) -> None:
        await self._signal("KILL")

    async def abandon(self) -> None:
        await self._process.kill()  # Drop the CLI even if the container is hung.

    async def _signal(self, signal: str) -> None:
        if await self.poll() is not None:
            return
        script = 'kill -"$1" "-$2" 2>/dev/null || kill -"$1" "$2" 2>/dev/null'
        result = await run_control(
            self._runtime,
            ["sh", "-c", script, "process-signal", signal, str(self._pid)],
        )
        if result.exit_code != 0 and await self.poll() is None:
            raise SandboxError(
                f"container process signal failed: {result.stderr.strip()}"
            )


class DockerBackend(RuntimeBackend[DockerRuntimeInfo]):
    """A container reached through the docker CLI: every operation is an `exec`."""

    SUPPORTS_TASK_IMAGES: ClassVar[bool] = True
    SUPPORTS_USER_SWITCHING: ClassVar[bool] = True
    SUPPORTS_STOP_CONFIRMATION: ClassVar[bool] = True
    SUPPORTS_MEMORY_LIMIT: ClassVar[bool] = True
    SUPPORTS_COMPOSE: ClassVar[bool] = True
    is_local = True

    def __init__(self, config: DockerConfig, name: str | None = None) -> None:
        super().__init__(name)
        self.config = config
        self.info = DockerRuntimeInfo(**self.config.model_dump())
        self._container: str | None = None  # our `--name` (used for exec/rm)
        self._service_url: str | None = None
        self._image_env: dict[str, str] = {}
        self._image_user: str | None = None
        self._stopped = False
        self._proxy: EgressProxy | None = None
        self._cut = False
        # Borrowing an initially open workspace still requires a firewall during the run.
        self.filter_workspace = False
        self.memory_label: str | None = None
        # Shared workspace volume for split Docker deployments: the workspace
        # container seeds and owns this named Docker volume at `workdir`, and the
        # sibling harness container mounts the same volume at `workdir` so harnesses
        # run their own native file tools directly without FUSE or remote file clones.
        self._workspace_volume: str | None = None
        self._owns_workspace_volume: bool = False

    def ensure_workspace_volume(self) -> str:
        """Allocate a named Docker volume at `workdir` so a split harness container
        can share the workspace filesystem natively without FUSE."""
        if self._workspace_volume is None:
            self._workspace_volume = f"vf-ws-{uuid.uuid4().hex[:16]}"
            self._owns_workspace_volume = True
        return self._workspace_volume

    @classmethod
    @contextlib.asynccontextmanager
    async def attach(
        cls,
        config: DockerConfig,
        container: str,
        *,
        service_url: str | None = None,
    ) -> AsyncIterator[DockerBackend]:
        """Borrow a Compose service container; its caller owns creation and removal.
        `service_url` is the host URL of a local workspace's published service port."""
        if config.mounts:
            raise ValueError("Cannot attach runtime mounts to an existing container")
        backend = cls(config)
        backend._container = container
        backend.info.borrowed = True  # cleanup never removes a borrowed container
        try:
            await backend._inspect_container()
            backend.info.id = container
            backend._service_url = service_url
            if service_url is not None:
                await backend._start_proxy()
            yield backend
        finally:
            await backend.stop()

    @property
    def _restricted(self) -> bool:
        return not self.info.borrowed and (
            self.filter_workspace or self.network_restricted
        )

    @property
    def published_port(self) -> int:
        return SERVICE_PORT

    async def _inspect_container(self, section: str = "Config") -> dict:
        assert self._container is not None
        template = "{{json ." + section + "}}"
        args = ("container", "inspect", "--format", template, self._container)
        info = json.loads(await _checked("Container inspection failed", *args))
        if section == "Config":
            self._image_env = dict(entry.split("=", 1) for entry in info["Env"] or [])
            self._image_user = (info.get("User") or "").strip() or None
            # Compose determines its actual image and working directory. Owned
            # containers honor the configured override before the image default.
            if self.info.borrowed:
                self.info.image = info["Image"]
                self.info.workdir = info["WorkingDir"] or "/"
            else:
                self.info.workdir = (
                    self.config.workdir or info.get("WorkingDir") or "/app"
                )
            self.config = self.config.model_copy(
                update={"image": self.info.image, "workdir": self.info.workdir}
            )
        return info

    async def lost(self) -> RuntimeLoss | None:
        # The harness can finish using the shared volume after the workspace
        # exits. Confirm the exit before attempting to grade in that container.
        if self._container is None or self.stopped:
            return None
        try:
            async with asyncio.timeout(5):
                state = await self._inspect_container("State")
        except (SandboxError, OSError, ValueError):
            return None
        status = state.get("Status")
        if status not in ("exited", "dead"):
            return None
        oom = state.get("OOMKilled", False)
        return RuntimeLoss(
            "oom_killed" if oom else f"container_{status}",
            infra=oom or status == "dead" or bool(state.get("Error")),
            evidence={"status": status, "exit_code": state.get("ExitCode")},
        )

    async def start(self) -> None:
        started = time.perf_counter()
        try:
            version = await cli("docker", "version")
        except FileNotFoundError as e:
            raise RuntimeError(
                "docker runtime selected but the `docker` CLI is not installed"
            ) from e
        if version.exit_code != 0:
            detail = (version.stderr or version.stdout).strip()
            hint = ""
            if "permission denied" in detail.lower():
                hint = (
                    "\nYour user isn't in the `docker` group. Either run the command "
                    'under `sg docker -c "..."`, or add yourself with '
                    "`sudo usermod -aG docker $USER` and start a new login shell."
                )
            raise RuntimeError(
                f"docker runtime selected but the engine is not reachable: {detail}{hint}"
            )
        self.filter_workspace = self._restricted
        # Engine names are global; cleanup must never target a caller's existing container.
        name = self._container = f"vf-{uuid.uuid4().hex}"
        config = self.config
        limits = []
        if self.memory_label:
            limits.append(f"--label={self.memory_label}")
        if config.cpu is not None:
            limits.append(f"--cpus={config.cpu}")
        if config.memory is not None:
            limits.append(f"--memory={config.memory}g")
        options = ["--detach", f"--name={name}", "--entrypoint=sleep", *limits]
        options.extend(["--network=bridge", f"--publish=127.0.0.1::{SERVICE_PORT}"])
        if not _LINUX:
            options.append(f"--add-host={_HOST_ALIAS}:host-gateway")
        if self._restricted:
            options += [
                "--cap-drop=NET_ADMIN",
                "--cap-drop=NET_RAW",
                "--security-opt=no-new-privileges",
                "--sysctl=net.ipv6.conf.all.disable_ipv6=1",
            ]
        gpu_type, gpu_count = parse_gpu(config.gpu)
        if gpu_count:
            options.append(f"--gpus={gpu_count}")

        def mount(kind: str, source: str, target: str, *flags: str) -> None:
            value = io.StringIO()
            csv.writer(value).writerow(
                [f"type={kind}", f"source={source}", f"target={target}", *flags]
            )
            options.extend(["--mount", value.getvalue().removesuffix("\r\n")])

        # Refuse kernels that would leave nested mounts writable.
        readonly = ("readonly", "bind-recursive=readonly", "bind-propagation=rprivate")
        for target, bind in config.mounts.items():
            mount("bind", bind.source, target, *(readonly if bind.read_only else ()))
        claim_volume_workdir = False
        if self._workspace_volume is not None:
            target = config.workdir or await image_workdir(config.image)
            if not can_share_workdir(target, config.mounts):
                self._workspace_volume = None
                self._owns_workspace_volume = False
            else:
                if self._owns_workspace_volume:
                    claim_volume_workdir = not await _image_has_dir(
                        config.image, target, limits
                    )
                # Only the workspace image can seed an empty volume.
                flags = () if self._owns_workspace_volume else ("volume-nocopy",)
                mount("volume", self._workspace_volume, target, *flags)
        options.extend(_env_args(self.env))
        container_id = await _run("run", *options, config.image, "infinity")
        self.info.id = container_id[:12]
        if gpu_type and gpu_count:
            # Check the devices Docker actually exposed, including on remote daemons.
            query = ("nvidia-smi", "--query-gpu=name", "--format=csv,noheader")
            gpus = await cli("docker", "exec", name, *query)
            if gpus.exit_code:
                detail = (gpus.stderr or gpus.stdout).strip()
                raise SandboxError(f"Cannot verify Docker GPU type: {detail}")
            names = gpus.stdout.strip().splitlines()
            pattern = re.compile(
                rf"(?:^|[\s-]){re.escape(gpu_type)}(?:$|[\s-])", re.IGNORECASE
            )
            if len(names) != gpu_count or not all(map(pattern.search, names)):
                raise SandboxError(
                    f"Requested {config.gpu!r}, but Docker exposed: {', '.join(names) or 'no GPUs'}"
                )
        container = await self._inspect_container()
        workdir = self.config.workdir
        assert workdir is not None
        # Create a missing workdir (or claim an empty volume mounted over a missing
        # directory) without overwriting the ownership of a seeded image directory.
        setup = (
            'mkdir -p "$1" && chown "$2" "$1"'
            if claim_volume_workdir
            else 'if [ ! -d "$1" ]; then mkdir -p "$1" && chown "$2" "$1"; fi'
        )
        user = container["User"] or "0"
        command = ("sh", "-c", setup, "workspace-directory", workdir, user)
        await _checked(
            "docker workdir setup failed", "exec", "--user=0", name, *command
        )
        await validate_runtime_mounts(self.bind(), [])
        published = await cli("docker", "port", name, f"{SERVICE_PORT}/tcp")
        host_port = (published.stdout.split() or [""])[0].rpartition(":")[2]
        if published.exit_code != 0 or not host_port.isdigit():
            detail = (published.stderr or published.stdout).strip()
            raise SandboxError(f"docker did not publish the service port: {detail}")
        self._service_url = f"http://127.0.0.1:{host_port}"
        await self._start_proxy()
        logger.debug(
            "Started docker runtime %s in %s image=%s",
            self._container,
            format_time(time.perf_counter() - started),
            self.config.image,
        )

    def host_url(self, url: str) -> str:
        if self._proxy is None or not is_loopback_host(urlsplit(url).hostname or ""):
            return url
        return self._proxy.callback_url(url, self._proxy_host)

    def local_service_url(self, port: int) -> str:
        if port != SERVICE_PORT or self._service_url is None:
            raise SandboxError(f"docker publishes only port {SERVICE_PORT}, not {port}")
        return self._service_url

    @property
    def _proxy_host(self) -> str:
        """Where the container reaches the proxy: on Linux its listener lives in the
        container's own network namespace."""
        return "127.0.0.1" if _LINUX else _HOST_ALIAS

    async def _start_proxy(self) -> None:
        # Unrestricted containers use the proxy for host callbacks only. Restricted
        # ones send egress through it too, open until prepare_execution applies policy.
        policy = (
            NetworkPolicy(NetworkPolicyConfig(), [], allow_non_global=True)
            if self._restricted
            else NetworkPolicy(NetworkPolicyConfig(allow=[]), [])
        )
        if _LINUX or self._restricted:
            await _ensure_network_image()
        self._proxy = EgressProxy(policy)
        if _LINUX:
            await self._proxy.start(listener=await self._container_listener())
        else:
            await self._proxy.start("127.0.0.1")

    async def _container_listener(self) -> socket.socket:
        """Create the proxy listener inside the container netns, serviced here."""
        # A listener only needs Python and the target network namespace.
        # Avoid starting a second copy of a large, task-controlled image.
        assert self._container is not None
        with (
            tempfile.TemporaryDirectory(prefix="vf-proxy-") as directory,
            socket.socket(socket.AF_UNIX) as control,
        ):
            control.bind(f"{directory}/control.sock")
            control.listen(1)
            await self._network_helper(
                "proxy listener",
                "DAC_OVERRIDE",
                "--user=0",
                "--security-opt=no-new-privileges",
                f"--volume={directory}:/run/vf:Z",
                "--entrypoint=python3",
                _NETWORK_IMAGE,
                "-I",
                "-S",
                "-c",
                _PASS_LISTENER,
            )
            connection, _ = control.accept()
            with connection:
                _, descriptors, *_ = socket.recv_fds(connection, 64, 1)
                return socket.socket(fileno=descriptors[0])

    async def prepare_execution(
        self, routes: list[str] | None, network: NetworkPolicyConfig | None = None
    ) -> None:
        """Allow the declared framework routes, then leave the proxy, enforcing the
        configured policy or `network`, as the only way out. `None` routes reopen the
        network for a trusted phase, undoing the cut."""
        if self._proxy is None or not self._restricted:
            return
        if network is None and not self.config.network_restricted and not self._cut:
            return
        if routes is None:
            self._proxy.policy = NetworkPolicy(
                NetworkPolicyConfig(), [], allow_non_global=True
            )
            if self._cut:
                await self._net_admin(
                    "ip route del blackhole 127.0.0.11/32 table local; "
                    "iptables -F INPUT; iptables -F OUTPUT",
                    "reopen",
                )
                self._cut = False
            return
        framework = [
            urlsplit(url)._replace(path="", query="", fragment="").geturl()
            for url in routes
        ]
        self._proxy.policy = NetworkPolicy(network or self.config, framework)
        if self._cut:
            return
        # Off Linux the host proxy has a real address; allow only its listening port.
        proxy_address = ""
        if not _LINUX:
            match = f'$2 == "{_HOST_ALIAS}" {{ print $1; exit }}'
            found = await self.bind().run(["awk", match, "/etc/hosts"], {})
            proxy_address = found.stdout.strip()
            if found.exit_code != 0 or not proxy_address:
                raise SandboxError(
                    f"could not resolve {_HOST_ALIAS} in docker: {found.stderr.strip()}"
                )
        script = (
            "set -eu; HOST=$1; PORT=$2; "
            "GW=$(ip -4 route show default | awk '/^default via/{print $3; exit}'); "
            # Docker's embedded DNS otherwise forwards requests outside the namespace.
            "ip route add blackhole 127.0.0.11/32 table local; "
            # Published loopback traffic comes from the gateway. Peers must not send
            # requests or get replies.
            "iptables -F INPUT; "
            "iptables -A INPUT -m addrtype --src-type LOCAL -j ACCEPT; "
            'iptables -A INPUT -s "$GW" -j ACCEPT; '
            "iptables -A INPUT -m conntrack --ctstate ESTABLISHED,RELATED "
            "--ctdir REPLY -j ACCEPT; iptables -A INPUT -j REJECT; "
            "iptables -F OUTPUT; iptables -A OUTPUT -o lo -j ACCEPT; "
            "iptables -A OUTPUT -m conntrack --ctstate ESTABLISHED,RELATED "
            '--ctdir REPLY -d "$GW" -j ACCEPT; '
            'if [ -n "$HOST" ]; then iptables -A OUTPUT -d "$HOST" '
            '-p tcp --dport "$PORT" -j ACCEPT; fi; '
            "iptables -A OUTPUT -j REJECT"
        )
        await self._net_admin(script, "cut", proxy_address, str(self._proxy.port))
        self._cut = True

    async def _net_admin(self, script: str, action: str, *args: str) -> None:
        command = [_NETWORK_IMAGE, "sh", "-c", script, action, *args]
        await self._network_helper(f"network {action}", "NET_ADMIN", *command)

    async def _network_helper(self, action: str, capability: str, *args: str) -> None:
        """Grant a helper only its required capability in the container's netns."""
        assert self._container is not None
        await _run(
            action,
            "--rm",
            f"--network=container:{self._container}",
            "--cap-drop=ALL",
            f"--cap-add={capability}",
            *args,
        )

    async def teardown(self) -> None:
        if self._proxy is not None:
            await self._proxy.stop()
        await super().teardown()

    async def verify_stopped(self) -> None:
        if not self.stopped or self.info.borrowed:
            raise SandboxError(
                "cannot confirm termination of a live or borrowed container"
            )
        if self._container is None:
            return
        async with asyncio.timeout(60):
            result = await cli("docker", "container", "inspect", self._container)
        if result.exit_code and any(
            message in result.stderr
            for message in ("No such container:", "No such object:")
        ):
            return
        raise SandboxError("could not confirm Docker container removal")

    def _exec_env(self, env: dict[str, str]) -> dict[str, str]:
        local = ("localhost", "127.0.0.1", _HOST_ALIAS)
        if self._proxy is not None and self._restricted:
            # Every process goes through the proxy, so one started during setup keeps
            # its allowed egress after the cut.
            # No credentials: only this container can reach its proxy, and tools that
            # strip secret-looking variables would drop a URL that carried them.
            proxy = f"http://{self._proxy_host}:{self._proxy.port}"
            keys = ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy")
            env = env | dict.fromkeys(keys, proxy)
            exclusions = ",".join(local)
        else:
            # Callback URLs must bypass any proxy the image or task configures.
            values = self._image_env | env
            existing = (
                entry.strip()
                for key in ("NO_PROXY", "no_proxy")
                for entry in values.get(key, "").split(",")
                if entry.strip()
            )
            exclusions = ",".join(dict.fromkeys((*existing, *local)))
        return {**env, "NO_PROXY": exclusions, "no_proxy": exclusions}

    def _exec_argv(
        self,
        runtime: Runtime,
        env: dict[str, str] | None = None,
        *options: str,
        working_dir: str | None = None,
    ) -> list[str]:
        # File transfers use the view's identity, not its environment.
        values = self._exec_env({} if env is None else runtime.process_env(env))
        assert self._container is not None
        assert self.config.workdir is not None
        args = ["exec", *options, *_env_args(values)]
        if runtime.user is not None:
            args.append(f"--user={runtime.user}")
        args.extend(
            [f"--workdir={working_dir or self.config.workdir}", self._container]
        )
        return args

    def cleanup(self) -> None:
        if self.info.borrowed:
            return

        def remove(*args: str) -> bool:
            with contextlib.suppress(Exception):
                subprocess.run(
                    ["docker", *args], capture_output=True, timeout=30, check=True
                )
                return True
            return False

        if self._container is not None and not self._stopped:
            self._stopped = True  # Keep the name for verify_stopped.
            remove("rm", "--force", self._container)
        if self._owns_workspace_volume and self._workspace_volume is not None:
            self._owns_workspace_volume = not remove(
                "volume", "rm", "--force", self._workspace_volume
            )

    async def run(
        self,
        runtime: Runtime,
        argv: list[str],
        env: dict[str, str],
        *,
        working_dir: str | None = None,
    ) -> ProgramResult:
        args = self._exec_argv(runtime, env, working_dir=working_dir)
        return await cli("docker", *args, *argv)

    async def exec(
        self,
        runtime: Runtime,
        argv: list[str],
        env: dict[str, str],
        *,
        working_dir: str | None = None,
    ) -> RuntimeProcess:
        # Return the post-setsid PID on the existing stdout pipe, then wait
        # for our acknowledgement. If startup is cancelled, stdin closes
        # before the target can run. No pidfile or extra docker exec is needed.
        start = 'command -v -- "$1" >/dev/null || exit 127; echo "$$"; IFS= read -r ack || exit 1; exec "$@"'
        wrapper = (
            "if setsid -w true >/dev/null 2>&1; then "
            f'exec setsid -w sh -c {shlex.quote(start)} runtime-process "$@"; '
            f"fi; {start}"
        )
        args = self._exec_argv(runtime, env, "-i", working_dir=working_dir)
        client = await spawn(
            "docker", *args, "sh", "-c", wrapper, "runtime-process", *argv
        )
        assert client.stdin is not None and client.stdout is not None
        proc = SubprocessProcess(client)
        try:
            async with asyncio.timeout(5):
                pid = (await client.stdout.readline()).strip()
            if not pid.isdigit() or int(pid) <= 1:
                raise ValueError("PID unavailable")
            handle = ContainerProcess(proc, runtime, int(pid))
            client.stdin.write(b"\n")
            return handle
        except BaseException as error:
            client.stdin.close()
            await proc.kill()
            _, stderr = await run_shielded(client.communicate())
            if not isinstance(error, Exception):
                raise
            detail = (
                stderr.decode(errors="replace").strip()
                or str(error)
                or "PID unavailable"
            )
            raise SandboxError(
                f"container streaming process failed to start: {detail}"
            ) from error

    async def run_background(
        self, runtime: Runtime, argv: list[str], env: dict[str, str], log: str
    ) -> None:
        # The engine owns the process as a detached exec; no client stays attached.
        args = self._exec_argv(runtime, env, "--detach")
        script = background_command(argv, log)
        await _checked("docker background process failed", *args, "sh", "-c", script)

    async def read(
        self, runtime: Runtime, path: str, max_bytes: int | None = None
    ) -> bytes:
        code, data, stderr = await _communicate(
            "docker", *self._exec_argv(runtime), *read_argv(path, max_bytes)
        )
        if code != 0:
            raise SandboxError(
                f"read {path!r}: {stderr.decode(errors='replace').strip()}"
            )
        return data

    async def write(self, runtime: Runtime, path: str, data: bytes) -> None:
        parent = shlex.quote(str(PurePosixPath(path).parent))
        # Some Docker daemons inherit umask 000. Native plugins reject writable
        # paths, and staging must never relax a stricter mask.
        script = f"umask go-w && mkdir -p -- {parent} && cat > {shlex.quote(path)}"
        args = self._exec_argv(runtime, None, "-i")
        await _checked(f"write {path!r}", *args, "sh", "-c", script, input=data)


async def _ensure_network_image() -> None:
    """Cache the shared proxy and iptables helper before applying the network policy."""
    if (await cli("docker", "image", "inspect", _NETWORK_IMAGE)).exit_code == 0:
        return
    with tempfile.TemporaryDirectory(prefix="vf-network-") as directory:
        await _checked(
            "docker network image build failed",
            "build",
            f"--tag={_NETWORK_IMAGE}",
            "--file=-",
            directory,
            input=b"FROM docker.io/library/alpine:3.22\nRUN apk add --no-cache iptables python3\n",
        )
