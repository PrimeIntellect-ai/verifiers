"""Resolve Compose projects for Docker and native Prime services."""

import asyncio
import atexit
import json
import os
import shutil
import subprocess
import sys
import tempfile
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import dataclass, field
from functools import cached_property, partial
from pathlib import Path
from typing import Any

from verifiers.v1.errors import SandboxError
from verifiers.v1.runtimes import DockerBackend, DockerConfig, PrimeConfig
from verifiers.v1.runtimes.backends.docker import can_share_workdir, cli, image_workdir
from verifiers.v1.runtimes.base import SERVICE_PORT
from verifiers.v1.runtimes.docker_memory import (
    DEFAULT_WORKSPACE_GIB,
    GIB,
    reserve_memory,
    workspace_bytes,
)
from verifiers.v1.utils.aio import run_shielded
from verifiers.v1.utils.logging import get_logger

logger = get_logger(__name__)

# Docker routing and credential-helper lookup need these; local Compose must not see
# unrelated evaluator secrets through shell interpolation.
DOCKER_ENV = (
    "PATH",
    "HOME",
    "DOCKER_HOST",
    "DOCKER_CONTEXT",
    "DOCKER_CONFIG",
    "DOCKER_TLS_VERIFY",
    "DOCKER_CERT_PATH",
)
# Harbor's Compose templates mount its log directories as `${HOST_<NAME>_PATH}:
# ${ENV_<NAME>_PATH}`. Harbor binds one host directory per name, so every service
# that mounts a name shares it; a project volume per name keeps that sharing.
HARBOR_LOG_MOUNTS = {
    "VERIFIER_LOGS": "/logs/verifier",
    "AGENT_LOGS": "/logs/agent",
    "ARTIFACTS": "/logs/artifacts",
}


@dataclass(frozen=True)
class ComposeSpec:
    """Task requirements described by a Docker Compose file and its build inputs.

    Services are the named containers in that file; `workspace` selects the one
    used for task commands and files. Deployment manages their running lifetimes.
    """

    directory: str
    file: str = "environment/docker-compose.yaml"
    workspace: str = "main"
    image_override: bool = False
    build_dockerfile: bool = False


def _harbor_volume(name: str) -> str:
    return "harbor-" + name.lower().replace("_", "-")


@dataclass(eq=False)
class ComposeProject:
    """Resolved services and the optional local Compose invocation."""

    stack: AsyncExitStack
    config: dict = field(init=False)
    implicit_build: bool = False
    name: str = field(default_factory=lambda: f"vf-{uuid.uuid4().hex}")
    options: list[str] = field(default_factory=list)
    started: bool = False

    @cached_property
    def directory(self) -> Path:
        """Local Compose and image builds need scratch space. Prebuilt VMs do not."""
        tmp = tempfile.TemporaryDirectory(prefix="vf-compose-")
        return Path(self.stack.enter_context(tmp))

    @property
    def argv(self) -> list[str]:
        return ["docker", "compose", "--project-name", self.name]

    @cached_property
    def env(self) -> dict[str, str]:
        return {k: os.environ[k] for k in DOCKER_ENV if k in os.environ}

    def add_file(self, name: str, data: dict, *, literal=False) -> None:
        path = self.directory / name
        content = json.dumps(data)
        path.write_text(content.replace("$", "$$") if literal else content)
        self.options.extend(["-f", str(path)])

    async def require_docker(self, reason: str) -> None:
        try:
            probe = await cli("docker", "compose", "version", env=self.env)
        except FileNotFoundError:
            probe = None
        if probe is None or probe.exit_code:
            raise SandboxError(f"Docker Compose v2 is required {reason}")

    async def run(self, command: str, *args: str, timeout: float | None = None) -> str:
        if command in {"create", "up"} and not self.started:
            self.started = True
            atexit.register(self.down)
            self.stack.push_async_callback(self._release)
        async with asyncio.timeout(timeout):
            result = await cli(*self.argv, *self.options, command, *args, env=self.env)
        if result.exit_code:
            raise SandboxError(
                f"Compose {command} failed: {result.stderr or result.stdout}"
            )
        return result.stdout

    def down(self) -> None:
        # Find containers by project labels, even after the temporary files are gone.
        args = ["--env-file", os.devnull, "down", "--volumes", "--remove-orphans"]
        subprocess.run(
            [*self.argv, *args],
            env=self.env,
            capture_output=True,
            timeout=60,
            check=True,
        )
        atexit.unregister(self.down)

    async def _release(self) -> None:
        try:
            await run_shielded(asyncio.to_thread(self.down))
        except (subprocess.SubprocessError, OSError) as error:
            # Preserve the rollout error. The atexit callback retries removal.
            logger.warning("Compose project %s removal failed: %s", self.name, error)


def _defaults(config, spec: ComposeSpec, services: dict, directory: Path) -> dict:
    """Supply Harbor's workspace when the authored file only defines sidecars."""
    idle = "trap 'exit 0' TERM; while :; do sleep 3600 & wait $!; done"
    workspace: dict = {"command": ["sh", "-c", idle]}
    main = services.get(spec.workspace, {})
    if spec.image_override and isinstance(config, PrimeConfig):
        # Skip required substitutions belonging to a replaced image or build.
        main = services[spec.workspace] = {
            k: v for k, v in main.items() if k not in {"image", "build", "pull_policy"}
        }
    if not ({"image", "build"} & main.keys()):
        build = spec.build_dockerfile and not spec.image_override
        if build and (directory / "Dockerfile").is_file():
            workspace["build"] = {"context": ".", "dockerfile": "Dockerfile"}
        else:
            workspace["image"] = config.image
    return {
        "services": {spec.workspace: workspace},
        "volumes": {_harbor_volume(name): {} for name in HARBOR_LOG_MOUNTS},
    }


def _variables(config, name: str, directory: Path, environment: dict) -> dict:
    values = {
        key: value
        for key, value in environment.items()
        if key not in DOCKER_ENV and not key.startswith(("DOCKER_", "COMPOSE_"))
    }
    values.update(
        MAIN_IMAGE_NAME=name,
        CONTEXT_DIR=str(directory),
        PREBUILT_IMAGE_NAME=config.image,
        TEST_DIR="/tests",
    )
    for key, path in HARBOR_LOG_MOUNTS.items():
        values[f"HOST_{key}_PATH"] = _harbor_volume(key)
        values[f"ENV_{key}_PATH"] = path
    if config.cpu is not None:
        values["CPUS"] = f"{config.cpu:g}"
    if config.memory is not None:
        values["MEMORY"] = f"{round(config.memory * 1024)}M"
    return values


@asynccontextmanager
async def compose_project(
    config: DockerConfig | PrimeConfig, spec: ComposeSpec, environment: dict[str, str]
) -> AsyncIterator[ComposeProject]:
    """Resolve a task and own any local containers for the duration of the attempt."""
    # Harness images use deployment types but don't parse Compose or ship PyYAML.
    from verifiers.v1.runtimes.native_config import resolve_native
    from verifiers.v1.utils.compose import load_compose

    if config.mounts:
        raise ValueError("Runtime mounts are not supported for Compose tasks")
    async with AsyncExitStack() as stack:
        project = ComposeProject(stack)
        task = Path(spec.directory).resolve()
        if isinstance(config, DockerConfig):
            # Local binds can write back. Prime only reads files to stage on the VM.
            task = project.directory / "task"
            await run_shielded(asyncio.to_thread(shutil.copytree, spec.directory, task))
        path = task / spec.file
        if isinstance(config, PrimeConfig) and not path.resolve().is_relative_to(task):
            raise SandboxError("Native Compose files must be inside the task")
        doc = load_compose(path.read_bytes())
        for kind in ("volumes", "networks"):
            if any(
                v and (v.get("name") or v.get("external"))
                for v in (doc.get(kind) or {}).values()
            ):
                raise SandboxError(f"Compose {kind} must use project-scoped names")

        base = _defaults(config, spec, doc["services"], path.parent)
        project.implicit_build = "build" in base["services"][spec.workspace]
        variables = _variables(config, project.name, path.parent, environment)
        if isinstance(config, PrimeConfig):
            try:
                project.config = resolve_native(doc, base, task, variables, environment)
                if config.workdir is not None:
                    project.config["services"]["main"]["working_dir"] = config.workdir
            except (TypeError, ValueError, KeyError, AttributeError) as error:
                raise SandboxError(
                    f"Invalid native Compose project: {error}"
                ) from error
        else:
            if any(s.get("container_name") for s in doc["services"].values()):
                raise SandboxError(
                    "Remove container_name so Compose can name each rollout's services"
                )
            await project.require_docker("on the Docker host")
            project.env.update(variables)
            project.options.extend(["--project-directory", str(path.parent)])
            project.add_file("base.json", base)
            project.options.extend(["-f", str(path)])
            # Values added by the caller must survive Compose interpolation verbatim.
            env = {spec.workspace: {"environment": environment}}
            project.add_file("env.json", {"services": env}, literal=True)
            project.config = json.loads(await project.run("config", "--format", "json"))
        yield project


@asynccontextmanager
async def compose_services(
    config: DockerConfig,
    spec: ComposeSpec,
    environment: dict[str, str],
    *,
    trust_compose: bool = False,
    setup_timeout: float | None = None,
    workspace_volume: str | None = None,
    harness_memory: int = 0,
    tool_memory: int = 0,
) -> AsyncIterator[tuple[dict[str, DockerBackend], Callable[[], Awaitable[str]]]]:
    """Own one Compose attempt and lend its services until the context exits."""
    if not isinstance(config, DockerConfig):
        raise TypeError("Local Compose requires DockerConfig")
    if not trust_compose:
        raise ValueError(
            "Local Compose tasks can access host files and Docker privileges; "
            "only run trusted tasks with --env.agent.deployment.trust-compose"
        )
    if config.network_restricted:
        raise ValueError(
            "Local Compose does not enforce network policies; use ServicesSpec on Prime"
        )
    if config.gpu:
        raise ValueError("Compose currently supports CPU tasks")
    stack = AsyncExitStack()
    try:
        async with asyncio.timeout(setup_timeout):
            project = await stack.enter_async_context(
                compose_project(config, spec, environment)
            )
            compose = project.run
            # Validate authored services after interpolation, before adding our own.
            services = project.config["services"]
            for service in services.values():
                if service.get("network_mode") == "host":
                    raise SandboxError("Compose requires an isolated service network")
                deploy = service.get("deploy", {})
                reservations = deploy.get("resources", {}).get("reservations", {})
                if service.get("gpus") or reservations.get("devices"):
                    raise SandboxError("Compose currently supports CPU tasks")
                if service.get("scale", 1) != 1 or deploy.get("replicas", 1) != 1:
                    raise SandboxError("Compose requires one container per service")
                for port in service.get("ports", []):
                    if port.get("published") not in (None, "", 0, "0"):
                        raise SandboxError(
                            "Compose ports must use dynamically assigned host ports"
                        )
            # Compose rejects cycles, so this ends at the owner of main's network.
            owner = workspace = spec.workspace
            mode = services[owner].get("network_mode", "")
            while mode.startswith("service:"):
                owner = mode.removeprefix("service:")
                mode = services[owner].get("network_mode", "")

            main = config.model_dump(include={"image"}, exclude_defaults=True)
            if spec.image_override:
                main["image"] = config.image
            elif project.implicit_build:
                main.pop("image", None)
            if config.workdir is not None:
                main["working_dir"] = config.workdir
            overlay: dict[str, Any] = {"services": {workspace: main}}
            sizes: dict[str, int] = {}
            memory_label = None
            if harness_memory:
                # Compose config normalizes both limit spellings to bytes. Apply
                # a hard limit to every unbounded service before `up` can run it.
                for name, service in services.items():
                    resources = service.get("deploy", {}).get("resources", {})
                    limit = service.get("mem_limit") or resources.get("limits", {}).get(
                        "memory"
                    )
                    if name == workspace and config.memory is not None:
                        sizes[name] = workspace_bytes(config.memory)
                    elif limit and int(limit) > 0:
                        sizes[name] = int(limit)
                    else:
                        sizes[name] = DEFAULT_WORKSPACE_GIB * GIB
                        overlay["services"].setdefault(name, {})["mem_limit"] = sizes[
                            name
                        ]
                memory_label = await project.stack.enter_async_context(
                    reserve_memory(
                        workspace=sizes[workspace],
                        harness=harness_memory,
                        services=sum(sizes.values()) - sizes[workspace] + tool_memory,
                    )
                )
                for name in services:
                    overlay["services"].setdefault(name, {})["labels"] = [memory_label]
            if workspace_volume:
                service = services[workspace]
                workdir = config.workdir or service.get("working_dir")
                if not workdir:
                    image = main.get("image") or service.get("image")
                    if "build" in service and not spec.image_override:
                        await compose("build", workspace)
                        image = image or f"{project.config['name']}-{workspace}"
                    workdir = await image_workdir(image)
                mounts = [m["target"] for m in service.get("volumes", [])]
                mounts.extend(m.partition(":")[0] for m in service.get("tmpfs", []))
                if not can_share_workdir(workdir, mounts):
                    raise SandboxError(
                        "Compose workspace volume requires a non-root workdir without overlapping mounts"
                    )
                volume = {
                    "type": "volume",
                    "source": workspace_volume,
                    "target": workdir,
                }
                main.update(working_dir=workdir, volumes=[volume])
                overlay["volumes"] = {workspace_volume: {"name": workspace_volume}}
            limits = {}
            if config.cpu is not None:
                main["cpus"] = limits["cpus"] = config.cpu
            if config.memory is not None:
                main["mem_limit"] = limits["memory"] = f"{config.memory}g"
            if limits:
                main["deploy"] = {"resources": {"limits": limits}}
            # Port publication belongs to the service that owns main's network.
            publish = overlay["services"].setdefault(owner, {})
            publish["ports"] = [f"127.0.0.1::{SERVICE_PORT}"]
            if sys.platform != "linux":
                publish["extra_hosts"] = {"host.docker.internal": "host-gateway"}
            project.add_file("overlay.json", overlay)

            # Cancellation stops the CLI; the stack removes the project.
            await compose("up", "--detach", "--wait")
            containers = await compose(
                "ps", "--all", "--format", "{{.ID}} {{.Service}}"
            )
            published = await compose("port", owner, str(SERVICE_PORT))
            addresses = published.splitlines()
            service_url = next(
                f"http://{a}" for a in addresses if a.startswith("127.0.0.1:")
            )
            backends: dict[str, DockerBackend] = {}
            for line in containers.splitlines():
                container, service = line.split()
                url = service_url if service == workspace else None
                service_config = config
                if sizes:
                    service_config = config.model_copy(
                        update={"memory": sizes[service] / GIB}
                    )
                backends[service] = await stack.enter_async_context(
                    DockerBackend.attach(service_config, container, service_url=url)
                )
            if workspace not in backends:
                raise SandboxError(f"Compose requires workspace service {workspace!r}")
            backends[workspace]._workspace_volume = workspace_volume
            backends[workspace].memory_label = memory_label
        yield backends, partial(compose, "stop", workspace, timeout=60)
    finally:
        await run_shielded(stack.aclose())
