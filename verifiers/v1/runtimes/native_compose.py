"""Run Compose services as native Prime VMs. Only local builds use Docker."""

import asyncio
import fcntl
import hashlib
import io
import ipaddress
import json
import math
import os
import re
import shlex
import tarfile
import time
from collections import defaultdict
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

import httpx
from prime_sandboxes import AsyncImageClient
from prime_sandboxes.image_references import is_docker_hub_reference
from prime_sandboxes.models import BuildImageRequest, LocalhostForward

from verifiers.v1.errors import SandboxError
from verifiers.v1.runtimes import PrimeConfig
from verifiers.v1.runtimes.backends.docker import cli
from verifiers.v1.runtimes.backends.prime import leased_client
from verifiers.v1.runtimes.base import RuntimeBackend, RuntimeProcess
from verifiers.v1.runtimes.compose import ComposeSpec, compose_project
from verifiers.v1.runtimes.native_config import (
    CAPABILITIES,
    STAGING,
    exposed_ports,
    healthcheck,
    service_aliases,
)
from verifiers.v1.runtimes.oci import Image, ImageNotFound, inspect_image
from verifiers.v1.runtimes.private_network import lan_host
from verifiers.v1.utils.aio import run_shielded
from verifiers.v1.utils.logging import get_logger
from verifiers.v1.utils.paths import CACHE_DIR
from verifiers.v1.utils.retries import retrying

logger = get_logger(__name__)

# Bound task files travel with each rollout; larger inputs belong in an image.
_BIND_MAX_BYTES = 256 * 1024**2
_IMPORT_TAG = "v4"


@dataclass
class NativeMount:
    """A bind of task files, or a service-local volume seeded from the image."""

    target: str
    read_only: bool = False
    archive: bytes | None = None
    file: bool = False


@dataclass
class NativeService:
    config: PrimeConfig
    argv: list[str]
    env: dict[str, str]
    health: dict
    shell: list[str]
    definition: dict
    user: str | None = None
    stop_signal: str = "SIGTERM"
    internal: bool = False
    mounts: list[NativeMount] = field(default_factory=list)
    image_env: dict[str, str] = field(default_factory=dict)
    localhost_forwards: dict[int, str] = field(default_factory=dict)


@asynccontextmanager
async def _task_group():
    """Cancel sibling tasks on failure and surface the underlying service error."""
    try:
        async with asyncio.TaskGroup() as group:
            yield group
    except ExceptionGroup as errors:
        raise errors.exceptions[0]


async def _build_images(project, builds: dict) -> dict[str, Image]:
    """Only locally built services need stopped containers for filesystem export."""
    await project.require_docker(f"to build: {', '.join(builds)}")
    # The builds were already interpolated. Do not evaluate their values a second
    # time or expose runtime environment, mounts or prebuilt services to Docker.
    prepared = {
        "services": {
            name: {
                "build": build,
                "platform": "linux/amd64",
                "network_mode": "none",
                "command": ["true"],
            }
            for name, build in builds.items()
        }
    }
    project.options.extend(["--env-file", os.devnull])
    project.add_file("native.json", prepared, literal=True)
    await project.run("create", "--build")
    rows = await project.run(
        "ps", "--all", "--format", "{{.Service}} {{.ID}} {{.Image}}"
    )
    containers = [line.split() for line in rows.splitlines()]
    if (
        len(containers) != len(builds)
        or {name for name, _, _ in containers} != builds.keys()
    ):
        raise SandboxError("Compose did not create exactly one container per build")
    refs = [ref for _, _, ref in containers]
    result = await cli("docker", "image", "inspect", *refs, env=project.env)
    if result.exit_code:
        raise SandboxError(f"Compose image inspection failed: {result.stderr}")
    return {
        name: Image(
            meta["Id"],
            meta["Config"],
            meta["Size"],
            rootfs=meta["RootFS"],
            container=container,
        )
        for (name, container, _), meta in zip(
            containers, json.loads(result.stdout), strict=True
        )
    }


async def _images(project) -> dict[str, Image]:
    """Prefer authored images, falling back to a build only for a missing image."""
    services = project.config["services"]
    by_ref = defaultdict(list)
    builds = {}
    for name, service in services.items():
        ref = service.get("image")
        policy = service.get("pull_policy")
        build = service.get("build")
        # Harbor supplies MAIN_IMAGE_NAME for a project-local build.
        if not ref or policy == "build" or (build and ref == project.name):
            if not build:
                raise SandboxError(f"Missing build definition for {name!r}")
            builds[name] = build
        else:
            by_ref[ref].append(name)

    images = {}

    async def resolve(ref, names):
        try:
            image = await inspect_image(
                ref,
                refresh=any(services[n].get("pull_policy") == "always" for n in names),
            )
        except ImageNotFound:
            for name in names:
                service = services[name]
                if not service.get("build") or service.get("pull_policy") == "never":
                    raise
                builds[name] = service["build"]
        else:
            images.update(dict.fromkeys(names, image))

    async with _task_group() as group:
        for ref, names in by_ref.items():
            group.create_task(resolve(ref, names))
    if builds:
        images.update(await _build_images(project, builds))
    return images


def _service(
    config: PrimeConfig, name: str, spec: dict, image: Image, networks: dict
) -> NativeService:
    """Apply one service's overrides to its image defaults."""
    meta = image.config
    user = spec.get("user", meta.get("User"))
    user = str(user) if user not in (None, "") else None
    if user == "0":
        user = "root"
    if user and not re.fullmatch(r"[a-z_][a-z0-9_-]*[$]?", user):
        raise SandboxError(
            f"Service {name!r} requires a named user without a group override"
        )
    if spec.get("cap_add") and user not in {None, "root"}:
        raise SandboxError(f"Service {name!r} requires root for cap_add")

    # An explicit entrypoint (including []) also clears the image's CMD.
    entrypoint = spec.get("entrypoint")
    command = spec.get("command")
    if entrypoint is None:
        entrypoint = meta.get("Entrypoint")
        if command is None:
            command = meta.get("Cmd")
    argv = [str(arg) for arg in (entrypoint or []) + (command or [])]
    if not argv:
        raise SandboxError(
            f"Service {name!r} has no command. Set command or entrypoint."
        )

    defaults = dict(item.split("=", 1) for item in meta.get("Env") or [] if "=" in item)
    env = defaults | spec["environment"]
    attached = spec["networks"]
    internal = bool(attached) and all(networks[n].get("internal") for n in attached)

    # Explicit workspace resources win. Compose limits only increase VM defaults.
    def size(field, requested, scale=1):
        default = PrimeConfig.model_fields[field].default
        if name == "main" and getattr(config, field) != default:
            return getattr(config, field)
        return max(default, float(requested or 0) / scale)

    disk = size("disk", spec.get("storage_opt", {}).get("size"), 1024**3)
    options = config.model_dump()
    options.update(
        image=image.ref,
        workdir=spec.get("working_dir") or meta.get("WorkingDir") or "/",
        cpu=size("cpu", spec.get("cpus")),
        memory=size("memory", spec.get("mem_limit"), 1024**3),
        disk=max(disk, math.ceil(image.size / 1024**3) + 1),
    )
    if internal:
        options.update(allow=[], block=["*"])
    return NativeService(
        config=PrimeConfig(**options),
        definition=spec,
        argv=argv,
        user=user,
        env={k: v for k, v in env.items() if v is not None},
        image_env=defaults,
        health=healthcheck(meta, spec.get("healthcheck") or {}),
        shell=meta.get("Shell") or ["/bin/sh", "-c"],
        stop_signal=meta.get("StopSignal") or "SIGTERM",
        internal=internal,
    )


def _connect(services: dict[str, NativeService], images: dict[str, Image]) -> None:
    """Check dependencies and plan localhost forwards using image metadata."""
    groups = defaultdict(list)
    for name, service in services.items():
        for dep, options in service.definition["depends_on"].items():
            if (
                options["condition"] == "service_healthy"
                and services[dep].health.get("Test", ["NONE"])[0] == "NONE"
            ):
                raise SandboxError(
                    f"Native Compose dependency {name!r} -> {dep!r} requires a health check"
                )
        mode = service.definition.get("network_mode", "")
        if mode.startswith("service:"):
            groups[mode.removeprefix("service:")].append(name)

    for owner, peers in groups.items():
        members = [owner, *peers]
        ports = {}
        for name in members:
            for port in exposed_ports(images[name].config, services[name].definition):
                if port in ports:
                    raise SandboxError(
                        f"Duplicate localhost port {port} in group {owner!r}"
                    )
                ports[port] = name
        if not ports:
            raise SandboxError(
                "Native Compose network_mode service requires expose or Dockerfile EXPOSE"
            )
        for name in members:
            forwards = {port: peer for port, peer in ports.items() if peer != name}
            if len(forwards) > 64:
                raise SandboxError(f"Service {name!r} exceeds 64 localhost forwards")
            services[name].localhost_forwards = forwards


async def prepare_native(config: PrimeConfig, spec: ComposeSpec, env: dict[str, str]):
    """Resolve services and validate the whole deployment before publishing images."""
    if spec.workspace != "main" or config.checkpoint or config.gpu:
        raise SandboxError("Native Compose requires a CPU image workspace named 'main'")
    async with compose_project(config, spec, env) as project:
        definitions = project.config["services"]
        volumes = {k: v["volumes"] for k, v in definitions.items() if v.get("volumes")}
        mounts = await asyncio.to_thread(_mounts, volumes) if volumes else {}
        images = await _images(project)
        services = {
            name: _service(
                config, name, definition, images[name], project.config["networks"]
            )
            for name, definition in definitions.items()
        }
        for name, staged in mounts.items():
            services[name].mounts = staged
        _connect(services, images)
        pending = {k: v for k, v in images.items() if v.source or v.container}
        if not pending:
            return services
        resolved = {}
        async with AsyncImageClient() as client:
            for name, image in pending.items():
                service = services[name]
                identity = image.identity(service.config.workdir)
                if identity not in resolved:
                    resolved[identity] = await _import_image(
                        client, project, image, identity
                    )
                service.config = service.config.model_copy(
                    update={"image": resolved[identity]}
                )
        return services


def _mounts(volumes: dict[str, list[dict]]) -> dict[str, list[NativeMount]]:
    """Stage binds under one budget for the entire project, parents before children."""
    remaining = _BIND_MAX_BYTES
    result = {}
    for name, entries in volumes.items():
        targets = [PurePosixPath(entry["target"]) for entry in entries]
        mounts = []
        for target, entry in zip(targets, entries):
            mount = NativeMount(str(target), entry["read_only"])
            if entry["type"] == "bind":
                source = Path(entry["source"])
                # Nested mounts hide these files on Docker. Never upload them.
                hidden = [p.relative_to(target) for p in targets if target in p.parents]
                mount.file = source.is_file()
                mount.archive = _archive(source, hidden, remaining)
                remaining -= len(mount.archive)
            mounts.append(mount)
        result[name] = sorted(mounts, key=lambda m: (m.target.count("/"), m.target))
    return result


def _archive(source: Path, hidden: list[PurePosixPath], budget: int) -> bytes:
    """Pack a bind's source, including its own mode and owner as Docker shows them."""
    buffer = io.BytesIO()

    def include(info: tarfile.TarInfo) -> tarfile.TarInfo | None:
        if any(PurePosixPath(info.name).is_relative_to(path) for path in hidden):
            return None
        # Checked before each file is read, so oversized binds never fill memory.
        if buffer.tell() + info.size > budget:
            raise SandboxError(
                "Native Compose binds more than 256 MiB of task files; build them into an image"
            )
        return info

    with tarfile.open(fileobj=buffer, mode="w") as archive:
        if source.exists():
            archive.add(
                source, arcname="file" if source.is_file() else ".", filter=include
            )
        # Docker creates a missing source as an empty directory.
    return buffer.getvalue()


async def _mount(runtime, name: str, mounts: list[NativeMount]) -> None:
    """Mount task binds and initialized service volumes as Docker would."""
    unpack, attach, protect = [f"mkdir -p {STAGING}"], [], []
    for index, mount in enumerate(mounts):
        source, target = f"{STAGING}/{index}", shlex.quote(mount.target)
        if mount.archive is None:
            # Docker seeds a new volume from the image's directory, owner and mode.
            unpack.append(
                f"if [ -d {target} ]; then cp -a {target}/. {source}; else mkdir {source}; fi"
            )
        else:
            await runtime.write(f"{source}.tar", mount.archive)
            unpack.append(
                f"mkdir -p {source} && tar --numeric-owner -xf {source}.tar -C {source} && rm {source}.tar"
            )
        if mount.file:
            source += "/file"
            attach.append(f'mkdir -p "$(dirname {target})" && touch {target}')
        else:
            attach.append(f"mkdir -p {target}")
        attach.append(f"mount --bind {source} {target}")
        if mount.read_only:
            protect.append(f"mount -o remount,bind,ro {target}")
    # Read-only last, so nested mount points can still be made; then hide the staged
    # copies, which would otherwise bypass read-only mounts.
    script = " && ".join(
        [*unpack, *attach, *protect, f"mount -t tmpfs tmpfs {STAGING}"]
    )
    result = await runtime.run(["sh", "-c", script], {})
    if result.exit_code:
        raise SandboxError(
            f"Native Compose could not mount task files on {name!r}: {result.stderr}"
        )


async def _cached_vm(client, name: str, tag: str, *, platform=False) -> str | None:
    """Wait for an existing transfer or build, ignoring abandoned private uploads."""
    active = {"BUILDING"} if tag == _IMPORT_TAG else {"PENDING", "BUILDING"}
    while True:
        page = await client.list(search=f"{name}:{tag}", platform=platform)
        matches = [
            item
            for item in page.data
            if (item.image_name, item.image_tag, item.artifact_type)
            == (name, tag, "VM_SANDBOX")
        ]
        for item in matches:
            if item.status == "COMPLETED" and item.display_ref:
                return item.display_ref
        if not any(item.status in active for item in matches):
            return None
        await asyncio.sleep(5)


async def _import_image(client, project, image: Image, identity: str) -> str:
    """Reuse private VM imports, including those produced by older Docker exports."""
    async with asyncio.timeout(1800):
        name = "vf-compose-" + hashlib.sha256(identity.encode()).hexdigest()
        if image.rootfs and (cached := await _cached_vm(client, name, _IMPORT_TAG)):
            return cached

        source = image.source
        if source and not source.startswith("alpine@"):
            # Prime assigns Docker Hub transfers a platform-wide digest tag.
            repo, digest = source.split("@sha256:")
            hub = is_docker_hub_reference(source)
            if hub:
                name, tag = repo, f"sha256-{digest[:16]}"
                destination = {}
            else:
                name, tag = f"vf-compose-{digest}", "oci"
                destination = {
                    "image_name": name,
                    "image_tag": tag,
                    "visibility": "PRIVATE",
                    "team_id": client.client.config.team_id,
                }
            if cached := await _cached_vm(client, name, tag, platform=hub):
                return cached
            build = await client.transfer_image(source, **destination)
            return await _wait_for_build(client, build, source)

        # Rollout workers can share a cold build. Recheck once we own the lock.
        locks = CACHE_DIR / "compose-images"
        locks.mkdir(parents=True, exist_ok=True)
        with (locks / name).open("a") as lock:
            while True:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    await asyncio.sleep(1)
            if cached := await _cached_vm(client, name, _IMPORT_TAG):
                return cached
            build = await _upload_image(client, project, image, name)
            return await _wait_for_build(client, build, name)


async def _wait_for_build(client, build, name: str) -> str:
    while True:
        status = await client.get_build_status(build.build_id)
        if status["status"] == "COMPLETED":
            return build.full_image_path
        if status["status"] in {"FAILED", "CANCELLED"}:
            raise SandboxError(
                f"Compose VM image {name} build {status['status']}: {status.get('errorMessage', '')}"
            )
        await asyncio.sleep(5)


async def _upload_image(client, project, image: Image, name: str):
    """Package a local build or a Dockerfile adding Bash to a pinned Alpine base."""
    rootfs = project.directory / "rootfs.tar"
    dockerfile = project.directory / "Dockerfile"
    if image.container:
        result = await cli(
            "docker",
            "export",
            "--output",
            str(rootfs),
            image.container,
            env=project.env,
        )
        if result.exit_code:
            raise SandboxError(f"Compose filesystem export failed: {result.stderr}")
        base = "FROM scratch\nADD rootfs.tar /\n"
    else:
        base = f"FROM {image.source}\n"
    dockerfile.write_text(base + "RUN test -x /bin/bash || apk add --no-cache bash\n")
    context = project.directory / "context.tar.gz"

    def package():
        with tarfile.open(context, "w:gz") as archive:
            archive.add(dockerfile, arcname="Dockerfile")
            if image.container:
                archive.add(rootfs, arcname="rootfs.tar")

    await run_shielded(asyncio.to_thread(package))
    build = await client.initiate_build(
        BuildImageRequest(
            image_name=name,
            image_tag=_IMPORT_TAG,
            visibility="PRIVATE",
            team_id=client.client.config.team_id,
        )
    )
    with context.open("rb") as body:
        try:
            response = await run_shielded(
                asyncio.to_thread(
                    httpx.put,
                    build.upload_url,
                    content=body,
                    headers={"Content-Type": "application/octet-stream"},
                    timeout=600,
                )
            )
        except httpx.HTTPError as error:
            # A presigned upload URL is a credential. Never include it in errors.
            raise SandboxError(
                f"Compose image upload failed: {type(error).__name__}"
            ) from None
    if not response.is_success:
        raise SandboxError(
            f"Compose image upload failed with HTTP {response.status_code}"
        )
    await client.start_build(build.build_id)
    return build


async def _configure_network(name: str, service: NativeService, backends) -> None:
    backend = backends[name]
    if service.localhost_forwards:
        async with leased_client() as client:
            await client.set_localhost_forwards(
                backend.info.id,
                [
                    LocalhostForward(
                        port=port,
                        sandbox_id=backends[peer].info.id,
                    )
                    for port, peer in service.localhost_forwards.items()
                ],
            )
    if service.internal:
        # Internal-only services have no internet, including during setup.
        await backend.prepare_execution([])


async def _install_hosts(
    name: str, runtime, services: dict[str, NativeService], backends
) -> None:
    service = services[name]
    peers = {
        peer: shared
        for peer, other in services.items()
        if (
            shared := service.definition["networks"].keys()
            & other.definition["networks"].keys()
        )
    }
    hosts = {lan_host(backends[peer]): peer for peer in peers if peer != name}
    # LAN DNS returns peer-specific proxy addresses, not local interfaces.
    # Prime forwards incoming TCP to loopback listeners, so self aliases
    # remain bindable and reachable by peers without resolving self in DNS.
    addresses = {name: "127.0.0.1"}
    if hosts:
        # LAN DNS records can lag slightly behind VM creation; retry briefly.
        async for attempt in retrying(
            on=SandboxError,
            retries=4,
            label=f"Native Compose peer DNS on {name!r}",
        ):
            with attempt:
                addresses = {name: "127.0.0.1"}
                result = await runtime.run(["getent", "hosts", *hosts], {})
                if result.exit_code:
                    raise SandboxError(
                        f"Native Compose could not resolve peers on {name!r}: {result.stderr}"
                    )
                for line in result.stdout.splitlines():
                    address, host, *_ = line.split()
                    addresses[hosts[host]] = str(ipaddress.ip_address(address))
                if addresses.keys() != peers.keys():
                    raise SandboxError(
                        f"Native Compose could not resolve every peer on {name!r}"
                    )
    names = []
    for peer, shared in peers.items():
        aliases = service_aliases(peer, services[peer].definition, shared)
        names.append(f"{addresses[peer]} {' '.join(aliases)}")
    hostname = service.definition.get("hostname")
    if hostname:
        names.append(f"127.0.0.1 {hostname}")
    host_entries = "\n".join(names) + "\n"
    install = f"printf %s {shlex.quote(host_entries)} >> /etc/hosts"
    if hostname:
        install += f" && printf %s {shlex.quote(hostname)} > /proc/sys/kernel/hostname"
    result = await runtime.run(["sh", "-c", install], {})
    if result.exit_code:
        raise SandboxError(
            f"Native Compose could not install service names on {name!r}"
        )


async def _configure_vm(
    name: str, services: dict[str, NativeService], backends
) -> None:
    service = services[name]
    runtime = backends[name].bind().with_user(None).with_env({})
    await _install_hosts(name, runtime, services, backends)
    if service.mounts:
        await _mount(runtime, name, service.mounts)
    if size := service.definition.get("shm_size"):
        result = await runtime.run(
            ["mount", "-o", f"remount,size={int(size)}", "/dev/shm"], {}
        )
        if result.exit_code:
            raise SandboxError(
                f"Native Compose could not resize /dev/shm on {name!r}: {result.stderr}"
            )
    if requested := service.definition.get("cap_add"):
        result = await runtime.run(["cat", "/proc/self/status"], {})
        match = re.search(r"^CapEff:\s*([a-fA-F0-9]+)", result.stdout, re.MULTILINE)
        if not match:
            raise SandboxError(f"Cannot read capabilities on {name!r}")
        effective = int(match[1], 16)
        missing = [
            cap
            for bit, cap in enumerate(CAPABILITIES)
            if ("ALL" in requested or cap in requested) and not effective >> bit & 1
        ]
        if missing:
            raise SandboxError(f"Native Compose VM {name!r} lacks {', '.join(missing)}")


@dataclass
class NativeProcesses:
    services: dict[str, NativeService]
    processes: dict[str, RuntimeProcess] = field(default_factory=dict)

    async def start(self, deployment) -> None:
        backends = deployment.target_backends
        async with _task_group() as group:
            for name, service in self.services.items():
                backends[name].env = service.env
                backends[name].user = service.user
                group.create_task(_configure_network(name, service, backends))
                group.create_task(_configure_vm(name, self.services, backends))
        started = {name: asyncio.Event() for name in self.services}
        healthy = {}
        required = defaultdict(set)
        for service in self.services.values():
            for dependency, options in service.definition.get("depends_on", {}).items():
                required[options["condition"]].add(dependency)
        completed = required["service_completed_successfully"]
        completion_only = completed - required["service_healthy"]

        async def launch(name, service):
            for dependency, options in service.definition.get("depends_on", {}).items():
                await started[dependency].wait()
                if options["condition"] == "service_healthy":
                    await healthy[dependency]
                elif options["condition"] == "service_completed_successfully" and (
                    code := await self.processes[dependency].wait()
                ):
                    raise SandboxError(
                        f"Native Compose dependency {dependency!r} exited with {code}"
                    )
            runtime = deployment.target(name)
            # Output stays in the VM; streaming a daemon's logs would grow controller memory.
            self.processes[name] = await runtime.exec(
                [
                    "sh",
                    "-c",
                    'echo $$ > /tmp/vf-compose.pid; exec "$@" > /tmp/vf-compose.log 2>&1 < /dev/null',
                    "sh",
                    *service.argv,
                ],
                {},
            )
            started[name].set()

        async def ready(name, service):
            await started[name].wait()
            test = service.health.get("Test", ["NONE"])
            # Completion-only jobs are ready when they exit successfully, not healthy.
            if test[0] == "NONE" or name in completion_only:
                return
            argv = [*service.shell, test[1]] if test[0] == "CMD-SHELL" else test[1:]
            interval = (service.health.get("Interval") or 30_000_000_000) / 1e9
            start_interval = (
                service.health.get("StartInterval") or 5_000_000_000
            ) / 1e9
            timeout = (service.health.get("Timeout") or 30_000_000_000) / 1e9
            grace = service.health.get("StartPeriod", 0) / 1e9
            retries = service.health.get("Retries") or 3
            since = time.monotonic()
            failures = 0
            runtime = deployment.target(name)
            while failures < retries:
                await asyncio.sleep(
                    start_interval if time.monotonic() - since < grace else interval
                )
                if (code := await self.processes[name].poll()) is not None:
                    raise SandboxError(
                        f"Native Compose service {name!r} exited with {code} before becoming healthy"
                    )
                checked_at = time.monotonic()
                try:
                    async with asyncio.timeout(timeout):
                        result = await RuntimeBackend.run(
                            runtime.backend,
                            runtime,
                            ["sh", "-c", 'exec "$@" > /dev/null 2>&1', "sh", *argv],
                            {},
                        )
                    if result.exit_code == 0:
                        return
                except TimeoutError:
                    pass
                if checked_at - since >= grace:
                    failures += 1
            raise SandboxError(
                f"Native Compose service {name!r} failed its health check"
            )

        async with _task_group() as group:
            for name, service in self.services.items():
                group.create_task(launch(name, service))
                healthy[name] = group.create_task(ready(name, service))
        for name, process in self.processes.items():
            if (code := await process.poll()) is not None and (
                code != 0 or name not in completed
            ):
                raise SandboxError(
                    f"Native Compose service {name!r} exited with {code}"
                )

    async def stop(self, deployment, names) -> None:
        for name in names:
            process = self.processes.pop(name, None)
            if process is None or deployment.target_backends[name].stopped:
                continue
            try:
                async with asyncio.timeout(10):
                    if await process.poll() is None:
                        runtime = deployment.target(name).with_user(None)
                        result = await runtime.run(
                            [
                                "sh",
                                "-c",
                                'kill -s "$1" "$(cat /tmp/vf-compose.pid)"',
                                "sh",
                                self.services[name].stop_signal.removeprefix("SIG"),
                            ],
                            {},
                        )
                        if result.exit_code:
                            await process.kill()
                        await process.wait()
            except Exception:
                # The deployment still deletes every VM if graceful shutdown fails.
                logger.warning(
                    "Native Compose service %s did not stop cleanly",
                    name,
                    exc_info=True,
                )
