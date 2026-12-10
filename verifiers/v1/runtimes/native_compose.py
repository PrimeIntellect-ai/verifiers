"""Resolve Compose without Docker and run its supported services as native Prime VMs."""

import asyncio
import fcntl
import hashlib
import io
import ipaddress
import json
import math
import re
import shlex
import tarfile
import tempfile
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

import httpx
from prime_sandboxes import AsyncImageClient
from prime_sandboxes.models import BuildImageRequest, LocalhostForward
from pydantic import ByteSize, TypeAdapter

from verifiers.v1.errors import SandboxError
from verifiers.v1.runtimes import PrimeConfig
from verifiers.v1.runtimes.backends.prime import leased_client
from verifiers.v1.runtimes.base import RuntimeBackend, RuntimeProcess
from verifiers.v1.runtimes.compose import ComposeSpec
from verifiers.v1.runtimes.compose_resolve import resolve_compose
from verifiers.v1.runtimes.oci import (
    ImageMeta,
    fetch_oci_meta,
    package_build_context,
    resolve_dockerfile_meta,
)
from verifiers.v1.runtimes.private_network import lan_host
from verifiers.v1.utils.aio import run_shielded
from verifiers.v1.utils.logging import get_logger
from verifiers.v1.utils.paths import CACHE_DIR
from verifiers.v1.utils.retries import retrying

logger = get_logger(__name__)

# Reject unsupported Compose fields before building images or provisioning VMs.
_SERVICE_FIELDS = {
    "build",
    "image",
    "pull_policy",
    "platform",
    "command",
    "entrypoint",
    "environment",
    "working_dir",
    "user",
    "healthcheck",
    "depends_on",
    "expose",
    "networks",
    "cpus",
    "mem_limit",
    "storage_opt",
    "deploy",
    "shm_size",
    "cap_add",
    "volumes",
    "network_mode",
    "container_name",
    "hostname",
    # No effect: peers reach any port, processes run without a terminal, and Prime VMs
    # already have a PID 1 that reaps child processes.
    "ports",
    "tty",
    "stdin_open",
    "init",
}
_BUILD_FIELDS = {"context", "dockerfile", "no_cache", "pull"}
# Linux capability names in bit order (linux/capability.h).
_CAPABILITIES = (
    "CHOWN",
    "DAC_OVERRIDE",
    "DAC_READ_SEARCH",
    "FOWNER",
    "FSETID",
    "KILL",
    "SETGID",
    "SETUID",
    "SETPCAP",
    "LINUX_IMMUTABLE",
    "NET_BIND_SERVICE",
    "NET_BROADCAST",
    "NET_ADMIN",
    "NET_RAW",
    "IPC_LOCK",
    "IPC_OWNER",
    "SYS_MODULE",
    "SYS_RAWIO",
    "SYS_CHROOT",
    "SYS_PTRACE",
    "SYS_PACCT",
    "SYS_ADMIN",
    "SYS_BOOT",
    "SYS_NICE",
    "SYS_RESOURCE",
    "SYS_TIME",
    "SYS_TTY_CONFIG",
    "MKNOD",
    "LEASE",
    "AUDIT_WRITE",
    "AUDIT_CONTROL",
    "SETFCAP",
    "MAC_OVERRIDE",
    "MAC_ADMIN",
    "SYSLOG",
    "WAKE_ALARM",
    "BLOCK_SUSPEND",
    "AUDIT_READ",
    "PERFMON",
    "BPF",
    "CHECKPOINT_RESTORE",
)


# Bound task files travel with each rollout; larger inputs belong in an image.
_BIND_MAX_BYTES = 256 * 1024**2
# Mount sources stage here; no Compose target can contain it, as `/` is never one.
_STAGING = PurePosixPath("/.vf-compose")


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


def validate_native(config: dict, task_dir: Path) -> dict[str, str]:
    # Compose keeps top-level `x-*` extension blocks (YAML anchors); they configure nothing.
    if {key for key in config if not key.startswith("x-")} - {
        "name",
        "services",
        "networks",
        "volumes",
    }:
        raise SandboxError("Native Compose does not support secrets or configs")
    if any(set(volume) - {"name"} for volume in config.get("volumes", {}).values()):
        raise SandboxError("Native Compose supports project volumes without drivers")
    networks = config.get("networks", {})
    if any(
        set(network) - {"name", "internal", "ipam", "driver"}
        or network.get("ipam")
        or network.get("driver", "bridge") != "bridge"
        for network in networks.values()
    ):
        raise SandboxError(
            "Native Compose supports bridge project networks with optional internal isolation"
        )
    aliases = {}
    mounts: dict[str, set[tuple[str, str]]] = {}
    binds: list[tuple[str, str, Path, bool]] = []
    task = task_dir.resolve()
    services = config["services"]
    network_owners = {}
    for name, service in services.items():
        owner, seen = name, {name}
        while (mode := services[owner].get("network_mode", "")).startswith("service:"):
            owner = mode.removeprefix("service:")
            if owner not in services or owner in seen:
                raise SandboxError(
                    f"Native Compose service {name!r} has an invalid or cyclic network_mode"
                )
            seen.add(owner)
        network_owners[name] = owner
        if owner != name:
            # Separate VMs join the owner's LANs; declared ports are forwarded below.
            service["networks"] = {
                network: {} for network in services[owner].get("networks", {})
            }
    for name, service in config["services"].items():
        unsupported = set(service) - _SERVICE_FIELDS
        if unsupported:
            raise SandboxError(
                f"Native Compose service {name!r} does not support: "
                + ", ".join(sorted(unsupported))
            )
        if service.get("platform", "linux/amd64") != "linux/amd64":
            raise SandboxError(f"Native Compose service {name!r} requires linux/amd64")
        storage = service.get("storage_opt", {})
        if set(storage) - {"size"}:
            raise SandboxError(
                f"Native Compose service {name!r} supports only storage_opt.size"
            )
        if "size" in storage:
            size = str(storage["size"])
            if not re.fullmatch(
                r"\d*\.?\d+\s*(?:[kmgtp](?:i?b)?|b)?", size, re.IGNORECASE
            ):
                raise SandboxError(
                    f"Native Compose service {name!r} has an invalid storage_opt.size"
                )
            # Docker's K/KB/KiB suffixes all use powers of 1024.
            size = re.sub(r"([kmgtp])(?:i?b)?$", r"\1iB", size, flags=re.IGNORECASE)
            storage["size"] = TypeAdapter(ByteSize).validate_python(size)
            if not storage["size"]:
                raise SandboxError(
                    f"Native Compose service {name!r} requires positive storage_opt.size"
                )
        build = service.get("build", {})
        if set(build) - _BUILD_FIELDS or build.get("no_cache"):
            raise SandboxError(
                f"Native Compose service {name!r} has unsupported build options"
            )
        if build:
            ctx = Path(build["context"]).resolve()
            df = (ctx / build.get("dockerfile", "Dockerfile")).resolve()
            if not ctx.is_relative_to(task):
                raise SandboxError(
                    f"Native Compose build context for {name!r} must be inside the task"
                )
            if not df.is_relative_to(ctx):
                raise SandboxError(
                    f"Native Compose Dockerfile for {name!r} must be inside its build context"
                )
        elif str(service.get("image") or "").startswith("prime/"):
            raise SandboxError(
                f"Native Compose service {name!r} cannot use a prebuilt prime/ image reference"
            )
        deploy = service.get("deploy", {})
        resources = deploy.get("resources", {})
        # Compose adds empty sections, such as `placement: {}`, to every deploy block.
        if (
            {key for key, value in deploy.items() if value} - {"resources", "replicas"}
            or deploy.get("replicas", 1) != 1
            or {key for key, value in resources.items() if value} - {"limits"}
            or set(resources.get("limits", {})) - {"cpus", "memory"}
        ):
            raise SandboxError(
                f"Native Compose service {name!r} has unsupported deploy options"
            )
        for dependency, options in service.get("depends_on", {}).items():
            if (
                dependency not in config["services"]
                or options.get("restart")
                or not options.get("required", True)
                or options["condition"]
                not in {
                    "service_started",
                    "service_healthy",
                    "service_completed_successfully",
                }
            ):
                raise SandboxError(
                    f"Native Compose dependency {name!r} -> {dependency!r} is unsupported"
                )
        for volume in service.get("volumes", []):
            if PurePosixPath(volume["target"]).is_relative_to(_STAGING):
                raise SandboxError(
                    f"Native Compose service {name!r} cannot mount at {_STAGING}"
                )
            if volume["type"] == "bind":
                source = Path(volume["source"]).resolve()
                options = {
                    key for key, value in volume.get("bind", {}).items() if value
                }
                if not source.is_relative_to(task) or options - {
                    "create_host_path",
                    "selinux",
                }:
                    raise SandboxError(
                        f"Native Compose service {name!r} can bind only task files"
                    )
                binds.append(
                    (name, volume["target"], source, bool(volume.get("read_only")))
                )
                continue
            # Volumes copy image contents: no read-only, nocopy or subpath mount.
            if (
                volume["type"] != "volume"
                or volume.get("read_only")
                or any(volume.get("volume", {}).values())
            ):
                raise SandboxError(
                    f"Native Compose service {name!r} supports only task binds and plain volumes"
                )
            if volume.get("source"):
                mounts.setdefault(volume["source"], set()).add((name, volume["target"]))
        # Docker's default bridge network: no project network, so no service names.
        mode = service.get("network_mode")
        if mode not in {None, "bridge", "default"} and network_owners[name] == name:
            raise SandboxError(
                f"Native Compose service {name!r} does not support network_mode {mode!r}"
            )
        attached = service.get("networks", {})
        if (
            not attached
            and mode is None
            or set(attached) - set(networks)
            or any(set(options or {}) - {"aliases"} for options in attached.values())
        ):
            raise SandboxError(
                f"Native Compose service {name!r} requires project networks with optional aliases"
            )
        if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9.-]*", service.get("hostname", "x")):
            raise SandboxError(
                f"Native Compose service {name!r} has an invalid hostname"
            )
        for alias in [
            name,
            *([service["container_name"]] if "container_name" in service else []),
            *(
                alias
                for options in attached.values()
                for alias in (options or {}).get("aliases", [])
            ),
        ]:
            if (
                not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", alias)
                or alias in {"localhost", "host.docker.internal"}
                or alias in aliases
                and aliases[alias] != name
            ):
                raise SandboxError(
                    f"Native Compose has an invalid or ambiguous alias: {alias!r}"
                )
            aliases[alias] = name
    # A volume one service mounts at one path is a directory on that service's VM disk.
    for volume, targets in mounts.items():
        names = sorted({name for name, _ in targets})
        if len(names) > 1:
            raise SandboxError(
                f"Native Compose services {', '.join(names)} share volume "
                f"{volume!r}; each service VM has its own disk"
            )
        if len(targets) > 1:
            raise SandboxError(
                f"Native Compose service {names[0]!r} mounts volume {volume!r} at "
                "more than one path"
            )
    # Each mount gets its own copy of bound files, so only read-only copies may overlap.
    for index, (name, target, source, read_only) in enumerate(binds):
        for other, other_target, other_source, other_read_only in binds[index + 1 :]:
            if not (read_only and other_read_only) and (
                source.is_relative_to(other_source)
                or other_source.is_relative_to(source)
            ):
                raise SandboxError(
                    f"Native Compose binds overlapping task files writable at "
                    f"{name}:{target} and {other}:{other_target}"
                )
    # Reject cyclic depends_on graphs so NativeProcesses.start cannot deadlock.
    visiting: set[str] = set()
    visited: set[str] = set()

    def check_deps(svc_name: str) -> None:
        if svc_name in visited:
            return
        if svc_name in visiting:
            raise SandboxError(
                f"Native Compose has a cyclic depends_on involving {svc_name!r}"
            )
        visiting.add(svc_name)
        for dep in config["services"][svc_name].get("depends_on", {}):
            check_deps(dep)
        visiting.remove(svc_name)
        visited.add(svc_name)

    for name in config["services"]:
        check_deps(name)
    return network_owners


# Process-local cache of completed remote Prime VM images: (image_name, tag) -> (ref, size_bytes).
_REMOTE_IMAGE_CACHE: dict[tuple[str, str], tuple[str, int]] = {}
_REMOTE_IMAGE_TAG = "v5"


def _compose_health_to_oci(definition_health: dict | None, base_health: dict) -> dict:
    """Convert Compose JSON healthcheck fields (lowercase) into OCI inspect shape (PascalCase)."""
    if not definition_health:
        return dict(base_health)
    if definition_health.get("disable"):
        return {"Test": ["NONE"]}
    merged = dict(base_health)
    mapping = {
        "test": "Test",
        "interval": "Interval",
        "timeout": "Timeout",
        "start_period": "StartPeriod",
        "start_interval": "StartInterval",
        "retries": "Retries",
    }
    for src, dst in mapping.items():
        if src in definition_health and definition_health[src] is not None:
            merged[dst] = definition_health[src]
    return merged


def _build_native_service(
    name: str,
    definition: dict,
    meta: ImageMeta,
    config: PrimeConfig,
    networks_cfg: dict,
) -> tuple[NativeService, set[str]]:
    """Combine OCI/Dockerfile metadata with Compose overrides into a `NativeService`."""
    user = definition.get("user") or meta.user
    if user == "0":
        user = "root"
    if user and not re.fullmatch(r"[a-z_][a-z0-9_-]*[$]?", user):
        raise SandboxError(
            f"Native Compose service {name!r} requires a named user without a group override"
        )
    if "entrypoint" in definition:
        argv = [*definition["entrypoint"], *(definition.get("command") or [])]
    else:
        argv = [*meta.entrypoint, *definition.get("command", meta.cmd)]
    if not argv:
        raise SandboxError(f"Native Compose service {name!r} has no command")
    health = _compose_health_to_oci(definition.get("healthcheck"), meta.healthcheck)
    if health.get("Test", ["NONE"])[0] not in {"CMD", "CMD-SHELL", "NONE"}:
        raise SandboxError(
            f"Native Compose service {name!r} has an unsupported health check"
        )
    # Bridge-mode services join no project network and keep their internet.
    definition.setdefault("networks", {})
    internal = bool(definition["networks"]) and all(
        networks_cfg[network].get("internal", False)
        for network in definition["networks"]
    )
    if definition.get("cap_add") and user not in {None, "root"}:
        raise SandboxError(f"Native Compose service {name!r} requires root for cap_add")
    limits = definition.get("deploy", {}).get("resources", {}).get("limits", {})
    options = config.model_dump(exclude={"image", "workdir", "cpu", "memory", "disk"})
    options.update(
        image=definition.get("image") or "",
        workdir=definition.get("working_dir") or meta.workdir or "/",
    )
    authored = {
        "cpu": definition.get("cpus", limits.get("cpus")),
        "memory": definition.get("mem_limit", limits.get("memory")),
        "disk": definition.get("storage_opt", {}).get("size"),
    }
    for resource, scale in (("cpu", 1), ("memory", 1024**3), ("disk", 1024**3)):
        default = PrimeConfig.model_fields[resource].default
        size = getattr(config, resource) if name == "main" else default
        if authored[resource] is not None and size == default:
            size = max(float(authored[resource]) / scale, default)
        options[resource] = size
    options["disk"] = max(options["disk"], math.ceil(meta.size_bytes / 1024**3) + 1)
    if internal:
        options.update(allow=[], block=["*"])
    service = NativeService(
        PrimeConfig(**options),
        argv,
        {**meta.env, **(definition.get("environment") or {})},
        health,
        list(meta.shell) or ["/bin/sh", "-c"],
        definition,
        user,
        meta.stop_signal or "SIGTERM",
        internal,
        image_env=dict(meta.env),
    )
    return service, set(meta.exposed_ports) | set(definition.get("expose") or [])


def _apply_localhost_forwards_and_deps(
    services: dict[str, NativeService],
    exposed_by_service: dict[str, set[str]],
    network_owners: dict[str, str],
) -> None:
    for owner in dict.fromkeys(network_owners.values()):
        members = [name for name in services if network_owners[name] == owner]
        if len(members) == 1:
            continue
        ports: dict[int, str] = {}
        for name in members:
            for exposed in exposed_by_service.get(name, ()):
                port, protocol = exposed.split("/")
                if protocol != "tcp" or int(port) in ports:
                    raise SandboxError(
                        "Native Compose localhost groups require unique exposed TCP ports"
                    )
                ports[int(port)] = name
        if not ports:
            raise SandboxError(
                "Native Compose network_mode service requires ports declared by expose or Dockerfile EXPOSE"
            )
        for name in members:
            forwards = {port: peer for port, peer in ports.items() if peer != name}
            if len(forwards) > 64:
                raise SandboxError(
                    f"Native Compose service {name!r} exceeds 64 localhost forwards"
                )
            services[name].localhost_forwards = forwards
    for name, service in services.items():
        for dependency, options in service.definition.get("depends_on", {}).items():
            if options["condition"] == "service_healthy" and (
                services[dependency].health.get("Test", ["NONE"])[0] == "NONE"
            ):
                raise SandboxError(
                    f"Native Compose dependency {name!r} -> {dependency!r} requires a health check"
                )


async def _ensure_prime_image(
    client: AsyncImageClient,
    name: str,
    context_path: Path,
    dockerfile_rel: str,
) -> tuple[str, int]:
    """Return a cached Prime VM `(ref, size_bytes)`, uploading and building on a miss."""
    tag = _REMOTE_IMAGE_TAG
    cache_key = (name, tag)
    if cache_key in _REMOTE_IMAGE_CACHE:
        return _REMOTE_IMAGE_CACHE[cache_key]

    async def lookup() -> list:
        return [
            image
            for image in (await client.list(search=name)).data
            if image.image_name == name
            and image.image_tag == tag
            and image.artifact_type == "VM_SANDBOX"
        ]

    def hit(images: list) -> tuple[str, int] | None:
        for image in images:
            if image.status == "COMPLETED" and image.display_ref:
                entry = (image.display_ref, int(image.size_bytes or 0))
                _REMOTE_IMAGE_CACHE[cache_key] = entry
                return entry
        return None

    async with asyncio.timeout(1800):
        if found := hit(await lookup()):
            return found

    locks = CACHE_DIR / "compose-images"
    locks.mkdir(parents=True, exist_ok=True)
    with (locks / f"{name}-{tag}").open("a") as lock:
        while True:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                await asyncio.sleep(1)
        async with asyncio.timeout(1800):
            while True:
                existing = await lookup()
                if found := hit(existing):
                    return found
                if not any(image.status == "BUILDING" for image in existing):
                    break
                await asyncio.sleep(5)

        build = await client.initiate_build(
            BuildImageRequest(
                image_name=name,
                image_tag=tag,
                dockerfile_path=dockerfile_rel,
                platform="linux/amd64",
                visibility="PRIVATE",
                team_id=client.client.config.team_id,
            )
        )

        def upload() -> None:
            try:
                with context_path.open("rb") as source:
                    response = httpx.put(
                        build.upload_url,
                        content=source,
                        headers={"Content-Type": "application/octet-stream"},
                        timeout=600,
                    )
            except httpx.HTTPError as error:
                raise SandboxError(
                    f"Compose image upload failed: {type(error).__name__}"
                ) from None
            if not response.is_success:
                raise SandboxError(
                    f"Compose image upload failed with HTTP {response.status_code}"
                )

        await run_shielded(asyncio.to_thread(upload))
        await client.start_build(build.build_id)
        async with asyncio.timeout(1800):
            while True:
                status = await client.get_build_status(build.build_id)
                if status["status"] == "COMPLETED":
                    if found := hit(await lookup()):
                        return found
                    # Do not cache a 0-byte size fallback when list() hasn't caught up yet.
                    return (build.full_image_path, 0)
                if status["status"] in {"FAILED", "CANCELLED"}:
                    raise SandboxError(
                        f"Compose VM image {name} build {status['status']}: {status.get('errorMessage', '')}"
                    )
                await asyncio.sleep(5)


_BASH_BOOTSTRAP_LINE = (
    "RUN test -x /bin/bash || "
    "(command -v apk >/dev/null 2>&1 && apk add --no-cache bash) || true"
)


def _dockerfile_with_bash_bootstrap(original: str, meta: ImageMeta) -> str:
    """Append a `/bin/bash` install for minimal Alpine builds if needed."""
    non_root = meta.user not in {None, "root"}
    suffix = "\n".join(
        [
            "",
            *(["USER root"] if non_root else []),
            _BASH_BOOTSTRAP_LINE,
            *([f"USER {meta.user}"] if non_root else []),
            "",
        ]
    )
    return original.rstrip("\n") + suffix


def _service_build_context(
    name: str,
    definition: dict,
    meta: ImageMeta,
    task_dir: Path,
    tmp_dir: Path,
) -> tuple[str, Path, str]:
    """Package a service's Dockerfile context (or FROM wrapper) into a `.tar.gz` and return `(image_name, tar, dockerfile_rel)`."""
    context_tar = tmp_dir / f"{name}.tar.gz"
    if build := definition.get("build"):
        context_dir = Path(build["context"]).resolve()
        dockerfile_path = (
            context_dir / build.get("dockerfile", "Dockerfile")
        ).resolve()
        dockerfile_rel = dockerfile_path.relative_to(context_dir).as_posix()
        # Prime's command API launches /bin/bash, which minimal Alpine builds may omit.
        patched_df = _dockerfile_with_bash_bootstrap(
            dockerfile_path.read_text(encoding="utf-8"), meta
        )
        content_hash = package_build_context(
            context_dir,
            dockerfile_rel,
            task_dir,
            context_tar,
            dockerfile_override=patched_df.encode("utf-8"),
        )
        identity = ["build", dockerfile_rel, content_hash, meta.digest, "linux/amd64"]
    else:
        image_ref = definition["image"]
        base_ref = (
            f"{image_ref.split('@', 1)[0]}@{meta.digest}"
            if meta.digest.startswith("sha256:") and "@" not in image_ref
            else image_ref
        )
        wrapper_dir = tmp_dir / f"{name}-ctx"
        wrapper_dir.mkdir(parents=True, exist_ok=True)
        # Prime's command API launches /bin/bash, which minimal Alpine images omit.
        wrapper_df = _dockerfile_with_bash_bootstrap(f"FROM {base_ref}\n", meta)
        (wrapper_dir / "Dockerfile").write_text(wrapper_df, encoding="utf-8")
        dockerfile_rel = "Dockerfile"
        content_hash = package_build_context(
            wrapper_dir, dockerfile_rel, wrapper_dir, context_tar
        )
        identity = ["image", base_ref, content_hash, "linux/amd64"]
    image_name = (
        "vf-compose-" + hashlib.sha256(json.dumps(identity).encode()).hexdigest()
    )
    return image_name, context_tar, dockerfile_rel


async def prepare_native(
    config: PrimeConfig, spec: ComposeSpec, env: dict[str, str]
) -> dict[str, NativeService]:
    """Resolve Compose, fetch OCI/Dockerfile metadata, and build Prime VM images remotely."""
    if spec.workspace != "main" or config.checkpoint or config.gpu:
        raise SandboxError("Native Compose requires a CPU image workspace named 'main'")
    task_dir = Path(spec.directory).resolve()
    resolved = resolve_compose(
        config, spec, env, task_dir, project_name=f"vf-{uuid.uuid4().hex}"
    )
    network_owners = validate_native(resolved, task_dir)
    names = list(resolved["services"])

    async with httpx.AsyncClient(follow_redirects=True, timeout=60) as http:

        async def resolve_meta(name: str) -> ImageMeta:
            definition = resolved["services"][name]
            if build := definition.get("build"):
                dockerfile = (
                    Path(build["context"]).resolve()
                    / build.get("dockerfile", "Dockerfile")
                ).resolve()
                if not dockerfile.is_file():
                    raise SandboxError(
                        f"Native Compose Dockerfile not found for {name!r}: {dockerfile}"
                    )
                return await resolve_dockerfile_meta(dockerfile, client=http)
            if not (image_ref := definition.get("image")):
                raise SandboxError(
                    f"Native Compose service {name!r} has neither image nor build"
                )
            return await fetch_oci_meta(image_ref, client=http)

        metas = dict(
            zip(names, await asyncio.gather(*(resolve_meta(n) for n in names)))
        )

    for name, meta in metas.items():
        if resolved["services"][name].get("build") and meta.onbuild:
            raise SandboxError(
                f"Native Compose service {name!r} base image has unsupported ONBUILD triggers"
            )

    services: dict[str, NativeService] = {}
    exposed_by_service: dict[str, set[str]] = {}
    bound = 0
    for name in names:
        definition = resolved["services"][name]
        service, exposed = _build_native_service(
            name, definition, metas[name], config, resolved["networks"]
        )
        service.mounts = await asyncio.to_thread(
            _mounts, definition, _BIND_MAX_BYTES - bound
        )
        bound += sum(len(mount.archive or b"") for mount in service.mounts)
        services[name] = service
        exposed_by_service[name] = exposed

    _apply_localhost_forwards_and_deps(services, exposed_by_service, network_owners)

    with tempfile.TemporaryDirectory(prefix="vf-compose-remote-") as tmp:
        tmp_dir = Path(tmp)
        planned = [
            (
                name,
                *(
                    await run_shielded(
                        asyncio.to_thread(
                            _service_build_context,
                            name,
                            resolved["services"][name],
                            metas[name],
                            task_dir,
                            tmp_dir,
                        )
                    )
                ),
            )
            for name in names
        ]
        client = AsyncImageClient()
        try:
            in_flight: dict[str, asyncio.Task[tuple[str, int]]] = {}
            try:
                async with asyncio.TaskGroup() as group:
                    for _, image_name, context_tar, dockerfile_rel in planned:
                        if image_name not in in_flight:
                            in_flight[image_name] = group.create_task(
                                _ensure_prime_image(
                                    client, image_name, context_tar, dockerfile_rel
                                )
                            )
            except ExceptionGroup as failed:
                raise failed.exceptions[0] from failed
            built = {
                name: in_flight[image_name].result()
                for name, image_name, _, _ in planned
            }
        finally:
            await run_shielded(client.client.aclose())

    for name in names:
        ref, prime_size = built[name]
        min_disk = math.ceil(max(prime_size, metas[name].size_bytes) / 1024**3) + 1
        svc = services[name]
        svc.config = svc.config.model_copy(
            update={"image": ref, "disk": max(svc.config.disk, min_disk)}
        )
    return services


def _mounts(definition: dict, budget: int) -> list[NativeMount]:
    """A service's task binds and volumes, in Docker's mount order."""
    volumes = definition.get("volumes", [])
    targets = [PurePosixPath(volume["target"]) for volume in volumes]
    mounts = []
    for target, volume in zip(targets, volumes):
        if volume["type"] == "bind":
            source = Path(volume["source"]).resolve()
            # Nested mounts hide these files on Docker; they never reach the VM.
            hidden = [
                other.relative_to(target)
                for other in targets
                if other != target and other.is_relative_to(target)
            ]
            archive = _archive(source, hidden, budget)
            budget -= len(archive)
            mounts.append(
                NativeMount(
                    str(target),
                    bool(volume.get("read_only")),
                    archive,
                    source.is_file(),
                )
            )
        else:
            # Exporting a stopped container omits newly created volume directories.
            mounts.append(NativeMount(str(target)))
    return sorted(
        mounts, key=lambda mount: (len(PurePosixPath(mount.target).parts), mount.target)
    )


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
    unpack, attach, protect = [f"mkdir -p {_STAGING}"], [], []
    for index, mount in enumerate(mounts):
        source, target = f"{_STAGING}/{index}", shlex.quote(mount.target)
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
        [*unpack, *attach, *protect, f"mount -t tmpfs tmpfs {_STAGING}"]
    )
    result = await runtime.run(["sh", "-c", script], {})
    if result.exit_code:
        raise SandboxError(
            f"Native Compose could not mount task files on {name!r}: {result.stderr}"
        )


@dataclass
class NativeProcesses:
    services: dict[str, NativeService]
    processes: dict[str, RuntimeProcess] = field(default_factory=dict)

    async def start(self, deployment) -> None:
        async def prepare_service(name: str, backend: RuntimeBackend) -> None:
            service = self.services[name]
            runtime = backend.bind().with_user(None).with_env({})
            backend.env = service.env
            backend.user = service.user

            async def configure_network() -> None:
                if service.localhost_forwards:
                    async with leased_client() as client:
                        await client.set_localhost_forwards(
                            backend.info.id,
                            [
                                LocalhostForward(
                                    port=port,
                                    sandbox_id=deployment.target_backends[peer].info.id,
                                )
                                for port, peer in service.localhost_forwards.items()
                            ],
                        )
                if service.internal:
                    # Internal-only services have no internet, including during setup.
                    await backend.prepare_execution([])

            async def configure_vm() -> None:
                peers = {
                    peer: shared
                    for peer, other in self.services.items()
                    if (
                        shared := service.definition["networks"].keys()
                        & other.definition["networks"].keys()
                    )
                }
                hosts = {
                    lan_host(deployment.target_backends[peer]): peer
                    for peer in peers
                    if peer != name
                }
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
                            resolved = {name: "127.0.0.1"}
                            result = await runtime.run(["getent", "hosts", *hosts], {})
                            if result.exit_code:
                                raise SandboxError(
                                    f"Native Compose could not resolve peers on {name!r}: {result.stderr}"
                                )
                            for line in result.stdout.splitlines():
                                address, host, *_ = line.split()
                                resolved[hosts[host]] = str(
                                    ipaddress.ip_address(address)
                                )
                            if resolved.keys() != peers.keys():
                                raise SandboxError(
                                    f"Native Compose could not resolve every peer on {name!r}"
                                )
                            addresses = resolved
                names = []
                for peer, shared in peers.items():
                    definition = self.services[peer].definition
                    aliases = [
                        *(
                            [definition["container_name"]]
                            if "container_name" in definition
                            else []
                        ),
                        *(
                            alias
                            for network in sorted(shared)
                            for alias in (definition["networks"][network] or {}).get(
                                "aliases", []
                            )
                        ),
                    ]
                    names.append(
                        f"{addresses[peer]} {' '.join(dict.fromkeys([peer, *aliases]))}"
                    )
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
                    effective = int(
                        next(
                            line.split()[1]
                            for line in result.stdout.splitlines()
                            if line.startswith("CapEff:")
                        ),
                        16,
                    )
                    cap_names = {cap.upper().removeprefix("CAP_") for cap in requested}
                    # Docker already rejected names it does not know.
                    missing = [
                        cap
                        for bit, cap in enumerate(_CAPABILITIES)
                        if ("ALL" in cap_names or cap in cap_names)
                        and not effective >> bit & 1
                    ]
                    if missing:
                        raise SandboxError(
                            f"Native Compose VM {name!r} lacks {', '.join(missing)}"
                        )

            async with asyncio.TaskGroup() as service_group:
                service_group.create_task(configure_network())
                service_group.create_task(configure_vm())

        try:
            async with asyncio.TaskGroup() as group:
                for name in self.services:
                    group.create_task(
                        prepare_service(name, deployment.target_backends[name])
                    )
        except ExceptionGroup as failed:
            err = failed
            while isinstance(err, ExceptionGroup):
                err = err.exceptions[0]
            raise err
        started = {name: asyncio.Event() for name in self.services}
        healthy = {}
        completed = {
            dependency
            for service in self.services.values()
            for dependency, options in service.definition.get("depends_on", {}).items()
            if options["condition"] == "service_completed_successfully"
        }
        completion_only = completed - {
            dependency
            for service in self.services.values()
            for dependency, options in service.definition.get("depends_on", {}).items()
            if options["condition"] == "service_healthy"
        }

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

        try:
            async with asyncio.TaskGroup() as group:
                for name, service in self.services.items():
                    group.create_task(launch(name, service))
                    healthy[name] = group.create_task(ready(name, service))
        except ExceptionGroup as failed:
            raise failed.exceptions[0]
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
