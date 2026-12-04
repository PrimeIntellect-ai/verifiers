"""Runtime provider configs and the execution-time network policy they share."""

from collections.abc import Callable
from fnmatch import fnmatchcase
from glob import has_magic
from itertools import product
from pathlib import PurePosixPath
from typing import Annotated, Any, Literal, Self, TypeVar

from pydantic import Field, SerializeAsAny, field_validator, model_validator
from pydantic_config import BaseConfig

from verifiers.v1.configs.deployment import (
    DEFAULT_HARNESS_CPU,
    DEFAULT_HARNESS_MEMORY,
    DOCKER_HARNESS_IMAGE,
    HARNESS_IMAGE,
    HarnessRuntimeConfig,
)
from verifiers.v1.utils.network import (
    network_rule_matches,
    parse_network_rule,
)


class BindMount(BaseConfig):
    """An existing file or directory on the container engine's host."""

    source: str = Field(pattern=r"^/[^\x00]*$")
    """Absolute host path. The runtime never creates or removes the source."""
    read_only: bool = True


Mount = TypeVar("Mount", bound=BaseConfig)


def validate_mounts(mounts: dict[str, Mount]) -> dict[str, Mount]:
    """Normalize disjoint guest mount targets without covering runtime staging."""
    paths: dict[PurePosixPath, Mount] = {}
    for target, mount in mounts.items():
        path = PurePosixPath("/" + target.lstrip("/"))
        if (
            not target.startswith("/")
            or path == PurePosixPath("/")
            or ".." in path.parts
            or "\x00" in target
        ):
            raise ValueError(
                f"mount target {target!r} must be an absolute path below '/' with no '..' or NUL"
            )
        if any(
            path.is_relative_to(other) or other.is_relative_to(path) for other in paths
        ):
            raise ValueError(f"mount target {target!r} overlaps another mount")
        if any(
            path.is_relative_to(reserved) or reserved.is_relative_to(path)
            for reserved in (PurePosixPath("/tmp"), PurePosixPath("/var/tmp"))
        ):
            raise ValueError(
                "/tmp and /var/tmp are reserved for runtime and artifact staging"
            )
        paths[path] = mount
    return {str(path): mount for path, mount in paths.items()}


def intersect_network_hosts(left: str, right: str) -> str:
    """Return the narrower host pattern, rejecting unprovable glob overlaps."""
    for parent, child in ((left, right), (right, left)):
        if parent in ("*", child):
            return child
        # Matching a pattern as text proves containment only for domain suffixes.
        if has_magic(child) and not (
            parent.startswith("*.") and not has_magic(parent[2:])
        ):
            continue
        if fnmatchcase(child, parent):
            return child
    if all(has_magic(host) for host in (left, right)) and any(
        has_magic(host.removeprefix("*.")) for host in (left, right)
    ):
        raise ValueError(f"cannot intersect network hosts {left!r} and {right!r}")
    return ""


class NetworkPolicyConfig(BaseConfig):
    """What a box may reach. A runtime's own rules, a task's (`TaskData.network`) and a
    task's scoring (`ScoringConfig.network`) all use it; a task's policy combines with its
    runtime's rules: allowlists intersect and blocklists merge."""

    allow: list[str] = Field(default_factory=lambda: ["*"])
    """Destinations allowed during execution; `*` is unrestricted and `[]` is
    framework-only."""
    block: list[str] = Field(default_factory=list)
    """Denied destinations; bare domains include subdomains, `*.` excludes the base
    domain, and any `*` makes the policy framework-only."""

    @model_validator(mode="after")
    def validate_network_policy(self) -> Self:
        if not self.allow or "*" in self.block:
            # Empty allowlists and wildcard blocks both mean framework-only access.
            self.allow = []
            self.block = ["*"]
        elif self.allow != ["*"] and self.block:
            raise ValueError(
                "non-empty concrete allow and block egress lists are mutually exclusive"
            )
        return self

    @property
    def network_restricted(self) -> bool:
        return "*" not in self.allow or bool(self.block)

    def permits(self, scheme: str, host: str, port: int) -> bool:
        """Whether the destination is allowed by the configured egress rules."""
        return not any(
            network_rule_matches(rule, scheme, host, port, subdomains=True)
            for rule in self.block
        ) and any(network_rule_matches(rule, scheme, host, port) for rule in self.allow)

    def with_task_network_policy(self, network: "NetworkPolicyConfig") -> Self:
        values = self.model_dump()
        # Intersection must not erase syntax the runtime cannot enforce.
        task = type(self).model_validate(
            {**values, "allow": network.allow, "block": network.block}
        )
        allow, block = task.allow, task.block
        if "*" in allow:
            allow = self.allow
        elif "*" not in self.allow:
            intersection = []
            for left, right in product(allow, self.allow):
                if left == right:
                    intersection.append(left)
                    continue
                a, a_host, a_port = parse_network_rule(left)
                b, b_host, b_port = parse_network_rule(right)
                # Bare paths can be provider-specific CIDRs, not URL paths to discard.
                if any(
                    not url.hostname or (url.path and not url.scheme) for url in (a, b)
                ):
                    raise ValueError(
                        f"cannot intersect network rules {left!r} and {right!r}"
                    )
                if (
                    len({a.scheme, b.scheme} - {""}) > 1
                    or len({a_port, b_port} - {None}) > 1
                ):
                    continue
                host = intersect_network_hosts(a_host, b_host)
                if not host:
                    continue
                scheme = a.scheme or b.scheme
                port = a_port if a_port is not None else b_port
                authority = f"[{host}]" if ":" in host else host
                if port is not None:
                    authority = f"{authority}:{port}"
                intersection.append(f"{scheme}://{authority}" if scheme else authority)
            allow = list(dict.fromkeys(intersection))
        block = list(dict.fromkeys([*block, *self.block]))
        return type(self).model_validate({**values, "allow": allow, "block": block})


class _RuntimeConfigBase(BaseConfig):
    """Shared base for concrete runtime config models."""

    def harness_runtime_config(
        self,
        overrides: HarnessRuntimeConfig,
        *,
        network: NetworkPolicyConfig | None = None,
        default_image: Callable[[str], str] | None = None,
    ) -> Any:
        """Derive the sibling harness runtime config from this workspace config."""
        updates: dict[str, Any] = {}
        if "mounts" in type(self).model_fields:
            updates["mounts"] = {}
        return self.model_copy(update=updates) if updates else self


class SubprocessConfig(_RuntimeConfigBase):
    type: Literal["subprocess"] = "subprocess"


class DockerConfig(NetworkPolicyConfig, _RuntimeConfigBase):
    type: Literal["docker"] = "docker"
    image: str = "python:3.11-slim"
    workdir: str | None = None
    """Working directory override; None uses the task's workdir, the image's WORKDIR, or /app."""
    # TaskData.resources uses these units; non-default runtime config values take precedence.
    cpu: float | None = None
    """Pin the container to this many CPU cores. None = unlimited."""
    memory: float | None = None
    """Hard memory limit in GB. None = unlimited."""
    gpu: str | None = None
    """GPU spec, e.g. "A100" or "2". Docker exposes that many GPUs (needs the nvidia
    container toolkit) and checks requested types with nvidia-smi. None = none."""
    disk: float | None = None
    """Advisory disk request in GB. Docker has no portable per-container size limit, so this is accepted (so a task can declare it without a warning) but not
    enforced."""

    mounts: dict[str, BindMount] = Field(default_factory=dict)
    """Guest paths mapped to host paths, attached before task setup.
    Read-only mounts include submounts and require Docker Engine/CLI >=25.0 and
    Linux >=5.12 on the daemon. Artifact roots must stay outside mounts.
    Mount paths cannot traverse symlinks or be moved. Compose is unsupported."""

    _validate_mounts = field_validator("mounts")(validate_mounts)

    def harness_runtime_config(
        self,
        overrides: HarnessRuntimeConfig,
        *,
        network: NetworkPolicyConfig | None = None,
        default_image: Callable[[str], str] | None = None,
    ) -> "DockerConfig":
        image = (
            overrides.image
            if overrides.image is not None
            else (
                default_image("docker")
                if default_image is not None
                else DOCKER_HARNESS_IMAGE
            )
        )
        return DockerConfig(
            image=image,
            cpu=overrides.cpu if overrides.cpu is not None else DEFAULT_HARNESS_CPU,
            memory=(
                overrides.memory
                if overrides.memory is not None
                else DEFAULT_HARNESS_MEMORY
            ),
            workdir=self.workdir,
            allow=(
                network.allow
                if network is not None
                else (overrides.allow if overrides.allow is not None else ["*"])
            ),
            block=(
                network.block
                if network is not None
                else (overrides.block if overrides.block is not None else [])
            ),
        )


class PrimeVolume(BaseConfig):
    """A named volume, created if missing in the SDK client's personal or team scope."""

    name: str = Field(min_length=1)
    read_only: bool = True


class PrimeConfig(NetworkPolicyConfig, _RuntimeConfigBase):
    type: Literal["prime"] = "prime"
    image: str = "python:3.11-slim"
    """Docker image to run. Any pullable ref works: on the first use of an image, the
    platform auto-builds the VM image that the sandbox needs from it (~10 minutes)
    and caches the result, so later sandboxes on the same ref start in
    seconds."""
    workdir: str | None = None
    """Working directory override; None uses the task's workdir, or /app."""
    region: str | None = None
    """Region to provision in (None = provider-chosen)."""
    labels: list[str] = Field(default_factory=list)
    """Labels attached to the sandbox, extending any process-wide base labels (see ``set_base_sandbox_labels``)."""
    # TaskData.resources uses these units; non-default runtime config values take precedence.
    cpu: float = 1.0
    """CPU cores."""
    memory: float = 2.0
    """Memory in GB."""
    gpu: str | None = None
    """GPU spec, e.g. "A100" or "A100:2" (a bare count = provider-chosen type)."""
    disk: float = 5.0
    """Disk in GB. Unused with ``checkpoint``: a sandbox keeps its checkpoint's disk."""
    checkpoint: str | None = None
    """A DURABLE filesystem checkpoint to start from instead of ``image`` (see the SDK's
    ``checkpoint`` and ``wait_for_checkpoint``)."""
    restore_memory: bool = False
    """With ``checkpoint``: continue the processes of the paused sandbox that the checkpoint
    holds the memory of, instead of booting from its disk."""
    idle_timeout: float | None = 3600
    """Seconds of inactivity before the sandbox self-deletes (None disables)."""
    creates_per_min: int | None = None
    """Pace sandbox creation to this many per minute, enforced run-wide across every
    process of the run (None/<= 0 disables it). (Tunnel creation is limited separately
    — see interception.tunnel.prime.tunnel_limiter.)"""
    snapshots_per_min: int | None = None
    """Pace memory snapshots (a pause and a resume each) to this many per minute,
    run-wide like ``creates_per_min`` (None/<= 0 disables it). An owner that saves
    every running rollout at once (`save_all`) then spreads its pauses out."""

    mounts: dict[str, PrimeVolume] = Field(default_factory=dict)
    """Guest paths mapped to Prime volumes, created if missing before the VM.
    Each VM sees the volume head at creation;
    writes stay private until the SDK's `client.volumes.publish(sandbox_id, name)`
    finishes, before the VM stops. Verifiers never publishes or deletes volumes.
    Artifact roots must stay outside mounts;
    mount paths cannot traverse symlinks or be moved. Compose is unsupported."""

    _validate_mounts = field_validator("mounts")(validate_mounts)

    @model_validator(mode="after")
    def _validate_egress(self) -> Self:
        if not self.network_restricted:
            return self
        if not self.allow:
            return self
        from prime_sandboxes.models import validate_egress_lists

        validate_egress_lists(
            None if self.allow == ["*"] else self.allow,
            self.block or None,
        )
        return self

    def harness_runtime_config(
        self,
        overrides: HarnessRuntimeConfig,
        *,
        network: NetworkPolicyConfig | None = None,
        default_image: Callable[[str], str] | None = None,
    ) -> "PrimeConfig":
        fallback_image = (
            default_image("prime") if default_image is not None else HARNESS_IMAGE
        )
        image = (
            overrides.image
            if overrides.image is not None
            else (HARNESS_IMAGE if overrides.checkpoint else fallback_image)
        )
        explicit = overrides.model_fields_set
        updates: dict[str, Any] = {
            "image": image,
            "workdir": self.workdir,
            "mounts": {},
            "cpu": overrides.cpu if overrides.cpu is not None else DEFAULT_HARNESS_CPU,
            "memory": (
                overrides.memory
                if overrides.memory is not None
                else DEFAULT_HARNESS_MEMORY
            ),
            "region": overrides.region if "region" in explicit else self.region,
            "labels": list(dict.fromkeys([*self.labels, *overrides.labels])),
            "idle_timeout": (
                overrides.idle_timeout
                if "idle_timeout" in explicit
                else self.idle_timeout
            ),
            "creates_per_min": (
                overrides.creates_per_min
                if "creates_per_min" in explicit
                else self.creates_per_min
            ),
            "allow": (
                network.allow
                if network is not None
                else (overrides.allow if overrides.allow is not None else ["*"])
            ),
            "block": (
                network.block
                if network is not None
                else (overrides.block if overrides.block is not None else [])
            ),
        }
        for opt in ("gpu", "disk", "checkpoint", "restore_memory", "snapshots_per_min"):
            val = getattr(overrides, opt)
            if val is not None:
                updates[opt] = val
        return PrimeConfig(**updates)


class CustomRuntimeConfig(_RuntimeConfigBase):
    type: Literal["custom"] = "custom"
    import_path: str
    """Dotted path to a `RuntimeBackend` subclass, e.g. `my_package.runtime.MyBackend`."""

    @model_validator(mode="wrap")
    @classmethod
    def _validate_as_plugin_config(cls, data: Any, handler):
        """Validate the raw config as the backend's own `config_class`."""
        if (
            cls is not CustomRuntimeConfig
            or not isinstance(data, dict)
            or "import_path" not in data
        ):
            return handler(data)
        from verifiers.v1.runtimes.backends.custom import (
            import_backend,
            plugin_config_class,
        )

        config_class = plugin_config_class(import_backend(data["import_path"]))
        if config_class is CustomRuntimeConfig:
            return handler(data)
        return config_class.model_validate(data)


# Serialized by the runtime type, so a custom runtime's typed config keeps its fields.
RuntimeConfig = SerializeAsAny[
    Annotated[
        SubprocessConfig | DockerConfig | PrimeConfig | CustomRuntimeConfig,
        Field(discriminator="type"),
    ]
]
