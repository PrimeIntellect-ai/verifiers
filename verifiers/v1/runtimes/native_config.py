"""Resolve the supported Compose settings for a Prime deployment."""

import re
from collections import ChainMap
from graphlib import CycleError, TopologicalSorter
from itertools import combinations
from pathlib import Path, PurePosixPath

from pydantic import TypeAdapter

from verifiers.v1.errors import SandboxError
from verifiers.v1.utils.compose import build_args, resolve_compose
from verifiers.v1.utils.env import expand

_BOOL = TypeAdapter(bool)


_SERVICE_FIELDS = {
    "build",
    "image",
    "pull_policy",
    "platform",
    "command",
    "entrypoint",
    "environment",
    "env_file",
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
    # No effect: peers reach any port, and processes run without a terminal.
    "ports",
    "tty",
    "stdin_open",
}
_BUILD_FIELDS = {"context", "dockerfile", "args", "target", "no_cache", "pull"}
_POLICIES = {"build", "always", "missing", "if_not_present", "never"}
_CONDITIONS = {"service_started", "service_healthy", "service_completed_successfully"}
STAGING = PurePosixPath("/.vf-compose")


# Linux capability names in bit order (linux/capability.h).
CAPABILITIES = (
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


def _docker_bytes(value) -> int:
    # Docker's K, KB and KiB all specify powers of 1024.
    size = re.fullmatch(r"(\d*\.?\d+)\s*(?:([kmgtp])(?:i?b)?|b)?", str(value).lower())
    if not size:
        raise SandboxError(f"Invalid Compose size {value!r}")
    power = "bkmgtp".index(size[2] or "b")
    return int(float(size[1]) * 1024**power)


_QUOTED = re.compile(r"""(?:"((?:[^"\\]++|\\.)*)"|'((?:[^'\\]++|\\.)*)')\s*(?:#.*)?""")
# Escape a literal dollar for the subsequent interpolation pass.
_ESCAPES = {
    "n": "\n",
    "r": "\r",
    "t": "\t",
    "a": "\a",
    "b": "\b",
    "f": "\f",
    "v": "\v",
    "\\": "\\",
    '"': '"',
    "$": "$$",
}


def _env_file(
    root: Path, path: Path, env: dict, *, inherited=None, required=True, raw=False
) -> dict:
    path = path.resolve()
    if not path.is_relative_to(root):
        raise SandboxError("Native Compose environment files must be inside the task")
    if not required and not path.exists():
        return {}
    if not path.is_file():
        raise SandboxError(f"Expected regular environment file {path.name!r}")
    values: dict = {}
    # Project and service values win. A file can replace variables from earlier files.
    scope = ChainMap(env, values, inherited or {})
    lines = iter(path.read_text(encoding="utf-8-sig").splitlines())
    for line in lines:
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        entry = line.lstrip().removeprefix("export ")
        name, sep, value = entry.partition("=")
        if not raw and ":" in name:
            name, sep, value = entry.partition(":")
        name = name.strip()
        if not name or any(c.isspace() for c in name):
            raise SandboxError(f"Invalid variable in {path.name!r}")
        if not sep:
            values[name] = env.get(name)
            continue
        if not raw:
            # Compose keeps a leading # as data, even after whitespace following '='.
            value = value.strip()
            if value.startswith(("'", '"')):
                while not (quoted := _QUOTED.fullmatch(value)):
                    if (more := next(lines, None)) is None:
                        raise SandboxError(f"Unclosed quote in {path.name!r}")
                    value += "\n" + more
                if quoted[2] is not None:
                    values[name] = quoted[2].replace("\\'", "'")
                    continue
                value = re.sub(r"\\(.)", lambda m: _ESCAPES.get(m[1], m[0]), quoted[1])
            else:
                value = re.split(r"\s+#", value, 1)[0]
            value = expand(value, scope)
        values[name] = value
    return values


def _options(mapping: dict) -> dict:
    """Ignore extensions in Compose options, preserving user keys in env, args and service names."""
    return {k: v for k, v in mapping.items() if not k.startswith("x-")}


def _validate_service(name: str, service: dict, directory: Path, root: Path) -> None:
    if extra := service.keys() - _SERVICE_FIELDS:
        raise SandboxError(
            f"Unsupported fields for {name!r}: {', '.join(sorted(extra))}"
        )
    if service.get("platform", "linux/amd64") != "linux/amd64":
        raise SandboxError(f"Native Compose service {name!r} requires linux/amd64")
    if service.get("pull_policy", "missing") not in _POLICIES:
        raise SandboxError(f"Unsupported pull policy for Compose service {name!r}")
    if not service.get("image") and not service.get("build"):
        raise SandboxError(f"Compose service {name!r} requires an image or build")
    for key, kind in (("image", str), ("command", list), ("entrypoint", list)):
        if service.get(key) is not None and not isinstance(service[key], kind):
            raise SandboxError(f"Invalid {key} for Compose service {name!r}")
    if build := service.get("build"):
        build = service["build"] = _options(build)
        if build.keys() - _BUILD_FIELDS:
            raise SandboxError(f"Unsupported build options for {name!r}")
        context = (directory / build["context"]).resolve()
        dockerfile = (context / build["dockerfile"]).resolve()
        if not context.is_relative_to(root) or not dockerfile.is_relative_to(root):
            raise SandboxError(f"Build for {name!r} must be inside the task")
        build["context"] = str(context)
        if "args" in build:
            build["args"] = build_args(build)
    if caps := service.get("cap_add"):
        service["cap_add"] = [cap.upper().removeprefix("CAP_") for cap in caps]
        if unknown := set(service["cap_add"]) - {"ALL", *CAPABILITIES}:
            raise SandboxError(f"Unknown Compose capabilities {sorted(unknown)}")
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9.-]*", service.get("hostname", "x")):
        raise SandboxError(f"Invalid Compose hostname for {name!r}")


def _resources(name: str, service: dict) -> None:
    deploy = _options(service.get("deploy", {}))
    resources = _options(deploy.get("resources", {}))
    limits = _options(resources.get("limits", {}))
    if (
        {k for k, v in deploy.items() if v} - {"resources", "replicas"}
        or deploy.get("replicas", 1) != 1
        or {k for k, v in resources.items() if v} - {"limits"}
        or limits.keys() - {"cpus", "memory"}
    ):
        raise SandboxError(f"Unsupported deploy options for {name!r}")
    for key, field in (("cpus", "cpus"), ("memory", "mem_limit")):
        if key in limits:
            service.setdefault(field, limits[key])
    for key in ("mem_limit", "shm_size"):
        if key in service:
            service[key] = _docker_bytes(service[key])
    storage = service.get("storage_opt", {})
    if _options(storage).keys() - {"size"}:
        raise SandboxError(f"Service {name!r} supports only storage_opt.size")
    if "size" in storage:
        storage["size"] = _docker_bytes(storage["size"])
        if not storage["size"]:
            raise SandboxError(f"Service {name!r} needs positive storage_opt.size")


def _volumes(services: dict, volumes: dict, directory: Path, root: Path) -> None:
    """Each mount has a private copy. Only read-only file copies may overlap."""
    if any(v.keys() - {"name"} for v in volumes.values()):
        raise SandboxError("Native Compose supports project volumes without drivers")
    mounted = {}
    binds = []
    for name, service in services.items():
        for mount in service.get("volumes", []):
            target = PurePosixPath(mount["target"])
            if (
                target.anchor != "/"
                or ".." in target.parts
                or target == target.parent
                or target.is_relative_to(STAGING)
            ):
                raise SandboxError(
                    f"Service {name!r} has invalid mount target {target}"
                )
            read_only = mount["read_only"] = _BOOL.validate_python(
                mount.get("read_only", False)
            )
            source = mount.get("source")
            if mount["type"] == "bind":
                path = (directory / source).resolve()
                bind = _options(mount.get("bind", {}))
                options = {k for k, v in bind.items() if v}
                if not path.is_relative_to(root) or options - {
                    "create_host_path",
                    "selinux",
                }:
                    raise SandboxError(f"Service {name!r} can bind only task files")
                if (
                    not _BOOL.validate_python(bind.get("create_host_path", True))
                    and not path.exists()
                ):
                    raise SandboxError(
                        f"Service {name!r} requires existing bind source {source!r}"
                    )
                mount["source"] = str(path)
                binds.append((path, read_only, f"{name}:{target}"))
            elif (
                mount["type"] != "volume"
                or read_only
                or any(_options(mount.get("volume", {})).values())
            ):
                raise SandboxError(
                    f"Service {name!r} supports only task binds and plain volumes"
                )
            elif source:
                if source not in volumes:
                    raise SandboxError(f"Undeclared volume in Compose service {name!r}")
                other, previous = mounted.setdefault(source, (name, target))
                if name != other:
                    raise SandboxError(
                        f"Native Compose services {other}, {name} share volume {source!r}; each VM has its own disk"
                    )
                if target != previous:
                    raise SandboxError(
                        f"Service {name!r} mounts volume {source!r} at more than one path"
                    )
    for (a, ro_a, left), (b, ro_b, right) in combinations(binds, 2):
        if not (ro_a and ro_b) and (a.is_relative_to(b) or b.is_relative_to(a)):
            raise SandboxError(
                f"Native Compose binds overlapping task files writable at {left} and {right}"
            )


def service_aliases(name: str, service: dict, networks) -> list[str]:
    """The same names must be validated and installed on each shared network."""
    names = [name, service.get("container_name", name)]
    for network in sorted(networks):
        options = service["networks"][network] or {}
        names.extend(options.get("aliases", []))
    return list(dict.fromkeys(names))


def _networks(services: dict, networks: dict) -> None:
    """Resolve network owners in startup order so chains inherit the same LANs."""
    for net in networks.values():
        if (
            net.keys() - {"name", "internal", "ipam", "driver"}
            or net.get("ipam")
            or net.get("driver", "bridge") != "bridge"
        ):
            raise SandboxError(
                "Native Compose requires bridge project networks without IPAM"
            )
        net["internal"] = _BOOL.validate_python(net.get("internal", False))

    for name, service in services.items():
        deps = service["depends_on"] = dict(service.get("depends_on", {}))
        mode = service.get("network_mode")
        if mode is None:
            if not service.get("networks"):
                service["networks"] = {"default": {}}
            if "default" in service["networks"]:
                networks.setdefault("default", {})
        elif "networks" in service:
            raise SandboxError(f"{name!r} cannot set both network_mode and networks")
        elif mode.startswith("service:"):
            deps.setdefault(
                mode.removeprefix("service:"), {"condition": "service_started"}
            )
        elif mode not in {"bridge", "default"}:
            raise SandboxError(
                f"Native Compose service {name!r} does not support network_mode {mode!r}"
            )
        else:
            service["networks"] = {}
        for dep, options in deps.items():
            if (
                dep not in services
                or _options(options).keys() - {"condition", "restart", "required"}
                or options.get("condition") not in _CONDITIONS
                or _BOOL.validate_python(options.get("restart", False))
                or not _BOOL.validate_python(options.get("required", True))
            ):
                raise SandboxError(
                    f"Native Compose dependency {name!r} -> {dep!r} is unsupported"
                )

    graph = TopologicalSorter({name: s["depends_on"] for name, s in services.items()})
    try:
        order = list(graph.static_order())
    except CycleError as exc:
        raise SandboxError(f"Cyclic Compose dependencies: {exc.args[1]}") from exc
    aliases = {}
    for name in order:
        service = services[name]
        mode = service.get("network_mode", "")
        if mode.startswith("service:"):
            owner = services[mode.removeprefix("service:")]
            service["networks"] = {network: {} for network in owner["networks"]}
            if owner.get("network_mode", "").startswith("service:"):
                service["network_mode"] = owner["network_mode"]
        attached = service["networks"]
        if attached.keys() - networks.keys() or any(
            _options(v or {}).keys() - {"aliases"} for v in attached.values()
        ):
            raise SandboxError(
                f"Native Compose service {name!r} requires project networks with optional aliases"
            )
        for alias in service_aliases(name, service, attached):
            if (
                not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", alias)
                or alias in {"localhost", "host.docker.internal"}
                or aliases.setdefault(alias, name) != name
            ):
                raise SandboxError(f"Invalid or ambiguous Compose alias {alias!r}")


def _environment(files, root: Path, directory: Path, variables: dict) -> dict:
    inherited = {}
    for entry in files if isinstance(files, list) else [files]:
        opts = {"path": entry} if isinstance(entry, str) else _options(entry)
        fmt = opts.get("format", "")
        if opts.keys() - {"path", "required", "format"} or fmt not in {"", "raw"}:
            raise SandboxError("Unsupported Compose env_file options")
        required = _BOOL.validate_python(opts.get("required", True))
        path = directory / opts["path"]
        inherited.update(
            _env_file(
                root,
                path,
                variables,
                inherited=inherited,
                required=required,
                raw=fmt == "raw",
            )
        )
    return inherited


def resolve_native(
    doc: dict, base: dict, root: Path, variables: dict, environment: dict
) -> dict:
    """Normalize one task before looking up any images."""
    if doc.get("include") or any(s.get("extends") for s in doc["services"].values()):
        raise SandboxError("Native Compose does not support include or extends")
    allowed = {"version", "name", "services", "networks", "volumes"}
    if _options(doc).keys() - allowed:
        raise SandboxError("Native Compose does not support secrets or configs")

    directory = Path(variables["CONTEXT_DIR"])
    variables = (
        _env_file(root, directory / ".env", variables, required=False) | variables
    )
    doc = resolve_compose(doc, variables)
    doc.pop("version", None)
    doc["name"] = variables["MAIN_IMAGE_NAME"]
    for key in ("networks", "volumes"):
        doc[key] = base.get(key, {}) | {
            k: _options(v or {}) for k, v in (doc.get(key) or {}).items()
        }
    services = doc["services"]
    services["main"] = base["services"]["main"] | services.get("main", {})
    for name, service in services.items():
        service = services[name] = _options(service)
        _validate_service(name, service, directory, root)
        _resources(name, service)
        files = service.pop("env_file", [])
        explicit = service.get("environment", {})
        inherited = (
            _environment(files, root, directory, explicit | variables) if files else {}
        )
        service["environment"] = inherited | explicit
    services["main"]["environment"].update(environment)
    _networks(services, doc["networks"])
    _volumes(services, doc["volumes"], directory, root)
    return doc


_DURATION = re.compile(r"(\d+(?:\.\d+)?)(ns|us|µs|ms|s|m|h)")
_NS = {
    "ns": 1,
    "us": 1000,
    "µs": 1000,
    "ms": 10**6,
    "s": 10**9,
    "m": 60 * 10**9,
    "h": 3600 * 10**9,
}


def _duration(text: str) -> int:
    if str(text) == "0":
        return 0
    pos = total = 0
    for match in _DURATION.finditer(str(text)):
        if match.start() != pos:
            break
        pos = match.end()
        total += int(float(match[1]) * _NS[match[2]])
    if not pos or pos != len(str(text)):
        raise SandboxError(f"Invalid health check duration {text!r}")
    return total


def healthcheck(image: dict, check: dict) -> dict:
    """Merge Compose overrides with OCI defaults in Docker's nanosecond units."""
    if _BOOL.validate_python(check.get("disable", False)):
        return {"Test": ["NONE"]}
    health = dict(image.get("Healthcheck") or {})
    for key, value in _options(check).items():
        if key == "test":
            health["Test"] = value
        elif key == "retries":
            if retries := int(value):
                health["Retries"] = retries
        elif key in {"interval", "timeout", "start_period", "start_interval"}:
            if duration := _duration(value):
                health[key.title().replace("_", "")] = duration
        elif key != "disable":
            raise SandboxError(f"Unsupported Compose healthcheck field {key!r}")
    test = health.get("Test", ["NONE"])
    if (
        not isinstance(test, list)
        or not test
        or test[0] not in {"CMD", "CMD-SHELL", "NONE"}
        or (test[0] != "NONE" and len(test) < 2)
    ):
        raise SandboxError("Invalid native Compose health check")
    return health


def exposed_ports(image: dict, service: dict) -> set[int]:
    ports = set()
    for entry in [*(image.get("ExposedPorts") or {}), *service.get("expose", [])]:
        numbers, _, protocol = str(entry).partition("/")
        first, _, last = numbers.partition("-")
        start, end = int(first), int(last or first)
        if protocol not in ("", "tcp") or not 0 < start <= end <= 65535:
            raise SandboxError(
                f"Native Compose localhost groups require TCP ports, got {entry!r}"
            )
        ports.update(range(start, end + 1))
    return ports
