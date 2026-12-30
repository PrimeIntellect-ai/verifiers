"""Read Compose documents without a Docker daemon or access to host variables."""

import shlex
from collections.abc import Mapping
from copy import deepcopy
from functools import lru_cache

import yaml

from verifiers.v1.utils.env import expand


class _Loader(getattr(yaml, "CSafeLoader", yaml.SafeLoader)):
    def __init__(self, stream):
        super().__init__(stream)
        self._flattened = set()

    def flatten_mapping(self, node):
        # PyYAML recursively flattens merge sources in place. Check each mapping
        # only on its first visit, while it still contains just the authored keys.
        if node in self._flattened:
            return
        self._flattened.add(node)
        keys = set()
        for key, _ in node.value:
            if not isinstance(key, yaml.ScalarNode) or key.value in keys:
                raise ValueError(
                    f"Invalid or duplicate Compose key at line {key.start_mark.line + 1}"
                )
            keys.add(key.value)
        super().flatten_mapping(node)

    # PyYAML's YAML 1.1 resolver turns e.g. NO into False and 1:30 into 90.
    def resolve(self, kind, value, implicit):
        if (
            kind is yaml.ScalarNode
            and implicit[0]
            and (value.lower() in {"yes", "no", "on", "off"} or ":" in value)
        ):
            return self.DEFAULT_SCALAR_TAG
        return super().resolve(kind, value, implicit)


def load_compose(text: str | bytes) -> dict:
    """Read the authored document, leaving interpolation and short forms intact."""
    try:
        doc = yaml.load(text, Loader=_Loader)
    except yaml.YAMLError as exc:
        raise ValueError(f"Invalid Compose YAML: {exc}") from exc
    if not isinstance(doc, dict) or not isinstance(doc.get("services"), dict):
        raise TypeError("Compose requires a services mapping")
    for name, service in doc["services"].items():
        if not isinstance(name, str) or not isinstance(service, dict):
            raise TypeError(f"Invalid Compose service {name!r}")
    return doc


def _environment(values, env: Mapping[str, str]) -> dict[str, str | None]:
    if isinstance(values, list):
        if not all(isinstance(item, str) for item in values):
            raise TypeError("Compose environment and build args lists require strings")
        pairs = (item.partition("=") for item in values)
        values = {key: value if sep else None for key, sep, value in pairs}
    if not isinstance(values, dict):
        raise TypeError("Compose environment and build args must be mappings or lists")
    result = {}
    for key, value in values.items():
        if isinstance(value, (list, dict)):
            raise TypeError(f"Expected a scalar for {key!r}")
        if isinstance(value, bool):
            value = str(value).lower()
        result[key] = env.get(key) if value is None else str(value)
    return result


def build_args(build: dict) -> dict[str, str]:
    """Omit unresolved arguments so Dockerfile defaults apply without host lookups."""
    return {k: v for k, v in build.get("args", {}).items() if v is not None}


def _volume(value: str | dict) -> dict:
    if isinstance(value, dict):
        return value
    source, sep, rest = value.partition(":")
    if not sep:
        return {"type": "volume", "target": source}
    target, _, mode = rest.partition(":")
    kind = "bind" if source.startswith(("/", ".", "~")) else "volume"
    mount: dict = {
        "type": kind,
        "source": source,
        "target": target,
        "read_only": "ro" in mode.split(","),
    }
    for option in mode.split(","):
        if option in {"cached", "delegated", "consistent"}:
            mount["consistency"] = option
        elif option in {"z", "Z"}:
            mount.setdefault("bind", {})["selinux"] = option
        elif option == "nocopy":
            mount["volume"] = {"nocopy": True}
        elif option in {"shared", "rshared", "slave", "rslave", "private", "rprivate"}:
            mount.setdefault("bind", {})["propagation"] = option
        elif option not in {"", "ro", "rw"}:
            raise ValueError(f"Invalid volume option {option!r}")
    return mount


# Many task packages repeat one small template. Cache only authored YAML, never
# the environment or a service dictionary a caller can mutate.
_template = lru_cache(maxsize=8)(load_compose)


def parse_compose(text: str | bytes, *, env: Mapping[str, str] | None = None) -> dict:
    """Interpolate values from an explicit environment and expand service shorthand.

    Other fields pass through. No .env, env_file, include or extends files are read.
    """
    load = _template if len(text) <= 64 * 1024 else load_compose
    return resolve_compose(load(text), env or {})


def resolve_compose(doc: dict, env: Mapping[str, str]) -> dict:
    """Copy and interpolate the authored document in one pass, preserving aliases."""
    seen: dict[int, dict | list] = {}

    def resolve(value):
        if isinstance(value, str):
            return expand(value, env)
        if not isinstance(value, (dict, list)):
            return deepcopy(value)
        if id(value) in seen:
            return seen[id(value)]
        result = seen[id(value)] = value.copy()
        for key in value if isinstance(value, dict) else range(len(value)):
            result[key] = resolve(value[key])
        return result

    doc = resolve(doc)
    for name, original in doc["services"].items():
        service = doc["services"][name] = original.copy()
        if "build" in service:
            build = service["build"]
            if not isinstance(build, (str, dict)):
                raise TypeError(f"Invalid build for Compose service {name!r}")
            build = {"context": build} if isinstance(build, str) else dict(build)
            if "dockerfile" in build and "dockerfile_inline" in build:
                raise ValueError(
                    f"Service {name!r} declares both dockerfile and dockerfile_inline"
                )
            build.setdefault("context", ".")
            if "dockerfile_inline" not in build:
                build.setdefault("dockerfile", "Dockerfile")
            if "args" in build:
                build["args"] = _environment(build["args"], env)
            service["build"] = build
        if "environment" in service:
            service["environment"] = _environment(service["environment"], env)
        for key in ("command", "entrypoint"):
            if isinstance(service.get(key), str):
                service[key] = shlex.split(service[key])
        if isinstance(deps := service.get("depends_on"), list):
            service["depends_on"] = {
                dep: {"condition": "service_started"} for dep in deps
            }
        if isinstance(networks := service.get("networks"), list):
            service["networks"] = {network: {} for network in networks}
        if "volumes" in service:
            if not isinstance(service["volumes"], list):
                raise TypeError(f"volumes for Compose service {name!r} must be a list")
            service["volumes"] = [_volume(v) for v in service["volumes"]]
        if (health := service.get("healthcheck")) and isinstance(
            test := health.get("test"), str
        ):
            service["healthcheck"] = {**health, "test": ["CMD-SHELL", test]}
    return doc
