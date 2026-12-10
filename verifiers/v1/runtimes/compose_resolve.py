"""Resolve the native Prime Compose subset without Docker Compose."""

from __future__ import annotations

import os
import re
import shlex
from pathlib import Path, PurePosixPath
from typing import Any

from pydantic import ByteSize, TypeAdapter

from verifiers.v1.errors import SandboxError
from verifiers.v1.runtimes import PrimeConfig
from verifiers.v1.runtimes.compose import (
    DOCKER_ENV,
    HARBOR_LOG_MOUNTS,
    ComposeSpec,
    _harbor_volume,
)

_DURATION_RE = re.compile(r"(\d+(?:\.\d+)?|\.\d+)(ns|us|µs|μs|ms|s|m|h)")
_DURATION_NS = {
    "ns": 1,
    "us": 1_000,
    "µs": 1_000,
    "μs": 1_000,
    "ms": 1_000_000,
    "s": 1_000_000_000,
    "m": 60_000_000_000,
    "h": 3_600_000_000_000,
}
_SIZE_RE = re.compile(r"^\s*(\d*\.?\d+)\s*([kmgtp]?)(?:i?b)?\s*$", re.IGNORECASE)
_EXPOSE_RE = re.compile(r"^(\d+)(?:-(\d+))?(?:/(tcp|udp))?$", re.IGNORECASE)
_VAR_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_BYTE_SIZE = TypeAdapter(ByteSize)


def parse_bytes(value: Any, *, field: str) -> int:
    if isinstance(value, bool):
        raise SandboxError(f"Native Compose has an invalid {field}: {value!r}")
    if isinstance(value, (int, float)) and value >= 0:
        return int(value)
    match = _SIZE_RE.fullmatch(str(value))
    if not match:
        raise SandboxError(f"Native Compose has an invalid {field}: {value!r}")
    number, unit = match.groups()
    return int(_BYTE_SIZE.validate_python(f"{number}{unit}iB" if unit else number))


def parse_duration_ns(value: Any, *, field: str) -> int:
    if isinstance(value, bool):
        raise SandboxError(f"Native Compose has an invalid {field}: {value!r}")
    if isinstance(value, int) and value >= 0:
        return value
    text = str(value).strip()
    if text.isdigit():
        return int(text)
    pos, total = 0, 0.0
    for match in _DURATION_RE.finditer(text):
        if match.start() != pos:
            break
        total += float(match.group(1)) * _DURATION_NS[match.group(2)]
        pos = match.end()
    if not text or pos != len(text):
        raise SandboxError(f"Native Compose has an invalid {field}: {value!r}")
    return round(total)


def parse_expose_ports(entries: list[str], *, field: str) -> list[str]:
    ports: list[str] = []
    for entry in entries:
        match = _EXPOSE_RE.fullmatch(str(entry).strip())
        if not match:
            raise SandboxError(f"Native Compose has invalid {field}: {entry!r}")
        start, end = int(match.group(1)), int(match.group(2) or match.group(1))
        proto = (match.group(3) or "tcp").lower()
        if start <= 0 or end < start or end > 65535:
            raise SandboxError(f"Native Compose has invalid {field}: {entry!r}")
        ports.extend(f"{p}/{proto}" for p in range(start, end + 1))
    return ports


def _parse_bool(value: Any, *, field: str) -> bool:
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in {"true", "1", "yes"}:
        return True
    if text in {"false", "0", "no", ""}:
        return False
    raise SandboxError(f"Native Compose has an invalid boolean {field}: {value!r}")


def _parse_dotenv(path: Path, lookup: dict[str, str] | None = None) -> dict[str, str]:
    result: dict[str, str] = {}
    env = dict(lookup or {})
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[7:].lstrip()
        key, val = (p.strip() for p in line.split("=", 1))
        if quoted := re.fullmatch(r"(['\"])(.*?)\1(?:\s+#.*)?", val):
            quote, inner = quoted.groups()
            val = inner if quote == "'" else expand_vars(inner, env, compose=True)
        else:
            val = re.split(r"\s+#", val, maxsplit=1)[0].rstrip()
            val = expand_vars(val, env, compose=True)
        result[key] = env[key] = val
    return result


def expand_vars(text: str, mapping: dict[str, str], *, compose: bool = True) -> str:
    """Expand `$VAR` / `${VAR[op rhs]}` for Compose (`$$` escape) or Dockerfile (`\\$` escape)."""
    out: list[str] = []
    i, n = 0, len(text)
    while i < n:
        ch = text[i]
        if not compose and ch == "\\" and i + 1 < n and text[i + 1] in {"$", "\\"}:
            out.append(text[i + 1])
            i += 2
            continue
        if ch != "$" or i + 1 >= n:
            out.append(ch)
            i += 1
            continue
        nxt = text[i + 1]
        if compose and nxt == "$":
            out.append("$")
            i += 2
            continue
        if nxt == "{":
            depth, j = 1, i + 2
            while j < n and depth:
                if compose and text[j : j + 2] == "$$":
                    j += 2
                elif text[j : j + 2] == "${":
                    depth, j = depth + 1, j + 2
                elif text[j] == "}":
                    depth -= 1
                    if depth:
                        j += 1
                else:
                    j += 1
            if depth:
                if compose:
                    raise SandboxError(
                        f"Native Compose has unclosed variable in {text!r}"
                    )
                out.append("$")
                i += 1
                continue
            out.append(_eval_braced(text[i + 2 : j], mapping, compose=compose))
            i = j + 1
            continue
        if match := _VAR_RE.match(text, i + 1):
            out.append(mapping.get(match.group(0), ""))
            i = match.end()
        else:
            out.append("$")
            i += 1
    return "".join(out)


def _eval_braced(expr: str, mapping: dict[str, str], *, compose: bool) -> str:
    match = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)(.*)$", expr, re.DOTALL)
    if not match:
        if compose:
            raise SandboxError(f"Native Compose has invalid interpolation: ${{{expr}}}")
        return ""
    name, rest = match.groups()
    if not rest:
        return mapping.get(name, "")
    ops = (":-", "-", ":?", "?", ":+", "+") if compose else (":-", "-", ":+", "+")
    for op in ops:
        if rest.startswith(op):
            val = mapping.get(name, "")
            ok = (
                (name in mapping and val != "")
                if op.startswith(":")
                else name in mapping
            )
            rhs_raw = rest[len(op) :]
            if op.endswith("-"):
                return val if ok else expand_vars(rhs_raw, mapping, compose=compose)
            if op.endswith("+"):
                return expand_vars(rhs_raw, mapping, compose=compose) if ok else ""
            if ok:
                return val
            raise SandboxError(
                f"Native Compose variable {name!r} is required: "
                f"{expand_vars(rhs_raw, mapping, compose=compose)}"
            )
    raise SandboxError(f"Native Compose has invalid interpolation: ${{{expr}}}")


def _interpolate(obj: Any, mapping: dict[str, str]) -> Any:
    if isinstance(obj, str):
        return expand_vars(obj, mapping, compose=True)
    if isinstance(obj, list):
        return [_interpolate(x, mapping) for x in obj]
    if isinstance(obj, dict):
        return {k: _interpolate(v, mapping) for k, v in obj.items()}
    return obj


def _normalize_env(value: Any, lookup: dict[str, str]) -> dict[str, str | None]:
    if not value:
        return {}
    if isinstance(value, dict):
        return {
            str(k): (
                lookup.get(str(k))
                if v is None
                else ("true" if v else "false")
                if isinstance(v, bool)
                else str(v)
            )
            for k, v in value.items()
        }
    if isinstance(value, list):
        out: dict[str, str | None] = {}
        for item in map(str, value):
            if "=" in item:
                k, v = item.split("=", 1)
                out[k] = v
            else:
                out[item] = lookup.get(item)
        return out
    raise SandboxError(f"Native Compose has invalid environment: {value!r}")


def _load_env_files(
    value: Any, project_dir: Path, task_dir: Path, lookup: dict[str, str]
) -> dict[str, str]:
    merged: dict[str, str] = {}
    for entry in value if isinstance(value, list) else [value]:
        if isinstance(entry, str):
            raw_path, required = entry, True
        elif (
            isinstance(entry, dict)
            and not (set(entry) - {"path", "required", "format"})
            and entry.get("format") is None
        ):
            raw_path, required = (
                str(entry["path"]),
                _parse_bool(entry.get("required", True), field="env_file.required"),
            )
        else:
            raise SandboxError(f"Native Compose has unsupported env_file: {entry!r}")
        resolved = (project_dir / raw_path).resolve()
        if not resolved.is_relative_to(task_dir):
            raise SandboxError("Native Compose env_file must be inside the task")
        if resolved.exists():
            merged.update(_parse_dotenv(resolved, {**lookup, **merged}))
        elif required:
            raise SandboxError(f"Native Compose env_file not found: {raw_path!r}")
    return merged


def _normalize_volume(entry: Any, project_dir: Path) -> dict[str, Any]:
    if isinstance(entry, dict):
        vol = {"type": "volume", **entry}
        if vol["type"] == "bind" and vol.get("source") is not None:
            vol["source"] = str((project_dir / str(vol["source"])).resolve())
        if "read_only" in vol:
            vol["read_only"] = bool(vol["read_only"])
        return vol
    parts = str(entry).split(":") if isinstance(entry, str) else []
    if len(parts) == 1:
        return {"type": "volume", "target": parts[0]}
    if len(parts) not in {2, 3}:
        raise SandboxError(f"Native Compose has invalid volume: {entry!r}")
    source, target = parts[0], parts[1]
    opts = (
        [o.strip() for o in parts[2].split(",") if o.strip()] if len(parts) == 3 else []
    )
    if unknown := [o for o in opts if o not in {"ro", "rw", "z", "Z"}]:
        raise SandboxError(
            f"Native Compose volume {entry!r} has unsupported options: {', '.join(unknown)}"
        )
    if source.startswith((".", "/", "~")) or "/" in source:
        src = Path(os.path.expanduser(source))
        bind = {"create_host_path": True}
        if selinux := next((o for o in opts if o in {"z", "Z"}), None):
            bind["selinux"] = selinux
        vol: dict[str, Any] = {
            "type": "bind",
            "source": str((src if src.is_absolute() else project_dir / src).resolve()),
            "target": target,
            "bind": bind,
        }
    else:
        vol = {"type": "volume", "source": source, "target": target}
    if "ro" in opts:
        vol["read_only"] = True
    return vol


def _normalize_service(
    raw: dict[str, Any],
    *,
    project_dir: Path,
    task_dir: Path,
    interp_env: dict[str, str],
    rollout_env: dict[str, str] | None,
) -> dict[str, Any]:
    svc = {k: v for k, v in raw.items() if v is not None}
    env_files = (
        _load_env_files(svc.pop("env_file"), project_dir, task_dir, interp_env)
        if "env_file" in svc
        else {}
    )
    combined_env: dict[str, str | None] = {
        **env_files,
        **_normalize_env(svc.pop("environment", None), interp_env),
        **(rollout_env or {}),
    }
    if merged_env := {k: v for k, v in combined_env.items() if v is not None}:
        svc["environment"] = merged_env

    if "build" in svc:
        build = (
            {"context": svc["build"]}
            if isinstance(svc["build"], str)
            else dict(svc["build"])
        )
        build["context"] = str((project_dir / str(build.get("context", "."))).resolve())
        build["dockerfile"] = str(build.get("dockerfile") or "Dockerfile")
        if "no_cache" in build:
            build["no_cache"] = _parse_bool(build["no_cache"], field="build.no_cache")
        svc["build"] = build

    for field in ("command", "entrypoint"):
        if field in svc:
            val = svc[field]
            svc[field] = (
                shlex.split(val) if isinstance(val, str) else [str(x) for x in val]
            )

    if "depends_on" in svc:
        deps = svc["depends_on"]
        svc["depends_on"] = (
            {str(d): {"condition": "service_started", "required": True} for d in deps}
            if isinstance(deps, list)
            else {
                str(d): {"condition": "service_started", "required": True, **(o or {})}
                for d, o in deps.items()
            }
        )
    if "volumes" in svc:
        svc["volumes"] = [_normalize_volume(v, project_dir) for v in svc["volumes"]]
    if "expose" in svc:
        exp = svc["expose"]
        svc["expose"] = parse_expose_ports(
            exp if isinstance(exp, list) else [exp], field="expose"
        )
    if "healthcheck" in svc:
        hc = svc["healthcheck"]
        if hc.get("disable") is not None and _parse_bool(
            hc["disable"], field="healthcheck.disable"
        ):
            svc["healthcheck"] = {"test": ["NONE"]}
        else:
            norm: dict[str, Any] = {}
            if "test" in hc:
                t = hc["test"]
                norm["test"] = (
                    ["CMD-SHELL", t] if isinstance(t, str) else [str(x) for x in t]
                )
            for k in ("interval", "timeout", "start_period", "start_interval"):
                if hc.get(k) is not None:
                    norm[k] = parse_duration_ns(hc[k], field=f"healthcheck.{k}")
            if hc.get("retries") is not None:
                norm["retries"] = int(hc["retries"])
            svc["healthcheck"] = norm
    if "deploy" in svc:
        deploy = dict(svc["deploy"])
        if isinstance(deploy.get("resources"), dict):
            res = dict(deploy["resources"])
            if isinstance(res.get("limits"), dict):
                lim = dict(res["limits"])
                if lim.get("cpus") is not None:
                    lim["cpus"] = float(lim["cpus"])
                if lim.get("memory") is not None:
                    lim["memory"] = parse_bytes(
                        lim["memory"], field="deploy.resources.limits.memory"
                    )
                res["limits"] = lim
            deploy["resources"] = res
        svc["deploy"] = deploy

    if "cpus" in svc:
        svc["cpus"] = float(svc["cpus"])
    for key in ("mem_limit", "shm_size"):
        if key in svc:
            svc[key] = parse_bytes(svc[key], field=key)
    if "cap_add" in svc:
        svc["cap_add"] = [str(c) for c in svc["cap_add"]]
    if "working_dir" in svc:
        svc["working_dir"] = str(PurePosixPath(str(svc["working_dir"])))
    for key in ("user", "hostname", "container_name"):
        if key in svc:
            svc[key] = str(svc[key])

    if "networks" in svc:
        nets = svc["networks"]
        svc["networks"] = (
            {str(n): {} for n in nets}
            if isinstance(nets, list)
            else {str(n): dict(o or {}) for n, o in nets.items()}
        )
    if not svc.get("networks") and svc.get("network_mode") is None:
        svc["networks"] = {"default": {}}
    return svc


def resolve_compose(
    config: PrimeConfig,
    spec: ComposeSpec,
    environment: dict[str, str],
    task_dir: Path,
    *,
    project_name: str,
) -> dict[str, Any]:
    """Resolve and normalize a Compose task into `docker compose config --format json` shape."""
    import yaml

    if config.mounts:
        raise ValueError("Runtime mounts are not supported for Compose tasks")
    resolved_task = task_dir.resolve()
    compose_path = (resolved_task / spec.file).resolve()
    if not compose_path.is_relative_to(resolved_task):
        raise SandboxError("Native Compose files must be inside the task")
    if not compose_path.is_file():
        raise SandboxError(f"Compose file not found: {spec.file}")

    project_dir = compose_path.parent
    dotenv = project_dir / ".env"
    if not dotenv.resolve().is_relative_to(resolved_task):
        raise SandboxError("Native Compose .env must be inside the task")

    base_env: dict[str, str] = {
        k: v
        for k, v in environment.items()
        if k not in DOCKER_ENV and not k.startswith(("DOCKER_", "COMPOSE_"))
    }
    base_env.update(
        {
            "MAIN_IMAGE_NAME": project_name,
            "CONTEXT_DIR": str(project_dir),
            "PREBUILT_IMAGE_NAME": config.image,
            "TEST_DIR": "/tests",
            **{f"HOST_{k}_PATH": _harbor_volume(k) for k in HARBOR_LOG_MOUNTS},
            **{f"ENV_{k}_PATH": p for k, p in HARBOR_LOG_MOUNTS.items()},
        }
    )
    if config.cpu is not None:
        base_env["CPUS"] = f"{config.cpu:g}"
    if config.memory is not None:
        base_env["MEMORY"] = f"{round(config.memory * 1024)}M"
    interp_env: dict[str, str] = (
        {**_parse_dotenv(dotenv, base_env), **base_env}
        if dotenv.is_file()
        else dict(base_env)
    )

    raw = yaml.safe_load(compose_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or not isinstance(raw.get("services") or {}, dict):
        raise SandboxError("Compose file must define a services mapping")
    if raw.get("include") or any(
        isinstance(s, dict) and s.get("extends")
        for s in (raw.get("services") or {}).values()
    ):
        raise SandboxError("Native Compose does not support include or extends")

    authored = _interpolate(raw, interp_env)
    for kind in ("volumes", "networks"):
        section = authored.get(kind) or {}
        if isinstance(section, dict) and any(
            isinstance(v, dict) and (v.get("name") or v.get("external"))
            for v in section.values()
        ):
            raise SandboxError(f"Compose {kind} must use project-scoped names")

    authored_services = {
        str(k): dict(v or {}) for k, v in (authored.get("services") or {}).items()
    }
    base_main: dict[str, Any] = {
        "image": config.image,
        "command": [
            "sh",
            "-c",
            "trap 'exit 0' TERM; while :; do sleep 3600 & wait $!; done",
        ],
    }
    if {"image", "build"} & authored_services.get(spec.workspace, {}).keys():
        del base_main["image"]
    elif (
        spec.build_dockerfile
        and not spec.image_override
        and (project_dir / "Dockerfile").is_file()
    ):
        del base_main["image"]
        base_main["build"] = {"context": ".", "dockerfile": "Dockerfile"}

    services: dict[str, dict[str, Any]] = {}
    for name in dict.fromkeys([spec.workspace, *authored_services]):
        raw_svc = (
            {**base_main, **authored_services.get(name, {})}
            if name == spec.workspace
            else authored_services[name]
        )
        svc = _normalize_service(
            raw_svc,
            project_dir=project_dir,
            task_dir=resolved_task,
            interp_env=interp_env,
            rollout_env=environment if name == spec.workspace else None,
        )
        if name == spec.workspace:
            if spec.image_override:
                svc["image"] = config.image
                svc.pop("build", None)
                svc.pop("pull_policy", None)
            if config.workdir is not None:
                svc["working_dir"] = config.workdir
        services[name] = svc

    volumes = {
        _harbor_volume(n): {"name": f"{project_name}_{_harbor_volume(n)}"}
        for n in HARBOR_LOG_MOUNTS
    } | {
        str(k): {"name": f"{project_name}_{k}", **(v or {})}
        for k, v in (authored.get("volumes") or {}).items()
    }
    networks: dict[str, dict[str, Any]] = {}
    for k, v in (authored.get("networks") or {}).items():
        net = {"name": f"{project_name}_{k}", **(v or {})}
        if "internal" in net and net["internal"] is not None:
            net["internal"] = _parse_bool(
                net["internal"], field=f"networks.{k}.internal"
            )
        networks[str(k)] = net
    if "default" not in networks and any(
        "default" in s.get("networks", {}) for s in services.values()
    ):
        networks["default"] = {"name": f"{project_name}_default"}

    return {
        "name": project_name,
        "services": services,
        "networks": networks,
        "volumes": volumes,
        **{
            k: v
            for k, v in authored.items()
            if k not in {"name", "services", "networks", "volumes", "version"}
        },
    }
