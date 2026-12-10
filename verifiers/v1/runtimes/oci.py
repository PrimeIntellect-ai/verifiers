"""Fetch OCI image metadata over HTTPS, fold Dockerfile directives, and pack build contexts."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
import tarfile
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any

import httpx

from verifiers.v1.errors import SandboxError
from verifiers.v1.runtimes.compose_resolve import (
    expand_vars,
    parse_duration_ns,
    parse_expose_ports,
)

_MANIFEST_LIST_TYPES = {
    "application/vnd.oci.image.index.v1+json",
    "application/vnd.docker.distribution.manifest.list.v2+json",
}
_MANIFEST_ACCEPT = (
    "application/vnd.oci.image.index.v1+json, "
    "application/vnd.docker.distribution.manifest.list.v2+json, "
    "application/vnd.oci.image.manifest.v1+json, "
    "application/vnd.docker.distribution.manifest.v2+json"
)
_DOCKER_HUB_HOSTS = {"docker.io", "index.docker.io", "registry-1.docker.io"}
_CHALLENGE_RE = re.compile(r'([a-zA-Z0-9_-]+)="([^"]*)"')
_FROM_RE = re.compile(
    r"^(?:--platform=\S+\s+)*(\S+)(?:\s+[Aa][Ss]\s+([A-Za-z0-9._-]+))?$"
)
_HEREDOC_RE = re.compile(r"(?:^|\s)<<-?\s*(['\"]?)([A-Za-z_][A-Za-z0-9_]*)\1(?=\s|$)")

_OCI_META_CACHE: dict[tuple[str, str, str], ImageMeta] = {}
_OCI_META_LOCKS: dict[tuple[str, str, str], asyncio.Lock] = {}


@dataclass(frozen=True)
class ImageMeta:
    """Resolved OCI container config metadata for a linux/amd64 image."""

    entrypoint: list[str] = field(default_factory=list)
    cmd: list[str] = field(default_factory=list)
    env: dict[str, str] = field(default_factory=dict)
    workdir: str = "/"
    user: str | None = None
    healthcheck: dict[str, Any] = field(default_factory=dict)
    shell: list[str] = field(default_factory=lambda: ["/bin/sh", "-c"])
    stop_signal: str = "SIGTERM"
    exposed_ports: frozenset[str] = field(default_factory=frozenset)
    size_bytes: int = 0
    digest: str = ""
    onbuild: tuple[str, ...] = ()


def parse_image_ref(reference: str) -> tuple[str, str, str]:
    """Split an OCI image reference into `(registry_host, repository, tag_or_digest)`."""
    ref = reference.strip()
    if not ref:
        raise SandboxError("Empty image reference")
    name_part, _, digest = ref.partition("@")
    first, sep, rest = name_part.partition("/")
    if sep and ("." in first or ":" in first or first == "localhost"):
        host, path = first.lower(), rest
    else:
        host, path = "registry-1.docker.io", name_part
    if host in _DOCKER_HUB_HOSTS:
        host = "registry-1.docker.io"
    repo, tag = (
        path.rsplit(":", 1) if path.rfind(":") > path.rfind("/") else (path, "latest")
    )
    if host == "registry-1.docker.io" and "/" not in repo:
        repo = f"library/{repo}"
    return host, repo, digest or tag


async def _registry_get(
    client: httpx.AsyncClient,
    url: str,
    *,
    host: str,
    auth_cache: dict[str, str],
    headers: dict[str, str] | None = None,
) -> httpx.Response:
    req = dict(headers or {})
    if host in auth_cache:
        req["Authorization"] = auth_cache[host]
    resp = await client.get(url, headers=req)
    if resp.status_code != 401:
        return resp
    challenge = resp.headers.get("www-authenticate", "")
    if not challenge.lower().startswith("bearer "):
        return resp
    params = dict(_CHALLENGE_RE.findall(challenge))
    realm = params.get("realm")
    if not realm:
        return resp
    tok_resp = await client.get(
        realm,
        params={k: v for k, v in params.items() if k in {"service", "scope"} and v},
    )
    token = (
        tok_resp.json().get("token") or tok_resp.json().get("access_token")
        if tok_resp.is_success
        else None
    )
    if not token:
        return resp
    auth_cache[host] = f"Bearer {token}"
    return await client.get(url, headers={**req, "Authorization": auth_cache[host]})


async def fetch_oci_meta(
    image_ref: str, *, client: httpx.AsyncClient | None = None
) -> ImageMeta:
    """Fetch OCI config metadata for `linux/amd64` over HTTPS without downloading layers."""
    if image_ref.strip().lower() == "scratch":
        return ImageMeta()
    key = parse_image_ref(image_ref)
    if key in _OCI_META_CACHE:
        return _OCI_META_CACHE[key]
    async with _OCI_META_LOCKS.setdefault(key, asyncio.Lock()):
        if key in _OCI_META_CACHE:
            return _OCI_META_CACHE[key]
        host, repo, ref = key
        owns = client is None
        http = client or httpx.AsyncClient(follow_redirects=True, timeout=60)
        try:
            auth: dict[str, str] = {}
            resp = await _registry_get(
                http,
                f"https://{host}/v2/{repo}/manifests/{ref}",
                host=host,
                auth_cache=auth,
                headers={"Accept": _MANIFEST_ACCEPT},
            )
            if not resp.is_success:
                raise SandboxError(
                    f"Failed to fetch OCI manifest for {image_ref!r}: HTTP {resp.status_code}"
                )
            manifest = resp.json()
            digest = resp.headers.get("docker-content-digest") or (
                ref if ref.startswith("sha256:") else ""
            )
            mtype = (
                manifest.get("mediaType")
                or resp.headers.get("content-type", "").split(";", 1)[0].strip()
            )
            if mtype in _MANIFEST_LIST_TYPES or "manifests" in manifest:
                amd64 = next(
                    (
                        str(m["digest"])
                        for m in manifest.get("manifests") or []
                        if (m.get("platform") or {}).get("os") == "linux"
                        and (m.get("platform") or {}).get("architecture") == "amd64"
                        and (m.get("annotations") or {}).get(
                            "vnd.docker.reference.type"
                        )
                        != "attestation-manifest"
                    ),
                    None,
                )
                if not amd64:
                    raise SandboxError(
                        f"OCI image {image_ref!r} has no linux/amd64 manifest"
                    )
                resp = await _registry_get(
                    http,
                    f"https://{host}/v2/{repo}/manifests/{amd64}",
                    host=host,
                    auth_cache=auth,
                    headers={"Accept": _MANIFEST_ACCEPT},
                )
                if not resp.is_success:
                    raise SandboxError(
                        f"Failed to fetch linux/amd64 manifest for {image_ref!r}: HTTP {resp.status_code}"
                    )
                manifest = resp.json()
                digest = resp.headers.get("docker-content-digest") or amd64
            cfg_digest = (manifest.get("config") or {}).get("digest")
            if not cfg_digest:
                raise SandboxError(
                    f"OCI manifest for {image_ref!r} has no config descriptor"
                )
            blob = await _registry_get(
                http,
                f"https://{host}/v2/{repo}/blobs/{cfg_digest}",
                host=host,
                auth_cache=auth,
            )
            if not blob.is_success:
                raise SandboxError(
                    f"Failed to fetch OCI config blob for {image_ref!r}: HTTP {blob.status_code}"
                )
            cfg = blob.json().get("config") or {}
            user = cfg.get("User") or None
            meta = ImageMeta(
                entrypoint=list(cfg.get("Entrypoint") or []),
                cmd=list(cfg.get("Cmd") or []),
                env=dict(e.split("=", 1) for e in cfg.get("Env") or [] if "=" in e),
                workdir=cfg.get("WorkingDir") or "/",
                user="root" if user == "0" else user,
                healthcheck=dict(cfg.get("Healthcheck") or {}),
                shell=list(cfg.get("Shell") or ["/bin/sh", "-c"]),
                stop_signal=cfg.get("StopSignal") or "SIGTERM",
                exposed_ports=frozenset(
                    p if "/" in p else f"{p}/tcp"
                    for p in (cfg.get("ExposedPorts") or {})
                ),
                size_bytes=sum(
                    int(layer.get("size") or 0)
                    for layer in manifest.get("layers") or []
                ),
                digest=digest,
                onbuild=tuple(cfg.get("OnBuild") or ()),
            )
            _OCI_META_CACHE[key] = meta
            return meta
        finally:
            if owns:
                await http.aclose()


def _parse_dockerfile_instructions(text: str) -> list[tuple[str, str]]:
    lines, i, out = text.splitlines(), 0, []
    while i < len(lines):
        raw, i = lines[i], i + 1
        if not raw.strip() or raw.strip().startswith("#"):
            continue
        buf = raw
        while buf.rstrip().endswith("\\") and i < len(lines):
            buf = buf.rstrip()[:-1]
            while i < len(lines) and lines[i].lstrip().startswith("#"):
                i += 1
            if i < len(lines):
                buf, i = buf + lines[i], i + 1
        parts = buf.strip().split(None, 1)
        if not parts:
            continue
        kw = parts[0].upper()
        arg = parts[1].strip() if len(parts) > 1 else ""
        if kw in {"RUN", "COPY"}:
            for _, delim in _HEREDOC_RE.findall(arg):
                while i < len(lines) and lines[i].strip() != delim:
                    i += 1
                i = min(i + 1, len(lines))
        out.append((kw, arg))
    return out


def _parse_env_instruction(arg: str, env_vars: dict[str, str]) -> list[tuple[str, str]]:
    ws, eq = re.search(r"\s", arg), arg.find("=")
    if eq == -1 or (ws and ws.start() < eq):
        key, _, val = arg.partition(" ")
        val = val.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in {"'", '"'}:
            inner = val[1:-1]
            return [
                (
                    key,
                    expand_vars(inner, env_vars, compose=False)
                    if val[0] == '"'
                    else inner,
                )
            ]
        return [(key, expand_vars(val, env_vars, compose=False))]
    pairs: list[tuple[str, str]] = []
    i, n = 0, len(arg)
    while i < n:
        while i < n and arg[i].isspace():
            i += 1
        eq = arg.find("=", i)
        if eq == -1:
            break
        key, i = arg[i:eq], eq + 1
        if i < n and arg[i] in {"'", '"'}:
            q, i, buf = arg[i], i + 1, []
            while i < n and arg[i] != q:
                if q == '"' and arg[i] == "\\" and i + 1 < n:
                    buf.extend((arg[i], arg[i + 1]))
                    i += 2
                else:
                    buf.append(arg[i])
                    i += 1
            i += i < n and arg[i] == q
            raw = "".join(buf)
            val = (
                expand_vars(raw.replace('\\"', '"'), env_vars, compose=False)
                if q == '"'
                else raw
            )
        else:
            buf = []
            while i < n and not arg[i].isspace():
                if arg[i] == "\\" and i + 1 < n:
                    buf.append(arg[i + 1])
                    i += 2
                else:
                    buf.append(arg[i])
                    i += 1
            val = expand_vars("".join(buf), env_vars, compose=False)
        pairs.append((key, val))
        env_vars = {**env_vars, key: val}
    return pairs


def _parse_json_list(text: str) -> list[str] | None:
    if not text.startswith("["):
        return None
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return None
    return (
        parsed
        if isinstance(parsed, list) and all(isinstance(x, str) for x in parsed)
        else None
    )


def _parse_healthcheck(arg: str) -> dict[str, Any]:
    rest = arg.strip()
    if rest.upper() == "NONE":
        return {"Test": ["NONE"]}
    hc: dict[str, Any] = {}
    dur_flags = {
        "--interval": "Interval",
        "--timeout": "Timeout",
        "--start-period": "StartPeriod",
        "--start-interval": "StartInterval",
    }
    while rest.startswith("--"):
        token, _, rest = rest.partition(" ")
        rest = rest.lstrip()
        flag, sep, val = token.partition("=")
        if not sep:
            raise SandboxError(f"Unsupported Dockerfile HEALTHCHECK flag: {token!r}")
        if flag in dur_flags:
            hc[dur_flags[flag]] = parse_duration_ns(val, field=f"HEALTHCHECK {flag}")
        elif flag == "--retries":
            hc["Retries"] = int(val)
        else:
            raise SandboxError(f"Unsupported Dockerfile HEALTHCHECK flag: {flag!r}")
    if not rest.upper().startswith("CMD"):
        raise SandboxError(f"Unsupported Dockerfile HEALTHCHECK: {arg!r}")
    cmd_arg = rest[3:].strip()
    exec_form = _parse_json_list(cmd_arg)
    hc["Test"] = (
        ["CMD", *exec_form] if exec_form is not None else ["CMD-SHELL", cmd_arg]
    )
    return hc


async def resolve_dockerfile_meta(
    dockerfile: Path, *, client: httpx.AsyncClient | None = None
) -> ImageMeta:
    """Resolve final-stage OCI metadata for a local Dockerfile without Docker."""
    global_args: dict[str, str] = {}
    stages: list[tuple[str, str | None, list[tuple[str, str]]]] = []
    for kw, arg in _parse_dockerfile_instructions(
        dockerfile.read_text(encoding="utf-8")
    ):
        if not stages and kw == "ARG":
            k, sep, v = arg.partition("=")
            global_args[k.strip()] = (
                v.strip().strip("\"'") if sep else global_args.get(k.strip(), "")
            )
        elif kw == "FROM":
            match = _FROM_RE.match(expand_vars(arg, global_args, compose=False).strip())
            if not match:
                raise SandboxError(f"Could not parse Dockerfile FROM: {arg!r}")
            stages.append(
                (match.group(1), match.group(2).lower() if match.group(2) else None, [])
            )
        elif stages:
            stages[-1][2].append((kw, arg))
    if not stages:
        raise SandboxError(f"Dockerfile {dockerfile} has no FROM instruction")

    by_alias = {alias: idx for idx, (_, alias, _) in enumerate(stages) if alias}
    cur: int | None = len(stages) - 1
    chain, seen, root_base = [], set(), ""
    while cur is not None:
        if cur in seen:
            raise SandboxError("Cyclic FROM stages in Dockerfile")
        seen.add(cur)
        chain.append(cur)
        ref = stages[cur][0]
        if ref.lower() in by_alias and by_alias[ref.lower()] < cur:
            cur = by_alias[ref.lower()]
        else:
            root_base, cur = ref, None
    chain.reverse()

    base = await fetch_oci_meta(root_base, client=client)
    entrypoint, cmd = list(base.entrypoint), list(base.cmd)
    env, workdir, user = dict(base.env), base.workdir or "/", base.user
    healthcheck, shell = dict(base.healthcheck), list(base.shell)
    stop_signal, exposed = base.stop_signal, set(base.exposed_ports)

    stage_args: dict[str, str] = {}
    for idx in chain:
        for kw, arg in stages[idx][2]:
            vars_map = {**env, **stage_args}
            if kw == "ARG":
                k, sep, v = arg.partition("=")
                k = k.strip()
                if sep:
                    stage_args[k] = expand_vars(
                        v.strip().strip("\"'"), vars_map, compose=False
                    )
                elif k in global_args:
                    stage_args[k] = global_args[k]
            elif kw == "ENV":
                for k, v in _parse_env_instruction(arg, vars_map):
                    env[k] = v
            elif kw == "WORKDIR":
                p = expand_vars(arg.strip(), vars_map, compose=False)
                workdir = str(
                    PurePosixPath(p)
                    if p.startswith("/")
                    else PurePosixPath(workdir) / p
                )
            elif kw == "USER":
                u = expand_vars(arg.strip(), vars_map, compose=False)
                user = "root" if u == "0" else (u or None)
            elif kw == "SHELL":
                parsed = _parse_json_list(arg.strip())
                if parsed is None:
                    raise SandboxError(f"Invalid Dockerfile SHELL: {arg!r}")
                shell = parsed
            elif kw == "ENTRYPOINT":
                entrypoint = _parse_json_list(arg.strip()) or [*shell, arg.strip()]
                cmd = []
            elif kw == "CMD":
                cmd = _parse_json_list(arg.strip()) or [*shell, arg.strip()]
            elif kw == "EXPOSE":
                exposed.update(
                    parse_expose_ports(
                        expand_vars(arg, vars_map, compose=False).split(),
                        field="EXPOSE",
                    )
                )
            elif kw == "HEALTHCHECK":
                healthcheck = _parse_healthcheck(arg)
            elif kw == "STOPSIGNAL":
                stop_signal = expand_vars(arg.strip(), vars_map, compose=False)

    return ImageMeta(
        entrypoint=entrypoint,
        cmd=cmd,
        env=env,
        workdir=workdir,
        user=user,
        healthcheck=healthcheck,
        shell=shell,
        stop_signal=stop_signal,
        exposed_ports=frozenset(exposed),
        size_bytes=base.size_bytes,
        digest=base.digest,
        onbuild=base.onbuild,
    )


def _compile_dockerignore_pattern(pat: str) -> re.Pattern[str]:
    """Compile a normalized `.dockerignore` pattern following moby/patternmatcher rules."""
    tokens: list[str] = ["^"]
    i, n = 0, len(pat)
    while i < n:
        if pat[i : i + 3] == "**/":
            tokens.append("(?:.+/)?")
            i += 3
        elif pat[i : i + 3] == "/**":
            tokens.append("(?:/.*)?")
            i += 3
        elif pat[i : i + 2] == "**":
            tokens.append(".*")
            i += 2
        elif pat[i] == "*":
            tokens.append("[^/]*")
            i += 1
        elif pat[i] == "?":
            tokens.append("[^/]")
            i += 1
        elif pat[i] == "[":
            end = pat.find("]", i + 1)
            if end == -1:
                tokens.append(re.escape("["))
                i += 1
            else:
                body = pat[i + 1 : end]
                if body.startswith("!"):
                    body = "^" + body[1:]
                tokens.append(f"[{body}]")
                i = end + 1
        else:
            tokens.append(re.escape(pat[i]))
            i += 1
    tokens.append("$")
    return re.compile("".join(tokens))


def _load_dockerignore(
    context_dir: Path, dockerfile_rel: str
) -> list[tuple[bool, re.Pattern[str]]]:
    specific = context_dir / f"{dockerfile_rel}.dockerignore"
    ignore_file = specific if specific.is_file() else context_dir / ".dockerignore"
    if not ignore_file.is_file():
        return []
    rules: list[tuple[bool, re.Pattern[str]]] = []
    for raw in ignore_file.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        neg = line.startswith("!")
        pat = (line[1:].strip() if neg else line).lstrip("/").rstrip("/")
        if pat:
            rules.append((neg, _compile_dockerignore_pattern(pat)))
    return rules


def _match_dockerignore(
    rel_posix: str, rules: list[tuple[bool, re.Pattern[str]]]
) -> bool:
    ignored, parts = False, PurePosixPath(rel_posix).parts
    prefixes = ["/".join(parts[:i]) for i in range(1, len(parts) + 1)]
    for neg, regex in rules:
        if any(regex.match(prefix) for prefix in prefixes):
            ignored = not neg
    return ignored


def package_build_context(
    context_dir: Path,
    dockerfile_rel: str,
    task_dir: Path,
    output_path: Path,
    *,
    dockerfile_override: bytes | None = None,
) -> str:
    """Create a deterministic `.tar.gz` of `context_dir` and return its content SHA-256."""
    import io

    ctx, task = context_dir.resolve(), task_dir.resolve()
    df_norm = PurePosixPath(dockerfile_rel).as_posix().lstrip("./")
    rules = _load_dockerignore(ctx, df_norm)
    has_neg = any(neg for neg, _ in rules)

    def check_symlink(rel: str, full: Path) -> None:
        if full.is_symlink() and not full.resolve().is_relative_to(task):
            raise SandboxError(
                f"Native Compose build context symlink escapes task: {rel!r}"
            )

    entries: list[tuple[str, Path]] = []
    for root, dirs, files in os.walk(ctx, followlinks=False):
        root_p = Path(root)
        dirs.sort()
        files.sort()
        kept: list[str] = []
        for d in dirs:
            full = root_p / d
            rel = full.relative_to(ctx).as_posix()
            is_df_parent = df_norm.startswith(rel + "/")
            ignored = not is_df_parent and _match_dockerignore(rel, rules)
            if ignored and not has_neg:
                continue
            check_symlink(rel, full)
            if not ignored:
                entries.append((rel, full))
            if not full.is_symlink():
                kept.append(d)
        dirs[:] = kept
        for f in files:
            full = root_p / f
            rel = full.relative_to(ctx).as_posix()
            if rel != df_norm and _match_dockerignore(rel, rules):
                continue
            check_symlink(rel, full)
            entries.append((rel, full))

    entries.sort(key=lambda item: item[0])
    hasher = hashlib.sha256()
    with (
        output_path.open("wb") as raw_out,
        tarfile.open(fileobj=raw_out, mode="w:gz", compresslevel=6) as tar,
    ):
        for rel, full in entries:
            if dockerfile_override is not None and rel == df_norm:
                info = tarfile.TarInfo(rel)
                info.size = len(dockerfile_override)
                info.mode = 0o644
                hasher.update(
                    f"{info.name}\0{info.type!r}\0{info.mode:o}\0{info.size}\0{info.linkname}\n".encode()
                )
                hasher.update(dockerfile_override)
                tar.addfile(info, io.BytesIO(dockerfile_override))
                continue
            info = tar.gettarinfo(full, arcname=rel)
            info.uid = info.gid = info.mtime = 0
            info.uname = info.gname = ""
            hasher.update(
                f"{info.name}\0{info.type!r}\0{info.mode:o}\0{info.size}\0{info.linkname}\n".encode()
            )
            if info.isreg():
                with full.open("rb") as src:

                    class _HashReader:
                        def read(self, size: int = -1) -> bytes:
                            chunk = src.read(size)
                            if chunk:
                                hasher.update(chunk)
                            return chunk

                    tar.addfile(info, _HashReader())
            else:
                tar.addfile(info)
    return hasher.hexdigest()
