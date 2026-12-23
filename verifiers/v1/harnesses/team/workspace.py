"""Generalized workspace isolation (`shared` vs `isolated`) for `TeamHarness`.

When `workspace_mode="isolated"`, each peer runs inside its own isolated working directory
provisioned under the runtime's temp directory:

- If the canonical workspace is a clean git repository root with a valid `HEAD` and no
  ignored files omitted by worktrees, each peer gets a detached `git worktree` (preserving
  full `git diff` / `git status` / `git log` inside the peer directory while keeping
  canonical `HEAD` and working tree untouched).
- Otherwise (non-git workspace, subdirectory checkout, dirty repo, or repo with ignored
  setup files), each peer gets an isolated snapshot copy (excluding `.git`) with a
  content+mode SHA-256 base file manifest.

Peers merge their changes back into the canonical workspace through the serialized
`publish_workspace` tool, which enforces base-hash conflict detection (rejecting conflicts
without corrupting the canonical workspace) and optionally validates changes via
`publish_check_cmd` in a disposable staging copy before touching the canonical workspace.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import shlex
import uuid
from collections.abc import Mapping
from pathlib import PurePosixPath
from typing import Any, Literal, cast

from verifiers.v1.runtimes import ProgramResult, Runtime
from verifiers.v1.runtimes.base import Program, RuntimeProcess
from verifiers.v1.utils.logging import get_logger

logger = get_logger(__name__)

# Embedded helper run inside the target runtime (works across Subprocess, Docker, Prime, etc.).
_MANIFEST_SCRIPT = r"""
import hashlib, json, os, stat, sys

root = sys.argv[1]
manifest = {}
for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
    rel_dir = os.path.relpath(dirpath, root)
    kept_dirs = []
    for d in dirnames:
        if d == ".git":
            continue
        full_d = os.path.join(dirpath, d)
        rel_d = d if rel_dir == "." else os.path.join(rel_dir, d)
        rel_d = rel_d.replace(os.sep, "/")
        if os.path.islink(full_d):
            manifest[rel_d] = "symlink:" + os.readlink(full_d)
        else:
            kept_dirs.append(d)
    dirnames[:] = kept_dirs
    for name in filenames:
        if rel_dir == "." and name == ".git":
            continue
        full = os.path.join(dirpath, name)
        rel = name if rel_dir == "." else os.path.join(rel_dir, name)
        rel = rel.replace(os.sep, "/")
        if os.path.islink(full):
            manifest[rel] = "symlink:" + os.readlink(full)
        elif os.path.isfile(full):
            h = hashlib.sha256()
            with open(full, "rb") as f:
                while chunk := f.read(65536):
                    h.update(chunk)
            mode = stat.S_IMODE(os.lstat(full).st_mode)
            manifest[rel] = f"file:{mode:o}:{h.hexdigest()}"
print(json.dumps(manifest))
"""

_COPY_SNAPSHOT_SCRIPT = r"""
import os, shutil, sys

src, dst = sys.argv[1], sys.argv[2]
os.makedirs(dst, exist_ok=True)
for entry in os.listdir(src):
    if entry == ".git":
        continue
    s = os.path.join(src, entry)
    d = os.path.join(dst, entry)
    if os.path.islink(s):
        os.symlink(os.readlink(s), d)
    elif os.path.isdir(s):
        shutil.copytree(s, d, symlinks=True, dirs_exist_ok=True)
    else:
        shutil.copy2(s, d)
"""

_PUBLISH_SCRIPT = r"""
import hashlib, json, os, shutil, stat, subprocess, sys, tempfile

payload_path = sys.argv[1]
with open(payload_path, "r", encoding="utf-8") as f:
    payload = json.load(f)

canonical_dir = payload["canonical_dir"]
peer_dir = payload["peer_dir"]
base_manifest = payload["base_manifest"]
paths_filter = payload.get("paths")
check_cmd = payload.get("publish_check_cmd")
stage_parent = payload.get("stage_parent")

def scan(root):
    out = {}
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        rel_dir = os.path.relpath(dirpath, root)
        kept_dirs = []
        for d in dirnames:
            if d == ".git":
                continue
            full_d = os.path.join(dirpath, d)
            rel_d = d if rel_dir == "." else os.path.join(rel_dir, d)
            rel_d = rel_d.replace(os.sep, "/")
            if os.path.islink(full_d):
                out[rel_d] = "symlink:" + os.readlink(full_d)
            else:
                kept_dirs.append(d)
        dirnames[:] = kept_dirs
        for name in filenames:
            if rel_dir == "." and name == ".git":
                continue
            full = os.path.join(dirpath, name)
            rel = name if rel_dir == "." else os.path.join(rel_dir, name)
            rel = rel.replace(os.sep, "/")
            if os.path.islink(full):
                out[rel] = "symlink:" + os.readlink(full)
            elif os.path.isfile(full):
                h = hashlib.sha256()
                with open(full, "rb") as fh:
                    while chunk := fh.read(65536):
                        h.update(chunk)
                mode = stat.S_IMODE(os.lstat(full).st_mode)
                out[rel] = f"file:{mode:o}:{h.hexdigest()}"
    return out

def match_filter(rel_path, filters):
    if not filters:
        return True
    for flt in filters:
        norm = flt.rstrip("/")
        if norm == "." or rel_path == norm or rel_path.startswith(norm + "/"):
            return True
    return False

def paths_overlap(p1, p2):
    return p1 == p2 or p1.startswith(p2 + "/") or p2.startswith(p1 + "/")

def remove_path(path):
    if os.path.islink(path) or os.path.isfile(path):
        os.unlink(path)
    elif os.path.isdir(path):
        shutil.rmtree(path)

def ensure_parent_dirs(root, rel):
    parts = rel.split("/")[:-1]
    cur = root
    for part in parts:
        cur = os.path.join(cur, part)
        if os.path.islink(cur) or os.path.isfile(cur):
            os.unlink(cur)
        os.makedirs(cur, exist_ok=True)

def copy_entry(src, dst_root, rel):
    dst = os.path.join(dst_root, rel)
    ensure_parent_dirs(dst_root, rel)
    remove_path(dst)
    if os.path.islink(src):
        os.symlink(os.readlink(src), dst)
    else:
        shutil.copy2(src, dst)

def backup_copy(src, dst):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if os.path.islink(src):
        os.symlink(os.readlink(src), dst)
    elif os.path.isdir(src):
        shutil.copytree(src, dst, symlinks=True)
    else:
        shutil.copy2(src, dst)

def apply_changes(target_root, changed, deleted):
    for rel in deleted:
        remove_path(os.path.join(target_root, rel))
    for rel in changed:
        copy_entry(os.path.join(peer_dir, rel), target_root, rel)

def apply_changes_transactional(target_root, changed, deleted, backup_parent):
    backup_dir = tempfile.mkdtemp(prefix=".backup-", dir=backup_parent)
    backed_up = set()
    created_roots = set()
    try:
        candidates = set(changed) | set(deleted)
        for rel in candidates:
            parts = rel.split("/")
            cur_rel = ""
            for idx, part in enumerate(parts):
                cur_rel = part if not cur_rel else f"{cur_rel}/{part}"
                full = os.path.join(target_root, cur_rel)
                is_last = idx == len(parts) - 1
                if not os.path.lexists(full):
                    if rel in changed:
                        created_roots.add(cur_rel)
                    break
                if os.path.islink(full) or not os.path.isdir(full):
                    backed_up.add(cur_rel)
                    break
                if is_last:
                    backed_up.add(cur_rel)
                    break

        def prune_nested(paths):
            ordered = sorted(paths, key=lambda p: (p.count("/"), p))
            kept = []
            for p in ordered:
                if any(p.startswith(k + "/") for k in kept):
                    continue
                kept.append(p)
            return kept

        backed_up_list = prune_nested(backed_up)
        created_list = [
            p
            for p in prune_nested(created_roots)
            if not any(p == b or p.startswith(b + "/") for b in backed_up_list)
        ]

        for rel in backed_up_list:
            backup_copy(
                os.path.join(target_root, rel),
                os.path.join(backup_dir, rel),
            )

        try:
            apply_changes(target_root, changed, deleted)
        except BaseException:
            for rel in created_list:
                remove_path(os.path.join(target_root, rel))
            for rel in backed_up_list:
                dst = os.path.join(target_root, rel)
                remove_path(dst)
                backup_copy(os.path.join(backup_dir, rel), dst)
            raise
    finally:
        shutil.rmtree(backup_dir, ignore_errors=True)

def sanitize_stage_symlinks(stage_root, canon_root):
    canon_abs = os.path.abspath(canon_root)
    canon_real = os.path.realpath(canon_root)
    stage_real = os.path.realpath(stage_root)

    def _inside(path, root):
        return path == root or path.startswith(root + os.sep)

    for dirpath, dirnames, filenames in os.walk(stage_root, followlinks=False):
        entries = list(dirnames) + list(filenames)
        kept_dirs = []
        for d in dirnames:
            if not os.path.islink(os.path.join(dirpath, d)):
                kept_dirs.append(d)
        dirnames[:] = kept_dirs

        for name in entries:
            full = os.path.join(dirpath, name)
            if not os.path.islink(full):
                continue
            target = os.readlink(full)
            if os.path.isabs(target):
                resolved_norm = os.path.normpath(target)
            else:
                resolved_norm = os.path.normpath(os.path.join(dirpath, target))
            resolved_real = os.path.realpath(resolved_norm)
            if _inside(resolved_real, stage_real):
                continue
            rel_in_canon = None
            if _inside(resolved_real, canon_real):
                rel_in_canon = os.path.relpath(resolved_real, canon_real)
            elif _inside(resolved_norm, canon_abs):
                rel_in_canon = os.path.relpath(resolved_norm, canon_abs)
            if rel_in_canon is not None:
                remapped = (
                    stage_real
                    if rel_in_canon == "."
                    else os.path.join(stage_real, rel_in_canon)
                )
                os.unlink(full)
                os.symlink(remapped, full)

peer_manifest = scan(peer_dir)
canonical_manifest = scan(canonical_dir)

peer_changed = []
peer_deleted = []

for rel, ph in peer_manifest.items():
    if not match_filter(rel, paths_filter):
        continue
    if base_manifest.get(rel) != ph:
        peer_changed.append(rel)

for rel in base_manifest:
    if not match_filter(rel, paths_filter):
        continue
    if rel not in peer_manifest:
        peer_deleted.append(rel)

peer_changed.sort()
peer_deleted.sort()

if not peer_changed and not peer_deleted:
    print(json.dumps({
        "ok": True,
        "published": [],
        "deleted": [],
        "no_changes": True,
        "new_base_manifest": base_manifest,
    }))
    sys.exit(0)

canonical_changed = {
    p
    for p in (canonical_manifest.keys() | base_manifest.keys())
    if canonical_manifest.get(p) != base_manifest.get(p)
}

conflicts = set()
for rel in peer_changed:
    base_h = base_manifest.get(rel)
    canon_h = canonical_manifest.get(rel)
    peer_h = peer_manifest[rel]
    if canon_h != base_h and canon_h != peer_h:
        conflicts.add(rel)
    for cp in canonical_changed:
        if cp != rel and paths_overlap(rel, cp):
            conflicts.add(rel)
            conflicts.add(cp)

for rel in peer_deleted:
    base_h = base_manifest.get(rel)
    canon_h = canonical_manifest.get(rel)
    if canon_h is not None and canon_h != base_h:
        conflicts.add(rel)
    for cp in canonical_changed:
        if cp != rel and paths_overlap(rel, cp):
            conflicts.add(rel)
            conflicts.add(cp)

if conflicts:
    print(json.dumps({
        "ok": False,
        "error": "merge conflict",
        "conflicts": sorted(conflicts),
    }))
    sys.exit(0)

# Validate `publish_check_cmd` in a disposable staging copy so failed checks never
# leave side effects or partial writes anywhere in `canonical_dir`.
if check_cmd:
    stage_dir = tempfile.mkdtemp(prefix=".stage-", dir=stage_parent)
    try:
        for entry in os.listdir(canonical_dir):
            s = os.path.join(canonical_dir, entry)
            d = os.path.join(stage_dir, entry)
            if os.path.islink(s):
                os.symlink(os.readlink(s), d)
            elif os.path.isdir(s):
                shutil.copytree(s, d, symlinks=True, dirs_exist_ok=True)
            else:
                shutil.copy2(s, d)
        apply_changes(stage_dir, peer_changed, peer_deleted)
        sanitize_stage_symlinks(stage_dir, canonical_dir)
        proc = subprocess.run(
            ["sh", "-c", check_cmd],
            cwd=stage_dir,
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0:
            print(json.dumps({
                "ok": False,
                "error": "publish_check_cmd failed",
                "exit_code": proc.returncode,
                "stdout": proc.stdout[-4000:],
                "stderr": proc.stderr[-4000:],
            }))
            sys.exit(0)
    finally:
        shutil.rmtree(stage_dir, ignore_errors=True)

apply_changes_transactional(canonical_dir, peer_changed, peer_deleted, stage_parent)

# Update peer base manifest and sync clean non-conflicting canonical updates back into peer_dir.
touched = set(peer_changed) | set(peer_deleted)
new_base = dict(base_manifest)
for rel in peer_changed:
    new_base[rel] = peer_manifest[rel]
for rel in peer_deleted:
    new_base.pop(rel, None)

canonical_after = scan(canonical_dir)
synced = []
ignored_prefixes = ("__pycache__/", ".pytest_cache/")
peer_dirty_paths = {
    p
    for p in (peer_manifest.keys() | base_manifest.keys())
    if peer_manifest.get(p) != base_manifest.get(p)
}
for rel, ch in canonical_after.items():
    if rel in touched:
        continue
    if any(rel.startswith(p) or ("/" + p) in rel for p in ignored_prefixes):
        continue
    peer_dirty = any(paths_overlap(p, rel) for p in peer_dirty_paths)
    if not peer_dirty and ch != base_manifest.get(rel):
        copy_entry(os.path.join(canonical_dir, rel), peer_dir, rel)
        new_base[rel] = ch
        synced.append(rel)

for rel in list(base_manifest):
    if rel in touched:
        continue
    peer_dirty = any(paths_overlap(p, rel) for p in peer_dirty_paths)
    if not peer_dirty and rel not in canonical_after:
        if not any(c.startswith(rel + "/") for c in canonical_after):
            remove_path(os.path.join(peer_dir, rel))
        new_base.pop(rel, None)
        synced.append(rel)

print(json.dumps({
    "ok": True,
    "published": peer_changed,
    "deleted": peer_deleted,
    "synced_from_canonical": sorted(synced),
    "new_base_manifest": new_base,
}))
"""


def _validate_rel_paths(paths: list[str] | None) -> list[str] | None:
    if paths is None:
        return None
    cleaned: list[str] = []
    for raw in paths:
        if not isinstance(raw, str) or not raw.strip():
            raise ValueError("each path in `paths` must be a non-empty relative path")
        norm = raw.strip().replace("\\", "/")
        while norm.startswith("./"):
            norm = norm[2:]
        p = PurePosixPath(norm)
        if p.is_absolute() or ".." in p.parts:
            raise ValueError(
                f"invalid path {raw!r}: must be relative to the workspace root without '..'"
            )
        cleaned.append(str(p))
    return cleaned


class _WorkdirRuntime:
    """`Runtime` proxy that runs commands and resolves relative paths inside `workdir`.

    Works uniformly across every `RuntimeBackend` (`subprocess`, `docker`, `prime`, ...)
    and every inner harness (`bash`, `claude-code`, `codex`, `opencode`, `pi`, `prime-agent`)
    without mutating the shared backend's working directory.
    """

    def __init__(self, base: Runtime, workdir: str) -> None:
        self._base = base
        self._workdir = workdir

    @property
    def backend(self) -> Any:
        return self._base.backend

    @property
    def env(self) -> Mapping[str, str]:
        return self._base.env

    @property
    def user(self) -> str | None:
        return self._base.user

    @property
    def home(self) -> str | None:
        return self._base.home

    @property
    def config(self) -> Any:
        return self._base.config

    @property
    def info(self) -> Any:
        return self._base.info

    @property
    def name(self) -> str:
        return self._base.name

    @property
    def type(self) -> str:
        return self._base.type

    @property
    def is_local(self) -> bool:
        return self._base.is_local

    @property
    def network_restricted(self) -> bool:
        return self._base.network_restricted

    @property
    def published_port(self) -> int | None:
        return self._base.published_port

    def with_env(self, env: Mapping[str, str]) -> _WorkdirRuntime:
        return _WorkdirRuntime(self._base.with_env(env), self._workdir)

    def with_user(self, user: str | None, home: str | None = None) -> _WorkdirRuntime:
        return _WorkdirRuntime(self._base.with_user(user, home), self._workdir)

    def process_env(self, env: dict[str, str]) -> dict[str, str]:
        return self._base.process_env(env)

    def host_url(self, url: str) -> str:
        return self._base.host_url(url)

    def local_service_url(self, port: int) -> str:
        return self._base.local_service_url(port)

    async def set_network(self, network: Any, *, routes: Any = ()) -> None:
        await self._base.set_network(network, routes=routes)

    def _wrap_argv(self, argv: list[str]) -> list[str]:
        return [
            "sh",
            "-c",
            'cd "$1" && shift && exec "$@"',
            "vf-workdir",
            self._workdir,
            *argv,
        ]

    def _resolve_path(self, path: str) -> str:
        if path.startswith("/"):
            return path
        return f"{self._workdir.rstrip('/')}/{path}"

    async def run(
        self, argv: list[str], env: dict[str, str], *, program: Program | None = None
    ) -> ProgramResult:
        return await self._base.run(self._wrap_argv(argv), env, program=program)

    async def attach(
        self, job: dict[str, Any], *, program: Program | None = None
    ) -> ProgramResult:
        return await self._base.attach(job, program=program)

    async def exec(self, argv: list[str], env: dict[str, str]) -> RuntimeProcess:
        return await self._base.exec(self._wrap_argv(argv), env)

    async def run_background(
        self, argv: list[str], env: dict[str, str], log: str
    ) -> None:
        await self._base.run_background(
            self._wrap_argv(argv), env, self._resolve_path(log)
        )

    async def write(self, path: str, data: bytes) -> None:
        await self._base.write(self._resolve_path(path), data)

    async def read(self, path: str, max_bytes: int | None = None) -> bytes:
        return await self._base.read(self._resolve_path(path), max_bytes=max_bytes)

    async def alive(self) -> bool:
        return await self._base.alive()

    def temp_path(
        self,
        *parts: str,
        env: Mapping[str, str] | None = None,
        default: str | None = None,
    ) -> str:
        return self._base.temp_path(*parts, env=env, default=default)

    async def prepare_uv_script(
        self,
        script: str | bytes,
        env: dict[str, str] | None = None,
        *,
        activate: bool = True,
    ) -> list[str]:
        return await self._base.prepare_uv_script(script, env, activate=activate)

    async def run_uv_script(
        self,
        script: str | bytes,
        args: list[str] | None = None,
        env: dict[str, str] | None = None,
    ) -> ProgramResult:
        argv = await self._base.prepare_uv_script(script, env)
        return await self.run([*argv, *(args or [])], env or {})


class TeamWorkspaceManager:
    """Provisions per-peer isolated workspaces and serializes verified publishes to canonical."""

    def __init__(
        self,
        runtime: Runtime,
        trace_id: str,
        *,
        publish_check_cmd: str | None = None,
    ) -> None:
        self.runtime = runtime
        self.trace_id = trace_id
        self.publish_check_cmd = publish_check_cmd
        self.canonical_dir: str = ""
        self.root_dir: str = runtime.temp_path(f"vf-team-{trace_id[:12]}/workspaces")
        self.backend_kind: Literal["git", "snapshot"] = "snapshot"
        self.peer_dirs: dict[str, str] = {}
        self._peer_base_manifests: dict[str, dict[str, str]] = {}
        self._publish_lock = asyncio.Lock()
        self.publishes: int = 0
        self.conflicts: int = 0
        self.check_failures: int = 0
        self._python_bin: str = "python3"

    async def _detect_python(self) -> str:
        res = await self.runtime.run(
            ["sh", "-c", "command -v python3 || command -v python"], {}
        )
        if res.exit_code == 0 and res.stdout.strip():
            return res.stdout.strip().splitlines()[0]
        raise RuntimeError(
            "workspace_mode='isolated' requires python3 or python inside the runtime"
        )

    async def _scan_manifest(self, directory: str) -> dict[str, str]:
        res = await self.runtime.run(
            [self._python_bin, "-c", _MANIFEST_SCRIPT, directory], {}
        )
        if res.exit_code != 0:
            raise RuntimeError(
                f"failed to scan workspace manifest for {directory}: {res.stderr.strip()}"
            )
        return dict(json.loads(res.stdout))

    async def setup(self, peer_ids: list[str]) -> None:
        """Provision one isolated directory per peer (git worktree or snapshot copy)."""
        pwd_res = await self.runtime.run(["pwd", "-P"], {})
        if pwd_res.exit_code != 0 or not pwd_res.stdout.strip():
            raise RuntimeError(
                f"failed to determine canonical workspace path: {pwd_res.stderr.strip()}"
            )
        self.canonical_dir = pwd_res.stdout.strip().splitlines()[-1]
        self._python_bin = await self._detect_python()
        await self.runtime.run(
            ["sh", "-c", f"mkdir -p {shlex.quote(self.root_dir)}"], {}
        )

        # Use git worktrees only when the canonical workspace is the git repo root with
        # a valid HEAD and no modified, untracked, or ignored files (ignored files are not
        # checked out by `git worktree add`, which would otherwise look like deletions).
        git_check = await self.runtime.run(
            [
                "sh",
                "-c",
                (
                    "git rev-parse --is-inside-work-tree >/dev/null 2>&1 "
                    "&& git rev-parse --verify HEAD >/dev/null 2>&1 "
                    '&& test "$(pwd -P)" = "$(git rev-parse --show-toplevel)" '
                    '&& test -z "$(git status --porcelain --ignored)"'
                ),
            ],
            {},
        )
        use_git = git_check.exit_code == 0
        self.backend_kind = "git" if use_git else "snapshot"

        base_manifest = await self._scan_manifest(self.canonical_dir)
        for pid in peer_ids:
            peer_dir = f"{self.root_dir}/{pid}"
            if use_git:
                wt_res = await self.runtime.run(
                    ["git", "worktree", "add", "--detach", peer_dir, "HEAD"], {}
                )
                if wt_res.exit_code != 0:
                    raise RuntimeError(
                        f"failed to create git worktree for {pid}: {wt_res.stderr.strip()}"
                    )
            else:
                cp_res = await self.runtime.run(
                    [
                        self._python_bin,
                        "-c",
                        _COPY_SNAPSHOT_SCRIPT,
                        self.canonical_dir,
                        peer_dir,
                    ],
                    {},
                )
                if cp_res.exit_code != 0:
                    raise RuntimeError(
                        f"failed to snapshot workspace for {pid}: {cp_res.stderr.strip()}"
                    )
            self.peer_dirs[pid] = peer_dir
            self._peer_base_manifests[pid] = dict(base_manifest)

    def wrap_runtime(self, peer_id: str, peer_runtime: Runtime) -> Runtime:
        """Bind `peer_runtime` so all commands and relative paths execute in `peer_id`'s workspace."""
        peer_dir = self.peer_dirs[peer_id]
        env_runtime = peer_runtime.with_env(
            {
                **peer_runtime.env,
                "VF_TEAM_WORKSPACE": peer_dir,
                "VF_TEAM_CANONICAL_WORKSPACE": self.canonical_dir,
            }
        )
        return cast(Runtime, _WorkdirRuntime(env_runtime, peer_dir))

    async def publish(
        self,
        peer_id: str,
        *,
        message: str = "",
        paths: list[str] | None = None,
    ) -> dict[str, Any]:
        """Atomically publish `peer_id`'s isolated workspace changes to canonical workspace."""
        if peer_id not in self.peer_dirs:
            raise ValueError(f"unknown peer workspace {peer_id!r}")
        validated_paths = _validate_rel_paths(paths)

        async with self._publish_lock:
            payload_path = (
                f"{self.root_dir}/.publish-{peer_id}-{uuid.uuid4().hex[:8]}.json"
            )
            payload = {
                "canonical_dir": self.canonical_dir,
                "peer_dir": self.peer_dirs[peer_id],
                "base_manifest": self._peer_base_manifests[peer_id],
                "paths": validated_paths,
                "publish_check_cmd": self.publish_check_cmd,
                "stage_parent": self.root_dir,
            }
            await self.runtime.write(payload_path, json.dumps(payload).encode("utf-8"))
            try:
                res = await self.runtime.run(
                    [self._python_bin, "-c", _PUBLISH_SCRIPT, payload_path], {}
                )
            finally:
                with contextlib.suppress(Exception):
                    await self.runtime.run(["rm", "-f", payload_path], {})

            if res.exit_code != 0:
                raise RuntimeError(
                    f"publish helper failed for {peer_id}: {res.stderr.strip()}"
                )
            outcome: dict[str, Any] = json.loads(res.stdout)

            if not outcome.get("ok"):
                err = outcome.get("error", "")
                if err == "merge conflict":
                    self.conflicts += 1
                    outcome["canonical_workspace"] = self.canonical_dir
                    outcome["hint"] = (
                        "Canonical workspace changed since your base snapshot. To publish "
                        "your non-conflicting files immediately, call publish_workspace with "
                        "`paths=[...]` listing only the files you own; otherwise inspect "
                        "the conflicting files in the canonical workspace or coordinate with "
                        "peers via send_message before retrying."
                    )
                elif err == "publish_check_cmd failed":
                    self.check_failures += 1
                    outcome["rolled_back"] = True
                return outcome

            new_base = outcome.pop("new_base_manifest", None)
            if isinstance(new_base, dict):
                self._peer_base_manifests[peer_id] = new_base
            if not outcome.get("no_changes"):
                self.publishes += 1
            if message:
                outcome["message"] = message
            outcome["backend"] = self.backend_kind
            return outcome

    async def cleanup(self) -> None:
        """Remove git worktrees and peer isolated workspace directories cleanly."""
        if self.backend_kind == "git" and self.peer_dirs:
            for peer_dir in list(self.peer_dirs.values()):
                with contextlib.suppress(Exception):
                    await self.runtime.run(
                        ["git", "worktree", "remove", "--force", peer_dir], {}
                    )
            with contextlib.suppress(Exception):
                await self.runtime.run(["git", "worktree", "prune"], {})
        if self.root_dir:
            with contextlib.suppress(Exception):
                await self.runtime.run(["rm", "-rf", self.root_dir], {})

    def summary(self) -> dict[str, Any]:
        return {
            "workspace_mode": "isolated",
            "workspace_backend": self.backend_kind,
            "workspace_publishes": self.publishes,
            "workspace_conflicts": self.conflicts,
            "workspace_check_failures": self.check_failures,
        }
