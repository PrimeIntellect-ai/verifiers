"""Launch the Prime harness session daemon and control it over a private Unix socket."""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import io
import json
import shlex
import tarfile
import time
import uuid
from dataclasses import asdict
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING, Any

from verifiers.v1.errors import RelayError, ToolsetError
from verifiers.v1.utils.logging import clip, get_logger

if TYPE_CHECKING:
    from verifiers.v1.harness import Harness
    from verifiers.v1.runtimes.runtime import Runtime
    from verifiers.v1.session import RolloutSession
    from verifiers.v1.task import Task

logger = get_logger(__name__)

SESSION_ROOT = "/tmp/vf-session"
SESSION_START_SECONDS = 90.0
RELEASE_ATTEMPTS = 5
"""Attempts to end a tool hold, 1 s apart and doubling: about 15 s in all."""
_SESSION_DEPS = (
    "aiohttp>=3.14.1",
    "httpx>=0.27.0",
    "openai>=2.54.0,<3",
    "pydantic>=2.12.3",
    "prime-pydantic-config[toml]>=0.4.3",
    "prime-sandboxes>=0.5.25",
    "loguru>=0.7.0",
    "tomli-w>=1.0.0",
    "numpy>=2.1.0",
    "anthropic>=1.0.0",
    "renderers>=0.2.1.dev17",
)
_SESSION_IMPORT_CHECK = """
from importlib.metadata import version
from importlib.util import find_spec
from packaging.version import Version

assert Version(version("prime-sandboxes")) >= Version("0.5.25")
assert all(find_spec(name) for name in (
    "aiohttp", "anthropic", "httpx", "loguru", "numpy", "openai",
    "prime_sandboxes", "pydantic", "pydantic_config", "renderers", "tomli_w",
))
"""


def _pack_tar_gz(files: dict[str, bytes]) -> tuple[str, bytes]:
    buf = io.BytesIO()
    hasher = hashlib.sha256()
    with tarfile.open(fileobj=buf, mode="w:gz", compresslevel=6) as tf:
        for rel, data in sorted(files.items()):
            hasher.update(rel.encode())
            hasher.update(data)
            info = tarfile.TarInfo(rel)
            info.size = len(data)
            info.mode = 0o644
            tf.addfile(info, io.BytesIO(data))
    return hasher.hexdigest()[:16], buf.getvalue()


@cache
def _verifiers_source_archive() -> tuple[str, bytes]:
    """Pack the local `verifiers/` Python package (~550 KB tar.gz) once per process."""
    import verifiers

    pkg_root = Path(verifiers.__file__).resolve().parent
    files = {
        path.relative_to(pkg_root.parent).as_posix(): path.read_bytes()
        for path in pkg_root.rglob("*")
        if path.is_file()
        and "__pycache__" not in path.parts
        and path.suffix not in {".pyc", ".pyo"}
    }
    return _pack_tar_gz(files)


def _extra_module_archive(classes: tuple[type, ...]) -> tuple[str, bytes] | None:
    """Pack loose non-`verifiers` Python modules (e.g. test fixtures or standalone
    scripts without their own `pyproject.toml`) into a small overlay tarball."""
    import sys

    files: dict[str, bytes] = {}
    for cls in classes:
        mod_name = cls.__module__
        if mod_name in {"builtins", "verifiers"} or mod_name.startswith("verifiers."):
            continue
        mod_file = getattr(sys.modules.get(mod_name), "__file__", None)
        if not mod_file or not (p := Path(mod_file).resolve()).is_file():
            continue
        top_file = getattr(sys.modules.get(mod_name.split(".")[0]), "__file__", None)
        if top_file and Path(top_file).name == "__init__.py":
            pkg_dir = Path(top_file).resolve().parent
            files.update(
                (item.relative_to(pkg_dir.parent).as_posix(), item.read_bytes())
                for item in pkg_dir.rglob("*.py")
                if "__pycache__" not in item.parts
            )
        else:
            files[f"{mod_name.replace('.', '/')}.py"] = p.read_bytes()
    return _pack_tar_gz(files) if files else None


async def _ensure_session_runtime(
    runtime: Runtime,
    *,
    task_cls: type | None,
    fuse_workspace: bool = False,
    harness_cls: type | None = None,
) -> tuple[str, dict[str, str]]:
    """Probe the image and all source markers in one call, uploading only missing overlays."""
    if runtime.type == "subprocess":
        import sys

        return sys.executable, {}

    task_python = None
    if task_cls is not None and not task_cls.__module__.startswith("verifiers."):
        from verifiers.v1.mcp.launch import _package_dir, install_in_runtime
        from verifiers.v1.mcp.server import ServerBase

        # Loose modules have no package metadata. Ship them with the source overlay.
        try:
            packaged = _package_dir(task_cls) != _package_dir(ServerBase)
        except ToolsetError:
            packaged = False
        if packaged:
            task_python = await install_in_runtime(
                task_cls, runtime, label="harness session server"
            )
            # A loose task module can live beside a pyproject but be omitted
            # from its wheel. Keep it on PYTHONPATH without shadowing packages.
            if "." in task_cls.__module__:
                task_cls = None

    overlays = {}
    if task_python is None:
        digest, archive = _verifiers_source_archive()
        overlays[f"/var/tmp/vf-src-{digest}"] = archive
    classes = tuple(cls for cls in (task_cls, harness_cls) if cls is not None)
    if extra := _extra_module_archive(classes):
        digest, archive = extra
        overlays[f"/var/tmp/vf-extra-{digest}"] = archive

    venv = "/var/tmp/vf-session-venv"
    candidates = [task_python] if task_python else ["python3", f"{venv}/bin/python"]
    check = _SESSION_IMPORT_CHECK
    deps = _SESSION_DEPS
    if fuse_workspace:
        check += "assert find_spec('fuse')"
        deps += ("fusepy==3.0.1",)
    markers = "".join(f"test -f {path}/.ready && echo {path}; " for path in overlays)
    probe = await runtime.run(
        [
            "sh",
            "-c",
            (
                f"{markers}for py in {shlex.join(candidates)}; do "
                f'if "$py" -I -c {shlex.quote(check)} 2>/dev/null; '
                'then echo "$py"; break; fi; done'
            ),
        ],
        {},
    )
    ready = set(probe.stdout.splitlines())
    python = next((py for py in candidates if py in ready), None)
    if python is None:
        # Custom images may lack the session dependencies. Keep any installs isolated.
        python = task_python or f"{venv}/bin/python"
        create = (
            ""
            if task_python
            else f"uv venv --system-site-packages --allow-existing {venv} && "
        )
        result = await runtime.run(
            [
                "sh",
                "-c",
                create
                + f"uv pip install --python {shlex.quote(python)} --no-cache {shlex.join(deps)}",
            ],
            {},
        )
        if result.exit_code:
            raise RelayError(
                f"failed to install harness session deps: {clip((result.stderr or result.stdout)[-1000:])}"
            )

    for path, archive in overlays.items():
        if path not in ready:
            await _stage_overlay(runtime, path, archive)
    return python, {"PYTHONPATH": ":".join(overlays)} if overlays else {}


async def _stage_overlay(runtime: Runtime, target_dir: str, archive: bytes) -> None:
    marker = f"{target_dir}/.ready"
    archive_path = f"/tmp/vf-ovl-{uuid.uuid4().hex[:12]}.tar.gz"
    await runtime.write(archive_path, archive)
    extract = await runtime.run(
        [
            "sh",
            "-c",
            (
                f"set -e; mkdir -p {shlex.quote(target_dir)}; "
                f"tar -xzf {shlex.quote(archive_path)} -C {shlex.quote(target_dir)}; "
                f"rm -f {shlex.quote(archive_path)}; touch {shlex.quote(marker)}"
            ),
        ],
        {},
    )
    if extract.exit_code != 0:
        raise RelayError(
            f"failed to stage overlay {target_dir}: {clip(extract.stderr or extract.stdout)}"
        )


# Tiny stdlib helper run inside the harness VM to speak JSON over the Unix control socket.
# Reads the JSON payload from a file when `payload_arg` starts with `@`, avoiding Linux
# `MAX_ARG_STRLEN` (128 KiB) limits on multimodal `/prepare_users` payloads.
_CTL_SCRIPT = r"""
import http.client, os, socket, sys
sock_path, route, arg = sys.argv[1], sys.argv[2], sys.argv[3]
if arg.startswith("@"):
    with open(arg[1:], "rb") as f: data = f.read()
    try: os.unlink(arg[1:])
    except OSError: pass
else:
    data = arg.encode()
class U(http.client.HTTPConnection):
    def connect(self):
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.settimeout(120)
        self.sock.connect(sock_path)
c = U("localhost")
c.request("POST", route, body=data, headers={"Content-Type": "application/json"})
r = c.getresponse()
body = r.read().decode(errors="replace")
if r.status >= 400:
    sys.stderr.write(f"HTTP {r.status}: {body}\n"); sys.exit(1)
sys.stdout.write(body)
"""


def _symbol_ref(cls: type) -> str:
    return f"{cls.__module__}:{cls.__qualname__}"


def _task_needs_packaging(session: RolloutSession) -> bool:
    """Whether the task package must be installed into the harness VM for hooks."""
    return bool(
        session.trace_stops
        or session.request_interceptors
        or session.response_interceptors
        or session.request_stops
        or session.response_stops
    )


class HarnessSessionHandle:
    """Host controller for one `HarnessSessionServer` process inside the harness VM."""

    def __init__(
        self,
        harness_runtime: Runtime,
        trace_id: str,
        *,
        running: dict[str, str] | None = None,
    ) -> None:
        self.runtime = harness_runtime
        self.dir = f"{SESSION_ROOT}/{trace_id}" if running is None else running["dir"]
        self.url = "" if running is None else running["url"]
        self.control_socket = (
            f"{self.dir}/control.sock" if running is None else running["control_socket"]
        )
        self.pid_path = f"{self.dir}/pid"
        self.config_path = f"{self.dir}/boot.json"
        self.log_path = f"{self.dir}/session.log"
        self._python: str = "python3"
        self._started = running is not None
        self.fuse_mounted: bool = bool(
            running.get("fuse_mounted", False) if running is not None else False
        )
        self._connected = asyncio.Event()
        self._configuring = asyncio.Lock()

    @property
    def state(self) -> dict[str, Any]:
        """Plain state persisted on `Checkpoint.session['live']['harness_session']`."""
        return {
            "dir": self.dir,
            "url": self.url,
            "control_socket": self.control_socket,
            "fuse_mounted": self.fuse_mounted,
        }

    async def _run_root(self, argv: list[str], env: dict[str, str]) -> Any:
        """Execute a control command on the harness VM with `working_dir='/'` so
        `sandboxd` never `chdir`s into the FUSE mountpoint on `workdir` while the
        session server is starting, quiescing, or tearing down."""
        from verifiers.v1.runtimes.backends.prime import PrimeBackend

        backend = getattr(self.runtime, "backend", None)
        if isinstance(backend, PrimeBackend):
            return await backend.run(self.runtime, argv, env, working_dir="/")
        return await self.runtime.run(argv, env)

    async def start(
        self,
        *,
        gateway_url: str,
        gateway_token: str,
        box_secret: str,
        workspace: Runtime,
        workspace_auth: dict[str, Any],
        harness: Harness,
        task: Task,
        session: RolloutSession,
        workers: dict[str, tuple[list[str], dict[str, str]]],
        direct_lan: bool = True,
    ) -> str:
        """Install runtime deps if needed, launch the daemon, and return its 127.0.0.1 URL."""
        needs_task_pkg = _task_needs_packaging(session)
        harness_is_custom = not type(harness).__module__.startswith("verifiers.")
        fuse_workspace = self.runtime.type == "prime" and harness.needs_workspace_fs
        self._python, extra_env = await _ensure_session_runtime(
            self.runtime,
            task_cls=type(task) if needs_task_pkg else None,
            fuse_workspace=fuse_workspace,
            harness_cls=type(harness) if harness_is_custom else None,
        )

        boot: dict[str, Any] = {
            "trace_id": session.trace.id,
            "gateway_url": gateway_url.rstrip("/"),
            "gateway_token": gateway_token,
            "box_secret": box_secret,
            "control_socket": self.control_socket,
            "workspace": {
                "sandbox_id": workspace.info.id,
                "workdir": getattr(workspace.info, "workdir", None) or "/app",
                "user": workspace.user,
                "home": workspace.home,
                "env": dict(workspace.env),
                "direct_lan": direct_lan,
            },
            "workspace_auth": workspace_auth,
            "workers": workers,
            "harness_cls": _symbol_ref(type(harness)),
            "harness_config_cls": _symbol_ref(type(harness.config)),
            "harness_config": harness.config.model_dump(mode="json"),
            "harness_supports_tool_interception": bool(
                harness.SUPPORTS_TOOL_INTERCEPTION
            ),
            "codex_version": session.codex_version,
            "task_data": task.data.model_dump(mode="json"),
            "route": {
                "model": session.ctx.model,
                "sampling": session.ctx.sampling.model_dump(exclude_none=True),
            },
            "limits": asdict(session.limits),
            "network_policy": {
                "allow": list(session.network_policy.allow),
                "block": list(session.network_policy.block),
            },
            "state": session.state_adapter.dump_python(
                session.trace.state, mode="json"
            ),
            "fuse_workspace": fuse_workspace,
        }
        if needs_task_pkg:
            boot["task_cls"] = _symbol_ref(type(task))
            boot["task_data_cls"] = _symbol_ref(type(task.data))
            boot["task_config_cls"] = _symbol_ref(type(task.config))
            boot["task_config"] = task.config.model_dump(mode="json")

        ready = f"{self.dir}/port-{uuid.uuid4().hex}"
        q_dir = shlex.quote(self.dir)
        q_cfg = shlex.quote(self.config_path)
        await self.runtime.run(
            ["sh", "-c", f"mkdir -p -m 700 -- {q_dir} && chmod 700 -- {q_dir}"], {}
        )
        await self.runtime.write(self.config_path, json.dumps(boot).encode())
        await self.runtime.run_background(
            [
                "sh",
                "-c",
                (
                    f"chmod 600 -- {q_cfg} && "
                    f"{shlex.quote(self._python)} -m verifiers.v1.interception.harness_session "
                    f"--config {q_cfg} "
                    f"--ready {shlex.quote(ready)} "
                    f"--pid {shlex.quote(self.pid_path)} "
                    f'|| printf "ERR:%s\\n" "$?" > {shlex.quote(ready)}'
                ),
            ],
            extra_env,
            log=self.log_path,
        )
        deadline = time.monotonic() + SESSION_START_SECONDS
        while True:
            wait_s = max(0.2, min(10.0, deadline - time.monotonic()))
            res = await self._run_root(
                [
                    "sh",
                    "-c",
                    (
                        'f="$1"; end="$2"; '
                        "while :; do "
                        '  if [ -s "$f" ]; then cat "$f"; exit 0; fi; '
                        '  [ $(date +%s) -ge "$end" ] && exit 1; '
                        "  sleep 0.05; "
                        "done"
                    ),
                    "sh",
                    ready,
                    str(int(time.time() + wait_s) + 1),
                ],
                {},
            )
            raw_ready = res.stdout.strip()
            if raw_ready.startswith("{"):
                ready_data = json.loads(raw_ready)
                port = int(ready_data["port"])
                self.url = f"http://127.0.0.1:{port}"
                self.fuse_mounted = bool(ready_data.get("fuse_mounted", False))
                self._started = True
                self._connected.set()
                return self.url
            if raw_ready.startswith("ERR:") or time.monotonic() > deadline:
                log = (
                    await self._run_root(["tail", "-n", "60", self.log_path], {})
                ).stdout
                raise RelayError(
                    f"harness session server failed to start ({raw_ready or 'timeout'}): "
                    f"{log.strip()[-1500:]}"
                )

    async def _call(self, route: str, payload: dict[str, Any]) -> dict[str, Any]:
        encoded = json.dumps(payload)
        if len(encoded) > 32768:
            payload_path = f"{self.dir}/ctl-{uuid.uuid4().hex[:12]}.json"
            await self.runtime.write(payload_path, encoded.encode())
            payload_arg = f"@{payload_path}"
        else:
            payload_arg = encoded
        result = await self._run_root(
            [
                self._python if self.runtime.type == "subprocess" else "python3",
                "-I",
                "-c",
                _CTL_SCRIPT,
                self.control_socket,
                route,
                payload_arg,
            ],
            {},
        )
        if result.exit_code != 0:
            raise RelayError(
                f"harness session control {route} failed: "
                f"{clip((result.stderr or result.stdout).strip())}"
            )
        return json.loads(result.stdout) if result.stdout.strip() else {}

    async def configure(
        self,
        *,
        gateway_url: str | None = None,
        gateway_token: str | None = None,
        workspace_auth: dict[str, Any] | None = None,
        allowed_tool_roots: tuple[str, ...] | None = None,
        workers: dict[str, tuple[list[str], dict[str, str]]] | None = None,
        upstreams: dict[str, str] | None = None,
        abort_inflight: bool = False,
    ) -> None:
        async with self._configuring:
            await self._call(
                "/configure",
                {
                    "gateway_url": gateway_url,
                    "gateway_token": gateway_token,
                    "workspace_auth": workspace_auth,
                    "allowed_tool_roots": allowed_tool_roots,
                    "workers": workers,
                    "upstreams": upstreams,
                    "abort_inflight": abort_inflight,
                },
            )
            self._connected.set()

    async def hold_tools(self, timeout: float) -> bool:
        resp = await self._call("/hold_tools", {"timeout": timeout})
        return bool(resp.get("drained", False))

    async def release_tools(self, *, attempts: int = RELEASE_ATTEMPTS) -> None:
        delay = 1.0
        error = ""
        for attempt in range(attempts):
            try:
                await self._call("/release_tools", {})
                return
            except Exception as exc:  # noqa: BLE001 - raised after the last attempt
                error = str(exc) if isinstance(exc, RelayError) else repr(exc)
            if attempt + 1 < attempts:
                await asyncio.sleep(delay)
                delay *= 2
        raise RelayError(f"the tool proxy did not release: {error}")

    async def prepare_users(self, messages: list[Any]) -> dict[str, Any]:
        return await self._call(
            "/prepare_users",
            {"messages": [m.model_dump(mode="json") for m in messages]},
        )

    async def quiesce(self) -> dict[str, Any]:
        return await self._call("/quiesce", {})

    async def resume(self) -> None:
        await self._call("/resume", {})

    async def finalize(self) -> dict[str, Any]:
        return await self._call("/finalize", {})

    async def wait_connected(self) -> None:
        await self._connected.wait()

    async def failure(self) -> RelayError | None:
        """The session daemon's failure if it exited unexpectedly; for a harness that
        died, so the trace names `RelayError` rather than `HarnessError`."""
        if not self._started:
            return None
        pid = shlex.quote(self.pid_path)
        log = shlex.quote(self.log_path)
        check = (
            f'if ! kill -0 "$(cat {pid} 2>/dev/null)" 2>/dev/null; then '
            "echo DEAD; "
            f"tail -n 20 {log} 2>/dev/null; "
            "fi"
        )
        with contextlib.suppress(Exception):
            result = await self._run_root(["sh", "-c", check], {})
            lines = result.stdout.splitlines()
            if lines and lines[0] == "DEAD":
                tail = "\n".join(lines[1:]).strip()
                detail = f": {clip(tail[-500:])}" if tail else ""
                return RelayError(f"the harness session server exited{detail}")
        return None

    async def stop(self, *, abandon: bool = False) -> None:
        self._connected.set()
        if not self._started:
            return
        self._started = False
        if abandon:
            return
        with contextlib.suppress(Exception):
            await self._call("/shutdown", {})
        with contextlib.suppress(Exception):
            await self._run_root(
                [
                    "sh",
                    "-c",
                    f'kill "$(cat {shlex.quote(self.pid_path)})" 2>/dev/null; rm -rf {shlex.quote(self.dir)}',
                ],
                {},
            )


__all__ = ["RELEASE_ATTEMPTS", "HarnessSessionHandle"]
