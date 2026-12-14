"""Launch the Prime harness session daemon and control it over a private Unix socket."""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import io
import json
import shlex
import tarfile
import uuid
from dataclasses import asdict
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING, Any

from verifiers.v1.errors import RelayError, ToolsetError
from verifiers.v1.runtimes.runtime import post_control, run_control, start_control
from verifiers.v1.runtimes.worker_install import workspace_python
from verifiers.v1.utils.logging import clip, get_logger

if TYPE_CHECKING:
    from verifiers.v1.harness import Harness
    from verifiers.v1.runtimes.runtime import Runtime
    from verifiers.v1.session import RolloutSession
    from verifiers.v1.task import Task

logger = get_logger(__name__)

SESSION_ROOT = "/tmp/vf-session"
RELEASE_ATTEMPTS = 5
"""Attempts to end a tool hold, 1 s apart and doubling: about 15 s in all."""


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
    session_dir: str,
    *,
    task_cls: type | None,
    harness_cls: type | None = None,
) -> tuple[str, dict[str, str]]:
    """Stage code overlays on top of the dependencies shipped in the harness image."""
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

    markers = "".join(f"test -f {path}/.ready && echo {path}; " for path in overlays)
    directory = shlex.quote(session_dir)
    probe = await runtime.run(
        [
            "sh",
            "-c",
            (
                f"mkdir -p -m 700 -- {directory} && chmod 700 -- {directory} || exit 1; "
                f"{markers}:"
            ),
        ],
        {},
    )
    if probe.exit_code:
        raise RelayError("failed to prepare private harness session directory")
    ready = set(probe.stdout.splitlines())
    for path, archive in overlays.items():
        if path not in ready:
            await _stage_overlay(runtime, path, archive)
    env = {"PYTHONPATH": ":".join(overlays)} if overlays else {}
    return task_python or "python3", env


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
        self._started = running is not None
        self._connected = asyncio.Event()
        self._configuring = asyncio.Lock()

    @property
    def state(self) -> dict[str, Any]:
        """Plain state persisted on `Checkpoint.session['live']['harness_session']`."""
        return {
            "dir": self.dir,
            "url": self.url,
            "control_socket": self.control_socket,
        }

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
    ) -> str:
        """Launch the daemon in the prepared image and return its loopback URL."""
        needs_task_pkg = _task_needs_packaging(session)
        harness_is_custom = not type(harness).__module__.startswith("verifiers.")
        python, extra_env = await _ensure_session_runtime(
            self.runtime,
            self.dir,
            task_cls=type(task) if needs_task_pkg else None,
            harness_cls=type(harness) if harness_is_custom else None,
        )

        boot: dict[str, Any] = {
            "trace_id": session.trace.id,
            "gateway_url": gateway_url.rstrip("/"),
            "gateway_token": gateway_token,
            "box_secret": box_secret,
            "control_socket": self.control_socket,
            "workspace": {
                "workdir": getattr(workspace.info, "workdir", None) or "/app",
                "fs_python": await workspace_python(workspace)
                if harness.needs_workspace_fs
                else None,
                "user": workspace.user,
                "home": workspace.home,
                "env": dict(workspace.env),
                # Borrowed workspaces can't join a freshly provisioned harness LAN.
                "direct_lan": getattr(self.runtime.backend, "lan", None) is not None,
            },
            "workspace_auth": workspace_auth,
            "workers": workers,
            "harness_cls": _symbol_ref(type(harness)),
            "harness_config_cls": _symbol_ref(type(harness.config)),
            "harness_config": harness.config.model_dump(mode="json"),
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
        }
        if needs_task_pkg:
            boot["task_cls"] = _symbol_ref(type(task))
            boot["task_data_cls"] = _symbol_ref(type(task.data))
            boot["task_config_cls"] = _symbol_ref(type(task.config))
            boot["task_config"] = task.config.model_dump(mode="json")

        ready = f"{self.dir}/port"
        await self.runtime.write(self.config_path, json.dumps(boot).encode())
        try:
            port = await start_control(
                self.runtime,
                [
                    python,
                    "-P",
                    "-m",
                    "verifiers.v1.interception.harness_session",
                    "--config",
                    self.config_path,
                    "--ready",
                    ready,
                    "--pid",
                    self.pid_path,
                ],
                extra_env,
                log=self.log_path,
                ready=ready,
            )
        except RuntimeError as error:
            raise RelayError(str(error)) from error
        if not port.isdecimal():
            raise RelayError(f"harness session server returned invalid port {port!r}")
        self.url = f"http://127.0.0.1:{port}"
        self._started = True
        self._connected.set()
        return self.url

    async def _call(self, route: str, payload: dict[str, Any]) -> dict[str, Any]:
        result = await post_control(self.runtime, self.control_socket, route, payload)
        if result.exit_code != 0:
            raise RelayError(
                f"harness session control {route} failed: "
                f"{clip((result.stdout or result.stderr).strip())}"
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
            result = await run_control(self.runtime, ["sh", "-c", check])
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
            await run_control(
                self.runtime,
                [
                    "sh",
                    "-c",
                    f'kill "$(cat {shlex.quote(self.pid_path)})" 2>/dev/null; rm -rf {shlex.quote(self.dir)}',
                ],
            )


__all__ = ["RELEASE_ATTEMPTS", "HarnessSessionHandle"]
