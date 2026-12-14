"""Launch the Prime harness session daemon and control it over a private Unix socket."""

from __future__ import annotations

import asyncio
import contextlib
import io
import json
import shlex
import sys
import tarfile
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any

from verifiers.v1.errors import RelayError, ToolsetError
from verifiers.v1.runtimes.runtime import post_control, run_control, start_control
from verifiers.v1.runtimes.worker_install import workspace_python
from verifiers.v1.utils.logging import clip, get_logger

if TYPE_CHECKING:
    from verifiers.v1.harness import Harness
    from verifiers.v1.runtimes.execution import ExecutionConnection
    from verifiers.v1.runtimes.runtime import Runtime
    from verifiers.v1.session import RolloutSession
    from verifiers.v1.task import Task

logger = get_logger(__name__)

SESSION_ROOT = "/tmp/vf-session"
RELEASE_ATTEMPTS = 5
"""Attempts to end a tool hold, 1 s apart and doubling: about 15 s in all."""


@lru_cache(maxsize=8)
def _session_sources(modules: tuple[str, ...]) -> bytes:
    """Ship local verifiers (including native plugins) and loose Python hooks together."""
    files: dict[str, Path] = {}
    for name in modules:
        root = getattr(sys.modules.get(name.partition(".")[0]), "__file__", None)
        if root and Path(root).name == "__init__.py":
            package = Path(root).resolve().parent
            for path in package.rglob("*" if name == "verifiers" else "*.py"):
                if (
                    path.is_file()
                    and "__pycache__" not in path.parts
                    and path.suffix not in {".pyc", ".pyo"}
                ):
                    files[path.relative_to(package.parent).as_posix()] = path
        elif source := getattr(sys.modules.get(name), "__file__", None):
            if Path(source).is_file():
                files[f"{name.replace('.', '/')}.py"] = Path(source)
    if not files:
        return b""
    data = io.BytesIO()
    with tarfile.open(
        fileobj=data, mode="w:gz", compresslevel=1, dereference=True
    ) as tar:
        for rel, path in files.items():
            tar.add(path, arcname=rel, recursive=False)
    return data.getvalue()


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

    modules = {
        cls.__module__
        for cls in (task_cls, harness_cls)
        if cls is not None and not cls.__module__.startswith("verifiers.")
    }
    if task_python is None:
        modules.add("verifiers")
    archive = await asyncio.to_thread(_session_sources, tuple(sorted(modules)))
    # Each fresh harness hosts one daemon. A restored VM resumes that daemon,
    # so no remote cache, digest probes or second installation are needed.
    if archive:
        await runtime.write(f"{session_dir}/src.tgz", archive)
    result = await runtime.run(
        [
            "sh",
            "-ec",
            """
            install -d -m 700 -- "$1"
            if [ -f "$1/src.tgz" ]; then
                mkdir -p "$1/src"
                tar -xzf "$1/src.tgz" -C "$1/src"
                rm "$1/src.tgz"
            fi
            """,
            "vf-session",
            session_dir,
        ],
        {},
    )
    if result.exit_code:
        raise RelayError(
            f"failed to prepare private harness session directory: {clip(result.stderr or result.stdout)}"
        )
    env = {"PYTHONPATH": f"{session_dir}/src"} if archive else {}
    return task_python or "python3", env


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
        self.control_socket = f"{self.dir}/control.sock"
        self.pid_path = f"{self.dir}/pid"
        self.config_path = f"{self.dir}/boot.json"
        self.log_path = f"{self.dir}/session.log"
        self._started = running is not None
        self._connected = asyncio.Event()
        self._configuring = asyncio.Lock()

    @property
    def state(self) -> dict[str, Any]:
        """Plain state persisted on `Checkpoint.session['live']['harness_session']`."""
        return {"dir": self.dir, "url": self.url}

    async def start(
        self,
        *,
        gateway_url: str,
        gateway_token: str,
        box_secret: str,
        bridge: ExecutionConnection,
        workspace_auth: dict[str, Any],
        harness: Harness,
        task: Task,
        session: RolloutSession,
    ) -> str:
        """Launch the daemon in the prepared image and return its loopback URL."""
        workspace = bridge.runtime
        needs_task_pkg = _task_needs_packaging(session)
        python, extra_env = await _ensure_session_runtime(
            self.runtime,
            self.dir,
            task_cls=type(task) if needs_task_pkg else None,
            harness_cls=type(harness),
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
            "workers": bridge.commands,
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
