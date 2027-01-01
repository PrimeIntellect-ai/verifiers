"""Launch the Prime harness session daemon and control it over a private Unix socket."""

from __future__ import annotations

import asyncio
import contextlib
import io
import json
import secrets
import sys
import tarfile
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypedDict

from verifiers.v1.configs.client import TrainClientConfig
from verifiers.v1.errors import RelayError, ToolsetError
from verifiers.v1.runtimes.runtime import post_control, run_control, start_control
from verifiers.v1.runtimes.worker_install import workspace_worker
from verifiers.v1.utils.logging import clip

if TYPE_CHECKING:
    from verifiers.v1.harness import Harness
    from verifiers.v1.runtimes.execution import ExecutionConnection
    from verifiers.v1.runtimes.runtime import Runtime
    from verifiers.v1.session import RolloutSession
    from verifiers.v1.task import Task

# Each Prime harness owns its VM, including this loopback listener.
SESSION_PORT = 17321

# The daemon owns __main__. Import the rollout script without running its main guard.
_SESSION_MAIN = "_vf_session_main"


@lru_cache(maxsize=8)
def _session_sources(modules: tuple[str, ...]) -> bytes:
    """Ship local verifiers (including native plugins) and loose Python hooks together."""
    files: dict[str, Path] = {}
    for name in modules:
        root = getattr(sys.modules.get(name.partition(".")[0]), "__file__", None)
        if name == "__main__":
            if not root or not Path(root).is_file():
                raise RelayError("a harness session needs a source file for __main__")
            files[f"{_SESSION_MAIN}.py"] = Path(root)
        elif root and Path(root).name == "__init__.py":
            package = Path(root).resolve().parent
            for path in package.rglob("*" if name == "verifiers" else "*.py"):
                if (
                    path.is_file()
                    and "__pycache__" not in path.parts
                    and not path.name.startswith("vf-worker-linux-")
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
        from verifiers.v1.mcp.launch import install_in_runtime, runtime_sources

        # Loose modules have no package metadata. Ship them with the source overlay.
        try:
            packaged = len(await runtime_sources(task_cls)) > 1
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
    setup = 'install -d -m 700 -- "$1"'
    env = {}
    if archive:
        await runtime.write(f"{session_dir}/src.tgz", archive)
        setup += """
            mkdir -p "$1/src"
            tar -xzf "$1/src.tgz" -C "$1/src"
            rm "$1/src.tgz"
        """
        env["PYTHONPATH"] = f"{session_dir}/src"
    result = await runtime.run(["sh", "-ec", setup, "vf-session", session_dir], {})
    if result.exit_code:
        raise RelayError(
            f"failed to prepare private harness session directory: {clip(result.stderr or result.stdout)}"
        )
    return task_python or "python3", env


def _symbol_ref(obj: object) -> str:
    cls = type(obj)
    return f"{cls.__module__}:{cls.__qualname__}"


def _session_ref(obj: object) -> str:
    # Only the session daemon has the script overlay, not the MCP /task client.
    cls = type(obj)
    if cls.__module__ == "__main__":
        return f"{_SESSION_MAIN}:{cls.__qualname__}"
    return _symbol_ref(obj)


class SessionRoutes(TypedDict):
    """Connections that change when a checkpoint moves to new VMs."""

    gateway_url: str
    gateway_token: str
    workspace_auth: dict[str, Any]
    upstreams: dict[str, str]


class HarnessSessionHandle:
    """Host controller for one `HarnessSessionServer` process inside the harness VM."""

    url = f"http://127.0.0.1:{SESSION_PORT}"

    def __init__(self, runtime: Runtime, secret: str | None = None) -> None:
        self.runtime = runtime
        self.secret = secret or secrets.token_urlsafe(32)
        self.dir = runtime.temp_path("vf-session")
        self.control_socket = f"{self.dir}/control.sock"
        self.pid_path = f"{self.dir}/pid"
        self.log_path = f"{self.dir}/session.log"
        self._closed = False
        self._connected = asyncio.Event()

    async def start(
        self,
        *,
        routes: SessionRoutes,
        bridge: ExecutionConnection,
        harness: Harness,
        task: Task,
        session: RolloutSession,
    ) -> None:
        """Launch the daemon and wait for its private control socket."""
        workspace = bridge.runtime
        # Only hook-bearing tasks need their package and state in the harness VM.
        needs_task_pkg = bool(
            session.trace_stops
            or session.request_interceptors
            or session.response_interceptors
            or session.request_stops
            or session.response_stops
        )
        python, extra_env = await _ensure_session_runtime(
            self.runtime,
            self.dir,
            task_cls=type(task) if needs_task_pkg else None,
            harness_cls=type(harness),
        )
        need_worker = harness.needs_workspace_fs or bridge.enabled
        worker_path = await workspace_worker(workspace) if need_worker else None

        boot: dict[str, Any] = {
            **routes,
            "trace_id": session.trace.id,
            "box_secret": self.secret,
            "workspace": {
                "workdir": getattr(workspace.info, "workdir", None) or "/app",
                "fs_worker": worker_path if harness.needs_workspace_fs else None,
                "exec_worker": worker_path if bridge.enabled else None,
                "user": workspace.user,
                "home": workspace.home,
                "env": dict(workspace.env),
                # Borrowed workspaces can't join a freshly provisioned harness LAN.
                "direct_lan": getattr(self.runtime.backend, "lan", None) is not None,
            },
            "harness_cls": _session_ref(harness),
            "harness_config_cls": _session_ref(harness.config),
            "harness_config": harness.config.model_dump(mode="json"),
            "model": session.ctx.model,
            "training": isinstance(session.ctx.client, TrainClientConfig),
            "sampling": session.ctx.sampling.model_dump(exclude_none=True),
            "limits": asdict(session.limits),
            "network_policy": session.network_policy.model_dump(
                include={"allow", "block"}
            ),
        }
        if needs_task_pkg:
            boot.update(
                task_cls=_session_ref(task),
                task_data_cls=_session_ref(task.data),
                task_data=task.data.model_dump(mode="json"),
                task_config_cls=_session_ref(task.config),
                task_config=task.config.model_dump(mode="json"),
                state=session.state_adapter.dump_python(
                    session.trace.state, mode="json"
                ),
            )

        await self.runtime.write(f"{self.dir}/boot.json", json.dumps(boot).encode())
        daemon = "verifiers.v1.interception.harness_session"
        try:
            await start_control(
                self.runtime,
                [python, "-P", "-m", daemon, self.dir],
                extra_env,
                log=self.log_path,
                ready=self.control_socket,
            )
        except RuntimeError as error:
            raise RelayError(str(error)) from error
        self._connected.set()

    async def _call(self, route: str, payload: dict[str, Any]) -> dict[str, Any]:
        # Prime keeps only the last 10 MiB of stdout. Control calls can overlap.
        reply = f"{self.dir}/{secrets.token_hex(16)}.reply"
        try:
            result = await post_control(
                self.runtime, self.control_socket, route, payload, reply=reply
            )
            if result.exit_code:
                # curl writes HTTP error bodies to the file too, but a connection
                # failure may not have created it.
                detail = result.stdout or result.stderr
                with contextlib.suppress(Exception):
                    body = await self.runtime.read(reply)
                    detail = body.decode(errors="replace").strip() or detail
                raise RelayError(
                    f"harness session control {route} failed: {clip(detail)}"
                )
            body = await self.runtime.read(reply)
            return json.loads(body) if body.strip() else {}
        finally:
            with contextlib.suppress(Exception):
                await run_control(self.runtime, ["rm", "-f", "--", reply])

    async def configure(
        self,
        *,
        gateway_url: str | None = None,
        allowed_tool_roots: tuple[str, ...] | None = None,
    ) -> None:
        await self._call(
            "/configure",
            {"gateway_url": gateway_url, "allowed_tool_roots": allowed_tool_roots},
        )

    async def prepare_users(self, messages: list[Any]) -> dict[str, Any]:
        return await self._call(
            "/prepare_users",
            {"messages": [m.model_dump(mode="json") for m in messages]},
        )

    async def quiesce(self) -> dict[str, Any]:
        return await self._call("/quiesce", {})

    async def resume(self, routes: SessionRoutes | None = None) -> None:
        await self._call("/resume", dict(routes) if routes else {})
        self._connected.set()

    async def finalize(self) -> dict[str, Any]:
        # Setup can fail before the VM has a control socket.
        if not self._connected.is_set() or self._closed:
            return {}
        return await self._call("/finalize", {})

    async def wait_connected(self) -> None:
        await self._connected.wait()

    async def failure(self) -> RelayError | None:
        """The session daemon's failure if it exited unexpectedly; for a harness that
        died, so the trace names `RelayError` rather than `HarnessError`."""
        if not self._connected.is_set() or self._closed:
            return None
        check = """
            kill -0 "$(cat "$1" 2>/dev/null)" 2>/dev/null && exit 0
            echo DEAD
            tail -n 20 "$2" 2>/dev/null
        """
        command = ["sh", "-c", check, "vf-session", self.pid_path, self.log_path]
        with contextlib.suppress(Exception):
            result = await run_control(self.runtime, command)
            lines = result.stdout.splitlines()
            if lines and lines[0] == "DEAD":
                tail = "\n".join(lines[1:]).strip()
                detail = f": {clip(tail[-500:])}" if tail else ""
                return RelayError(f"the harness session server exited{detail}")
        return None

    async def stop(self, *, abandon: bool = False) -> None:
        if self._closed:
            return
        self._closed = True
        self._connected.set()
        if abandon:
            return
        with contextlib.suppress(Exception):
            await self._call("/shutdown", {})
            return
        with contextlib.suppress(Exception):
            await run_control(
                self.runtime,
                ["sh", "-c", 'kill "$(cat "$1")"', "sh", self.pid_path],
            )


__all__ = ["HarnessSessionHandle", "SessionRoutes"]
