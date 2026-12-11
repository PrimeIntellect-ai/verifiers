"""Host-side launcher and controller for `HarnessSessionServer` running in the harness VM.

- Installs/locates `verifiers` (and the task package only when the task defines
  `@vf.intercept` or `@vf.stop` hooks) in the harness VM.
- Boots `python -m verifiers.v1.interception.harness_session` on `127.0.0.1` with a
  private Unix control socket (`/tmp/vf-session/<trace_id>/control.sock`).
- Calls `/configure`, `/configure_tools`, `/hold_tools`, `/release_tools`,
  `/register_worker`, `/prepare_users`, `/quiesce`, `/resume`, `/finalize`, `/abandon`,
  and `/shutdown` over the control socket via `harness_runtime.run`.
"""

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

from verifiers.v1.errors import RelayError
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
    "fusepy==3.0.1",
    "pydantic>=2.12.3",
    "prime-pydantic-config[toml]>=0.4.3",
    "prime-sandboxes>=0.5.24",
    "loguru>=0.7.0",
    "tomli-w>=1.0.0",
    "numpy>=2.1.0",
    "anthropic>=1.0.0",
    "renderers>=0.2.1.dev17",
)
_SESSION_IMPORT_CHECK = (
    "import importlib.util as u; "
    "assert all(u.find_spec(m) is not None for m in ("
    "'aiohttp','anthropic','fuse','httpx','loguru','numpy','openai',"
    "'prime_sandboxes','pydantic','pydantic_config','renderers','tomli_w'))"
)
_DIRECT_LAN_CHECK = (
    "import importlib.util as u; s = u.find_spec('prime_sandboxes'); "
    "assert s and s.submodule_search_locations and "
    "'direct_lan' in open(s.submodule_search_locations[0] + '/sandbox.py', encoding='utf-8', errors='ignore').read()"
)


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
        if mod_name == "builtins" or mod_name.startswith("verifiers"):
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
    harness_cls: type | None = None,
    direct_lan: bool = True,
) -> tuple[str, dict[str, str]]:
    """Prepare Python + `verifiers` (and optional task/harness modules) inside the harness VM.

    Fast path: uploads only the ~550 KB `verifiers` source overlay (plus any loose
    non-packaged task/harness module files) and reuses the harness image's pre-baked
    system Python dependencies. When a packaged third-party task with hooks needs its
    own dependencies installed, falls back to `install_in_runtime`.
    """
    if runtime.type == "subprocess":
        import sys

        return sys.executable, {}

    extra_classes = tuple(c for c in (task_cls, harness_cls) if c is not None)
    extra_overlay = _extra_module_archive(extra_classes)

    # Check if task_cls lives in its own installable package (with a pyproject.toml
    # different from the verifiers repo root). If so, install its deps via uv; if it
    # is a loose module (like integration fixtures), ship it via PYTHONPATH overlay!
    if task_cls is not None:
        from verifiers.v1.mcp.launch import _package_dir, install_in_runtime
        from verifiers.v1.mcp.server import ServerBase

        try:
            task_pkg = _package_dir(task_cls)
            vf_pkg = _package_dir(ServerBase)
        except Exception:  # noqa: BLE001 - loose module, ship via overlay
            task_pkg = vf_pkg = ""
        if task_pkg and task_pkg != vf_pkg:
            python = await install_in_runtime(
                task_cls, runtime, label="harness session server"
            )
            # Ensure fusepy and prime-sandboxes>=0.5.24 are available in the isolated task venv.
            qpy = shlex.quote(python)
            await runtime.run(
                [
                    "sh",
                    "-c",
                    (
                        f"{qpy} -c \"import importlib.util as u; assert u.find_spec('fuse')\" 2>/dev/null || "
                        f"uv pip install --python {qpy} --no-cache fusepy==3.0.1; "
                        + (
                            f"{qpy} -c {shlex.quote(_DIRECT_LAN_CHECK)} 2>/dev/null || "
                            f"uv pip install --python {qpy} --no-cache 'prime-sandboxes>=0.5.24'"
                            if direct_lan
                            else "true"
                        )
                    ),
                ],
                {},
            )
            env: dict[str, str] = {}
            if extra_overlay is not None:
                edigest, earchive = extra_overlay
                edir = f"/var/tmp/vf-extra-{edigest}"
                await _stage_overlay(runtime, edir, earchive)
                env["PYTHONPATH"] = edir
            return python, env

    digest, archive = _verifiers_source_archive()
    overlay_dir = f"/var/tmp/vf-src-{digest}"
    marker = f"{overlay_dir}/.ready"
    venv_dir = "/var/tmp/vf-session-venv"
    venv_py = f"{venv_dir}/bin/python"

    # 1. Check if overlay + dependencies are already available (1 RTT when warm).
    # Also verify prime-sandboxes>=0.5.24 (`direct_lan` support) on pre-baked images.
    q_check = shlex.quote(_SESSION_IMPORT_CHECK)
    q_lan = shlex.quote(_DIRECT_LAN_CHECK)
    q_venv_py = shlex.quote(venv_py)
    probe = await runtime.run(
        [
            "sh",
            "-c",
            (
                f"[ -f {shlex.quote(marker)} ] && echo OVERLAY_OK; "
                f"for py in python3 {q_venv_py}; do "
                f'  if command -v "$py" >/dev/null 2>&1 && "$py" -c {q_check} 2>/dev/null; then '
                '    echo "PY=$py"; '
                f'    "$py" -c {q_lan} 2>/dev/null && echo DIRECT_LAN_OK; '
                "    break; "
                "  fi; "
                "done"
            ),
        ],
        {},
    )
    lines = set(probe.stdout.splitlines())
    has_overlay = "OVERLAY_OK" in lines
    has_direct_lan = "DIRECT_LAN_OK" in lines
    python_bin = next(
        (line.removeprefix("PY=") for line in lines if line.startswith("PY=")), None
    )

    if not has_overlay:
        await _stage_overlay(runtime, overlay_dir, archive, check_existing=False)

    pythonpath = [overlay_dir]
    if extra_overlay is not None:
        edigest, earchive = extra_overlay
        edir = f"/var/tmp/vf-extra-{edigest}"
        await _stage_overlay(runtime, edir, earchive)
        pythonpath.append(edir)

    if python_bin is None:
        # Fallback when running on an older harness base image without session deps baked in.
        deps_args = " ".join(shlex.quote(d) for d in _SESSION_DEPS)
        install = await runtime.run(
            [
                "sh",
                "-c",
                (
                    f"set -e; uv venv --system-site-packages --allow-existing {shlex.quote(venv_dir)}; "
                    f"uv pip install --python {shlex.quote(venv_py)} --no-cache {deps_args}"
                ),
            ],
            {},
        )
        if install.exit_code != 0:
            raise RelayError(
                f"failed to install harness session deps: {clip((install.stderr or install.stdout)[-1000:])}"
            )
        python_bin = venv_py
    elif not has_direct_lan and direct_lan:
        # Upgrade only prime-sandboxes (~0.2s) when an older prebaked harness image has <0.5.24.
        upgrade = await runtime.run(
            [
                "sh",
                "-c",
                (
                    "uv pip install --system --no-cache 'prime-sandboxes>=0.5.24' 2>/dev/null "
                    f"|| uv pip install --python {shlex.quote(python_bin)} --no-cache 'prime-sandboxes>=0.5.24'"
                ),
            ],
            {},
        )
        if upgrade.exit_code != 0:
            logger.debug(
                "Could not upgrade prime-sandboxes for direct LAN (falling back to gateway): %s",
                clip((upgrade.stderr or upgrade.stdout)[-400:]),
            )

    return python_bin, {"PYTHONPATH": ":".join(pythonpath)}


async def _stage_overlay(
    runtime: Runtime,
    target_dir: str,
    archive: bytes,
    *,
    check_existing: bool = True,
) -> None:
    marker = f"{target_dir}/.ready"
    if (
        check_existing
        and (await runtime.run(["test", "-f", marker], {})).exit_code == 0
    ):
        return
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
        if isinstance(backend, PrimeBackend) and backend._client is not None:
            assert backend.info.id is not None
            await backend._awake.wait()
            proc = await backend._client.open_process(
                backend.info.id,
                "exec "
                + shlex.join(["sh", "-c", 'exec "$@" < /dev/null', "sh", *argv]),
                working_dir="/",
                env=self.runtime.process_env(env),
                user=self.runtime.user,
            )
            return await backend._collect(proc)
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
        self._python, extra_env = await _ensure_session_runtime(
            self.runtime,
            task_cls=type(task) if needs_task_pkg else None,
            harness_cls=type(harness) if harness_is_custom else None,
            direct_lan=direct_lan,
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
            "workers": {
                name: {"argv": list(argv), "env": dict(env)}
                for name, (argv, env) in workers.items()
            },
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
            "fuse_workspace": bool(
                self.runtime.type == "prime"
                and getattr(harness, "needs_workspace_fs", False)
            ),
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
        abort_inflight: bool = False,
    ) -> None:
        async with self._configuring:
            payload: dict[str, Any] = {"abort_inflight": abort_inflight}
            if gateway_url is not None:
                payload["gateway_url"] = gateway_url.rstrip("/")
            if gateway_token is not None:
                payload["gateway_token"] = gateway_token
            if workspace_auth is not None:
                payload["workspace_auth"] = workspace_auth
            if allowed_tool_roots is not None:
                payload["allowed_tool_roots"] = list(allowed_tool_roots)
            await self._call("/configure", payload)
            self._connected.set()

    async def register_worker(
        self, name: str, argv: list[str], env: dict[str, str]
    ) -> None:
        await self._call("/register_worker", {"name": name, "argv": argv, "env": env})

    async def configure_tools(self, upstreams: dict[str, str]) -> None:
        await self._call("/configure_tools", {"upstreams": upstreams})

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

    async def abandon(self) -> None:
        with contextlib.suppress(Exception):
            await self._call("/abandon", {})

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
