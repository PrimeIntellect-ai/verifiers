"""Run OpenEnv environments with UV by default, or Docker when requested.

The engine plays the user: the env's `run()` opens the model's interaction and
steps the OpenEnv server over its HTTP/WebSocket protocol — each assistant
action advances the environment, the next observation comes back as the user
turn, and a `done` result ends the exchange. OpenEnv's per-step rewards are
summed onto the seat's trace (`openenv_reward`)."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import ipaddress
import json
import os
import re
import shutil
import socket
import ssl
import struct
import subprocess
import tempfile
import time
from collections.abc import Iterator
from contextlib import suppress
from dataclasses import dataclass
from typing import Any, Self
from urllib.parse import unquote, urlsplit
from urllib.request import getproxies, proxy_bypass

import httpx
from pydantic import Field, model_validator

import verifiers.v1 as vf
from verifiers.v1.utils.aio import run_shielded

_GIT_URL_PREFIX = "git+"
_WS_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
_CALL_TOOL_ACTION_SCHEMA: dict[str, Any] = {
    "additionalProperties": False,
    "description": (
        "Call a specific tool via MCP.\n\n"
        "This action triggers MCP's tools/call operation with the\n"
        "specified tool name and arguments."
    ),
    "properties": {
        "metadata": {
            "additionalProperties": True,
            "description": "Additional metadata for the action",
            "title": "Metadata",
            "type": "object",
        },
        "type": {
            "const": "call_tool",
            "default": "call_tool",
            "description": "Action type discriminator",
            "title": "Type",
            "type": "string",
        },
        "tool_name": {
            "description": "Name of the tool to call",
            "title": "Tool Name",
            "type": "string",
        },
        "arguments": {
            "additionalProperties": True,
            "description": "Arguments to pass to the tool",
            "title": "Arguments",
            "type": "object",
        },
    },
    "required": ["tool_name"],
    "title": "CallToolAction",
    "type": "object",
}


class OpenEnvData(vf.TaskData):
    env: str | None
    base_url: str | None
    use_docker: bool
    provider_kwargs: dict[str, Any]
    reset: dict[str, Any]


class OpenEnvConfig(vf.TasksetConfig):
    env: str | None = None
    """Environment id passed to OpenEnv. Required unless `base_url` is set."""
    base_url: str | None = None
    """Connect to an existing OpenEnv server instead of starting `env`."""
    use_docker: bool = False
    """Use Docker instead of the default UV runner. The engine runs host-side
    (in the eval process), so this needs Docker on the host."""
    provider_kwargs: dict[str, Any] = Field(default_factory=dict)
    """Extra arguments for the local OpenEnv server launcher (`app`, `port`,
    `env_vars`, `workers`, `project_path`, `tag`, `context_timeout_s`)."""
    resets: list[dict[str, Any]] = Field(default_factory=lambda: [{}])
    """One finite task per set of arguments passed to OpenEnv's `reset`."""

    @model_validator(mode="after")
    def validate_config(self) -> Self:
        if not self.env and not self.base_url:
            raise ValueError("pass `env` or `base_url`")
        return self


class OpenEnvTask(vf.Task[OpenEnvData]):
    def passed(self, trace: vf.Trace) -> None:
        # Each OpenEnv env sums rewards on its own scale; a task for one env defines success.
        return None


def parse_action(message: str, action_schema: dict[str, Any]) -> dict[str, Any]:
    """The model's reply as an OpenEnv action dict (JSON, fenced JSON, or — for a
    single-required-field schema such as Wordle's — the raw field value)."""
    message = message.strip()
    if message.startswith("```") and message.endswith("```"):
        message = "\n".join(message.splitlines()[1:-1]).strip()
    try:
        action = json.loads(message)
    except json.JSONDecodeError:
        action = message
    if isinstance(action, dict):
        return action
    required = action_schema.get("required", [])
    if len(required) != 1:
        raise ValueError("non-object actions require exactly one required field")
    return {required[0]: action}


@dataclass(slots=True)
class _StepResult:
    observation: dict[str, Any]
    reward: float | None
    done: bool


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        sock.listen(1)
        return int(sock.getsockname()[1])


def _basic_auth_header(username: str | None, password: str | None) -> str | None:
    if username is None and password is None:
        return None
    raw = f"{unquote(username or '')}:{unquote(password or '')}".encode()
    return "Basic " + base64.b64encode(raw).decode("ascii")


def _format_host_port(host: str, port: int, *, omit_port: bool = False) -> str:
    formatted = f"[{host}]" if ":" in host and not host.startswith("[") else host
    return formatted if omit_port else f"{formatted}:{port}"


def _is_loopback_host(host: str) -> bool:
    if host.lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _select_ws_proxy(host: str, use_ssl: bool) -> str | None:
    if _is_loopback_host(host) or proxy_bypass(host):
        return None
    proxies = {k.lower(): v for k, v in getproxies().items()}
    keys = ("https", "wss", "all") if use_ssl else ("http", "ws", "all")
    for key in keys:
        if proxy := proxies.get(key):
            return proxy
    return None


def _http_base_url(url: str) -> str:
    base = url.rstrip("/")
    if base.startswith("ws://"):
        return "http://" + base[5:]
    if base.startswith("wss://"):
        return "https://" + base[6:]
    if not base.startswith(("http://", "https://")):
        return "http://" + base
    return base


def _ws_url(base_url: str) -> str:
    base = base_url.rstrip("/")
    if base.startswith("http://"):
        ws = "ws://" + base[7:]
    elif base.startswith("https://"):
        ws = "wss://" + base[8:]
    elif base.startswith(("ws://", "wss://")):
        ws = base
    else:
        ws = "ws://" + base
    return f"{ws}/ws"


async def _wait_for_health(
    base_url: str,
    timeout_s: float,
    *,
    process: asyncio.subprocess.Process | None = None,
) -> None:
    deadline = time.monotonic() + timeout_s
    health_url = f"{base_url}/health"
    async with httpx.AsyncClient() as http:
        while time.monotonic() < deadline:
            if process is not None and process.returncode is not None:
                raise RuntimeError(
                    f"OpenEnv server exited prematurely with code {process.returncode}"
                )
            remaining = deadline - time.monotonic()
            try:
                response = await http.get(health_url, timeout=min(remaining, 2.0))
                if response.status_code == 200:
                    return
            except httpx.HTTPError:
                pass
            await asyncio.sleep(0.5)
    raise TimeoutError(
        f"OpenEnv server at {base_url} did not become ready within {timeout_s:.1f}s"
    )


class _UVProcess:
    def __init__(
        self,
        *,
        project_path: str,
        app: str = "server.app:app",
        host: str = "127.0.0.1",
        reload: bool = False,
        env_vars: dict[str, str] | None = None,
        context_timeout_s: float = 60.0,
        port: int | None = None,
        workers: int = 1,
    ) -> None:
        self.project_path = (
            project_path
            if project_path.startswith(_GIT_URL_PREFIX)
            else os.path.abspath(project_path)
        )
        self.app = app
        self.host = host
        self.reload = reload
        self.env_vars = env_vars
        self.context_timeout_s = context_timeout_s
        self.port = port
        self.workers = workers
        self._process: asyncio.subprocess.Process | None = None
        self._clone_dir: str | None = None

    async def start(self) -> str:
        if shutil.which("uv") is None:
            raise RuntimeError(
                "`uv` executable not found. Install uv from https://docs.astral.sh "
                "and ensure it is on PATH."
            )
        bind_port = self.port or _find_free_port()
        deadline = time.monotonic() + self.context_timeout_s
        project_path = self.project_path
        if project_path.startswith(_GIT_URL_PREFIX):
            repo_url = project_path[len(_GIT_URL_PREFIX) :]
            clone_dir = tempfile.mkdtemp(prefix="openenv-uv-clone-")
            self._clone_dir = clone_dir
            git_proc: asyncio.subprocess.Process | None = None
            try:
                git_proc = await asyncio.create_subprocess_exec(
                    "git",
                    "clone",
                    "--depth",
                    "1",
                    repo_url,
                    clone_dir,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                )
                _, stderr = await asyncio.wait_for(
                    git_proc.communicate(),
                    timeout=max(0.0, deadline - time.monotonic()),
                )
            except FileNotFoundError as exc:
                await run_shielded(self.stop())
                raise RuntimeError(
                    f"`git` executable not found; required to clone {project_path!r}."
                ) from exc
            except TimeoutError as exc:
                if git_proc is not None and git_proc.returncode is None:
                    git_proc.kill()
                    with suppress(TimeoutError, OSError):
                        await run_shielded(
                            asyncio.wait_for(git_proc.wait(), timeout=5.0)
                        )
                await run_shielded(self.stop())
                raise RuntimeError(
                    f"Timed out cloning {repo_url!r} after {self.context_timeout_s:.1f}s"
                ) from exc
            except BaseException:
                if git_proc is not None and git_proc.returncode is None:
                    git_proc.kill()
                    with suppress(TimeoutError, OSError):
                        await run_shielded(
                            asyncio.wait_for(git_proc.wait(), timeout=5.0)
                        )
                await run_shielded(self.stop())
                raise
            if git_proc.returncode != 0:
                await run_shielded(self.stop())
                raise RuntimeError(
                    f"Failed to clone {repo_url!r}: "
                    f"{stderr.decode('utf-8', errors='replace')}"
                )
            project_path = clone_dir

        command = [
            "uv",
            "run",
            "--isolated",
            "--project",
            project_path,
            "--",
            "uvicorn",
            self.app,
            "--host",
            self.host,
            "--port",
            str(bind_port),
            "--workers",
            str(self.workers),
        ]
        if self.reload:
            command.append("--reload")

        env = os.environ.copy()
        if self.env_vars:
            env.update(self.env_vars)

        try:
            self._process = await asyncio.create_subprocess_exec(
                *command, env=env, cwd=project_path
            )
        except OSError as exc:
            await run_shielded(self.stop())
            raise RuntimeError(f"Failed to launch `uv run`: {exc}") from exc
        except BaseException:
            await run_shielded(self.stop())
            raise

        client_host = "127.0.0.1" if self.host in {"0.0.0.0", "::"} else self.host
        base_url = f"http://{client_host}:{bind_port}"
        try:
            await _wait_for_health(
                base_url,
                max(0.0, deadline - time.monotonic()),
                process=self._process,
            )
        except BaseException:
            await run_shielded(self.stop())
            raise
        return base_url

    async def stop(self) -> None:
        if self._process is not None:
            proc, self._process = self._process, None
            if proc.returncode is None:
                proc.terminate()
                try:
                    await asyncio.wait_for(proc.wait(), timeout=10.0)
                except TimeoutError:
                    proc.kill()
                    with suppress(TimeoutError):
                        await asyncio.wait_for(proc.wait(), timeout=5.0)
        if self._clone_dir is not None:
            clone_dir, self._clone_dir = self._clone_dir, None
            shutil.rmtree(clone_dir, ignore_errors=True)


class _DockerProcess:
    def __init__(
        self,
        *,
        image: str,
        port: int | None = None,
        env_vars: dict[str, str] | None = None,
        context_timeout_s: float = 60.0,
    ) -> None:
        self.image = image
        self.port = port
        self.env_vars = env_vars
        self.context_timeout_s = context_timeout_s
        self._container_id: str | None = None

    async def start(self) -> str:
        try:
            await asyncio.to_thread(
                subprocess.run,
                ["docker", "version"],
                check=True,
                capture_output=True,
                timeout=5,
            )
        except (
            subprocess.CalledProcessError,
            FileNotFoundError,
            subprocess.TimeoutExpired,
        ) as exc:
            raise RuntimeError(
                "Docker is not available. Please install Docker Desktop or Docker Engine."
            ) from exc

        bind_port = self.port or _find_free_port()
        # Allow a cold image pull from registry.hf.space to finish without starving
        # the post-start health check, while still bounding stalled `docker run` calls.
        launch_timeout_s = max(self.context_timeout_s, 300.0)
        slug = re.sub(r"[^a-zA-Z0-9_.-]+", "-", self.image).strip("-")[:40] or "env"
        name = f"openenv-{slug}-{os.getpid()}-{bind_port}"
        cmd = [
            "docker",
            "run",
            "-d",
            "--name",
            name,
            "-p",
            f"127.0.0.1:{bind_port}:8000",
        ]
        if self.env_vars:
            for key, value in self.env_vars.items():
                cmd.extend(["-e", f"{key}={value}"])
        cmd.append(self.image)

        self._container_id = name
        proc: asyncio.subprocess.Process | None = None
        try:
            proc = await asyncio.create_subprocess_exec(
                *cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            stdout, stderr = await asyncio.wait_for(
                proc.communicate(),
                timeout=launch_timeout_s,
            )
        except TimeoutError as exc:
            if proc is not None and proc.returncode is None:
                proc.kill()
                with suppress(TimeoutError, OSError):
                    await run_shielded(asyncio.wait_for(proc.wait(), timeout=5.0))
            await run_shielded(self.stop())
            raise TimeoutError(
                f"Timed out starting Docker container {name!r} after {launch_timeout_s:.1f}s"
            ) from exc
        except BaseException:
            if proc is not None and proc.returncode is None:
                proc.kill()
                with suppress(TimeoutError, OSError):
                    await run_shielded(asyncio.wait_for(proc.wait(), timeout=5.0))
            await run_shielded(self.stop())
            raise
        if proc.returncode != 0:
            self._container_id = None
            raise RuntimeError(
                f"Failed to start Docker container ({proc.returncode}): "
                f"{stderr.decode('utf-8', errors='replace')}"
            )
        cid = stdout.decode("utf-8", errors="replace").strip()
        self._container_id = cid or name
        base_url = f"http://127.0.0.1:{bind_port}"
        try:
            await _wait_for_health(base_url, self.context_timeout_s)
        except BaseException:
            await run_shielded(self.stop())
            raise
        return base_url

    async def stop(self) -> None:
        if self._container_id is None:
            return
        cid, self._container_id = self._container_id, None
        for args in (["docker", "stop", cid], ["docker", "rm", "-f", cid]):
            with suppress(subprocess.SubprocessError, OSError):
                await asyncio.to_thread(
                    subprocess.run, args, capture_output=True, timeout=10, check=False
                )


class _WebSocket:
    """Minimal RFC 6455 async WebSocket client built on stdlib asyncio."""

    def __init__(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
        *,
        max_msg_size: int = 100 * 1024 * 1024,
    ) -> None:
        self._reader = reader
        self._writer = writer
        self._max_msg_size = max_msg_size
        self._write_lock = asyncio.Lock()
        self._messages: asyncio.Queue[str | BaseException] = asyncio.Queue(maxsize=16)
        self._error: BaseException | None = None
        self.closed = False
        self._reader_task = asyncio.create_task(self._read_loop())

    @classmethod
    async def connect(
        cls,
        url: str,
        *,
        connect_timeout_s: float = 30.0,
        max_msg_size: int = 100 * 1024 * 1024,
    ) -> Self:
        parsed = urlsplit(url)
        use_ssl = parsed.scheme == "wss"
        host = parsed.hostname
        if not host:
            raise ValueError(f"invalid WebSocket URL: {url!r}")
        port = parsed.port or (443 if use_ssl else 80)
        path = parsed.path or "/"
        if parsed.query:
            path = f"{path}?{parsed.query}"
        ssl_ctx = ssl.create_default_context() if use_ssl else None
        stream_limit = max(65536, min(max_msg_size, 1024 * 1024))
        deadline = time.monotonic() + connect_timeout_s

        proxy_url = _select_ws_proxy(host, use_ssl)
        if proxy_url is not None:
            proxy = urlsplit(proxy_url if "://" in proxy_url else f"http://{proxy_url}")
            proxy_host = proxy.hostname
            if not proxy_host:
                raise ValueError(f"invalid proxy URL: {proxy_url!r}")
            proxy_ssl = proxy.scheme == "https"
            proxy_port = proxy.port or (443 if proxy_ssl else 80)
            reader, writer = await asyncio.wait_for(
                asyncio.open_connection(
                    proxy_host,
                    proxy_port,
                    ssl=ssl.create_default_context() if proxy_ssl else None,
                    limit=stream_limit,
                ),
                timeout=max(0.1, deadline - time.monotonic()),
            )
            try:
                target = _format_host_port(host, port)
                connect_lines = [
                    f"CONNECT {target} HTTP/1.1",
                    f"Host: {target}",
                ]
                proxy_auth = _basic_auth_header(proxy.username, proxy.password)
                if proxy_auth is not None:
                    connect_lines.append(f"Proxy-Authorization: {proxy_auth}")
                writer.write(("\r\n".join(connect_lines) + "\r\n\r\n").encode("ascii"))
                await writer.drain()
                raw_proxy = await asyncio.wait_for(
                    reader.readuntil(b"\r\n\r\n"),
                    timeout=max(0.1, deadline - time.monotonic()),
                )
                proxy_status = raw_proxy.decode("latin-1").split("\r\n", 1)[0]
                proxy_parts = proxy_status.split(" ", 2)
                if len(proxy_parts) < 2 or not proxy_parts[1].startswith("2"):
                    raise ConnectionError(f"Proxy CONNECT failed: {proxy_status}")
                if ssl_ctx is not None:
                    await asyncio.wait_for(
                        writer.start_tls(ssl_ctx, server_hostname=host),
                        timeout=max(0.1, deadline - time.monotonic()),
                    )
            except BaseException:
                writer.close()
                with suppress(Exception):
                    await writer.wait_closed()
                raise
        else:
            reader, writer = await asyncio.wait_for(
                asyncio.open_connection(
                    host,
                    port,
                    ssl=ssl_ctx,
                    limit=stream_limit,
                ),
                timeout=connect_timeout_s,
            )

        try:
            key = base64.b64encode(os.urandom(16)).decode("ascii")
            omit_port = (use_ssl and port == 443) or (not use_ssl and port == 80)
            host_header = _format_host_port(host, port, omit_port=omit_port)
            req_lines = [
                f"GET {path} HTTP/1.1",
                f"Host: {host_header}",
                "Upgrade: websocket",
                "Connection: Upgrade",
                f"Sec-WebSocket-Key: {key}",
                "Sec-WebSocket-Version: 13",
            ]
            auth = _basic_auth_header(parsed.username, parsed.password)
            if auth is not None:
                req_lines.append(f"Authorization: {auth}")
            writer.write(("\r\n".join(req_lines) + "\r\n\r\n").encode("ascii"))
            await writer.drain()

            raw_head = await asyncio.wait_for(
                reader.readuntil(b"\r\n\r\n"),
                timeout=max(0.1, deadline - time.monotonic()),
            )
            lines = raw_head.decode("latin-1").split("\r\n")
            status_parts = lines[0].split(" ", 2)
            if len(status_parts) < 2 or status_parts[1] != "101":
                raise ConnectionError(f"WebSocket handshake failed: {lines[0]}")
            headers: dict[str, str] = {}
            for line in lines[1:]:
                if ":" in line:
                    k, v = line.split(":", 1)
                    headers[k.strip().lower()] = v.strip()
            expected = base64.b64encode(
                hashlib.sha1((key + _WS_GUID).encode("ascii")).digest()
            ).decode("ascii")
            if headers.get("sec-websocket-accept") != expected:
                raise ConnectionError("WebSocket handshake rejected: bad accept key")
        except BaseException:
            writer.close()
            with suppress(Exception):
                await writer.wait_closed()
            raise
        return cls(reader, writer, max_msg_size=max_msg_size)

    async def _send_frame(self, opcode: int, payload: bytes) -> None:
        length = len(payload)
        header = bytearray([0x80 | opcode])
        if length < 126:
            header.append(0x80 | length)
        elif length < 65536:
            header.append(0x80 | 126)
            header.extend(struct.pack("!H", length))
        else:
            header.append(0x80 | 127)
            header.extend(struct.pack("!Q", length))
        mask = os.urandom(4)
        header.extend(mask)
        masked = bytes(b ^ mask[i & 3] for i, b in enumerate(payload))
        async with self._write_lock:
            self._writer.write(bytes(header) + masked)
            await self._writer.drain()

    async def _read_loop(self) -> None:
        buf = bytearray()
        try:
            while True:
                head = await self._reader.readexactly(2)
                fin = bool(head[0] & 0x80)
                opcode = head[0] & 0x0F
                masked = bool(head[1] & 0x80)
                length = head[1] & 0x7F
                if length == 126:
                    (length,) = struct.unpack("!H", await self._reader.readexactly(2))
                elif length == 127:
                    (length,) = struct.unpack("!Q", await self._reader.readexactly(8))
                if opcode not in (0x0, 0x1, 0x2, 0x8, 0x9, 0xA):
                    raise RuntimeError(f"Unsupported WebSocket opcode: {opcode}")
                if opcode in (0x8, 0x9, 0xA):
                    if length > 125:
                        raise RuntimeError("WebSocket control frame exceeded 125 bytes")
                elif len(buf) + length > self._max_msg_size:
                    raise RuntimeError(
                        f"WebSocket message exceeded max size ({self._max_msg_size} bytes)"
                    )
                mask = await self._reader.readexactly(4) if masked else b""
                payload = await self._reader.readexactly(length) if length else b""
                if masked:
                    payload = bytes(b ^ mask[i & 3] for i, b in enumerate(payload))
                if opcode == 0x9:  # ping -> pong
                    await self._send_frame(0xA, payload)
                    continue
                if opcode == 0xA:  # pong
                    continue
                if opcode == 0x8:  # close
                    self.closed = True
                    self._error = ConnectionError("WebSocket closed by server")
                    with suppress(asyncio.QueueFull):
                        self._messages.put_nowait(self._error)
                    return
                if opcode in (0x0, 0x1, 0x2):
                    if payload:
                        buf.extend(payload)
                    if fin:
                        message = bytes(buf).decode("utf-8")
                        buf.clear()
                        await self._messages.put(message)
        except asyncio.CancelledError:
            raise
        except (
            OSError,
            asyncio.IncompleteReadError,
            RuntimeError,
            UnicodeDecodeError,
            struct.error,
        ) as exc:
            self.closed = True
            self._error = exc
            with suppress(asyncio.QueueFull):
                self._messages.put_nowait(exc)

    async def send_json(self, data: dict[str, Any]) -> None:
        await self._send_frame(0x1, json.dumps(data).encode("utf-8"))

    async def receive_str(self) -> str:
        if self._messages.empty() and self._error is not None:
            raise self._error
        item = await self._messages.get()
        if isinstance(item, BaseException):
            raise item
        return item

    async def close(self, *, timeout_s: float = 2.0) -> None:
        if not self.closed:
            self.closed = True
            with suppress(Exception):
                await asyncio.wait_for(self._send_frame(0x8, b""), timeout=timeout_s)
        if not self._reader_task.done():
            self._reader_task.cancel()
            with suppress(asyncio.CancelledError, Exception):
                await self._reader_task
        self._writer.close()
        try:
            await asyncio.wait_for(self._writer.wait_closed(), timeout=timeout_s)
        except (TimeoutError, OSError):
            self._writer.transport.abort()
        except BaseException:
            self._writer.transport.abort()
            raise


class _OpenEnvClient:
    """Thin WebSocket + HTTP client for OpenEnv's `/schema` and `/ws` protocol."""

    def __init__(
        self,
        base_url: str,
        *,
        runner: _UVProcess | _DockerProcess | None = None,
        connect_timeout_s: float = 30.0,
        message_timeout_s: float = 60.0,
    ) -> None:
        self.base_url = _http_base_url(base_url)
        self._ws_url = _ws_url(base_url)
        self._runner = runner
        self._connect_timeout_s = connect_timeout_s
        self._message_timeout_s = message_timeout_s
        self._ws: _WebSocket | None = None

    @classmethod
    async def from_env(
        cls, repo_id: str, *, use_docker: bool = False, **provider_kwargs: Any
    ) -> _OpenEnvClient:
        kwargs = dict(provider_kwargs)
        if "provider" in kwargs:
            raise ValueError(
                "The `provider` argument is not supported; pass `use_docker=True` "
                "or `base_url` to connect to a remote OpenEnv server."
            )
        port = kwargs.pop("port", None)
        env_vars = kwargs.pop("env_vars", None)
        workers = kwargs.pop("workers", 1)
        context_timeout_s = kwargs.pop("context_timeout_s", 60.0)
        if use_docker:
            tag = kwargs.pop("tag", "latest")
            image = f"registry.hf.space/{repo_id.replace('/', '-')}:{tag}"
            runner: _UVProcess | _DockerProcess = _DockerProcess(
                image=image,
                port=port,
                env_vars=env_vars,
                context_timeout_s=context_timeout_s,
            )
        else:
            project_path = (
                kwargs.pop("project_path", None)
                or f"git+https://huggingface.co/spaces/{repo_id}"
            )
            runner = _UVProcess(
                project_path=project_path,
                app=kwargs.pop("app", "server.app:app"),
                host=kwargs.pop("host", "127.0.0.1"),
                reload=kwargs.pop("reload", False),
                env_vars=env_vars,
                context_timeout_s=context_timeout_s,
                port=port,
                workers=workers,
            )
        base_url = await runner.start()
        return cls(base_url, runner=runner)

    async def __aenter__(self) -> Self:
        try:
            self._ws = await _WebSocket.connect(
                self._ws_url,
                connect_timeout_s=self._connect_timeout_s,
            )
        except Exception as exc:
            await run_shielded(self.aclose())
            raise ConnectionError(
                f"Failed to connect to {self._ws_url}: {exc}"
            ) from exc
        except BaseException:
            await run_shielded(self.aclose())
            raise
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        try:
            if self._ws is not None:
                ws, self._ws = self._ws, None
                if not ws.closed:
                    with suppress(Exception):
                        await asyncio.wait_for(
                            ws.send_json({"type": "close"}), timeout=2.0
                        )
                with suppress(Exception):
                    await ws.close(timeout_s=2.0)
        finally:
            if self._runner is not None:
                runner, self._runner = self._runner, None
                await runner.stop()

    async def _rpc(self, payload: dict[str, Any]) -> _StepResult:
        assert self._ws is not None
        deadline = time.monotonic() + self._message_timeout_s
        await asyncio.wait_for(
            self._ws.send_json(payload),
            timeout=max(0.0, deadline - time.monotonic()),
        )
        raw = await asyncio.wait_for(
            self._ws.receive_str(),
            timeout=max(0.0, deadline - time.monotonic()),
        )
        response = json.loads(raw)
        if response.get("type") == "error":
            err = response.get("data", {})
            raise RuntimeError(
                f"Server error: {err.get('message', 'Unknown error')} "
                f"(code: {err.get('code', 'UNKNOWN')})"
            )
        data = response.get("data", {})
        return _StepResult(
            observation=data.get("observation", {}),
            reward=data.get("reward"),
            done=bool(data.get("done", False)),
        )

    async def reset(self, **kwargs: Any) -> _StepResult:
        return await self._rpc({"type": "reset", "data": kwargs})

    async def step(self, action: dict[str, Any]) -> _StepResult:
        return await self._rpc({"type": "step", "data": action})


class OpenEnvEnvConfig(vf.EnvConfig):
    player: vf.AgentConfig = vf.AgentConfig()


class OpenEnvEnv(vf.Env[OpenEnvEnvConfig]):
    async def run(self, task, agents):
        data = task.data
        if data.base_url:
            client = _OpenEnvClient(data.base_url)
        else:
            assert data.env is not None
            client = await _OpenEnvClient.from_env(
                data.env, use_docker=data.use_docker, **data.provider_kwargs
            )
        total = 0.0
        async with client:
            async with httpx.AsyncClient(timeout=10) as http:
                response = await http.get(f"{client.base_url}/schema")
                response.raise_for_status()
            action_schema = response.json()["action"]
            if action_schema.get("title") in {
                "Action",
                "CallToolAction",
                "ListToolsAction",
            }:
                # Generic MCP Action omits how to call the tools it advertises.
                result = await client.step({"type": "list_tools"})
                action_schema = _CALL_TOOL_ACTION_SCHEMA | {
                    "available_tools": result.observation["tools"]
                }
            result = await client.reset(**data.reset)

            def payload() -> str:
                return json.dumps(
                    {
                        "observation": result.observation,
                        "action_schema": action_schema,
                    },
                    ensure_ascii=False,
                )

            async with agents.player.interaction(task) as interaction:
                segment = await interaction.turn(payload())
                while not segment.terminated and not result.done:
                    action = segment.last_reply.strip()
                    if not action:
                        # No action can advance OpenEnv. End this run explicitly
                        # instead of replaying the same observation forever when
                        # the agent has no turn or episode cap.
                        interaction.trace.stop("empty_action")
                        break
                    result = await client.step(parse_action(action, action_schema))
                    # OpenEnv reports per-step rewards; v1 scores their total.
                    total += result.reward or 0.0
                    if result.done:
                        break
                    segment = await interaction.turn(payload())
        trace = interaction.trace
        trace.record_reward("openenv_reward", total)


class OpenEnvTaskset(vf.Taskset[OpenEnvTask, OpenEnvConfig]):
    def load(self) -> Iterator[OpenEnvTask]:
        config = self.config
        source = config.base_url or config.env
        for idx, reset in enumerate(config.resets):
            yield OpenEnvTask(
                OpenEnvData(
                    name=f"{source}#{idx}",
                    prompt=None,
                    env=config.env,
                    base_url=config.base_url,
                    use_docker=config.use_docker,
                    provider_kwargs=config.provider_kwargs,
                    reset=reset,
                ),
                config.task,
            )
