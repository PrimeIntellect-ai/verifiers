"""Prime-VM interception server: runs aiohttp inside a Prime VM on the rollout LAN.

Prime rollouts reach interception at `http://<vm-id>.sandbox.internal:<port>` instead of
opening a public `PrimeTunnel`. The VM runs aiohttp on `0.0.0.0:0` and forwards every HTTP
request over binary-framed, write-batched stdio RPC (`FramedRPC`) to a host-side loopback
`InterceptionServer`.
"""

from __future__ import annotations

import asyncio
import contextlib
import secrets
from collections import deque
from collections.abc import AsyncIterator, Collection
from contextlib import asynccontextmanager
from typing import Any

import httpx

from verifiers.v1.configs.deployment import HARNESS_IMAGE
from verifiers.v1.configs.interception import InterceptionServerConfig
from verifiers.v1.configs.runtime import PrimeConfig
from verifiers.v1.errors import InterceptionError
from verifiers.v1.interception import rpc as _rpc_mod
from verifiers.v1.interception.base import Interception, Slot
from verifiers.v1.interception.rpc import FramedRPC
from verifiers.v1.interception.server import (
    _HOP_HEADERS,
    SERVER_HEADER,
    InterceptionServer,
)
from verifiers.v1.runtimes import PrimeBackend, make_backend
from verifiers.v1.runtimes.backends.prime import leased_client
from verifiers.v1.runtimes.private_network import INTERCEPTION_TAG, keepalive, lan_host
from verifiers.v1.session import RolloutSession
from verifiers.v1.utils.aio import run_shielded
from verifiers.v1.utils.logging import clip, get_logger

logger = get_logger(__name__)

MAX_LANS_PER_SANDBOX = 32
"""Prime Sandboxes hard limit on simultaneous LAN network memberships per VM."""

_STREAM_CHUNK_SIZE = 65536


_VM_HTTP_MAIN = r"""
from aiohttp import web

MAX_REQUEST_BODY = 1024**3


async def _main():
    # Reserve stdout exclusively for framed binary RPC packets.
    rpc_out_fd = os.dup(sys.stdout.fileno())
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    rpc_writer_file = os.fdopen(rpc_out_fd, "wb")

    loop = asyncio.get_running_loop()
    reader = asyncio.StreamReader(limit=MAX_FRAME + 16)
    read_transport, _ = await loop.connect_read_pipe(
        lambda: asyncio.StreamReaderProtocol(reader), sys.stdin.buffer
    )
    write_transport, write_protocol = await loop.connect_write_pipe(
        asyncio.streams.FlowControlMixin, rpc_writer_file
    )
    writer = asyncio.StreamWriter(write_transport, write_protocol, None, loop)

    async def chunks():
        while data := await reader.read(65536):
            yield data

    async def write(packet):
        writer.write(packet)
        await writer.drain()

    streams = {}
    next_stream_id = 0

    async def handle_rpc(op, params, payload):
        if op == "http_chunk":
            queue = streams.get(params["stream_id"])
            if queue is not None:
                await queue.put((params, payload))
            return None
        raise ValueError(f"unknown op {op!r}")

    rpc = FramedRPC(chunks(), write, handle_rpc)

    async def handle_http(request):
        nonlocal next_stream_id
        raw = await request.read() if request.can_read_body else b""
        next_stream_id += 1
        stream_id = str(next_stream_id)
        queue = asyncio.Queue(maxsize=64)
        streams[stream_id] = queue
        sent_request = False
        finished = False
        try:
            sent_request = True
            try:
                init, body = await rpc.call_binary(
                    "http_request",
                    payload=raw,
                    stream_id=stream_id,
                    method=request.method,
                    path=request.path,
                    query=request.rel_url.raw_query_string,
                    headers=[[k, v] for k, v in request.headers.items()],
                )
            except Exception as error:
                finished = True
                return web.Response(
                    status=502,
                    text=str(error),
                    headers={"x-vf-interception": "1"},
                )

            if not init.get("stream"):
                finished = True
                resp = web.Response(status=init["status"], body=body)
                for name, value in init.get("headers") or ():
                    if name.lower() != "content-length":
                        resp.headers.add(name, value)
                return resp

            stream = web.StreamResponse(status=init["status"])
            for name, value in init.get("headers") or ():
                if name.lower() != "content-length":
                    stream.headers.add(name, value)
            await stream.prepare(request)
            while True:
                if request.transport is None or request.transport.is_closing():
                    break
                try:
                    meta, chunk = await asyncio.wait_for(queue.get(), timeout=0.25)
                except TimeoutError:
                    continue
                if chunk:
                    await stream.write(chunk)
                if meta.get("error"):
                    if request.transport is not None:
                        request.transport.close()
                    finished = True
                    break
                if meta.get("eof"):
                    await stream.write_eof()
                    finished = True
                    break
            return stream
        finally:
            streams.pop(stream_id, None)
            if sent_request and not finished:
                await rpc.notify("http_cancel", stream_id=stream_id)

    app = web.Application(client_max_size=MAX_REQUEST_BODY)
    app.router.add_route("*", "/{tail:.*}", handle_http)

    runner = web.AppRunner(app, access_log=None)
    await runner.setup()
    try:
        site = web.TCPSite(runner, "0.0.0.0", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]
        await rpc.notify("ready", port=port)
        await rpc.wait_closed()
    finally:
        await runner.cleanup()
        read_transport.close()
        writer.close()


asyncio.run(_main())
"""


def _vm_server_bootstrap() -> str:
    from pathlib import Path

    rpc_source = Path(_rpc_mod.__file__).read_text(encoding="utf-8")
    return f"{rpc_source}\nimport os, sys\n{_VM_HTTP_MAIN}"


class PrimeLanInterceptionServer(Interception):
    """Interception server exposed on a Prime VM over rollout LANs, delegating to host `_host`."""

    def __init__(
        self,
        config: PrimeConfig | None = None,
        state_service_secrets: Collection[str] = (),
    ) -> None:
        super().__init__(requires_tunnel=False, uses_prime_lan=True)
        self.vm_config = config or PrimeConfig(image=HARNESS_IMAGE, cpu=2.0, memory=4.0)
        self.name = f"vf-interception-{secrets.token_hex(4)}"
        self.state_service_secrets = frozenset(state_service_secrets)
        self._host = InterceptionServer(
            InterceptionServerConfig(),
            requires_tunnel=False,
            state_service_secrets=state_service_secrets,
        )
        self.healthy = True
        self.backend: PrimeBackend | None = None
        self.sandbox_id: str | None = None
        self.port = 0
        self.base_url = ""
        self._rpc: FramedRPC | None = None
        self._http: httpx.AsyncClient | None = None
        self._ready = asyncio.Event()
        self._stream_tasks: dict[str, asyncio.Task] = {}
        self._cancelled_streams: deque[str] = deque(maxlen=1024)
        self._joined_lans: dict[str, int] = {}
        self._lan_locks: dict[str, asyncio.Lock] = {}

    @property
    def sessions(self) -> dict[str, RolloutSession]:
        return self._host.sessions

    @property
    def load(self) -> int:
        return self._host.load

    @property
    def lan_count(self) -> int:
        return len(self._joined_lans)

    def has_capacity(self, multiplex: int) -> bool:
        return (
            self.healthy
            and self.load < multiplex
            and self.lan_count < MAX_LANS_PER_SANDBOX
        )

    def _handle_vm_gone(self, reason: str) -> None:
        if not self.healthy:
            return
        self.healthy = False
        logger.error("Lost Prime LAN interception VM %s - %s", self.sandbox_id, reason)
        for session in list(self._host.sessions.values()):
            session.error = InterceptionError(f"interception VM lost: {reason}")
            session.release()

    async def start(self) -> None:
        await self.stack.enter_async_context(self._host)
        self._http = await self.stack.enter_async_context(
            httpx.AsyncClient(
                base_url=self._host.base_url,
                timeout=httpx.Timeout(None, connect=5.0),
                limits=httpx.Limits(max_connections=None, max_keepalive_connections=64),
                trust_env=False,
            )
        )

        backend = make_backend(self.vm_config, name=self.name)
        assert isinstance(backend, PrimeBackend)
        self.backend = backend
        self.stack.push_async_callback(backend.stop)
        await backend.start()
        assert backend.info.id is not None
        self.sandbox_id = backend.info.id
        await self.stack.enter_async_context(keepalive(backend))

        runtime = backend.bind()
        script_path = "/tmp/vf-interception-server.py"
        await runtime.write(script_path, _vm_server_bootstrap().encode("utf-8"))
        # Zero extra RTT when `aiohttp` is already baked into the image; fall back to
        # installing it once on older images so the VM still boots cleanly.
        boot_cmd = (
            '(python3 -c "import aiohttp" >/dev/null 2>&1 || '
            "(if command -v uv >/dev/null 2>&1; then "
            "uv pip install --system --no-cache 'aiohttp>=3.14.1' >/dev/null; "
            "else python3 -m pip install --quiet 'aiohttp>=3.14.1'; fi)) && "
            f"exec python3 -u {script_path}"
        )
        process = await runtime.exec(["sh", "-c", boot_cmd], {})
        stderr_tail = bytearray()

        async def drain_stderr() -> None:
            with contextlib.suppress(Exception):
                async for chunk in process.stderr:
                    stderr_tail.extend(chunk)
                    del stderr_tail[:-4000]

        stderr_task = asyncio.create_task(drain_stderr())
        rpc = FramedRPC(process.stdout, process.write, self._handle_rpc)
        self._rpc = rpc

        async def watch_rpc() -> None:
            error = await rpc.wait_closed()
            if self.healthy:
                detail = stderr_tail.decode("utf-8", errors="replace").strip()
                self._handle_vm_gone(detail or str(error or "RPC closed"))

        watch_task = asyncio.create_task(watch_rpc())

        async def cleanup_process() -> None:
            watch_task.cancel()
            await rpc.close()
            with contextlib.suppress(Exception):
                await process.kill()
            stderr_task.cancel()
            await asyncio.gather(watch_task, stderr_task, return_exceptions=True)
            for task in list(self._stream_tasks.values()):
                task.cancel()
            await asyncio.gather(*self._stream_tasks.values(), return_exceptions=True)
            self._stream_tasks.clear()

        self.stack.push_async_callback(cleanup_process)

        try:
            async with asyncio.timeout(60):
                ready_wait = asyncio.create_task(self._ready.wait())
                await asyncio.wait(
                    {ready_wait, watch_task}, return_when=asyncio.FIRST_COMPLETED
                )
                if not ready_wait.done():
                    ready_wait.cancel()
                    await asyncio.gather(ready_wait, return_exceptions=True)
                if not self._ready.is_set():
                    detail = stderr_tail.decode("utf-8", errors="replace").strip()
                    raise InterceptionError(
                        f"Prime interception VM exited before ready: {clip(detail)}"
                    )
        except TimeoutError as error:
            detail = stderr_tail.decode("utf-8", errors="replace").strip()
            raise InterceptionError(
                f"Prime interception VM did not start within 60s: {clip(detail)}"
            ) from error

        self.base_url = f"http://{lan_host(backend)}:{self.port}"
        logger.info(
            "Started Prime LAN interception server vm=%s url=%s",
            self.sandbox_id,
            self.base_url,
        )
        self.stack.callback(
            logger.info,
            "Stopped Prime LAN interception server vm=%s url=%s",
            self.sandbox_id,
            self.base_url,
        )

    async def attach_lan(self, network_id: str) -> None:
        """Join this interception VM to `network_id` as `tag:vf-interception`."""
        if not self.sandbox_id:
            raise InterceptionError("Prime LAN interception VM is not started")
        lock = self._lan_locks.setdefault(network_id, asyncio.Lock())
        async with lock:
            if network_id in self._joined_lans:
                self._joined_lans[network_id] += 1
                return
            async with leased_client() as client:
                await client._join_lan(network_id, self.sandbox_id, [INTERCEPTION_TAG])
            self._joined_lans[network_id] = 1

    async def detach_lan(self, network_id: str) -> None:
        """Leave `network_id` once its last rollout releases it."""
        if not self.sandbox_id:
            return
        lock = self._lan_locks.get(network_id)
        if lock is None:
            return
        async with lock:
            count = self._joined_lans.get(network_id, 0)
            if count <= 1:
                self._joined_lans.pop(network_id, None)
                try:
                    async with leased_client() as client:
                        await client.remove_lan_member(network_id, self.sandbox_id)
                except Exception:
                    logger.debug(
                        "Failed to remove interception VM %s from LAN %s",
                        self.sandbox_id,
                        network_id,
                        exc_info=True,
                    )
                if not lock.locked() and network_id not in self._joined_lans:
                    self._lan_locks.pop(network_id, None)
            else:
                self._joined_lans[network_id] = count - 1
        if (
            self._lan_locks.get(network_id) is lock
            and not lock.locked()
            and network_id not in self._joined_lans
        ):
            self._lan_locks.pop(network_id, None)

    def register(self, session: RolloutSession) -> tuple[str, str]:
        if not self.healthy:
            raise InterceptionError("Prime LAN interception VM lost")
        model_secret, state_secret = self._host.register(session)
        if not session.judge_only:
            session.local_state_base = self._host.base_url or None
            host_proxy = session.proxy_mcp
            if host_proxy is not None:

                @asynccontextmanager
                async def lan_proxy_mcp(url: str, secret: str) -> AsyncIterator[str]:
                    async with host_proxy(url, secret) as local_url:
                        suffix = local_url.removeprefix(self._host.base_url.rstrip("/"))
                        yield f"{self.base_url.rstrip('/')}{suffix}"

                session.proxy_mcp = lan_proxy_mcp
        return model_secret, state_secret

    def unregister(self, model_secret: str, state_secret: str) -> None:
        session = self._host.sessions.get(model_secret)
        if session is not None:
            session.local_state_base = None
        self._host.unregister(model_secret, state_secret)

    @asynccontextmanager
    async def acquire(
        self,
        session: RolloutSession,
        *,
        lan_network_id: str | None = None,
    ) -> AsyncIterator[Slot]:
        model_secret, state_secret = self.register(session)
        attached = False
        try:
            if lan_network_id is not None:
                await self.attach_lan(lan_network_id)
                attached = True
            yield self.base_url, model_secret, state_secret
        finally:
            self.unregister(model_secret, state_secret)
            if attached and lan_network_id is not None:
                await run_shielded(self.detach_lan(lan_network_id))

    async def _handle_rpc(self, op: str, params: dict[str, Any], payload: bytes) -> Any:
        if op == "ready":
            self.port = int(params["port"])
            self._ready.set()
            return None
        if op == "http_request":
            return await self._handle_http_request(params, payload)
        if op == "http_cancel":
            stream_id = str(params.get("stream_id", ""))
            task = self._stream_tasks.pop(stream_id, None)
            if task is not None and not task.done():
                task.cancel()
            elif stream_id:
                self._cancelled_streams.append(stream_id)
            return None
        raise ValueError(f"unknown interception RPC op {op!r}")

    async def _handle_http_request(
        self, params: dict[str, Any], payload: bytes
    ) -> tuple[dict[str, Any], bytes]:
        assert self._http is not None
        stream_id = str(params["stream_id"])
        method = str(params["method"])
        path = str(params["path"])
        query = str(params.get("query") or "")
        url = f"{path}?{query}" if query else path

        headers = httpx.Headers([(k, v) for k, v in (params.get("headers") or ())])
        blocked = _HOP_HEADERS | set(
            map(str.strip, headers.get("connection", "").lower().split(","))
        )
        # Preserve `content-encoding`: VM aiohttp reads raw bytes without decompressing.
        for name in blocked | {"host", "content-length"}:
            headers.pop(name, None)

        request = self._http.build_request(
            method, url, headers=headers, content=payload
        )
        response = await self._http.send(request, stream=True)
        close_now = True
        try:
            resp_blocked = _HOP_HEADERS | set(
                map(
                    str.strip, response.headers.get("connection", "").lower().split(",")
                )
            )
            resp_headers = [
                [name, value]
                for name, value in response.headers.multi_items()
                if name.lower() not in resp_blocked
            ]
            if not any(k.lower() == SERVER_HEADER for k, _ in resp_headers):
                resp_headers.append([SERVER_HEADER, "1"])

            content_type = response.headers.get("content-type", "").lower()
            is_stream = response.headers.get("content-length") is None and (
                path.startswith(("/mcp/", "/execution/stream"))
                or "text/event-stream" in content_type
            )
            if not is_stream:
                chunks = [chunk async for chunk in response.aiter_raw()]
                return (
                    {
                        "status": response.status_code,
                        "headers": resp_headers,
                        "stream": False,
                    },
                    b"".join(chunks),
                )

            if stream_id in self._cancelled_streams:
                return (
                    {
                        "status": response.status_code,
                        "headers": resp_headers,
                        "stream": False,
                    },
                    b"",
                )

            async def pump() -> None:
                rpc = self._rpc
                try:
                    async for chunk in response.aiter_raw():
                        if rpc is None or rpc.closed:
                            break
                        await rpc.notify(
                            "http_chunk", payload=chunk, stream_id=stream_id
                        )
                    if rpc is not None and not rpc.closed:
                        await rpc.notify("http_chunk", stream_id=stream_id, eof=True)
                except httpx.TransportError:
                    if rpc is not None and not rpc.closed:
                        await rpc.notify("http_chunk", stream_id=stream_id, error=True)
                except asyncio.CancelledError:
                    raise
                finally:
                    self._stream_tasks.pop(stream_id, None)
                    await run_shielded(response.aclose())

            close_now = False
            self._stream_tasks[stream_id] = asyncio.create_task(pump())
            return (
                {
                    "status": response.status_code,
                    "headers": resp_headers,
                    "stream": True,
                },
                b"",
            )
        finally:
            if close_now:
                await run_shielded(response.aclose())
