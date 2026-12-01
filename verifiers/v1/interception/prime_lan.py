"""Prime-VM interception server: runs aiohttp inside a Prime VM on the rollout LAN.

Instead of opening a public `PrimeTunnel` back to the evaluator host, Prime rollouts
reach the interception server over their private LAN at
`http://<vm-id>.sandbox.internal:<port>`. The VM runs an aiohttp listener on
`0.0.0.0:0` and forwards every HTTP request over a binary-framed, write-batched stdio
RPC pipe (`FramedRPC`) to a host-side loopback `InterceptionServer`.

Delegating directly to `InterceptionServer` keeps one source of truth for model
dialects, `EvalClient` / `TrainClient`, `session.flowing` / `session.committing()`,
`x-vf-interception`, `judge_only`, tool gates, `/execution`, `/state`, `/task`, and
`/mcp/{capability}` — while keeping the env worker, ZMQ, renderers, and local vLLM on
the host/training cluster.

Each VM joins at most `MAX_LANS_PER_SANDBOX` (32) rollout LANs concurrently. The
`PrimeLanInterceptionPool` warms one VM and scales horizontally as concurrent Prime
rollouts grow, reusing each VM across rollouts until teardown.
"""

from __future__ import annotations

import asyncio
import contextlib
import secrets
from collections.abc import AsyncIterator, Collection
from contextlib import asynccontextmanager
from typing import Any

import httpx

from verifiers.v1.configs.deployment import HARNESS_IMAGE
from verifiers.v1.configs.interception import InterceptionServerConfig
from verifiers.v1.configs.runtime import PrimeConfig
from verifiers.v1.errors import InterceptionError, SandboxError
from verifiers.v1.interception.base import Interception, Slot
from verifiers.v1.interception.rpc import FramedRPC
from verifiers.v1.interception.server import InterceptionServer
from verifiers.v1.runtimes import PrimeBackend, make_backend
from verifiers.v1.runtimes.backends.prime import leased_client
from verifiers.v1.runtimes.private_network import INTERCEPTION_TAG, keepalive, lan_host
from verifiers.v1.session import RolloutSession
from verifiers.v1.utils.aio import run_shielded
from verifiers.v1.utils.logging import clip, get_logger, isolated

logger = get_logger(__name__)

MAX_LANS_PER_SANDBOX = 32
"""Prime Sandboxes hard limit on simultaneous LAN network memberships per VM."""

_STREAM_CHUNK_SIZE = 65536
_HOP_HEADERS = {
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "proxy-connection",
    "te",
    "trailer",
    "transfer-encoding",
    "upgrade",
}


def _default_interception_vm_config() -> PrimeConfig:
    return PrimeConfig(image=HARNESS_IMAGE, cpu=2.0, memory=4.0)


# ---------------------------------------------------------------------------
# VM-side HTTP front-end (executed inside the Prime VM)
# ---------------------------------------------------------------------------


_VM_SERVER_BOOTSTRAP = r"""
import asyncio
import contextlib
import json
import os
import sys

from aiohttp import web

MAX_FRAME = 64 * 1024 * 1024
MAX_WRITE_BATCH = 4 * 1024 * 1024
MAX_REQUEST_BODY = 1024**3
HEALTH_PATH = "/vf/health"


def encode_frame(header, payload=b""):
    hdr = json.dumps(header, separators=(",", ":")).encode()
    if len(hdr) + len(payload) > MAX_FRAME:
        raise RuntimeError("interception RPC frame exceeds 64 MiB")
    return len(hdr).to_bytes(4, "big") + len(payload).to_bytes(4, "big") + hdr + payload


async def iter_frames(chunks):
    buf = bytearray()
    async for chunk in chunks:
        buf.extend(chunk)
        while len(buf) >= 8:
            hsz = int.from_bytes(buf[:4], "big")
            psz = int.from_bytes(buf[4:8], "big")
            total = hsz + psz
            if total > MAX_FRAME:
                raise RuntimeError("interception RPC frame exceeds 64 MiB")
            if len(buf) < 8 + total:
                break
            hdr = json.loads(buf[8 : 8 + hsz])
            payload = bytes(buf[8 + hsz : 8 + total])
            del buf[: 8 + total]
            yield hdr, payload
    if buf:
        raise RuntimeError("incomplete interception RPC frame")


class RPCError(Exception):
    def __init__(self, payload):
        self.payload = payload
        super().__init__(str(payload))


class FramedRPC:
    def __init__(self, chunks, write, handler):
        self._chunks = chunks
        self._write = write
        self._handler = handler
        self._pending = {}
        self._tasks = set()
        self._out_queue = asyncio.Queue()
        self._closed = None
        self._next_id = 0
        self._writer = asyncio.create_task(self._write_loop())
        self._reader = asyncio.create_task(self._read_loop())

    async def _write_loop(self):
        try:
            while True:
                first = await self._out_queue.get()
                batch = bytearray(first)
                while not self._out_queue.empty() and len(batch) < MAX_WRITE_BATCH:
                    batch.extend(self._out_queue.get_nowait())
                await self._write(bytes(batch))
        except asyncio.CancelledError:
            raise
        except BaseException as error:
            self._fail(error)

    def _fail(self, error):
        if self._closed is None:
            self._closed = error
        for fut in list(self._pending.values()):
            if not fut.done():
                fut.set_exception(error)

    def _enqueue(self, header, payload=b""):
        if self._closed is not None:
            raise self._closed
        self._out_queue.put_nowait(encode_frame(header, payload))

    async def _dispatch(self, header, payload):
        req_id = header.get("id")
        try:
            result = await self._handler(header["op"], header.get("params") or {}, payload)
        except Exception as error:
            if req_id is not None:
                with contextlib.suppress(Exception):
                    self._enqueue(
                        {
                            "reply": req_id,
                            "error": {"type": type(error).__name__, "message": str(error)},
                        }
                    )
            return
        if req_id is not None:
            with contextlib.suppress(Exception):
                self._enqueue({"reply": req_id, "result": result})

    async def _read_loop(self):
        try:
            async for header, payload in iter_frames(self._chunks):
                if "reply" in header:
                    fut = self._pending.get(header["reply"])
                    if fut is not None and not fut.done():
                        if "error" in header:
                            fut.set_exception(RPCError(header["error"]))
                        else:
                            fut.set_result((header.get("result"), payload))
                elif "op" in header:
                    task = asyncio.create_task(self._dispatch(header, payload))
                    self._tasks.add(task)
                    task.add_done_callback(self._tasks.discard)
            raise EOFError("RPC stream closed")
        except BaseException as error:
            self._fail(error)

    async def call_binary(self, op, payload=b"", **params):
        if self._closed is not None:
            raise self._closed
        self._next_id += 1
        req_id = str(self._next_id)
        fut = asyncio.get_running_loop().create_future()
        self._pending[req_id] = fut
        try:
            self._enqueue({"id": req_id, "op": op, "params": params}, payload)
            return await fut
        finally:
            self._pending.pop(req_id, None)

    async def notify(self, op, payload=b"", **params):
        if self._closed is not None:
            return
        with contextlib.suppress(Exception):
            self._enqueue({"op": op, "params": params}, payload)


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
    stop_event = asyncio.Event()

    async def handle_rpc(op, params, payload):
        if op == "http_chunk":
            queue = streams.get(params["stream_id"])
            if queue is not None:
                await queue.put((params, payload))
            return None
        if op == "shutdown":
            stop_event.set()
            return {"ok": True}
        raise ValueError(f"unknown op {op!r}")

    rpc = FramedRPC(chunks(), write, handle_rpc)

    async def handle_health(request):
        resp = web.Response(text="ok", headers={"x-vf-interception": "1"})
        resp.force_close()
        return resp

    async def handle_http(request):
        raw = await request.read() if request.can_read_body else b""
        stream_id = f"r-{id(request)}-{loop.time()}"
        queue = asyncio.Queue()
        streams[stream_id] = queue
        streaming_started = False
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
            if not init.get("stream"):
                resp = web.Response(status=init["status"], body=body)
                for name, value in init.get("headers") or ():
                    low = name.lower()
                    if low == "content-length":
                        continue
                    resp.headers.add(name, value)
                return resp

            stream = web.StreamResponse(status=init["status"])
            for name, value in init.get("headers") or ():
                low = name.lower()
                if low == "content-length":
                    continue
                stream.headers.add(name, value)
            await stream.prepare(request)
            streaming_started = True
            while True:
                if request.transport is None or request.transport.is_closing():
                    await rpc.notify("http_cancel", stream_id=stream_id)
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
                    break
                if meta.get("eof"):
                    await stream.write_eof()
                    break
            return stream
        except ConnectionResetError:
            await rpc.notify("http_cancel", stream_id=stream_id)
            raise
        finally:
            streams.pop(stream_id, None)
            if streaming_started:
                await rpc.notify("http_cancel", stream_id=stream_id)

    app = web.Application(client_max_size=MAX_REQUEST_BODY)
    app.router.add_get(HEALTH_PATH, handle_health)
    app.router.add_route("*", "/{tail:.*}", handle_http)

    runner = web.AppRunner(app, access_log=None)
    await runner.setup()
    try:
        site = web.TCPSite(runner, "0.0.0.0", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]
        await rpc.notify("ready", port=port)
        stop_wait = asyncio.create_task(stop_event.wait())
        done, pending = await asyncio.wait(
            {rpc._reader, stop_wait}, return_when=asyncio.FIRST_COMPLETED
        )
        for task in pending:
            task.cancel()
        await asyncio.gather(*pending, return_exceptions=True)
    finally:
        await runner.cleanup()
        read_transport.close()
        writer.close()


asyncio.run(_main())
"""


# ---------------------------------------------------------------------------
# Host-side controller for one Prime interception VM
# ---------------------------------------------------------------------------


class PrimeLanInterceptionServer(Interception):
    """An interception server exposed on a Prime VM over rollout LANs.

    All interception logic runs in a loopback host `InterceptionServer` (`self._host`),
    keeping one implementation of dialects, `EvalClient` / `TrainClient`, `flowing` /
    `committing`, `judge_only`, `x-vf-interception`, `/tool`, `/execution`, `/state`,
    `/task`, and `/mcp/{capability}`. The Prime VM runs aiohttp on `0.0.0.0:0` and
    tunnels LAN HTTP traffic to `self._host` over a binary-framed, write-batched stdio
    RPC pipe (`FramedRPC`).
    """

    def __init__(
        self,
        config: PrimeConfig | None = None,
        state_service_secrets: Collection[str] = (),
        *,
        name: str | None = None,
    ) -> None:
        super().__init__(requires_tunnel=False)
        self.vm_config = config or _default_interception_vm_config()
        self.name = name or f"vf-interception-{secrets.token_hex(4)}"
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
        self.local_state_url = ""
        self._rpc: FramedRPC | None = None
        self._http: httpx.AsyncClient | None = None
        self._ready = asyncio.Event()
        self._stream_tasks: dict[str, asyncio.Task] = {}
        self._joined_lans: dict[str, int] = {}
        self._lan_locks: dict[str, asyncio.Lock] = {}
        self._lan_count_lock = asyncio.Lock()

    @property
    def sessions(self) -> dict[str, RolloutSession]:
        return self._host.sessions

    @property
    def load(self) -> int:
        return self._host.load

    @property
    def lan_count(self) -> int:
        return len(self._joined_lans)

    @property
    def lan_member(self) -> tuple[str, int]:
        """`(sandbox_id, port)` of this VM on Prime LANs."""
        if not self.sandbox_id or not self.port:
            raise InterceptionError("Prime LAN interception VM is not started")
        return self.sandbox_id, self.port

    def _handle_vm_gone(self, reason: str) -> None:
        if not self.healthy:
            return
        self.healthy = False
        logger.error("Lost Prime LAN interception VM %s - %s", self.sandbox_id, reason)
        for session in list(self._host.sessions.values()):
            session.error = InterceptionError(f"interception VM lost: {reason}")
            session.release()

    async def start(self) -> None:
        # 1. Start the host-side loopback InterceptionServer + local HTTPX client.
        await self.stack.enter_async_context(self._host)
        self.local_state_url = self._host.base_url
        self._http = await self.stack.enter_async_context(
            httpx.AsyncClient(
                base_url=self._host.base_url,
                timeout=httpx.Timeout(None, connect=5.0),
                limits=httpx.Limits(max_connections=None, max_keepalive_connections=64),
                trust_env=False,
            )
        )

        # 2. Boot the Prime interception VM and start its binary-framed HTTP front-end.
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
        await runtime.write(script_path, _VM_SERVER_BOOTSTRAP.encode("utf-8"))
        check = await runtime.run(["python3", "-c", "import aiohttp"], {})
        if check.exit_code != 0:
            install_cmd = (
                "if command -v uv >/dev/null 2>&1; then "
                "uv pip install --system --no-cache 'aiohttp>=3.14.1'; "
                "else python3 -m pip install --quiet 'aiohttp>=3.14.1'; fi"
            )
            install = await runtime.run(["sh", "-c", install_cmd], {})
            if install.exit_code != 0:
                raise SandboxError(
                    "failed to install aiohttp in Prime interception VM: "
                    f"{clip((install.stderr or install.stdout).strip())}"
                )

        process = await runtime.exec(["python3", "-u", script_path], {})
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
            with contextlib.suppress(Exception):
                if not rpc.closed:
                    async with asyncio.timeout(2):
                        await rpc.call("shutdown")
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
        async with self._lan_count_lock:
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
        async with self._lan_count_lock:
            lock = self._lan_locks.get(network_id)
        if lock is None:
            return
        async with lock:
            count = self._joined_lans.get(network_id, 0)
            if count <= 1:
                self._joined_lans.pop(network_id, None)
                self._lan_locks.pop(network_id, None)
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
            else:
                self._joined_lans[network_id] = count - 1

    def register(self, session: RolloutSession) -> tuple[str, str]:
        if not self.healthy:
            raise InterceptionError("Prime LAN interception VM lost")
        model_secret, state_secret = self._host.register(session)
        if not session.judge_only:
            session.local_state_base = self.local_state_url or None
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
        if lan_network_id is not None:
            await self.attach_lan(lan_network_id)
        model_secret, state_secret = self.register(session)
        try:
            yield self.base_url, model_secret, state_secret
        finally:
            self.unregister(model_secret, state_secret)
            if lan_network_id is not None:
                await run_shielded(self.detach_lan(lan_network_id))

    # --- RPC dispatch from the VM-side HTTP front-end -----------------------

    async def _handle_rpc(self, op: str, params: dict[str, Any], payload: bytes) -> Any:
        if op == "ready":
            self.port = int(params["port"])
            self._ready.set()
            return None
        if op == "http_request":
            return await self._handle_http_request(params, payload)
        if op == "http_cancel":
            task = self._stream_tasks.pop(params.get("stream_id", ""), None)
            if task is not None and not task.done():
                task.cancel()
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

        header_pairs: list[list[str]] = params.get("headers") or []
        headers = httpx.Headers([(k, v) for k, v in header_pairs])
        blocked = _HOP_HEADERS | set(
            map(str.strip, headers.get("connection", "").lower().split(","))
        )
        for name in blocked | {"host", "content-length", "content-encoding"}:
            headers.pop(name, None)

        request = self._http.build_request(
            method, url, headers=headers, content=payload
        )
        response = await self._http.send(request, stream=True)
        resp_blocked = _HOP_HEADERS | set(
            map(str.strip, response.headers.get("connection", "").lower().split(","))
        )
        resp_headers = [
            [name, value]
            for name, value in response.headers.multi_items()
            if name.lower() not in resp_blocked
        ]

        content_type = response.headers.get("content-type", "").lower()
        is_stream = path.startswith("/mcp/") or "text/event-stream" in content_type
        if not is_stream:
            try:
                body = await response.aread()
            finally:
                await response.aclose()
            return (
                {
                    "status": response.status_code,
                    "headers": resp_headers,
                    "stream": False,
                },
                body,
            )

        async def pump() -> None:
            rpc = self._rpc
            try:
                async for chunk in response.aiter_raw(_STREAM_CHUNK_SIZE):
                    if rpc is None or rpc.closed:
                        break
                    await rpc.notify("http_chunk", payload=chunk, stream_id=stream_id)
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

        task = asyncio.create_task(pump())
        self._stream_tasks[stream_id] = task
        return (
            {
                "status": response.status_code,
                "headers": resp_headers,
                "stream": True,
            },
            b"",
        )


class PrimeLanInterceptionPool(Interception):
    """Elastic pool of `PrimeLanInterceptionServer` VMs for Prime LAN rollouts.

    Each VM serves up to `min(multiplex, MAX_LANS_PER_SANDBOX)` concurrent rollout
    LANs simultaneously. Starts warm on `start()` and grows on demand.
    """

    def __init__(
        self,
        *,
        multiplex: int = MAX_LANS_PER_SANDBOX,
        vm_config: PrimeConfig | None = None,
        state_service_secrets: tuple[str, ...] = (),
    ) -> None:
        super().__init__(requires_tunnel=False)
        self.multiplex = max(1, min(multiplex, MAX_LANS_PER_SANDBOX))
        self.vm_config = vm_config or _default_interception_vm_config()
        self.state_service_secrets = state_service_secrets
        self.servers: list[PrimeLanInterceptionServer] = []
        self._lock = asyncio.Lock()
        self._warm_task: asyncio.Task[PrimeLanInterceptionServer] | None = None

    async def start(self) -> None:
        self._warm_task = asyncio.create_task(self._server())

    async def stop(self) -> None:
        if self._warm_task is not None:
            self._warm_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await self._warm_task
        await super().stop()

    async def _free_retired(self) -> None:
        for server in [s for s in self.servers if not s.healthy and s.load == 0]:
            self.servers.remove(server)
            try:
                await run_shielded(server.stop())
            except Exception:
                logger.warning(
                    "Failed to stop a retired Prime LAN interception server",
                    exc_info=True,
                )

    async def _server(self) -> PrimeLanInterceptionServer:
        await self._free_retired()
        for server in self.servers:
            if (
                server.healthy
                and server.load < self.multiplex
                and server.lan_count < MAX_LANS_PER_SANDBOX
            ):
                return server
        server = PrimeLanInterceptionServer(
            self.vm_config,
            self.state_service_secrets,
        )
        with isolated():
            await self.stack.enter_async_context(server)
            self.servers.append(server)
            logger.info(
                "Grew Prime LAN interception pool to %d VM(s) multiplex=%d",
                len(self.servers),
                self.multiplex,
            )
        return server

    @asynccontextmanager
    async def acquire(
        self,
        session: RolloutSession,
        *,
        lan_network_id: str | None = None,
    ) -> AsyncIterator[Slot]:
        if self._warm_task is not None:
            with contextlib.suppress(Exception):
                await asyncio.shield(self._warm_task)
            self._warm_task = None
        async with self._lock:
            server = await self._server()
            if lan_network_id is not None:
                await server.attach_lan(lan_network_id)
            model_secret, state_secret = server.register(session)
        try:
            yield server.base_url, model_secret, state_secret
        finally:
            server.unregister(model_secret, state_secret)
            if lan_network_id is not None:
                await run_shielded(server.detach_lan(lan_network_id))
