from __future__ import annotations

import contextlib
import contextvars
import functools
import hashlib
import hmac
import inspect
import ipaddress
import os
from collections.abc import Callable
from typing import TYPE_CHECKING, ClassVar, Generic, TypeVar
from urllib.parse import parse_qs, urlsplit

from pydantic import TypeAdapter, ValidationError
from pydantic_config import BaseConfig

from verifiers.v1.interception.relay import read_route
from verifiers.v1.state import State, StateT, state_cls
from verifiers.v1.utils.generic import concrete_type
from verifiers.v1.utils.logging import get_logger

if TYPE_CHECKING:
    from httpx import AsyncClient, Response
    from mcp.server.mcpserver import MCPServer

ConfigT = TypeVar("ConfigT", bound=BaseConfig)
logger = get_logger(__name__)

# State calls may cross a tunnel, so allow transient startup failures without hanging forever.
STATE_TIMEOUT = 30.0  # seconds per request
STATE_RETRIES = 4


def _is_loopback_url(url: str) -> bool:
    """Return True when `url` targets a loopback host, which must bypass env HTTP proxies."""
    try:
        host = urlsplit(url).hostname
    except ValueError:
        return False
    if not host:
        return False
    host = host.rstrip(".")
    if not host:
        return False
    if host == "localhost" or host.endswith(".localhost"):
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


async def _channel_request(
    method: str,
    url: str,
    secret: str,
    *,
    route: str | None = None,
    content: bytes | None = None,
    client: AsyncClient | None = None,
) -> Response:
    """Retry tunnel transport errors and 5xx responses, but not invalid 4xx requests."""
    import httpx
    from tenacity import (
        AsyncRetrying,
        retry_if_exception,
        stop_after_attempt,
        wait_exponential_jitter,
    )

    def transient(e: BaseException) -> bool:
        return isinstance(e, httpx.TransportError) or (
            isinstance(e, httpx.HTTPStatusError) and e.response.status_code >= 500
        )

    async def request() -> Response:
        manager = (
            contextlib.nullcontext(client)
            if client is not None
            else httpx.AsyncClient(
                timeout=STATE_TIMEOUT, trust_env=not _is_loopback_url(url)
            )
        )
        async with manager as request_client:
            headers = {"Authorization": f"Bearer {secret}"}
            if route:
                headers["X-Verifiers-State-Route"] = route
            if content is not None:
                headers["Content-Type"] = "application/json"
            resp = await request_client.request(
                method, url, content=content, headers=headers
            )
            resp.raise_for_status()
            return resp

    return await AsyncRetrying(
        stop=stop_after_attempt(STATE_RETRIES + 1),
        wait=wait_exponential_jitter(initial=0.5, max=30),
        retry=retry_if_exception(transient),
        reraise=True,
    )(request)


# Shared servers receive the calling rollout's state channel in URL parameters because one
# process cannot carry a single rollout's channel in its environment.
STATE_URL_PARAM = "vf_state_url"
STATE_ROUTE_PARAM = "vf_state_route"
STATE_SIGNATURE_PARAM = "vf_state_signature"
STATE_TOKEN = "state"
"""The token of a state channel's route config (`VF_STATE_FILE`): its secret."""


def state_signature(secret: str, url: str, route: str) -> str:
    """Authenticate one exact shared-server state destination."""
    message = f"vf-state-v1\0{url}\0{route}".encode()
    return hmac.new(secret.encode(), message, hashlib.sha256).hexdigest()


# A context variable isolates the state seen by concurrent calls on one shared server.
_call_state: contextvars.ContextVar[State | None] = contextvars.ContextVar(
    "vf_call_state", default=None
)
_request_query_params: contextvars.ContextVar[dict[str, list[str]] | None] = (
    contextvars.ContextVar("vf_request_query_params", default=None)
)


def _request_query(name: str) -> str | None:
    params = _request_query_params.get()
    values = params.get(name, []) if params else []
    if len(values) > 1:
        raise ValueError(f"duplicate {name!r} state coordinate")
    return values[0] if values else None


class MCPURL(str):
    """A managed MCP server's URL, with its bearer credential kept out of the string."""

    mcp_secret: str

    def __new__(cls, url: str, secret: str):
        value = super().__new__(cls, url)
        value.mcp_secret = secret
        return value


def _authorized(headers: list[tuple[bytes, bytes]], secret: str) -> bool:
    credentials = [value for name, value in headers if name.lower() == b"authorization"]
    return len(credentials) == 1 and hmac.compare_digest(
        credentials[0], f"Bearer {secret}".encode()
    )


def _die_with_parent() -> None:
    """On Linux, prevent a server from outliving its launcher."""
    import ctypes
    import signal

    with contextlib.suppress(Exception):
        ctypes.CDLL(None).prctl(1, signal.SIGKILL)  # PR_SET_PDEATHSIG


def _import_ref(ref: str) -> object:
    import importlib

    module_name, _, qualname = ref.partition(":")
    obj: object = importlib.import_module(module_name)
    for attr in qualname.split("."):
        obj = getattr(obj, attr)
    return obj


class ServerBase(Generic[ConfigT, StateT]):
    TOOL_PREFIX: ClassVar[str | None] = ""
    """The empty value falls back to the snake-cased class name. None advertises the server's
    tools bare (no `<server>_` prefix); name collisions across servers are then the taskset
    author's concern."""

    def __init__(self, config: ConfigT) -> None:
        self.config = config
        self._state_cls = state_cls(type(self))
        self._state_adapter = TypeAdapter(self._state_cls)
        self._inert_state: StateT = self._state_cls()  # type: ignore[assignment]
        self._state_clients: dict[bool, AsyncClient] = {}
        self._serving = False
        self._exit_stack = contextlib.AsyncExitStack()

    async def _state_client_for(self, url: str) -> AsyncClient | None:
        """Return a pooled state client with `trust_env=False` for loopback URLs."""
        if not self._serving:
            return None
        trust_env = not _is_loopback_url(url)
        client = self._state_clients.get(trust_env)
        if client is None:
            import httpx

            client = await self._exit_stack.enter_async_context(
                httpx.AsyncClient(timeout=STATE_TIMEOUT, trust_env=trust_env)
            )
            self._state_clients[trust_env] = client
        return client

    @property
    def state(self) -> StateT:
        current = _call_state.get()
        return current if current is not None else self._inert_state  # type: ignore[return-value]

    def _state_channel(self) -> tuple[str | None, str, str | None]:
        """Use an env channel, or authenticate the exact coordinates of a shared call.
        A channel file replaces the env channel: a host that continues this server from
        a memory snapshot rewrites it, as it moves a relay (`write_route`)."""
        url = os.environ.get("VF_STATE_URL")
        secret = os.environ.get("VF_STATE_SECRET", "")
        if path := os.environ.get("VF_STATE_FILE"):
            url, tokens = read_route(path)
            secret = tokens[STATE_TOKEN]
        if url:
            return url, secret, None
        shared_url = _request_query(STATE_URL_PARAM)
        route = _request_query(STATE_ROUTE_PARAM)
        signature = _request_query(STATE_SIGNATURE_PARAM)
        if not any((shared_url, route, signature)):
            return None, "", None
        if not secret or not shared_url or not route or not signature:
            raise ValueError("invalid shared state coordinates")
        if not hmac.compare_digest(
            signature, state_signature(secret, shared_url, route)
        ):
            raise ValueError("invalid shared state coordinates")
        return shared_url, secret, route

    async def _pull_state(self) -> State:
        url, secret, route = self._state_channel()
        if not url:
            return self._state_cls()
        response = await _channel_request(
            "GET",
            url,
            secret,
            route=route,
            client=await self._state_client_for(url),
        )
        try:
            return self._state_adapter.validate_json(response.content)
        except ValidationError as e:
            logger.warning("Rejected pulled %s state - %s", self._state_cls.__name__, e)
            raise

    async def _push_state(self, before: bytes) -> None:
        url, secret, route = self._state_channel()
        if not url:
            return
        state = _call_state.get()
        current = state if state is not None else self._inert_state
        after = self._state_adapter.dump_json(current)
        if after == before:
            return
        await _channel_request(
            "PUT",
            url,
            secret,
            route=route,
            content=after,
            client=await self._state_client_for(url),
        )

    async def _fetch_task(self, state_url: str | None, secret: str):
        """Fetch the rollout task; shared task-agnostic servers have no task channel."""
        if not state_url:
            return None
        task_url = (
            state_url[: -len("/state")] + "/task"
            if state_url.endswith("/state")
            else state_url
        )
        data = (
            await _channel_request(
                "GET",
                task_url,
                secret,
                client=await self._state_client_for(task_url),
            )
        ).json()
        return _import_ref(data["cls"]).model_validate_json(data["task"])

    async def _setup_task_from_channel(
        self, state_url: str | None, secret: str
    ) -> None:
        task = await self._fetch_task(state_url, secret)
        if task is not None:
            await self.setup_task(task)

    def _with_state(self, fn: Callable) -> Callable:
        """Sync state around one call, isolated by a context variable.

        Updates replace the whole state, so concurrent writes are last-write-wins. Mutations that
        must compose need to run sequentially.
        """

        @functools.wraps(fn)
        async def wrapper(*args, **kwargs):
            # Base State has no fields and rejects extras, so only subclasses need channel sync.
            sync_state = self._state_cls is not State
            state = await self._pull_state() if sync_state else State()
            token = _call_state.set(state)
            try:
                before = self._state_adapter.dump_json(state) if sync_state else None
                try:
                    result = fn(*args, **kwargs)
                    if inspect.isawaitable(result):
                        result = await result
                except Exception as e:
                    from mcp.server.mcpserver.exceptions import ToolError
                    from mcp.shared.exceptions import MCPError

                    if isinstance(e, (ToolError, MCPError)):
                        raise
                    # MCPServer withholds an unexpected exception's text from the client, but
                    # tools raise to tell the model what went wrong.
                    raise ToolError(str(e)) from e
                if before is not None:
                    await self._push_state(before)
                return result
            finally:
                _call_state.reset(token)

        # Drop any copied __signature__ so inspect resolves the bound tool via __wrapped__.
        wrapper.__dict__.pop("__signature__", None)
        return wrapper

    @property
    def server_name(self) -> str:
        if self.TOOL_PREFIX is None:
            return ""
        return self.TOOL_PREFIX or "".join(
            ("_" + c.lower() if c.isupper() else c) for c in type(self).__name__
        ).lstrip("_")

    async def setup(self) -> None:
        """Initialize task-agnostic server state."""

    async def setup_task(self, task) -> None:
        """Initialize per-task state; taskset-scoped servers skip this hook."""

    def register(self, mcp: MCPServer) -> None:
        """Register this server's MCP handlers."""
        raise NotImplementedError

    def _serve(self) -> None:
        import asyncio
        import socket
        from pathlib import Path

        import uvicorn
        from mcp.server.mcpserver import MCPServer

        from verifiers import __version__

        # Consume the credential before setup can launch any child processes.
        mcp_secret = os.environ.pop("TOOL_SERVICE_MCP_SECRET", "")
        if not mcp_secret:
            raise ValueError("TOOL_SERVICE_MCP_SECRET is required to serve MCP")
        _die_with_parent()
        host = os.environ.get("MCP_HOST", "127.0.0.1")
        # Remote runtimes require their forwarded port; local servers let the OS choose. Report it
        # before setup so an expensive setup does not block port discovery.
        # Pass IPPROTO_TCP and set TCP_NODELAY explicitly: CPython's asyncio._set_nodelay
        # checks `sock.proto == IPPROTO_TCP`, which skips default proto=0 pre-bound sockets and
        # triggers a 40ms Nagle + delayed-ACK stall on uvicorn's split header/body writes.
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM, socket.IPPROTO_TCP)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        sock.bind((host, int(os.environ.get("MCP_PORT", "0"))))
        port_file = os.environ.get("MCP_PORT_FILE")
        if port_file:
            Path(port_file).write_text(str(sock.getsockname()[1]))

        async def serve() -> None:
            from mcp.server.transport_security import TransportSecuritySettings
            from starlette.responses import PlainTextResponse

            from verifiers.v1.interception.tunnel.base import HEALTH_PATH

            try:
                async with self._exit_stack:
                    self._serving = True
                    await self.setup()
                    state_url, secret, _ = self._state_channel()
                    await self._setup_task_from_channel(state_url, secret)
                    # Clients reach this server under different hostnames across runtimes.
                    security = TransportSecuritySettings(
                        enable_dns_rebinding_protection=False
                    )
                    mcp = MCPServer(
                        self.server_name or type(self).__name__,
                        version=__version__,
                    )
                    self.register(mcp)

                    @mcp.custom_route(HEALTH_PATH, methods=["GET"])
                    async def health(_request):
                        # See HEALTH_PATH.
                        return PlainTextResponse("ok", headers={"Connection": "close"})

                    mcp_app = mcp.streamable_http_app(
                        json_response=True,
                        stateless_http=True,
                        transport_security=security,
                    )

                    async def app(scope, receive, send):
                        if (
                            scope["type"] == "http"
                            and scope.get("path") != HEALTH_PATH
                            and not _authorized(scope.get("headers", []), mcp_secret)
                        ):
                            await PlainTextResponse("unauthorized", status_code=401)(
                                scope, receive, send
                            )
                            return
                        query = (
                            parse_qs(
                                scope.get("query_string", b"").decode(),
                                keep_blank_values=True,
                            )
                            if scope["type"] == "http"
                            else None
                        )
                        token = _request_query_params.set(query)
                        try:
                            await mcp_app(scope, receive, send)
                        finally:
                            _request_query_params.reset(token)

                    server = uvicorn.Server(uvicorn.Config(app, log_level="critical"))
                    await server.serve(sockets=[sock])
            finally:
                self._serving = False
                self._state_clients.clear()

        asyncio.run(serve())

    @classmethod
    def _config_cls(cls) -> type[BaseConfig]:
        """Resolve the server's config specialization through its MRO."""
        if config_cls := concrete_type(cls, BaseConfig):
            return config_cls
        raise TypeError(
            f"{cls.__name__} must parameterize its config, e.g. Toolset[MyConfig]"
        )

    @classmethod
    def run(cls) -> None:
        config_cls = cls._config_cls()
        if "VF_CONFIG" in os.environ:
            config = config_cls.model_validate_json(os.environ["VF_CONFIG"])
        else:
            from pydantic_config import cli

            config = cli(config_cls)
        cls(config)._serve()
