"""The eval client: proxies harness-native request to the provider."""

import re
from collections.abc import Mapping

import httpx
from pydantic import ValidationError
from pydantic_core import from_json, to_json

from verifiers.v1.clients.base import build_async_httpx, join_url
from verifiers.v1.clients.client import SESSION_ID_HEADER, Client, RelayReply
from verifiers.v1.clients.prompt_cache import maybe_add_prompt_cache_control
from verifiers.v1.configs.client import (
    BaseClientConfig,
    resolve_api_key,
    resolve_headers,
)
from verifiers.v1.configs.sampling import SamplingConfig
from verifiers.v1.dialects import Dialect
from verifiers.v1.errors import model_error
from verifiers.v1.graph import PendingTurn
from verifiers.v1.semantic import ACP_EXTENSION_HEADERS
from verifiers.v1.types import Response

# These fields describe the localhost request, its original bytes, or its connection. HTTPX
# rebuilds the provider request from JSON; endpoint configuration and provider auth apply last.
_BLOCKED_REQUEST_HEADERS = (
    frozenset(
        {
            # The harness uses this rollout secret to authenticate with the localhost server.
            # The dialect adds the actual provider authorization after filtering.
            "authorization",
            "x-api-key",
            "x-goog-api-key",
            # HTTPX recalculates these for the provider URL, JSON bytes, and supported decoders.
            "accept-encoding",
            "content-encoding",
            "content-length",
            "content-type",
            "host",
            "transfer-encoding",
            # These control only the localhost HTTP exchange.
            "expect",
            "keep-alive",
            "proxy-authorization",
            "proxy-connection",
            "te",
            "trailer",
            "upgrade",
            # Provider affinity must not compete with the rollout-wide session header below.
            "session_id",
            # The eval owns the model and sampling settings, so it changes those JSON fields before
            # sending upstream. Hashes and signatures calculated from the intercepted body are stale.
            "content-digest",
            "content-md5",
            "digest",
            "repr-digest",
            "signature",
            "signature-input",
        }
    )
    | ACP_EXTENSION_HEADERS
)


# Let the regex skip to CR/LF; defer a trailing CR until the next byte rules out CRLF.
_SSE_EVENT_END = re.compile(rb"(?:\r\n|\n|\r(?=[^\n]))" * 2)


class EvalClient(Client):
    """Relay native JSON to the provider and parse a copy for the trace."""

    def __init__(self, config: BaseClientConfig) -> None:
        self.base_url = config.base_url
        self.api_key = resolve_api_key(config)
        self.cache_retention = getattr(config, "cache_retention", None)
        # Keep endpoint headers separate so they can override intercepted request headers before
        # the dialect's provider authentication is applied.
        self.headers = resolve_headers(config)
        self.client = build_async_httpx(config)

    async def get_response(
        self,
        dialect: Dialect,
        body: dict,
        sampling: SamplingConfig,
        session_id: str | None = None,
        turn: PendingTurn | None = None,
        headers: Mapping[str, str] | None = None,
    ) -> Response:
        body = maybe_add_prompt_cache_control(
            dialect, body, self.base_url, self.cache_retention
        )
        model = body.get("model") or ""
        path = dialect.resolve_upstream_path(str(model), streaming=False)
        resp = await self._request(
            join_url(self.base_url, path),
            dialect.prepare_upstream_body(body),
            self._headers(dialect, headers, session_id),
        )
        # A corrupted response (e.g. an HTML error page or a truncated body on a
        # flaky tunnel) surfaces as a JSON parse failure or a schema validation
        # failure — map these to a retryable 502 so the harness SDK retries the
        # call instead of crashing the whole rollout on one bad response.
        try:
            raw = from_json(resp.content)
            response = dialect.parse_response(dialect.validate_response(raw))
        except (ValueError, ValidationError) as e:
            raise model_error(
                f"malformed upstream response: {type(e).__name__}: {e}",
                status_code=502,
            ) from e
        # The interception server returns this full native provider object to the program.
        response.raw = raw
        return response

    def _headers(
        self,
        dialect: Dialect,
        incoming: Mapping[str, str] | None,
        session_id: str | None,
    ) -> httpx.Headers:
        """Provider headers from the intercepted request: keep feature headers
        (`openai-beta`, `anthropic-beta`), discard localhost auth and framing, then apply
        endpoint headers, session routing, and real provider auth."""
        headers = httpx.Headers(incoming)
        connection = headers.pop("connection", "")
        for name in _BLOCKED_REQUEST_HEADERS | set(
            map(str.strip, connection.lower().split(","))
        ):
            headers.pop(name, None)
        headers.update(self.headers)
        if session_id:
            headers[SESSION_ID_HEADER] = session_id
        headers.update(dialect.auth_headers(self.api_key))
        return headers

    async def _request(
        self,
        url: str,
        body: dict,
        headers: httpx.Headers,
        *,
        stream: bool = False,
    ) -> httpx.Response:
        headers.setdefault("content-type", "application/json")
        request = self.client.build_request(
            "POST",
            url,
            content=to_json(body, inf_nan_mode="null"),
            headers=headers,
        )
        try:
            response = await self.client.send(request, stream=stream)
        except httpx.TimeoutException as e:
            raise model_error(str(e), status_code=504) from e
        except httpx.HTTPError as e:
            raise model_error(str(e), status_code=503) from e
        except ConnectionResetError as e:
            raise model_error(str(e), status_code=503) from e
        if not stream:
            try:
                response.raise_for_status()
            except httpx.HTTPStatusError as e:
                raise model_error(
                    f"upstream {e.response.status_code}: {e.response.text}",
                    status_code=e.response.status_code,
                ) from e
            return response
        if response.status_code < 400:
            return response
        try:
            text = (await response.aread()).decode("utf-8", errors="replace")
        finally:
            await response.aclose()
        raise model_error(
            f"upstream {response.status_code}: {text}", status_code=response.status_code
        )

    async def relay(
        self,
        dialect: Dialect,
        body: dict,
        session_id: str | None = None,
        headers: Mapping[str, str] | None = None,
    ) -> RelayReply:
        # Error responses are mapped before any event is handed back.
        body = maybe_add_prompt_cache_control(
            dialect, body, self.base_url, self.cache_retention
        )
        model = body.get("model") or ""
        path = dialect.resolve_upstream_path(str(model), streaming=True)
        resp = await self._request(
            join_url(self.base_url, path),
            dialect.prepare_upstream_body(body),
            self._headers(dialect, headers, session_id),
            stream=True,
        )

        async def chunks():
            buffer = None
            async for chunk in resp.aiter_bytes():
                start = 0
                if buffer:
                    # Only the first event can straddle the previous chunk. A
                    # four-byte delimiter may already have three bytes buffered.
                    previous = len(buffer)
                    buffer.extend(chunk)
                    match = _SSE_EVENT_END.search(buffer, max(0, previous - 3))
                    if match is None:
                        continue
                    yield bytes(memoryview(buffer)[: match.end()])
                    start = match.end() - previous
                    buffer = None
                while match := _SSE_EVENT_END.search(chunk, start):
                    yield chunk[start : match.end()]
                    start = match.end()
                if start < len(chunk):
                    buffer = bytearray(chunk[start:])
            if buffer:
                yield bytes(buffer)

        return RelayReply(
            content_type=resp.headers.get("content-type", "text/event-stream"),
            chunks=chunks(),
            close=resp.aclose,
        )

    async def relay_aux(
        self,
        dialect: Dialect,
        route: str,
        body: dict,
        headers: Mapping[str, str] | None = None,
    ) -> dict:
        # A side request (e.g. count_tokens): relay its native JSON and return the provider JSON.
        resp = await self._request(
            join_url(self.base_url, route),
            dialect.prepare_upstream_body(body),
            self._headers(dialect, headers, None),
        )
        return from_json(resp.content)

    async def close(self) -> None:
        await self.client.aclose()
