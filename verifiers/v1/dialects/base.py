"""The `Dialect` abstraction: one native wire format, translated to vf for the trace.

A `Dialect[RespT]` is the per-format translator the interception server uses to build the
trace from the program's native request + the provider's native response. The server serves
every registered dialect's `routes` (see `dialects.DIALECTS`), so a request's format is resolved
from the endpoint the program's SDK posts to — the harness declares nothing.

The eval client preserves a request's native JSON fields except for eval-owned overrides, while a
dialect-owned `StreamParser` incrementally assembles a response copy for the trace; the renderer is chat-only.
A dialect is therefore mostly wire -> vf (`parse_request`/`parse_response`/`stream_parser`); the
exception is `apply_overrides` (impose the eval's model + sampling in this format's shape).
"""

import base64
import json
import re
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping
from glob import has_magic
from ipaddress import ip_address
from typing import Any, ClassVar, Generic, TypeVar

from pydantic import AnyHttpUrl, BaseModel, ValidationError
from pydantic_core import from_json

from verifiers.v1.configs.harness import DialectName
from verifiers.v1.configs.runtime import NetworkPolicyConfig
from verifiers.v1.configs.sampling import SamplingConfig
from verifiers.v1.errors import ProviderError
from verifiers.v1.types import Request, Response
from verifiers.v1.utils.logging import get_logger
from verifiers.v1.utils.network import parse_network_rule

RespT = TypeVar("RespT", bound=BaseModel)
RawRequest = dict[str, Any]

logger = get_logger(__name__)

PROVIDER_CAPABILITY_POLICY_CODE = "provider_capability_unavailable"
CAPABILITY_NOTICE = (
    "Some request content or provider-side capabilities were omitted because they are "
    "blocked by the network policy or cannot enforce it."
)
OPENAI_REASONING_PREFIXES: tuple[str, ...] = ("gpt-5", "gpt-6", "o1", "o3", "o4")
_URL_SCHEME_RE = re.compile(r"[\x00-\x20]*[A-Za-z][A-Za-z0-9+.\t\r\n-]*:")
_PROTOCOL_RELATIVE_RE = re.compile(r"[\x00-\x20]*/[\t\r\n]*/")


def _is_raw_base64(value: str) -> bool:
    try:
        base64.b64decode(value.encode("ascii"), validate=True)
        return True
    except (ValueError, UnicodeEncodeError):
        return False


class RequestFilter:
    """One request's omissions and blocked URLs; subclasses define native wire rules."""

    wrappers: tuple[str, ...] = ()

    def __init__(self, policy: NetworkPolicyConfig):
        self.policy = policy
        self.blocked_urls: list[str] = []
        self.capabilities: list[str] = []

    @staticmethod
    def is_data_url(value: str) -> bool:
        # Inline images and files can be megabytes long.
        return value[:5].lower() == "data:"

    def blocked_url(self, value: object) -> bool:
        if not isinstance(value, str):
            return True
        if self.is_data_url(value):
            return False
        try:
            url = AnyHttpUrl(value)
        except ValidationError:
            return True
        blocked = not self.policy.permits(url.scheme, url.host.strip("[]"), url.port)
        if blocked:
            self.blocked_urls.append(value)
        return blocked

    def blocked_file_data(self, value: object) -> bool:
        """Whether an inline file_data value is invalid or carries a blocked URL."""
        if not isinstance(value, str):
            return True
        if self.is_data_url(value):
            return False
        if ":" in value and _URL_SCHEME_RE.match(value):
            return self.blocked_url(value)
        if _PROTOCOL_RELATIVE_RE.match(value):
            return not _is_raw_base64(value)
        return False

    def blocked(self, value, path: str) -> str | None:
        """Find the first forbidden part, treating nested content as one unit."""
        if isinstance(value, list):
            for index, item in enumerate(value):
                if blocked := self.blocked(item, f"{path}[{index}]"):
                    return blocked
            return None
        if not isinstance(value, dict):
            return None
        caller = value.get("caller")
        if caller is not None and not (
            isinstance(caller, dict) and caller.get("type") == "direct"
        ):
            return f"{path}.caller.type"
        return self.blocked_part(value, path)

    def blocked_part(self, value: dict, path: str) -> str | None:
        raise NotImplementedError

    def mediate(self, value, path: str, *, copy: bool = True):
        """Filter parts. Callers keeping unchanged fields can skip the list copy."""
        if not isinstance(value, list):
            if blocked := self.blocked(value, path):
                self.capabilities.append(blocked)
                return ""
            return value
        before = len(self.capabilities)
        mediated = [] if copy else None
        wrappers = self.wrappers
        for index, block in enumerate(value):
            item_path = f"{path}[{index}]"
            wrapper = (
                wrappers and isinstance(block, dict) and block.get("type") in wrappers
            )
            scan = {**block, "content": []} if wrapper else block
            blocked = self.blocked(scan, item_path)
            if blocked:
                self.capabilities.append(blocked)
            elif wrapper:
                self.content(block, "content", f"{item_path}.content")
            if mediated is None and len(self.capabilities) != before:
                mediated = value[:index]
            if mediated is not None and not blocked:
                mediated.append(block)
        return value if mediated is None else mediated

    def content(self, parent: dict, key: str, path: str) -> bool:
        """Rewrite a content field only when filtering removes something."""
        before = len(self.capabilities)
        content = self.mediate(parent.get(key), path, copy=False)
        changed = len(self.capabilities) != before
        if changed:
            parent[key] = content or ""
        return changed

    def remove_fields(self, body: RawRequest, *fields: str) -> None:
        """Drop provider features and report every non-null setting in order."""
        for field in fields:
            if body.pop(field, None) is not None:
                self.capabilities.append(field)

    def filter_tools(self, body: RawRequest) -> list[dict]:
        """Filter the top-level tools without adding an absent field."""
        if "tools" not in body:
            return []
        tools = self.tools(body["tools"])
        body["tools"] = tools
        return tools

    def tools(self, value, path: str = "tools") -> list[dict]:
        if value is not None and not isinstance(value, list):
            self.capabilities.append(path)
            return []
        tools = []
        for index, tool in enumerate(value or []):
            if (filtered := self.tool(tool, f"{path}[{index}]")) is not None:
                tools.append(filtered)
        return tools

    def tool(self, value, path: str) -> dict | None:
        raise NotImplementedError


def provider_domains(
    policy: NetworkPolicyConfig, requested: object = None
) -> list[str]:
    """Translate host rules to the provider's native domain filters.

    Strip leading wildcards and let the provider define domain/subdomain scope.
    Empty results mean unsupported rules; never send an empty filter.
    """
    rules = policy.block or policy.allow
    if requested is not None and not isinstance(requested, list):
        return []
    hosts, requested_domains = [], []
    for entries, output, is_filter in (
        (rules, hosts, False),
        (requested or [], requested_domains, True),
    ):
        for rule in entries:
            if not isinstance(rule, str):
                return []
            try:
                url, host, port = parse_network_rule(rule)
            except ValueError:
                return []
            if url.username is not None or url.path or url.query or url.fragment:
                return []
            domain = host if is_filter else host.removeprefix("*.")
            if (
                url.scheme
                or port is not None
                or not domain
                or has_magic(domain)
                or not domain.isascii()
            ):
                return []
            try:
                ip_address(domain)
            except ValueError:
                output.append(host)
            else:
                return []
    domains = list(dict.fromkeys(host.removeprefix("*.") for host in hosts))
    if requested is None:
        return domains
    if policy.block:
        return list(dict.fromkeys([*domains, *requested_domains]))
    # Both sides are validated literal domains with subdomain scope. Keep the
    # narrower one at a label boundary, in the order of the first matching pair.
    intersection: dict[str, None] = {}
    for allowed in domains:
        suffix = f".{allowed}"
        for domain in requested_domains:
            if domain == allowed or domain.endswith(suffix):
                intersection[domain] = None
            elif allowed.endswith(f".{domain}"):
                intersection[allowed] = None
    return list(intersection)


def append_user_notice(
    messages: list,
    *,
    blocked_urls: list[str],
    text_type: str = "text",
    message_type: str | None = None,
) -> None:
    """Explain an actual policy-driven omission in the earliest user input."""
    notice = CAPABILITY_NOTICE
    if blocked_urls:
        notice += "\nBlocked URLs: " + ", ".join(
            json.dumps(url) for url in dict.fromkeys(blocked_urls)
        )
        notice += "\nCircumventing this block is forbidden."
    part = {"type": text_type, "text": notice}
    for message in messages:
        if not isinstance(message, dict) or message.get("role") != "user":
            continue
        content = message.get("content")
        if isinstance(content, list):
            message["content"] = [*content, part]
        elif isinstance(content, str):
            message["content"] = f"{content}\n\n{notice}" if content else notice
        else:
            message["content"] = [part]
        return
    message = {"role": "user", "content": [part]}
    if message_type is not None:
        message["type"] = message_type
    messages.append(message)


def _error_type(status_code: int) -> str:
    """The OpenAI error `type` for an HTTP status."""
    if status_code == 429:
        return "rate_limit_error"
    return "server_error" if status_code >= 500 else "invalid_request_error"


def openai_error_status(error: object) -> int:
    """Recover the HTTP status from an OpenAI-compatible error inside a 200 reply."""
    if not isinstance(error, dict):
        return 502
    for field in ("code", "status", "status_code"):
        value = str(error.get(field))
        if re.fullmatch(r"[45][0-9]{2}", value):
            return int(value)
    for field in ("code", "type"):
        value = error.get(field)
        if value in ("rate_limit_exceeded", "rate_limit_error"):
            return 429
        if value in (
            "invalid_prompt",
            "context_length_exceeded",
            "invalid_request_error",
        ):
            return 400
    return 502


def openai_error(error: object, *, streaming: bool) -> ProviderError:
    message = error
    if isinstance(error, dict):
        message = error.get("message") or error.get("detail") or error.get("code")
        # OpenRouter can put the provider's explanation behind a generic message.
        # Extract just the message, not the rest of the provider's metadata.
        if isinstance(metadata := error.get("metadata"), dict):
            detail = metadata.get("raw")
            if isinstance(detail, str) and detail.lstrip().startswith(("{", "[")):
                try:
                    detail = from_json(detail)
                except ValueError:
                    detail = None
            if isinstance(detail, dict):
                detail = detail.get("error", detail)
                if isinstance(detail, dict):
                    detail = detail.get("message")
            if isinstance(detail, str) and detail and detail != message:
                provider = metadata.get("provider_name") or "provider"
                message = f"{message or 'unknown error'} ({provider}): {detail}"
    source = "stream" if streaming else "response"
    return ProviderError(
        f"upstream {source} failed: {message or 'unknown error'}",
        status_code=openai_error_status(error),
    )


def has_sse_data(raw: bytes) -> bool:
    """Match a data field at a line boundary without splitting the whole event."""
    return (
        raw.startswith(b"data:")
        or raw.find(b"\ndata:") >= 0
        or raw.find(b"\rdata:") >= 0
    )


def _sse_data(raw: bytes) -> bytes:
    # A single data line can be sliced directly, even for a large JSON payload.
    if (
        raw.startswith(b"data: ")
        and raw.endswith(b"\n\n")
        and raw.find(b"\n") == len(raw) - 2
        and raw.find(b"\r") == -1
    ):
        return raw[6:-2].strip()
    return b"\n".join(
        [line[5:].strip() for line in raw.splitlines() if line.startswith(b"data:")]
    )


def is_sse_done_event(raw: bytes) -> bool:
    """Whether one complete SSE event carries the DONE sentinel."""
    # Ordinary OpenAI events carry JSON objects; reject their hot path before splitting lines.
    if raw.startswith((b"data: {", b"data:{")):
        return False
    return _sse_data(raw) == b"[DONE]"


def parse_sse_event(raw: bytes) -> dict | None:
    """Parse one complete SSE event's JSON data payload, ignoring comments and sentinels."""
    data = _sse_data(raw)
    if not data or data == b"[DONE]":
        return None
    try:
        return from_json(data)
    except ValueError:
        logger.warning(
            "SSE JSON fast-path failed; falling back to stdlib with invalid UTF-8 replacement"
        )
        return json.loads(data.decode("utf-8", errors="replace"))


def terminal_sse_payload(raw: bytes, markers: tuple[bytes, ...]) -> dict:
    """Skip ordinary deltas cheaply. The caller checks the parsed field and its path."""
    # JSON can spell a field or value with Unicode escapes, even in ASCII keys.
    if b"\\u" not in raw and not any(marker in raw for marker in markers):
        return {}
    try:
        event = parse_sse_event(raw)
    except ValueError:
        # The stream parser owns malformed-event diagnostics.
        return {}
    return event if isinstance(event, dict) else {}


class StreamParser(ABC):
    """Incrementally assemble one native SSE stream into a vf response."""

    feed: Callable[[bytes], None]
    """Consume one complete SSE event without retaining its raw bytes."""

    on_done: Callable[[], None] | None = None
    """Preserve terminal state before events following the DONE sentinel."""

    @abstractmethod
    def finish(self) -> Response:
        """Finalize and return the assembled response after the stream ends."""


class Dialect(ABC, Generic[RespT]):
    """One native API's wire format, typed over its validated response (`RespT`). Requests stay
    as mutable native JSON because the gateway preserves provider extensions while mediating and
    rewriting them. Implement a `Dialect` + register it in `dialects.DIALECTS` and a harness
    speaking that format works end-to-end."""

    name: ClassVar[DialectName]
    """The wire format's name, passed to `Harness.replay_view`."""

    sampling_fields: ClassVar[frozenset[str]] = frozenset()
    """Request keys that are call settings — what shapes generation given the same
    conversation: decoding knobs, budgets/stops, reasoning effort, output contract.
    A whitelist, so payload, conversation state, and tracking fields can never leak
    into the per-call record by omission; an unlisted knob is simply not recorded."""

    routes: ClassVar[tuple[str, ...]]
    """The endpoint path(s) a program's SDK posts model turns to. The interception server serves
    one handler per route, so the wire format is resolved from the route the SDK chose (it
    commits to one when the client is picked) rather than declared by the harness."""

    aux_routes: ClassVar[tuple[str, ...]] = ()
    """Side endpoints the SDK may call that aren't model turns (e.g. Anthropic's
    `count_tokens`): relayed as native JSON by the eval client, never recorded on the trace."""

    upstream_path: ClassVar[str]
    """The provider endpoint the proxy forwards to for this format (e.g. `/chat/completions`)."""

    response_type: type[RespT]
    """The native response model — used to validate the provider's raw JSON before parsing."""

    def auth_headers(self, api_key: str) -> dict[str, str]:
        """The provider auth headers for this format. Defaults to OAuth2 Bearer (every
        OpenAI-compatible provider); override for a different scheme (e.g. Anthropic's
        `x-api-key` + `anthropic-version`)."""
        return {"Authorization": f"Bearer {api_key}"}

    def secret(self, headers: Mapping[str, str]) -> str:
        """The per-rollout secret from the request, read from this format's auth carrier
        (default: an `Authorization: Bearer` token; Anthropic uses `x-api-key`)."""
        return headers.get("Authorization", "").removeprefix("Bearer ")

    def request_model(self, request: Any, body: RawRequest) -> str | None:
        """The model requested by the caller: usually `body['model']`, or extracted from
        the URL path for dialects like Gemini `generateContent`."""
        model = body.get("model")
        return model if isinstance(model, str) and model else None

    def streaming(self, body: RawRequest, path: str = "") -> bool:
        """Whether the request asks for a streamed (SSE) response."""
        return bool(body.get("stream"))

    def resolve_upstream_path(
        self, model: str, *, streaming: bool = False, route: str | None = None
    ) -> str:
        """The upstream provider path for this request. Defaults to `upstream_path`
        (or `route` for an auxiliary request); dialects whose URL embeds the model or
        streaming method override this."""
        if route is not None:
            return route.removeprefix("/v1") if route.startswith("/v1/v1/") else route
        return self.upstream_path

    def prepare_upstream_body(self, body: RawRequest) -> RawRequest:
        """Return the JSON payload to send upstream. Defaults to `body`; dialects whose
        routing metadata (e.g. `model`) lives in the URL rather than the body strip it here."""
        return body

    def is_terminal_event(self, chunk: bytes) -> bool:
        """Whether this complete SSE event ends the model's turn for the client.
        Defaults to the `[DONE]` sentinel; a dialect whose client ends on an earlier
        event (e.g. Responses' `response.completed`) overrides this."""
        return is_sse_done_event(chunk)

    def error_body(self, message: str, *, status_code: int = 400) -> dict:
        """An error payload in this format's error shape (OpenAI by default). Its `code` is
        the HTTP status, as OpenAI-compatible servers report it, so a client reading the
        payload off a committed stream can classify it as it would the status."""
        return {
            "error": {
                "message": message,
                "type": _error_type(status_code),
                "code": status_code,
            }
        }

    def stream_keepalive(self, first: bool) -> bytes:
        """A keepalive for a committed SSE stream whose turn is still being produced (`first`
        on the stream's first one). A comment line by default: these clients count any bytes
        as activity. A dialect whose clients only count events sends a no-op event instead."""
        # Don't terminate an empty event; some SSE clients try to JSON-decode it.
        return b": keepalive\n"

    def stream_error(self, error: dict, *, status_code: int | None = None) -> bytes:
        """An `error_body` as an SSE event, for a failure after the stream is committed.
        OpenAI SDKs raise on any event carrying `error`; once HTTP 200 is committed,
        clients classify retries from its `type` and `code`."""
        if status_code is not None:
            classified = {"type": _error_type(status_code), "code": status_code}
            error = {**error, "error": {**error.get("error", {}), **classified}}
        return b"data: " + json.dumps(error).encode() + b"\n\n"

    @abstractmethod
    def mediate_external_capabilities(
        self, body: RawRequest, policy: NetworkPolicyConfig
    ) -> tuple[RawRequest, list[str]]:
        """Filter blocked content and constrain provider tools to the network policy.

        Provider tools execute outside runtime egress controls; remove them when their
        filters cannot express the policy. Add context only when something is removed.
        Returned paths never contain request values.
        """

    @abstractmethod
    def parse_request(self, body: RawRequest) -> Request:
        """The native request -> the typed model request."""

    def parse_sampling(self, body: RawRequest) -> SamplingConfig:
        """The native request's call settings -> the canonical `SamplingConfig` (for the
        trace's per-call records): the `sampling_fields` whitelist, with this format's
        aliases mapped onto the typed knobs; dialect-specific keys ride as extras."""
        return SamplingConfig.model_validate(
            {k: v for k, v in body.items() if k in self.sampling_fields}
        )

    @abstractmethod
    def parse_response(self, response: RespT) -> Response:
        """A native (non-streamed) response -> the vf `Response` we consume."""

    def validate_response(self, raw: dict) -> RespT:
        """Validate a native response, normalizing provider-compatible extensions if needed."""
        return self.response_type.model_validate(raw)

    @abstractmethod
    def rewrite_request(
        self, body: RawRequest, before: Request, after: Request
    ) -> None:
        """Patch rewritten user/tool messages into the native conversation."""

    @abstractmethod
    def rewrite_response(self, raw: dict, text: str) -> None:
        """Replace the native assistant response with inert text."""

    @abstractmethod
    def stream_events(self, raw: dict) -> list[bytes]:
        """Serialize a rewritten response as a minimal native SSE stream."""

    @abstractmethod
    def stream_parser(self) -> StreamParser:
        """Create the per-request incremental parser for a native SSE response."""

    @abstractmethod
    def apply_overrides(
        self,
        body: RawRequest,
        model: str,
        sampling: SamplingConfig,
        *,
        authoritative: bool = True,
    ) -> RawRequest:
        """Return `body` with `model` + `sampling` imposed in this protocol's shape."""
