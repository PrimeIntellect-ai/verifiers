"""Shared client plumbing: transport defaults and URL/key utilities."""

import re
from contextlib import AsyncExitStack
from http.cookiejar import CookieJar, DefaultCookiePolicy

import httpx
from openai import AsyncOpenAI

from verifiers.v1.configs.client import (
    BaseClientConfig,
    resolve_api_key,
    resolve_headers,
)

DEFAULT_LIMITS = httpx.Limits(max_connections=1000, max_keepalive_connections=100)
MAX_RETRIES = 0
"""No client-side retries: failures surface to the harness SDK and the trace instead of
being silently reattempted."""

# An API version path segment (`v1`, `v1beta`, `v2`, ...) — the only kind `join_url` dedups.
VERSION_SEGMENT = re.compile(r"v\d+(?:alpha|beta\d*)?")


def build_async_httpx(config: BaseClientConfig) -> httpx.AsyncClient:
    return httpx.AsyncClient(
        timeout=httpx.Timeout(**config.timeout.model_dump()), limits=DEFAULT_LIMITS
    )


def shared_httpx(
    stack: AsyncExitStack, *, timeout: httpx.Timeout | float
) -> httpx.AsyncClient:
    """Share connections across rollouts without accepting response cookies.

    Each request supplies its own credentials and any explicit session cookies.
    """
    client = httpx.AsyncClient(
        timeout=timeout,
        limits=DEFAULT_LIMITS,
        cookies=CookieJar(policy=DefaultCookiePolicy(allowed_domains=())),
    )
    stack.push_async_callback(client.aclose)
    return client


def build_async_openai(config: BaseClientConfig) -> AsyncOpenAI:
    return openai_from_httpx(config, build_async_httpx(config))


def openai_from_httpx(
    config: BaseClientConfig, client: httpx.AsyncClient
) -> AsyncOpenAI:
    # The SDK adopts the http client's timeout, so it is configured in one place.
    return AsyncOpenAI(
        base_url=config.base_url,
        api_key=resolve_api_key(config),
        default_headers=resolve_headers(config) or None,
        max_retries=MAX_RETRIES,
        http_client=client,
    )


def join_url(base_url: str, path: str) -> str:
    """Join `base_url` with a dialect path without repeating the API version segment:
    `.../api/v1` + `/v1/messages` -> `.../api/v1/messages`, and
    `.../v1` + `/v1beta/interactions` -> `.../v1/interactions`. Only version-shaped
    segments dedup, so a base ending in `/chat` doesn't swallow `/chat/completions`."""
    head, _, rest = path.lstrip("/").partition("/")
    base = base_url.rstrip("/")
    tail = base.rsplit("/", 1)[-1]
    if VERSION_SEGMENT.fullmatch(head) and VERSION_SEGMENT.fullmatch(tail):
        return f"{base}/{rest}" if rest else base
    return base + path
