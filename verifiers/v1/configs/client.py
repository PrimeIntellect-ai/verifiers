"""Client configs: describe an OpenAI-compatible endpoint.

A `BaseClientConfig` is an OpenAI-compatible endpoint (base_url + API-key env var
+ extra headers); `clients.resolve_client` turns one into a live `Client` — the
interception server builds one per distinct config and shares it across the rollouts
it multiplexes. The default Prime endpoint, API key, and team fall back to
the active Prime CLI config. Both an eval's model client and in-env LLM calls (e.g. a
judge reward) build clients from these. `ClientConfig` is the CLI-selectable discriminated union
(eval | train).
"""

import os
from collections.abc import Iterator
from itertools import chain
from typing import Annotated, Literal
from urllib.parse import urlparse

from pydantic import BaseModel, Field, model_validator
from pydantic_config import BaseConfig
from renderers import RendererConfig

from verifiers.v1.utils.prime import load_prime_config

DEFAULT_PRIME_INFERENCE_URL = "https://api.pinference.ai/api/v1"

PRIME_INFERENCE_HOST = "pinference.ai"
PRIME_TEAM_ID_HEADER = "X-Prime-Team-ID"


class ClientTimeoutConfig(BaseConfig):
    """Timeouts (in seconds) for each phase of an HTTP request to the endpoint; `None`
    waits indefinitely. Distinct from the agent's stage timeouts, which bound a rollout."""

    connect: float | None = Field(30.0, gt=0)
    """Time to establish a connection, so an unreachable endpoint still fails fast."""
    read: float | None = Field(None, gt=0)
    """Time between received bytes. Unbounded by default: agentic completions are slow
    and the rollout timeout is the real backstop."""
    write: float | None = Field(None, gt=0)
    """Time between sent bytes."""
    pool: float | None = Field(None, gt=0)
    """Time to acquire a connection from the pool."""


class BaseClientConfig(BaseConfig):
    """An OpenAI-compatible endpoint. The API key is read from an env var."""

    base_url: str = DEFAULT_PRIME_INFERENCE_URL
    api_key_var: str = "PRIME_API_KEY"
    headers: dict[str, str] = Field(default_factory=dict)
    """Extra HTTP headers sent on every request."""
    headers_from_env: dict[str, str] = Field(default_factory=dict)
    """Header names mapped to environment variables, resolved when building a client.
    Set environment values override static headers."""
    timeout: ClientTimeoutConfig = ClientTimeoutConfig()

    @model_validator(mode="after")
    def apply_prime_config(self) -> "BaseClientConfig":
        if self.api_key_var != "PRIME_API_KEY":
            return self
        prime_config = load_prime_config()
        prime_base_url = (
            os.environ.get("PRIME_INFERENCE_URL")
            or prime_config.get("inference_url")
            or DEFAULT_PRIME_INFERENCE_URL
        )
        if (
            "base_url" not in self.model_fields_set
            and self.base_url == DEFAULT_PRIME_INFERENCE_URL
        ):
            # A discovered default must not become an explicit endpoint override.
            object.__setattr__(self, "base_url", prime_base_url)
        return self


class EvalClientConfig(BaseClientConfig):
    """The default (eval): forward each request to a matching endpoint via `EvalClient`."""

    type: Literal["eval"] = "eval"
    cache_retention: Literal["none", "short", "long"] | None = None
    """Anthropic prompt-cache lifetime. ``None`` follows ``PI_CACHE_RETENTION``
    (short by default); ``long`` emits ``ttl: "1h"``; ``none`` disables markers."""


class TrainClientConfig(BaseClientConfig):
    """Training: a vLLM `/inference/v1/generate` endpoint with client-side tokenization (via
    `TrainClient`), so responses carry token IDs and logprobs. Needs a running vLLM engine."""

    type: Literal["train"] = "train"
    renderer: RendererConfig | None = None
    """The `renderers.RendererConfig` to use (the same shared type prime-rl configures).
    `None` auto-resolves from the model — which falls back to the default renderer (no
    tool support) for models not in the renderer map, so set it explicitly for
    fine-tunes / tool-using envs."""
    renderer_model_name: str | None = None
    """Model the tokenizer/renderer pool is built for. Pin to the base model so a LoRA
    adapter name (served only for sampling) never drives tokenizer loading. Falls back to
    the per-request model when None."""
    multiplex: int = Field(256, ge=1)
    """Rollouts that share one renderer (~75-95 MB each): the pool warms one and grows on
    demand, so N concurrent rollouts hold ~N/multiplex tokenizers. A renderer is only busy
    for the render itself (ms against a multi-second turn), so one absorbs many rollouts;
    lower this when rendering is the slow part (very long prompts, frequent bridge misses)."""


ENDPOINT_FIELDS = frozenset({"base_url", "api_key_var", "headers", "headers_from_env"})
"""The fields that decide where a client sends which credentials."""


def same_endpoint(a: BaseClientConfig, b: BaseClientConfig) -> bool:
    return a.model_dump(include=ENDPOINT_FIELDS) == b.model_dump(
        include=ENDPOINT_FIELDS
    )


def client_configs(value: object) -> Iterator[BaseClientConfig]:
    """Every client config nested in `value`, through models, sequences and dicts."""
    if isinstance(value, BaseClientConfig):
        yield value
    if isinstance(value, BaseModel):
        for name in type(value).model_fields:
            yield from client_configs(getattr(value, name))
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from client_configs(item)
    elif isinstance(value, dict):
        for item in value.values():
            yield from client_configs(item)


# Discriminated union for a CLI-selectable client (`--client.type eval|train`).
ClientConfig = Annotated[
    EvalClientConfig | TrainClientConfig, Field(discriminator="type")
]


def resolve_api_key(config: BaseClientConfig) -> str:
    """The API key for `config`: its env var, falling back to the Prime CLI config for a
    `PRIME_API_KEY`-keyed pinference endpoint. `"EMPTY"` when unset."""
    api_key = os.environ.get(config.api_key_var)
    host = urlparse(config.base_url).hostname or ""
    if (
        not api_key
        and config.api_key_var == "PRIME_API_KEY"
        and (host == PRIME_INFERENCE_HOST or host.endswith(f".{PRIME_INFERENCE_HOST}"))
    ):
        api_key = load_prime_config().get("api_key")
    return api_key or "EMPTY"


def resolve_headers(config: BaseClientConfig) -> dict[str, str]:
    """Resolve request headers for this destination without storing credentials in config."""
    # Keep original spelling for SDKs that merge default headers case-sensitively.
    names: dict[str, str] = {}
    headers: dict[str, str] = {}
    for name, value in chain(
        config.headers.items(),
        (
            (name, value)
            for name, variable in config.headers_from_env.items()
            if (value := os.environ.get(variable)) is not None
        ),
    ):
        headers[names.setdefault(name.lower(), name)] = value
    host = urlparse(config.base_url).hostname or ""
    if (
        config.api_key_var == "PRIME_API_KEY"
        and (host == PRIME_INFERENCE_HOST or host.endswith(f".{PRIME_INFERENCE_HOST}"))
        and PRIME_TEAM_ID_HEADER.lower() not in names
    ):
        team_id = os.environ.get("PRIME_TEAM_ID") or load_prime_config().get("team_id")
        if team_id:
            headers[PRIME_TEAM_ID_HEADER] = team_id
    return headers
