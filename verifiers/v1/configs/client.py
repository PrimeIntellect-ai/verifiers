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
from itertools import chain
from typing import Annotated, Literal
from urllib.parse import urlparse

from pydantic import Field, model_validator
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
    kv_programming: bool = False
    """Enable live KV-cache weight-space programming: runs resumable vLLM sessions over
    `/kv_lab/session/turn`, exposes `/kv/{capability}` on the interception server, and
    records the authoritative `MutationProgram` onto `trace.info` for MVCC RL training."""
    kv_auto_pin_system: bool = True
    """Automatically pin system prompt tokens against accidental KV eviction."""
    kv_unit_block_size: int = Field(64, ge=1)
    """Default unit KV block size (auto-refreshed from vLLM anatomy at session start)."""
    kv_subagent_mode: Literal["isolated", "fork", "shared_dag"] = "isolated"
    """Multi-agent KV policy: 'isolated' (Level 1), 'fork' (Level 2a tree), or 'shared_dag' (Level 2b)."""
    kv_allow_cross_agent_probe: bool = False
    """Allow read-only `kv.of(child)` probing even when `kv_subagent_mode='isolated'`."""
    kv_max_parked_kv_sessions: int = Field(4, ge=1)
    """Cap on concurrent parked vLLM KV sessions + CoW snapshots per rollout."""
    kv_max_copacked_tokens: int = Field(32768, ge=256)
    """Hard ceiling on total tokens in a KV-connected multi-agent rollout component."""
    kv_detach_cross_agent_kv: bool = False
    """Option A (False, default) = full end-to-end gradient across cross-agent KV; Option B (True) = stop-grad."""
    kv_engine_urls: list[str] | None = None
    """Optional direct vLLM engine base URLs for stateful KV-cache programming (bypassing routers
    like vllm-router). When set, each rollout pins itself to one replica for all turns, subagents,
    CoW snapshots, and `/kv_lab_rpc` calls."""
    max_context_tokens: int | None = Field(None, ge=128)
    """Optional software context-window ceiling enforced by `TrainClient` (prompt + max_tokens <= limit).
    Enables simultaneous multi-budget 4-arm evaluation (e.g. Unconstrained 65K vs No-KV @ B vs Compact @ B)
    against a single 65K vLLM server without restarting vLLM."""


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
