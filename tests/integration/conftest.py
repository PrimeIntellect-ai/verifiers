"""Shared fixtures for the integration suite: REAL eval runs (a live model endpoint, real
runtimes) with the smallest settings that still exercise the path, asserting on the
resulting `Trace`(s). They need a model API key (`PRIME_API_KEY`); without one the
model-driven tests skip.

Each behavior module fixes one task and fans it across the harness x runtime grid in
`grid.py`, which also says why a cell is skipped. `run` drives `vf-run`'s in-process
runner. The placement fixtures below are indirect-only: they translate a parametrized
value, and using one without `indirect=True` fails loudly.
"""

import asyncio
import json
import os
from collections import Counter, defaultdict
from contextlib import asynccontextmanager
from pathlib import Path

import pytest
from aiohttp import test_utils, web
from grid import CI_MODEL_GAPS, agent_seats

from verifiers.v1.cli.run import run_episodes
from verifiers.v1.clients import EvalClientConfig, ModelContext
from verifiers.v1.configs.cli.run import RunnerConfig
from verifiers.v1.configs.harness import HarnessConfig
from verifiers.v1.configs.retries import RetryConfig, RetryRule
from verifiers.v1.configs.sampling import SamplingConfig
from verifiers.v1.episode import Episode
from verifiers.v1.utils.loaders import harness_config_type
from verifiers.v1.utils.prime import load_prime_config

CI_MODEL = "internal/deepseek-v4.1-flash-1017-ci"
CI_REASONING_EFFORT = "low"
# Judge config fields that keep config-plugged judges on the CI model and effort.
CI_JUDGE = {"model": CI_MODEL, "sampling": {"reasoning_effort": CI_REASONING_EFFORT}}
CI_DECISION_JUDGE = {"model": "cloudflare/clef"}
# Retry transient faults only; any other error fails the test.
CI_RETRIES = RetryConfig(
    rules=[
        *(
            RetryRule(type=error_type, max_retries=2)
            for error_type in (
                "ProviderError",
                "InterceptionError",
                "HarnessError",
                "RelayError",
            )
        ),
        # Retry confirmed provider faults, never an ordinary guest shutdown.
        RetryRule(
            type="SandboxError",
            message=(
                r"\(unavailable\)"
                r"|HTTP 429:"
                r"|HTTP 403: Blocked at edge"
                r"|process stream RPC failed \(not_found\): The sandbox has been terminated"
                r"|fork/exec /bin/bash: input/output error"
                r"|^workspace lost by its provider \(GUEST_CRASHED\)$"
                r"|Upload failed:"
            ),
            max_retries=2,
        ),
    ]
)

# Fixture tasksets (echo, echo-agentic, ...) live in tests/integration/fixtures,
# added to the path via `pythonpath` in pyproject so the loader resolves them by id.

LIVE_FIXTURES = {"run", "live_ctx"}


@pytest.fixture
def harness_runtime(request) -> dict:
    param = request.param
    return {"type": param} if isinstance(param, str) else dict(param)


@pytest.fixture
def tool_runtime(request) -> dict:
    """A `taskset.task.tools` override placing the tool server in the task's native
    `tools` service VM (`service`), or its own runtime, by type."""
    if request.param == "service":
        return {"service": "tools"}
    return {"runtime": {"type": request.param}}


@pytest.fixture
def harness(request) -> HarnessConfig:
    config = {"id": request.param} if isinstance(request.param, str) else request.param
    harness = harness_config_type(config["id"]).model_validate(config)
    if "scripted_model" not in request.fixturenames and (
        reason := CI_MODEL_GAPS.get((harness.id, harness.dialect))
    ):
        pytest.skip(reason)
    return harness


def pytest_configure(config) -> None:
    """Self-launching tool servers run `python -m <module>` in a fresh subprocess, which
    inherits `PYTHONPATH` but not pytest's in-process `pythonpath`. Put the fixture dir on
    `PYTHONPATH` so a fixture server module (e.g. `tool_response_image`)
    resolves there too — an installed example package (e.g. `glossary`) already would."""
    config.addinivalue_line(
        "markers", "opencode: integration cells on the OpenCode harness"
    )
    fixtures = str(Path(__file__).parent / "fixtures")
    existing = os.environ.get("PYTHONPATH", "")
    if fixtures not in existing.split(os.pathsep):
        os.environ["PYTHONPATH"] = (
            f"{fixtures}{os.pathsep}{existing}" if existing else fixtures
        )


def pytest_collection_modifyitems(config, items) -> None:
    """Skip the model-driven tests when no model endpoint is configured; the rest
    (scripted harness behaviors, the examples' own key check) decide for themselves."""
    if os.environ.get("PRIME_API_KEY") or load_prime_config().get("api_key"):
        return
    skip = pytest.mark.skip(
        reason="needs Prime credentials (PRIME_API_KEY or prime login)"
    )
    for item in items:
        if LIVE_FIXTURES & set(getattr(item, "fixturenames", ())):
            item.add_marker(skip)


def _label_prime_runtimes(config: dict) -> None:
    """Tag every prime runtime config (nested: harness / tool) with a `vf-ci` label, so
    leftover sandboxes can be found and cleaned up."""
    if isinstance(config, dict):
        if config.get("type") == "prime":
            config.setdefault("labels", ["vf-ci"])
        for value in config.values():
            _label_prime_runtimes(value)


def _eval_config(
    taskset: str,
    *,
    harness: str | HarnessConfig | None = "null",
    n: int = 1,
    num_tasks: int = 1,
    max_tokens: int = 2048,
    max_turns: int | None = 4,
    rollout_timeout: float = 180,
    taskset_overrides: dict | None = None,
    runtime: dict | None = None,
    env: dict | None = None,
    reasoning_effort: str | None = CI_REASONING_EFFORT,
    model: str = CI_MODEL,
    client: dict | None = None,
) -> RunnerConfig:
    """Build the smallest `RunnerConfig` that still exercises the path, used by the `run`
    fixture. `taskset_overrides` merges onto the
    `{id: ...}` config; `runtime` places the `agent` seat's harness (an agent field, not a
    harness one).

    `harness=None` leaves every seat on its own story — the multi-agent case: there
    is no run-level harness, so a single-agent test's `harness` lands on the `agent`
    seat and a multi-agent test pins its seats through `env` role fields instead."""
    taskset_cfg = {"id": taskset, **(taskset_overrides or {})}
    env_cfg = dict(env or {})
    _label_prime_runtimes(taskset_cfg)
    if harness:
        env_cfg.setdefault("agent", {})["harness"] = (
            harness_config_type(harness)(id=harness)
            if isinstance(harness, str)
            else harness
        )
    if runtime:
        runtime_cfg = dict(runtime)
        _label_prime_runtimes(runtime_cfg)
        env_cfg.setdefault("agent", {})["runtime"] = runtime_cfg
    env_cfg.setdefault("retries", CI_RETRIES)
    # Per-run caps live on the seats: cap each role the env declares (a test's own
    # seat dict wins over the shared defaults).
    for seat in agent_seats(taskset, env_cfg.get("id", "")):
        seat_cfg = env_cfg.setdefault(seat, {})
        seat_cfg.setdefault("max_turns", max_turns)
        seat_cfg.setdefault("max_output_tokens", max_tokens)
        seat_cfg.setdefault("timeout", {"rollout": rollout_timeout, "scoring": 60})
        # Agent runs retry locally; interactions retry with their whole episode.
        seat_cfg.setdefault("retries", CI_RETRIES)
    return RunnerConfig(
        env={
            "taskset": taskset_cfg,
            **env_cfg,
        },
        select={"limit": num_tasks},
        num_rollouts=n,
        sampling={
            "max_tokens": max_tokens,
            "reasoning_effort": reasoning_effort,
        },
        model=model,
        **({"client": client} if client else {}),
    )


@pytest.fixture
def run(tmp_path):
    """Run a taskset's episodes in-process with `vf-run`'s runner, saving them under
    `tmp_path`."""

    async def _episodes(taskset: str, **kwargs) -> list[Episode]:
        config = _eval_config(taskset, **kwargs)
        config.output_dir = tmp_path
        return await run_episodes(config)

    return _episodes


@pytest.fixture
async def live_ctx():
    """The live `ModelContext` (default model + endpoint config, provider-default sampling)
    for driving `Agent` directly — the agent-surface counterpart of `run`."""
    # Endpoint config only — each rollout builds and closes its own client.
    yield ModelContext(
        model=CI_MODEL,
        client=EvalClientConfig(),
        sampling=SamplingConfig(max_tokens=2048, reasoning_effort=CI_REASONING_EFFORT),
    )


def scripted_chat_reply(
    model: str,
    *,
    content: str = "OK",
    tool: str = "",
    arguments: dict | None = None,
    call_id: str = "scripted",
) -> dict:
    """One chat-completions reply for the scripted upstream."""
    message = {"role": "assistant", "content": None if tool else content}
    if tool:
        message["tool_calls"] = [
            {
                "id": call_id,
                "type": "function",
                "function": {"name": tool, "arguments": json.dumps(arguments or {})},
            }
        ]
    return {
        "id": f"chatcmpl-{call_id}",
        "object": "chat.completion",
        "created": 0,
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": message,
                "finish_reason": "tool_calls" if tool else "stop",
            }
        ],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    }


@pytest.fixture
async def scripted_model():
    """A deterministic upstream model: every call gets a plain "OK" in the caller's own
    dialect (chat completions, Responses, or Anthropic messages), streamed through that
    dialect's own encoder when asked. Yields a client config pointing at it."""
    from verifiers.v1.dialects.anthropic import AnthropicDialect
    from verifiers.v1.dialects.chat import ChatDialect
    from verifiers.v1.dialects.gemini_generate_content import (
        GeminiGenerateContentDialect,
    )
    from verifiers.v1.dialects.gemini_interactions import GeminiInteractionsDialect
    from verifiers.v1.dialects.responses import ResponsesDialect

    def responses(model: str) -> dict:
        text = {"type": "output_text", "text": "OK", "annotations": []}
        return {
            "id": "resp_scripted",
            "object": "response",
            "created_at": 0,
            "model": model,
            "status": "completed",
            "output": [
                {
                    "type": "message",
                    "id": "msg_scripted",
                    "status": "completed",
                    "role": "assistant",
                    "content": [text],
                }
            ],
            "parallel_tool_calls": True,
            "tool_choice": "auto",
            "tools": [],
            "usage": {
                "input_tokens": 1,
                "output_tokens": 1,
                "total_tokens": 2,
                "input_tokens_details": {"cached_tokens": 0},
                "output_tokens_details": {"reasoning_tokens": 0},
            },
        }

    def anthropic(model: str) -> dict:
        return {
            "id": "msg_scripted",
            "type": "message",
            "role": "assistant",
            "model": model,
            "content": [{"type": "text", "text": "OK"}],
            "stop_reason": "end_turn",
            "stop_sequence": None,
            "usage": {"input_tokens": 1, "output_tokens": 1},
        }

    def gemini(model: str) -> dict:
        return {
            "id": "int_scripted",
            "object": "interaction",
            "model": model,
            "status": "completed",
            "steps": [
                {"type": "model_output", "content": [{"type": "text", "text": "OK"}]}
            ],
            "usage": {
                "total_input_tokens": 1,
                "total_output_tokens": 1,
                "total_tokens": 2,
            },
        }

    def gemini_generate_content(model: str) -> dict:
        return {
            "responseId": "resp_scripted",
            "modelVersion": model,
            "candidates": [
                {
                    "index": 0,
                    "content": {"role": "model", "parts": [{"text": "OK"}]},
                    "finishReason": "STOP",
                }
            ],
            "usageMetadata": {
                "promptTokenCount": 1,
                "candidatesTokenCount": 1,
                "totalTokenCount": 2,
            },
        }

    routes = [
        ("/chat/completions", ChatDialect(), scripted_chat_reply),
        ("/responses", ResponsesDialect(), responses),
        ("/messages", AnthropicDialect(), anthropic),
        ("/interactions", GeminiInteractionsDialect(), gemini),
        (":generateContent", GeminiGenerateContentDialect(), gemini_generate_content),
        (
            ":streamGenerateContent",
            GeminiGenerateContentDialect(),
            gemini_generate_content,
        ),
    ]

    def build_reply(path, body, request=None):
        dialect, build = next(
            (dialect, build)
            for suffix, dialect, build in routes
            if path.endswith(suffix)
        )
        model = (
            dialect.request_model(request, body)
            if request is not None
            else body.get("model")
        )
        return dialect, build(str(model or "scripted"))

    async with serve_scripted_model(build_reply) as client:
        yield client


@asynccontextmanager
async def serve_scripted_model(build_reply):
    """Serve deterministic upstream responses using each dialect's stream encoding."""
    import inspect

    takes_request = len(inspect.signature(build_reply).parameters) >= 3

    async def answer(request: web.Request) -> web.StreamResponse:
        body = await request.json()
        result = (
            build_reply(request.path, body, request)
            if takes_request
            else build_reply(request.path, body)
        )
        dialect, raw = await result if inspect.isawaitable(result) else result
        if not dialect.streaming(body, request.path):
            return web.json_response(raw)
        response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await response.prepare(request)
        for event in dialect.stream_events(raw):
            await response.write(event)
        await response.write_eof()
        return response

    app = web.Application()
    app.router.add_post("/{tail:.*}", answer)
    async with test_utils.TestServer(app) as site:
        yield {"base_url": str(site.make_url("/v1"))}


class ScriptedModels:
    """Play each seat's script by turn, including retries after a held reply."""

    def __init__(self) -> None:
        self.scripts: dict[str, list[tuple[str, object]]] = {}
        self.calls: Counter[tuple[str, int]] = Counter()
        self.arrived: defaultdict[tuple[str, int], asyncio.Event] = defaultdict(
            asyncio.Event
        )
        self.gates: dict[tuple[str, int], asyncio.Event] = {}
        self.client: dict[str, str] = {}

    def hold(self, model: str, turn: int) -> None:
        self.gates[(model, turn)] = asyncio.Event()

    async def held(self, model: str, turn: int) -> None:
        await self.arrived[(model, turn)].wait()

    def release(self) -> None:
        for gate in self.gates.values():
            gate.set()

    def reset(self) -> None:
        self.release()
        self.calls.clear()
        self.arrived.clear()
        self.gates.clear()

    def turns(self, model: str) -> list[int]:
        """The turns the model was asked for, with repeats."""
        return sorted(
            turn
            for (name, turn), n in self.calls.items()
            if name == model
            for _ in range(n)
        )

    async def answer(self, path, body):
        from verifiers.v1.dialects.chat import ChatDialect

        model = body["model"]
        turn = sum(m.get("role") == "assistant" for m in body["messages"]) + 1
        key = model, turn
        self.calls[key] += 1
        self.arrived[key].set()
        if gate := self.gates.get(key):
            await gate.wait()
        script = self.scripts[model]
        tool, value = script[turn - 1] if turn <= len(script) else ("say", "done")
        reply = (
            {"content": value} if tool == "say" else {"tool": tool, "arguments": value}
        )
        return ChatDialect(), scripted_chat_reply(
            model, call_id=f"call_{turn}", **reply
        )


@pytest.fixture
async def models():
    server = ScriptedModels()
    async with serve_scripted_model(server.answer) as client:
        server.client = client
        try:
            yield server
        finally:
            server.release()


# The scripted engine's tokenizer and MoE shape; routing row `i` holds `i % 251`.
ENGINE_MODEL = "Qwen/Qwen3-0.6B"
ENGINE_ROUTING = (2, 2)  # (layers, top_k)


@pytest.fixture
async def scripted_engine():
    """A deterministic vLLM `/inference/v1/generate` engine for the train client: every call
    samples "DETERMINISTIC_BLOCK", with MoE routing for each forwarded position (the last
    sampled token never is), in the compact JSON vLLM sends. Yields a train client config
    pointing at it."""
    import base64
    import json

    import numpy as np
    from transformers import AutoTokenizer

    reply = AutoTokenizer.from_pretrained(ENGINE_MODEL).encode(
        "DETERMINISTIC_BLOCK", add_special_tokens=False
    )

    async def generate(request: web.Request) -> web.Response:
        body = await request.json()
        prompt = body["token_ids"]
        completion = [*reply, body["sampling_params"]["stop_token_ids"][0]]
        rows = len(prompt) + len(completion) - 1
        routing = np.broadcast_to(
            (np.arange(rows) % 251).astype(np.uint8)[:, None, None],
            (rows, *ENGINE_ROUTING),
        )
        choice = {
            "token_ids": completion,
            "logprobs": {
                "content": [
                    {"token": f"token_id:{token}", "logprob": -0.5}
                    for token in completion
                ]
            },
            "finish_reason": "stop",
            "routed_experts": {
                "data": base64.b64encode(routing.tobytes()).decode(),
                "shape": [rows, *ENGINE_ROUTING],
                "start": 0,
            },
        }
        usage = {
            "prompt_tokens": len(prompt),
            "completion_tokens": len(completion),
            "total_tokens": len(prompt) + len(completion),
        }
        payload = {"request_id": "gen-scripted", "choices": [choice], "usage": usage}
        return web.Response(
            body=json.dumps(payload, separators=(",", ":")),
            content_type="application/json",
        )

    app = web.Application()
    app.router.add_post("/inference/v1/generate", generate)
    async with test_utils.TestServer(app) as site:
        yield {
            "type": "train",
            "base_url": str(site.make_url("/v1")),
            "renderer_model_name": ENGINE_MODEL,
        }


@pytest.fixture
async def taken(monkeypatch):
    """Check cleanup of every VM snapshot and remove leftovers from failed runs."""
    from prime_sandboxes import APIError, AsyncSandboxClient

    from verifiers.v1.runtimes import PrimeBackend, Snapshot

    snapshots: list[str] = []
    snapshot_network = PrimeBackend.snapshot_network

    async def recording(self, peers, named=None):
        def record(results):
            snapshots.extend(result.id for result in results)
            if named is not None:
                named(results)

        return await snapshot_network(self, peers, record)

    monkeypatch.setattr(PrimeBackend, "snapshot_network", recording)
    yield snapshots
    if not snapshots:
        return
    pending = set(snapshots)
    try:
        async with AsyncSandboxClient() as client:
            for key in snapshots:
                try:
                    state = (await client.get_checkpoint(key)).state
                except APIError as exc:
                    if not str(exc).startswith("HTTP 404"):
                        raise
                else:
                    assert state == "DELETING", (
                        f"snapshot {key} leaked in state {state}"
                    )
                pending.discard(key)
    finally:
        if pending:
            await PrimeBackend.discard([Snapshot(id=key) for key in pending])
