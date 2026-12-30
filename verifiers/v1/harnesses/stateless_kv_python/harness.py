"""Stateless KV-Only Python Harness (`id = "stateless-kv-python"`).

Exposes the exact same `ipython` tool name (`{"code": str}`) and `kv.*` Python API
as `RLMHarness`, while eliminating ALL external disk and cross-turn RAM escape hatches:
  - Every `ipython` call runs in a fresh ephemeral Linux child forked from a clean,
    single-threaded zygote process (zero cross-turn Python globals or `sys.modules` state).
  - Linux Landlock LSM + `RLIMIT_FSIZE=0` + x86_64 `seccomp-bpf` block all filesystem
    writes, workspace reads, subprocesses, shared memory, and network sockets.
  - `KV_API_TOKEN` never enters the sandboxed child (proxied over a pre-opened FD).
  - `strict_kv_only=True` enforces short semantic `kv.tag(...)` names/counts and disables
    detached snapshots on `KVSessionController`.
  - Runs directly in-process with `NEEDS_CONTAINER = False` (zero Docker/Prime sandbox
    overhead) while still supporting MCP toolsets for turn-based streaming task feeds.
"""

from __future__ import annotations

import asyncio
import json
from contextlib import AsyncExitStack
from typing import Any, Literal

import certifi
import httpx
from openai import APIStatusError, AsyncOpenAI, DefaultAsyncHttpxClient
from pydantic import Field, PositiveInt

from verifiers.v1.clients import ModelContext
from verifiers.v1.configs.harness import HarnessConfig
from verifiers.v1.dialects.chat import message_to_wire
from verifiers.v1.harness import Harness
from verifiers.v1.harnesses.stateless_kv_python.sandbox import (
    StatelessKVPythonExecutor,
    _truncate_output,
)
from verifiers.v1.harnesses.utils.compaction import (
    COMPACTION_ATTEMPTS,
    CompactionFailed,
    CompactionFormatViolation,
    Compactor,
    bound_tool_message,
    discover_threshold,
    is_context_overflow,
)
from verifiers.v1.harnesses.utils.core import chat, gate_tool_call
from verifiers.v1.harnesses.utils.mcp import call_mcp, connect_mcp
from verifiers.v1.runtimes import ProgramResult, Runtime
from verifiers.v1.task import TaskData
from verifiers.v1.trace import Trace

STATELESS_KV_SYSTEM_PROMPT = """\
You have direct programmatic control over your own live GPU KV cache via the pre-imported `kv` Python module in the `ipython` tool.

Core `kv` API (`kv.messages()`, `kv.turns()`, `kv.find(...)`, `span.find(...)`, and `kv.slice(...)` return `Span` objects with `.start`, `.end`, `.length`, `.role`, `.preview`, `.text`, slicing `span[a:b]`, and position set ops `a - b`, `a | b`, `a & b`; the system prompt is pinned automatically):
- Inspect & label: `kv.info()`, `kv.messages()`, `kv.turns()`, `kv.find(query, regex=False, role=None, within=None)`, `kv.slice(start, end)`, `kv.read_text(span)`, `kv.pin(span)`, `kv.tag(name, span)`.
- GPU probes (read-only): `kv.stats(span, scope="all_attn", reduce="summary")` (keys: `positions`, `per_position_k_norm`, `per_position_v_norm`; `.mean_for(sub)`), `kv.probe_attention(query, keys, scope="full_attn", metric="softmax", value_weighted=True)` (keys: `query_positions`, `key_positions`, `mean_over_layers`; `.for_span(s)`, `.mean_for(s)`, `.sum_for(s)`).
- KV edits (staged; pass `Span` objects and call `kv.commit()` to apply atomically; `receipt["warnings"]` reports skipped pinned tokens or length mismatches):
  - `kv.evict(span)` / `kv.keep_only(spans)` — remove tokens and free `live_tokens`.
  - `kv.scale(span, k=..., v=..., scope="full_attn")` / `kv.affine(span, k_scale=..., v_scale=..., k_bias=..., v_bias=...)` — in-place K/V tensor scaling/steering (does NOT free `live_tokens`).
  - `kv.copy(src, dst, alpha=...)` / `kv.merge(sources, dst=None, weights=..., evict_sources=True)` — positional KV blend over `[:min(len(src), len(dst))]` (when `dst=None`, folds `sources[1:]` into `sources[0]`). Note: `kv.read_text(dst)` decodes original token IDs and does NOT reflect in-place KV-tensor blends; read merged spans via your own attention.

Quick reference (run mid-episode after bulky tool outputs arrive, not just at turn 0):
```python
live = kv.info()['live_tokens']
stale = [m for m in kv.messages()[1:-2] if m.role == 'tool' and m.length > 500 and not m.pinned]
if stale: kv.evict(stale); kv.commit()
```

Runtime rules:
- Each `ipython` call runs in a fresh, stateless Python process with no writable disk, no shell, and no network.
- Variables do NOT persist across tool calls. Your live GPU KV cache is your ONLY persistent memory across turns — manage it via the `kv` API to stay within your live KV budget."""

STATELESS_IPYTHON_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "ipython",
        "description": (
            "Execute Python in a fresh, stateless process with `kv` and standard math/re/json "
            "libraries pre-imported. Variables do NOT persist across calls and there is no "
            "writable filesystem or shell; use this for `kv.*` operations and within-turn computation."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "code": {
                    "type": "string",
                    "description": "Python code to execute.",
                },
                "timeout": {
                    "type": "integer",
                    "description": "Optional timeout in seconds.",
                },
            },
            "required": ["code"],
        },
    },
}


class StatelessKVPythonHarnessConfig(HarnessConfig):
    dialect: Literal["chat_completions"] = "chat_completions"
    kv_programming: bool = True
    """Always enable KV-cache programming (`KVSessionController` + `/kv/{cap}`)."""
    kv_system_prompt: bool = True
    """Append concise stateless `kv` API & runtime instructions to the system prompt."""
    kv_live_limit_tokens: PositiveInt | None = None
    """Hard live-KV token cap enforced per session."""
    kv_use_v9_budget: bool = True
    kv_use_v9_finalize: bool = True
    kv_fallback_compaction: bool = False
    """When True with `kv_programming=True`, exceeding `kv_live_limit_tokens` triggers penalized
    emergency text compaction instead of stopping the rollout with `kv_context_exceeded`."""
    kv_fallback_reward_cap: float = Field(default=0.4, ge=0.0, lt=1.0)
    """Reward cap in `v9.finalize()` for correct rollouts that triggered >=1 emergency text compaction."""
    v9_cliff_aware: bool = False
    """Opt-in cliff-aware Tier-1 ranking in `verifiers.v1.kv.rank` (also controllable via `KV_V9_CLIFF_AWARE=1`)."""
    kv_warn_fraction: float = Field(default=0.55, ge=0.0, le=1.0)
    """Fraction of `kv_live_limit_tokens` at which a post-cell KV pressure warning is appended."""
    kv_max_trajectory_tokens: PositiveInt | None = None
    """Optional cumulative trajectory token cap (`L_cum`)."""
    kv_subagent_mode: Literal["isolated"] = "isolated"
    """Single-agent isolated KV mode (no detached snapshots or sub-agents)."""
    strict_kv_only: bool = True
    """Enforce short semantic `kv.tag` identifiers/counts to prevent covert KV-controller stashing."""
    kv_max_tag_len: PositiveInt = 24
    kv_max_tags: PositiveInt = 16
    expose_ipython: bool = True
    """Whether to expose the stateless `ipython` tool (False for `nokv` / `fifo` baseline arms)."""
    auto_fifo_evict: bool = False
    """If True, automatically evict oldest non-pinned non-system messages when approaching `B` (FIFO baseline)."""
    auto_fifo_trigger_fraction: float = Field(default=0.70, ge=0.1, le=0.99)
    """Fraction of `kv_live_limit_tokens` that triggers automatic FIFO eviction."""
    auto_fifo_target_fraction: float = Field(default=0.50, ge=0.1, le=0.95)
    """Target fraction of `kv_live_limit_tokens` after automatic FIFO eviction."""
    max_total_turns: PositiveInt = 80
    """Maximum model turns per rollout."""
    max_tool_output_bytes: PositiveInt = 8192
    """Maximum bytes returned from a single `ipython` cell."""
    max_mcp_output_bytes: PositiveInt = 20_000
    """Maximum bytes returned from a single MCP tool call (e.g., streaming chunks)."""
    cell_timeout_s: PositiveInt = 45
    """Per-cell wall-clock timeout in seconds (CPU time inside child is still capped at <=15s)."""
    enable_landlock: bool = True
    """Enforce Linux Landlock LSM read-only filesystem isolation inside every cell child."""
    enable_seccomp: bool = True
    """Enforce x86_64 seccomp-bpf syscall filtering inside every cell child."""
    kv_disabled_ops: list[str] = Field(default_factory=list)
    """Optional list of KV op names blocked at the proxy boundary (e.g. for evict-only ablations)."""
    append_to_system_prompt: str | None = None
    """Optional extra instructions appended to the system prompt."""


class StatelessKVPythonHarness(Harness[StatelessKVPythonHarnessConfig]):
    APPENDS_SYSTEM_PROMPT = True
    SUPPORTS_MCP = True
    SUPPORTS_RESUME = True
    SUPPORTS_TOOL_INTERCEPTION = True
    EXECUTES_CODE = True
    NEEDS_CONTAINER = False

    async def setup(self, runtime: Runtime) -> None:
        return None

    async def launch(
        self,
        ctx: ModelContext,
        trace: Trace,
        runtime: Runtime,
        endpoint: str,
        secret: str,
        mcp_urls: dict[str, str],
        data: TaskData,
        tool_interception_url: str | None = None,
    ) -> ProgramResult:
        task_system, prompt = self.resolve_prompt(data)
        sys_parts = [
            p
            for p in (
                task_system,
                STATELESS_KV_SYSTEM_PROMPT if self.config.kv_system_prompt else None,
                self.config.append_to_system_prompt,
            )
            if p
        ]
        system_prompt = "\n\n".join(sys_parts) or None

        if isinstance(prompt, str):
            initial: list[dict[str, Any]] = [{"role": "user", "content": prompt}] if prompt else []
        else:
            initial = [message_to_wire(m) for m in (prompt or [])]

        messages: list[dict[str, Any]] = (
            [{"role": "system", "content": system_prompt}] if system_prompt else []
        )
        messages.extend(initial)

        kv_api_url = runtime.env.get("KV_API_URL", "")
        kv_api_token = runtime.env.get("KV_API_TOKEN", "")
        if not kv_api_url:
            raise RuntimeError(
                "StatelessKVPythonHarness requires KV_API_URL in runtime.env "
                "(ensure kv_programming=True on the client/harness)."
            )

        executor: StatelessKVPythonExecutor | None = (
            StatelessKVPythonExecutor(
                kv_api_url=kv_api_url,
                kv_api_token=kv_api_token,
                enable_landlock=self.config.enable_landlock,
                enable_seccomp=self.config.enable_seccomp,
                default_timeout_s=self.config.cell_timeout_s,
                max_output_bytes=self.config.max_tool_output_bytes,
                disabled_ops=self.config.kv_disabled_ops,
            )
            if self.config.expose_ipython
            else None
        )

        client = AsyncOpenAI(
            base_url=endpoint,
            api_key=secret,
            timeout=httpx.Timeout(600.0, connect=10.0),
            http_client=DefaultAsyncHttpxClient(verify=certifi.where()),
        )
        tool_client = (
            httpx.AsyncClient(timeout=httpx.Timeout(None, connect=5.0))
            if tool_interception_url
            else None
        )
        kv_http = httpx.AsyncClient(
            timeout=httpx.Timeout(30.0, connect=5.0),
            headers={"Authorization": f"Bearer {kv_api_token}"} if kv_api_token else {},
        )

        async def _kv_post(op: str, payload: dict[str, Any] | None = None) -> dict[str, Any] | None:
            try:
                resp = await kv_http.post(f"{kv_api_url.rstrip('/')}/{op}", json=payload or {})
                if resp.status_code == 200:
                    data = resp.json()
                    if isinstance(data, dict) and data.get("ok"):
                        res = data.get("result")
                        return res if isinstance(res, dict) else {}
            except Exception:
                return None
            return None

        async def _maybe_auto_fifo_evict(pending_chars: int) -> None:
            limit = self.config.kv_live_limit_tokens
            if not self.config.auto_fifo_evict or limit is None:
                return
            info = await _kv_post("info", {})
            if not info:
                return
            live = int(info.get("live_tokens") or 0)
            est_pending = max(0, pending_chars // 3)
            trigger = min(int(limit * self.config.auto_fifo_trigger_fraction), int(limit * 0.85))
            if live + est_pending < trigger:
                return
            msgs_res = await _kv_post("messages", {})
            spans = list((msgs_res or {}).get("messages") or [])
            if not spans:
                return
            target_tokens = int(limit * self.config.auto_fifo_target_fraction)
            needed = max(0, (live + est_pending) - target_tokens)
            if needed <= 0:
                return
            evicted = 0
            staged_any = False
            saw_initial_user = False
            # Evict oldest non-system, non-pinned, non-initial-user spans first.
            for idx, sp in enumerate(spans):
                role = str(sp.get("role") or "")
                if role == "system" or sp.get("pinned"):
                    continue
                if role == "user" and not saw_initial_user:
                    saw_initial_user = True
                    continue
                # Keep the most recent span so the model sees its latest turn.
                if idx >= len(spans) - 1:
                    continue
                length = int(sp.get("length") or 0)
                start = int(sp.get("start") or 0)
                end = int(sp.get("end") or 0)
                if length <= 0 or end <= start:
                    continue
                res = await _kv_post(
                    "stage",
                    {
                        "kind": "evict",
                        "target": {"start": start, "end": end},
                        "force": False,
                        "commit": False,
                    },
                )
                if res is not None:
                    staged_any = True
                    evicted += length
                if evicted >= needed:
                    break
            if staged_any:
                await _kv_post("commit", {})

        tools: list[dict[str, Any]] = [STATELESS_IPYTHON_TOOL] if self.config.expose_ipython else []
        reserved = {"ipython"} if self.config.expose_ipython else set()
        turns = 0
        stop_reason: str | None = None
        pending_chars = 0

        try:
            async with AsyncExitStack() as stack:
                if mcp_urls:
                    mcp_cfg = {
                        "mcpServers": {
                            name: {"url": url, "timeout": self.config.tool_timeout}
                            for name, url in mcp_urls.items()
                        }
                    }
                    mcp_tools, dispatch, servers = await asyncio.wait_for(
                        connect_mcp(mcp_cfg, stack, reserved),
                        timeout=60.0,
                    )
                    tools.extend(mcp_tools)
                else:
                    dispatch, servers = {}, {}

                compactor: Compactor | None = None
                if self.config.kv_fallback_compaction:
                    threshold = (
                        max(1, int(self.config.kv_live_limit_tokens) - 2)
                        if self.config.kv_live_limit_tokens is not None
                        else await discover_threshold(client, ctx.model)
                    )
                    compactor = Compactor(
                        client=client,
                        model=ctx.model,
                        tools=tools,
                        enabled=True,
                        threshold=threshold,
                        attempts=COMPACTION_ATTEMPTS,
                        chat_fn=chat,
                    )

                while turns < self.config.max_total_turns:
                    turns += 1
                    if self.config.auto_fifo_evict and turns > 1:
                        await _maybe_auto_fifo_evict(pending_chars)
                    pending_chars = 0
                    try:
                        if compactor is not None:
                            prev_compactions = compactor.compaction_count
                            completion, messages = await compactor.complete(messages)
                            if compactor.compaction_count > prev_compactions:
                                cur = max(
                                    compactor.compaction_count,
                                    round(float(trace.metrics.get("kv_emergency_compactions") or 0)),
                                )
                                trace.record_metric("kv_emergency_compactions", float(cur))
                                trace.record_metric("num_compactions", float(compactor.compaction_count))
                        else:
                            completion = await chat(client, ctx.model, messages, tools)
                    except CompactionFormatViolation:
                        stop_reason = "format_violation"
                        break
                    except CompactionFailed:
                        stop_reason = "compaction_failed"
                        break
                    except APIStatusError as error:
                        if is_context_overflow(error):
                            stop_reason = "kv_context_exceeded"
                            break
                        raise
                    except SystemExit as error:
                        # `chat()` raises `SystemExit(MODEL_TRANSPORT_ERROR_EXIT_CODE)` for
                        # subprocess harnesses; since `stateless-kv-python` runs in-process
                        # inside EnvWorker, convert it to a non-zero ProgramResult so
                        # `verifiers.v1.harness` raises InterceptionError instead of
                        # terminating the worker process.
                        code = error.code if isinstance(error.code, int) else 1
                        detail = str(error.__cause__ or error)
                        return ProgramResult(exit_code=code, stdout="", stderr=detail)

                    message = completion.choices[0].message
                    # A malformed tool message cannot safely be replayed as input.
                    if any(not valid_arguments(c.function.arguments) for c in message.tool_calls or []):
                        trace.record_metric("invalid_tool_arguments",1.)
                        trace.record_reward("v9",0.)
                        stop_reason="invalid_tool_arguments"
                        break
                    messages.append(message.model_dump(exclude_none=True))
                    if not message.tool_calls:
                        break

                    for call in message.tool_calls:
                        name = call.function.name
                        tool_msg: dict[str, Any] = {
                            "role": "tool",
                            "tool_call_id": call.id,
                            "content": "",
                            "name": name,
                        }
                        if tool_interception_url is not None and tool_client is not None:
                            decision = await gate_tool_call(
                                tool_client, tool_interception_url, secret, call
                            )
                            if decision["action"] == "deny":
                                messages.append(bound_tool_message(decision["message"]))
                                continue

                        try:
                            tool_args = json.loads(call.function.arguments or "{}")
                        except json.JSONDecodeError as exc:
                            content = (
                                f"error: invalid JSON in tool arguments ({exc}); "
                                "resend the call with valid JSON"
                            )
                        else:
                            if not isinstance(tool_args, dict):
                                content = (
                                    f"error: tool arguments must be a JSON object, "
                                    f"got {type(tool_args).__name__}"
                                )
                            elif name == "ipython" and executor is not None:
                                code = tool_args.get("code", "")
                                if not isinstance(code, str):
                                    code = str(code)
                                req_timeout = tool_args.get("timeout")
                                try:
                                    cell_timeout = (
                                        int(req_timeout) if req_timeout is not None else None
                                    )
                                except (TypeError, ValueError):
                                    cell_timeout = None
                                content = await executor.execute(
                                    code,
                                    timeout_s=cell_timeout,
                                    max_output_bytes=self.config.max_tool_output_bytes,
                                )
                            elif name in dispatch:
                                content = _truncate_output(
                                    await call_mcp(servers, dispatch, name, tool_args),
                                    self.config.max_mcp_output_bytes,
                                )
                                # Surface proactive KV pressure notice after large streaming chunks
                                if (
                                    self.config.expose_ipython
                                    and self.config.kv_live_limit_tokens is not None
                                ):
                                    info = await _kv_post("info", {})
                                    if info:
                                        live = int(info.get("live_tokens") or 0)
                                        limit = int(self.config.kv_live_limit_tokens)
                                        est_chunk = len(content) // 4
                                        warn_at = int(limit * self.config.kv_warn_fraction)
                                        if warn_at > 0 and live + est_chunk >= warn_at:
                                            pct = 100.0 * (live + est_chunk) / max(limit, 1)
                                            content = (
                                                f"{content}\n\n[KV WARNING] Live KV is {live:,} tokens "
                                                f"(~{live + est_chunk:,} / {limit:,} = {pct:.1f}% including this chunk). "
                                                f"Manage your live KV cache via `kv` before hitting the hard {limit:,}-token limit."
                                            )
                            else:
                                content = f"error: unknown tool {name!r}"

                        tool_msg["content"] = content
                        pending_chars += len(content)
                        # Respect the harness's configured MCP/tool output caps instead of
                        # silently re-truncating large verified payloads at 20,000 bytes.
                        max_allowed = max(
                            int(self.config.max_tool_output_bytes),
                            int(self.config.max_mcp_output_bytes),
                        )
                        if len(content.encode("utf-8")) > max_allowed:
                            messages.append(bound_tool_message(tool_msg))
                        else:
                            messages.append(tool_msg)
                else:
                    stop_reason = "max_turns"
        finally:
            if executor is not None:
                executor.close()
            await kv_http.aclose()
            await client.close()
            if tool_client is not None:
                await tool_client.aclose()

        if self.config.kv_fallback_compaction and "kv_emergency_compactions" not in trace.metrics:
            trace.record_metric("kv_emergency_compactions", 0.0)
        if stop_reason is not None:
            trace.stop(stop_reason)
        return ProgramResult(exit_code=0, stdout="", stderr="")


def valid_arguments(raw):
    try:
        return isinstance(json.loads(raw),dict)
    except (TypeError,ValueError,RecursionError):
        return False
