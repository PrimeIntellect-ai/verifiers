"""RLM over ACP, with MCP tools exposed as pre-imported IPython skills."""

import hashlib
import os
import secrets
import shlex
from pathlib import Path
from typing import Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    NonNegativeInt,
    PositiveInt,
    model_validator,
)
from pydantic_config import BaseConfig

from verifiers.v1.acp import ACPConfig, ACPHarness, ACPTurn, JsonObject
from verifiers.v1.clients import ModelContext
from verifiers.v1.configs.harness import HarnessConfig
from verifiers.v1.configs.runtime import NetworkPolicyConfig
from verifiers.v1.harnesses.utils.install import ensure_installed, remove_dir
from verifiers.v1.runtimes import Runtime
from verifiers.v1.task import TaskData
from verifiers.v1.trace import Trace
from verifiers.v1.utils.logging import get_logger

logger = get_logger(__name__)

BuiltinSkill = Literal["bash", "edit", "fetch", "search"]
BuiltinTool = Literal["bash", "edit", "fetch", "ipython"]

RLM_REPO = "github.com/PrimeIntellect-ai/nano-rlm.git"
RLM_CACHE_DIR = "/tmp/vf-rlm"
RLM_STATE_DIR = "/tmp/vf-rlm-state"
RLM_RUNTIME_METADATA_KEY = "ai.prime.rlm/runtime-v1"
RLM_SESSION_METADATA_KEY = "ai.prime.rlm/session-v1"

KV_SYSTEM_PROMPT = """\
You have direct programmatic control over your own live GPU KV cache via the pre-imported `kv` Python module in IPython.

Your performance depends on both answer accuracy and live KV-cache efficiency: every turn you take attends over your current live KV cache, so letting stale, bulky, or low-value context accumulate increases KV serving cost and dilutes attention. Actively manage your live KV cache throughout the trajectory rather than leaving it untouched.

Core `kv` API (`kv.messages()`, `kv.turns()`, `kv.find(...)`, and `kv.slice(...)` return `Span` objects with `.start`, `.end`, `.length`, `.role`, `.preview`, `.text`; the system prompt is pinned automatically):
- Inspect & label: `kv.info()`, `kv.messages()`, `kv.turns()`, `kv.find(query, regex=False, role=None)`, `kv.slice(start, end)`, `kv.read_text(span)`, `kv.pin(span)`, `kv.tag(name, span)`.
- GPU probes (read-only): `kv.stats(span, scope="all_attn")`, `kv.probe_attention(query, keys, scope="full_attn", metric="softmax", value_weighted=True)`.
- KV edits (staged; pass `Span` objects and call `kv.commit()` to apply atomically):
  - `kv.evict(span)` / `kv.keep_only(spans)` — remove context you no longer need in live KV.
  - `kv.scale(span, k=..., v=..., scope="full_attn")` / `kv.affine(span, k_scale=..., v_scale=..., k_bias=..., v_bias=...)` — adjust the influence of specific spans in attention.
  - `kv.copy(src, dst, alpha=...)` / `kv.merge(sources, dst, weights=..., evict_sources=True)` — consolidate or blend KV representations across spans.

Quick reference (clean proactively mid-episode as phases finish, not just at turn 0 or near the limit):
```python
live = kv.info()['live_tokens']; msgs = kv.messages()
if len(msgs) > 1: kv.pin(msgs[1])  # pin user brief/specs; msgs[0] is system
stale = [m for m in msgs[2:-2] if m.length > 300 and not m.pinned] + [t for t in kv.turns()[:-3] if t.role == 'assistant' and t.length > 80 and not t.pinned]
if stale: kv.evict(stale); kv.commit()
```

You choose when and how to inspect, probe, or edit your KV cache (combining `kv` calls with your normal IPython work keeps turn count low). Always preserve any facts needed for your final answer. See the `kv` skill (`SKILL.md`) for full API details."""

KV_MULTIAGENT_SYSTEM_PROMPT = """\
Multi-agent KV operations (when delegating to sub-agents):
- Editable zero-copy CoW snapshot: `snap = kv.snapshot()`, edit `snap` (`snap.evict(...)`, `snap.scale(...)`, `snap.commit()`), then fork sub-agents onto it with `worker = await kv.spawn(task, name=..., kv_init=snap, keep_kv=True, persistent=...)`.
- Direct-child KV view & cross-agent transfer: `child_kv = kv.of(worker)` (full `kv` API on idle direct children), `imported = kv.import_span(child_span, dst=None, alpha=1.0, scope="all_attn")` (appends if `dst=None`, blends if `dst` given; returns a local `Span` for chaining `kv.scale(imported, ...)` before `kv.commit()`), `kv.children()`, and `worker.release()` / `snap.release()` to free GPU blocks."""


class _SessionSnapshot(BaseModel):
    model_config = ConfigDict(extra="ignore", strict=True)

    session_id: str = Field(pattern=r"^[A-Za-z0-9._:-]{1,128}$")
    metrics: dict[str, int | float]
    last_stop_reason: str | None = None


_TRUNCATION_STOPS = {
    "max_total_tokens": "max_total_tokens",
    "max_total_turns": "max_turns",
    "token_budget": "max_output_tokens",
    "compaction_failed": "compaction_failed",
    "format_violation": "format_violation",
}


class CompactionConfig(BaseConfig):
    """Context compaction policy for the RLM agent loop."""

    summarize_at_tokens: PositiveInt | None = None
    """Compact at this token count. When unset, compact when 16k tokens remain below the
    model context window when the provider advertises it."""
    max_compactions: PositiveInt | None = None
    """Compactions per session before the engine stops compacting; `None` =
    nano-rlm's default."""
    max_attempts: PositiveInt | None = None
    """Summary-generation attempts within one compaction cycle; `None` =
    nano-rlm's default (5). Training mode uses one attempt."""


class RLMHarnessConfig(HarnessConfig):
    dialect: Literal["chat_completions"] = "chat_completions"
    version: str = Field(
        default="6befbd33a877f01193bbb1227f8346f811d1c13a", min_length=1
    )
    """Git ref (branch, tag, or commit) of nano-rlm to install. Must know every
    field this harness puts on the wire, i.e. be at least the default ref."""
    training_mode: bool = True
    """Use one compaction attempt and disable automatic continuation nudges and
    runtime coaching. A normal stop with an empty reply ends with a format
    violation. Set false to allow summary retries, continuation nudges, and
    runtime coaching."""
    max_depth: NonNegativeInt | None = None
    """Recursion depth RLM may spawn sub-agents to; `None` = nano-rlm's default (1).
    Set 0 to disable recursion."""
    builtin_skills: list[BuiltinSkill] = Field(default_factory=lambda: ["edit"])
    """Built-in rlm skills to enable (the contract's `skills`); `["edit"]` by default,
    `[]` enables none. The base `skills` field takes SKILL.md paths."""
    builtin_tools: list[BuiltinTool] | None = None
    """Native tool selection; None uses nano-rlm's default and is omitted from the
    runtime contract. Explicit selection requires a nano-rlm ref supporting it."""
    vision: bool = False
    """Send images from IPython and MCP tools to a vision-capable model. Requires a
    nano-rlm version with the vision execution policy."""
    compaction: CompactionConfig | bool | None = None
    """Context compaction: a `[compaction]` section (or `true`) enables it with the
    given settings, `false` disables it (an overflowing session then fails), and
    unset defers to nano-rlm's default (on, automatic thresholds, bounded by
    `max_total_tokens`)."""
    max_concurrent_subagents: PositiveInt | None = None
    """Concurrent model calls across the session tree, including the root and compaction;
    `None` = nano-rlm's default (4), independent of recursion depth."""
    max_subagent_calls: PositiveInt | None = None
    """Tree-total recursive call cap; `None` uses nano-rlm's default (uncapped)."""
    delegation_prompt: bool | None = None
    """Append nano-rlm's delegation guidance (when to spawn children, how to brief,
    watch, collect and reconcile them) for every agent that can still delegate; `None`
    uses nano-rlm's default (off)."""
    exec_timeout: PositiveInt | None = None
    """IPython/native tool execution timeout in seconds; `None` uses nano-rlm's
    default (300). Separate from `tool_timeout`, which controls MCP calls."""
    provider_max_retries: NonNegativeInt | None = None
    """SDK retries per model call (429, 5xx, connection errors); `None` uses nano-rlm's
    default (5). Raise it so long rollouts ride out extended rate-limit bursts."""
    allow_git: bool | None = None
    """Allow unrestricted Git history queries (e.g. `git log --all`); `None` uses
    nano-rlm's default (false). Ordinary Git commands remain allowed either way;
    this is not filesystem or process isolation."""
    network_guidance: bool | None = None
    """Keep nano-rlm's prompt guidance that assumes outbound network access (installing
    extra kernel packages, the online-solutions warning). `None` turns it off when the
    box allows no network destinations and otherwise uses nano-rlm's default (on)."""
    max_total_turns: PositiveInt | None = None
    """Tree-total turn budget (one turn = one work-loop model call, any engine); every
    engine stops before its next call once spent. `None` = uncapped."""
    max_total_tokens: NonNegativeInt | None = 10_000_000
    """Tree-total budget of NEW tokens (completion + uncached prompt) across the session
    tree; once spent every engine stops and no further sub-agents spawn. 10M by default;
    `0` removes the budget (the rollout timeout is then the only terminator); `None`
    defers to nano-rlm's own default (1,000,000)."""
    max_tool_output_bytes: PositiveInt | None = None
    """Byte budget for a single tool result entering the conversation (middle truncation);
    overrides rlm's built-in 20KB default in either direction."""
    compact_runtime_prompt: bool = False
    """Compact nano-rlm's verbose built-in runtime manual (~5.8k -> ~0.35k tokens) in the
    system prompt at the interception boundary, preserving task instructions, `kv` instructions,
    `## Agent context`, and essential `rlm.shell` / `rlm.agent` / skill references verbatim."""
    append_to_system_prompt: str | None = None
    """Appended to the root engine's system prompt, after the taskset's system prompt."""
    subagent_append_to_system_prompt: str | None = None
    """Append for sub-agent engines that can still delegate (depth >= 1, below
    `max_depth`); unset falls back to `append_to_system_prompt`."""
    leaf_append_to_system_prompt: str | None = None
    """Append for depth-capped leaf engines; unset falls back to the sub-agent append."""
    kv_programming: bool = False
    """Enable KV-cache weight-space programming: bundles the `kv` Python skill package
    into `$RLM_HOME/skills/kv`, disables text compaction by default, and exposes the
    rollout's `/kv/{capability}` control plane via `KV_API_URL`/`KV_API_TOKEN`."""
    kv_system_prompt: bool = True
    """When `kv_programming=True`, append concise `kv` API instructions to the system prompt."""
    kv_subagent_mode: Literal["isolated", "fork", "shared_dag"] | None = None
    """Override multi-agent KV mode ('isolated' | 'fork' | 'shared_dag') on the rollout controller."""
    kv_allow_cross_agent_probe: bool | None = None
    kv_max_parked_kv_sessions: PositiveInt | None = None
    kv_max_copacked_tokens: PositiveInt | None = None
    kv_detach_cross_agent_kv: bool | None = None
    kv_live_limit_tokens: PositiveInt | None = None
    """Optional live-KV token cap enforced per session (independent of vLLM `max_model_len`)."""
    kv_use_v9_budget: bool = True
    """When True, agent._rollout_params overrides kv_live_limit_tokens with v9.budget(task) unless KV_EVAL_FIXED_BUDGET=1."""
    kv_use_v9_finalize: bool = True
    """When True, rollout records v9_limit so v9.finalize() runs (disabled automatically when KV_EVAL_FIXED_BUDGET=1)."""
    kv_fallback_compaction: bool = False
    """When True with `kv_programming=True`, exceeding `kv_live_limit_tokens` triggers penalized
    emergency text compaction instead of stopping the rollout with `kv_context_exceeded`."""
    kv_fallback_reward_cap: float = Field(default=0.4, ge=0.0, lt=1.0)
    """Reward cap in `v9.finalize()` for correct rollouts that triggered >=1 emergency text compaction."""
    v9_cliff_aware: bool = False
    """Opt-in cliff-aware Tier-1 ranking in `verifiers.v1.kv.rank` (also controllable via `KV_V9_CLIFF_AWARE=1`)."""
    kv_warn_fraction: float = Field(default=0.75, ge=0.0, le=1.0)
    """Fraction of `kv_live_limit_tokens` at which the IPython post-cell hook prints a 1-line KV warning."""
    kv_max_trajectory_tokens: PositiveInt | None = None
    """Optional cumulative trajectory token budget (`L_cum`, matching trainer `seq_len`). When set and
    `max_total_tokens` was left at its 10M default, also wires `max_total_tokens` to this value."""
    allow_subprocess: bool = False
    """Explicit opt-in to run RLMHarness under `SubprocessConfig` (for local/Slurm smoke tests
    without a container daemon)."""

    @model_validator(mode="after")
    def reject_disabled_tools(self) -> "RLMHarnessConfig":
        if self.disabled_tools:
            raise ValueError(
                "the rlm harness does not support `disabled_tools`; select the tool "
                "set with `builtin_tools` and skills with `builtin_skills` instead."
            )
        if self.kv_programming:
            from pathlib import Path

            from verifiers.v1.kv import KV_SKILL_DIR

            has_kv_skill = any(
                (isinstance(s, Path) and s.name == "kv")
                or (isinstance(s, dict) and str(s.get("runtime", "")).rstrip("/").endswith("/kv"))
                for s in self.skills
            )
            if not has_kv_skill:
                self.skills = [*self.skills, KV_SKILL_DIR]
            if self.compaction is None:
                if self.kv_fallback_compaction:
                    self.compaction = CompactionConfig()
                else:
                    self.compaction = False
            if (
                self.kv_max_trajectory_tokens is not None
                and "max_total_tokens" not in self.model_fields_set
            ):
                self.max_total_tokens = self.kv_max_trajectory_tokens
        return self


class RLMHarness(ACPHarness[RLMHarnessConfig]):
    APPENDS_SYSTEM_PROMPT = True
    SUPPORTS_MCP = True
    SUPPORTS_SKILLS = True
    _skills_install_dir: str | None = None

    @property
    def NEEDS_CONTAINER(self) -> bool:  # type: ignore[override]
        return not self.config.allow_subprocess

    async def setup(self, runtime: Runtime) -> None:
        directory = self._install_dir()
        binary = f"{directory}/bin/rlm"
        checkout = f"{directory}/checkout"
        ready = f"{directory}/.ready"
        ready_check = f"[ -f {shlex.quote(ready)} ] && [ -x {shlex.quote(binary)} ]"

        # Fast path: reuse content-addressed shared cache (including baked-in skills)
        # across concurrent rollouts without re-cloning or re-installing uv/venv.
        probe = await runtime.run(["sh", "-c", ready_check], {})
        if probe.exit_code != 0:
            if self.config.skills:
                await self.install_skills(runtime, f"{directory}/home/skills")
            home = f"{directory}/home" if self.config.skills else None
            home_env = f"RLM_HOME={shlex.quote(home)} " if home else ""
            local_checkout = self._local_checkout()
            if local_checkout:
                fetch_cmd = (
                    f"rm -rf {shlex.quote(checkout)} && "
                    f"cp -a {shlex.quote(local_checkout)} {shlex.quote(checkout)} && "
                    f"rm -rf {shlex.quote(checkout + '/.git')} && "
                )
            else:
                fetch_cmd = (
                    "(command -v git >/dev/null 2>&1 || "
                    "{ apt-get update -qq && apt-get install -y -qq git; } || dnf install -y -q git || apk add --no-cache git) && "
                    f"rm -rf {shlex.quote(checkout)} && git clone https://{RLM_REPO} {shlex.quote(checkout)} && "
                    f"git -C {shlex.quote(checkout)} checkout {shlex.quote(self.config.version)} && "
                    # The editable install needs the files, not the history; agents searching
                    # their workspace for a repository must not find the harness's own.
                    f"rm -rf {shlex.quote(checkout + '/.git')} && "
                )
            # install.sh installs the Python skill packages under $RLM_HOME/skills.
            # Unmanaged: install.sh's uv installer then writes no receipt under root's
            # $HOME/.config/uv, which a task image can point at the agent's workspace.
            install = (
                f"rm -f {shlex.quote(ready)} && "
                f"({fetch_cmd}"
                f"{home_env}UV_INSTALL_DIR={shlex.quote(directory + '/bin')} "
                f"UV_UNMANAGED_INSTALL={shlex.quote(directory + '/bin')} "
                f"UV_TOOL_BIN_DIR={shlex.quote(directory + '/bin')} "
                f"UV_TOOL_DIR={shlex.quote(directory + '/tools')} "
                f"RLM_CHECKOUT_PATH={shlex.quote(checkout)} bash {shlex.quote(checkout + '/install.sh')} && "
                f"touch {shlex.quote(ready)})"
            )
            logger.debug("Ensuring rlm %s is installed at %s", self.config.version, directory)
            env = self.config.resolved_env.copy()
            extra_uv_args = env.get("RLM_EXTRA_UV_ARGS", "")
            env["RLM_EXTRA_UV_ARGS"] = f"{extra_uv_args} --with mcp~=1.28".strip()
            await ensure_installed(
                runtime,
                directory=directory,
                ready=ready_check,
                install=install,
                env=env,
                label="rlm",
            )
        await super().setup(runtime)

    def _runtime_metadata(
        self,
        ctx: ModelContext,
        trace: Trace,
        runtime: Runtime,
        endpoint: str,
        secret: str,
        system_prompt: str | None,
    ) -> JsonObject:
        compaction = self.config.compaction
        policy_knobs: dict[str, Any] = {
            "max_depth": self.config.max_depth,
            "max_concurrent_subagents": self.config.max_concurrent_subagents,
            "max_subagent_calls": self.config.max_subagent_calls,
            "delegation_prompt": self.config.delegation_prompt,
            "exec_timeout": self.config.exec_timeout,
            "allow_git": self.config.allow_git,
            "network_guidance": self._network_guidance(runtime),
            "max_total_turns": self.config.max_total_turns,
            "max_total_tokens": self.config.max_total_tokens or None,
            "max_tool_output_bytes": self.config.max_tool_output_bytes,
        }
        if self.config.vision:
            policy_knobs["vision"] = True
        if self.config.training_mode:
            policy_knobs["training_mode"] = True
        if isinstance(compaction, bool):
            policy_knobs["compaction"] = compaction
        elif compaction is not None:
            policy_knobs["compaction"] = True
            summarize_at = compaction.summarize_at_tokens
            if (
                summarize_at is None
                and self.config.kv_fallback_compaction
                and self.config.kv_live_limit_tokens is not None
            ):
                summarize_at = max(1024, int(self.config.kv_live_limit_tokens * 0.90))
            policy_knobs["summarize_at_tokens"] = summarize_at
            policy_knobs["max_compactions"] = compaction.max_compactions
            policy_knobs["max_compaction_attempts"] = compaction.max_attempts
        kv_mode = self.config.kv_subagent_mode
        kv_prompt: str | None = None
        if self.config.kv_programming and self.config.kv_system_prompt:
            kv_prompt = KV_SYSTEM_PROMPT
            if kv_mode in ("fork", "shared_dag") and self.config.max_depth != 0:
                kv_prompt = f"{KV_SYSTEM_PROMPT}\n\n{KV_MULTIAGENT_SYSTEM_PROMPT}"
        appends = [
            text
            for text in (
                system_prompt,
                kv_prompt,
                self.config.append_to_system_prompt,
            )
            if text
        ]
        payload = {
            "session_id": trace.id,
            "model": ctx.model,
            "provider": {
                "base_url": endpoint,
                "api_key": secret,
                **(
                    {"max_retries": self.config.provider_max_retries}
                    if self.config.provider_max_retries is not None
                    else {}
                ),
            },
            # None = passthrough: the key stays off the wire and nano-rlm's own
            # default applies.
            "policy": {
                **{k: v for k, v in policy_knobs.items() if v is not None},
                # explicit null: nano-rlm reads it as unbounded (its own default is 1M)
                **(
                    {"max_total_tokens": None}
                    if self.config.max_total_tokens == 0
                    else {}
                ),
            },
            "system_prompt_path": None,
            "append_to_system_prompt": "\n\n".join(appends) or None,
            "subagent_append_to_system_prompt": (
                self.config.subagent_append_to_system_prompt
            ),
            "leaf_append_to_system_prompt": self.config.leaf_append_to_system_prompt,
            "skills": list(self.config.builtin_skills),
            "kernel_env": dict(runtime.env),
            "search_api_key": self.config.resolved_env.get("SERPER_API_KEY"),
        }
        if (
            "search" in self.config.builtin_skills
            and isinstance(runtime.config, NetworkPolicyConfig)
            and runtime.config.block
        ):
            payload["network_block"] = runtime.config.block
        if self.config.builtin_tools is not None:
            payload["builtin_tools"] = list(self.config.builtin_tools)
        return {RLM_RUNTIME_METADATA_KEY: payload}

    def _network_guidance(self, runtime: Runtime) -> bool | None:
        if self.config.network_guidance is not None:
            return self.config.network_guidance
        # The rollout's runtime config already carries the task's network policy.
        policy = runtime.config
        if isinstance(policy, NetworkPolicyConfig) and not policy.allow:
            return False
        return None

    async def prepare_acp(
        self,
        ctx: ModelContext,
        trace: Trace,
        runtime: Runtime,
        endpoint: str,
        secret: str,
        mcp_urls: dict[str, str],
        data: TaskData,
    ) -> ACPConfig:
        system_prompt, prompt = self.resolve_prompt(data)
        rlm_home = self._home(trace)
        if self.config.skills:
            # Per-trace isolated RLM_HOME symlinking shared read-only skills dir so
            # 512+ concurrent rollouts never collide on session state or re-install skills.
            shared_skills = f"{self._install_dir()}/home/skills"
            await runtime.run(
                [
                    "sh",
                    "-c",
                    f"mkdir -p {shlex.quote(rlm_home)} && ln -sfn {shlex.quote(shared_skills)} {shlex.quote(rlm_home + '/skills')}",
                ],
                {},
            )
        return ACPConfig(
            env={**self.config.resolved_env, "RLM_HOME": rlm_home},
            command=[f"{self._install_dir()}/bin/rlm", "--acp"],
            prompt=prompt,
            session_meta=self._runtime_metadata(
                ctx, trace, runtime, endpoint, secret, system_prompt
            ),
        )

    def _consume_snapshot(self, trace: Trace, metadata: dict[str, Any]) -> None:
        snapshot = _SessionSnapshot.model_validate(
            metadata.get(RLM_SESSION_METADATA_KEY)
        )
        if snapshot.session_id != trace.id:
            raise ValueError("RLM session snapshot does not match the rollout")
        trace.record_metrics(snapshot.metrics)
        if self.config.kv_fallback_compaction:
            n_comp = max(
                round(float(trace.metrics.get("num_compactions") or 0)),
                round(float(trace.metrics.get("kv_emergency_compactions") or 0)),
            )
            trace.record_metric("kv_emergency_compactions", float(n_comp))
        if trace.is_format_violation:
            trace.stop("format_violation")
        if condition := _TRUNCATION_STOPS.get(snapshot.last_stop_reason or ""):
            trace.stop(condition)

    def acp_turn_result(self, trace: Trace, result: ACPTurn) -> None:
        self._consume_snapshot(trace, result.response_metadata)

    def acp_close_result(self, trace: Trace, response_metadata: dict[str, Any]) -> None:
        if RLM_SESSION_METADATA_KEY in response_metadata:
            self._consume_snapshot(trace, response_metadata)

    async def cleanup(self, trace: Trace, runtime: Runtime) -> None:
        await runtime.run(["rm", "-rf", f"{RLM_STATE_DIR}/{trace.id}"], {})
        if self._skills_install_dir is not None:
            await remove_dir(
                runtime, self._skills_install_dir, "RLM skill installation"
            )

    def _home(self, trace: Trace) -> str:
        return f"{RLM_STATE_DIR}/{trace.id}/home"

    def _skills_home(self) -> str | None:
        """rlm's shared skills home inside the content-addressed cache dir."""
        if not self.config.skills:
            return None
        return f"{self._install_dir()}/home"

    def _local_checkout(self) -> str | None:
        raw = self.config.resolved_env.get("RLM_LOCAL_CHECKOUT") or os.environ.get("RLM_LOCAL_CHECKOUT")
        if raw and os.path.isdir(raw):
            return os.path.abspath(raw)
        return None

    def _install_dir(self) -> str:
        h = hashlib.sha256()
        h.update(self.config.version.encode())
        local = self._local_checkout()
        if local:
            h.update(b"|local:")
            h.update(local.encode())
        if self.config.skills:
            h.update(b"|skills:")
            for raw_path in sorted(str(p) for p in self.config.skills):
                p = Path(raw_path)
                h.update(raw_path.encode())
                if p.is_dir():
                    for f in sorted(p.rglob("*")):
                        if f.is_file() and "__pycache__" not in f.parts:
                            st = f.stat()
                            h.update(
                                f"|{f.relative_to(p)}:{st.st_size}:{int(st.st_mtime)}".encode()
                            )
                elif p.is_file():
                    st = p.stat()
                    h.update(f"|{st.st_size}:{int(st.st_mtime)}".encode())
        return f"{RLM_CACHE_DIR}-{h.hexdigest()[:24]}"


_RUNTIME_SECTION_MARKER = "## Runtime and ownership"
_COMPACT_RUNTIME_BASE = (
    "## Runtime\n"
    "- Persistent IPython REPL (`ipython` tool): variables, imports, and functions persist "
    "across cells. Use top-level `await` for async `rlm` calls.\n"
    "- Shell (do not use `subprocess`/`os.system`): `r = await rlm.shell.run(cmd, cwd=..., "
    "env=..., yield_after=10, timeout=None)` returns a `ShellJob` (`.ok`, `.exit_code`, "
    "`.text`, `.running`, `.timed_out`); call `res = await r.result()` if `.running` is True, "
    "or `await r.cancel()`. The IPython kernel is an isolated venv without project packages; "
    "run project code/tests via `rlm.shell.run`.\n"
    "- Prefer targeted inspection (`grep -n`, `sed -n 'A,Bp'`, `head`) over dumping whole "
    "files. Call `help(obj)` if unsure of any API signature.\n"
    "- Native `wait` tool suspends inference while background jobs or sub-agents finish; "
    "avoid polling/sleep loops in Python."
)


def compact_rlm_system_prompt(text: str) -> str:
    """Compact nano-rlm's verbose built-in runtime manual while preserving task/KV instructions.

    Everything before ``## Runtime and ownership`` (task prompt, ``KV_SYSTEM_PROMPT``,
    ``append_to_system_prompt``, and ``## Agent context``) is kept verbatim. The trailing
    ``~5.8k``-token runtime manual is replaced with a concise reference preserving only the
    active capabilities (delegation, sub-agent return rule, skill paths, git guard).

    Idempotent: calling twice returns the identical string.
    """
    import re
    text=re.sub(r"(?m)^.*Conversation log: .*messages\.jsonl.*$", "Use only the live conversation and task workspace. Do not consult runtime logs or evaluator files.",text)
    marker_idx = text.find(_RUNTIME_SECTION_MARKER)
    if marker_idx < 0:
        return text

    prefix = text[:marker_idx].rstrip()
    tail = text[marker_idx:]
    bullets = [_COMPACT_RUNTIME_BASE]

    if "\n## Delegation\n" in tail or tail.startswith("## Delegation\n"):
        bullets.append(
            "- Sub-agents: `child = await rlm.agent.spawn(task, name=..., persistent=False)` "
            "returns an `AgentHandle`; collect with `res = await child.result()` (`.status`, "
            "`.answer`, `.running`, `.turns`), or stop with `await child.cancel()`. "
            "(For KV-aware spawning, use `await kv.spawn(...)`.)"
        )
    if "Your final answer is your deliverable:" in tail:
        bullets.append(
            "- Finish by replying without calling a tool — that reply is your final answer "
            "returned to your parent."
        )

    # Preserve skill locations (without verbose boilerplate) if any skills are installed.
    skills_marker = "### Available skills\n"
    sk_idx = tail.find(skills_marker)
    if sk_idx >= 0:
        skill_lines: list[str] = []
        for raw_line in tail[sk_idx + len(skills_marker) :].splitlines():
            stripped = raw_line.strip()
            if not stripped or stripped.startswith("#"):
                break
            if stripped.startswith("- "):
                # Trim long descriptions down to `- <name> (<file: ...>)` when present.
                file_idx = stripped.rfind("(file:")
                colon_idx = stripped.find(":")
                if file_idx > 0 and 0 < colon_idx < file_idx:
                    skill_lines.append(
                        f"  {stripped[:colon_idx]} {stripped[file_idx:]}"
                    )
                else:
                    skill_lines.append(f"  {stripped}")
        if skill_lines:
            bullets.append("- Installed skills:\n" + "\n".join(skill_lines))

    if "Do not cheat by " in tail:
        bullets.append(
            "- Do not cheat by accessing online solutions or git history beyond the current "
            "branch (`git log --all`, other refs, remotes, reflog, clone/fetch/pull)."
        )

    return f"{prefix}\n\n" + "\n".join(bullets)


def compact_rlm_request_body(body: dict[str, Any]) -> bool:
    """In-place deterministic compaction of the system prompt in an API request body."""
    changed = False
    messages = body.get("messages")
    if isinstance(messages, list):
        for msg in messages:
            if not isinstance(msg, dict) or msg.get("role") != "system":
                continue
            content = msg.get("content")
            if isinstance(content, str):
                compacted = compact_rlm_system_prompt(content)
                if compacted != content:
                    msg["content"] = compacted
                    changed = True
            elif isinstance(content, list):
                for part in content:
                    if isinstance(part, dict) and isinstance(part.get("text"), str):
                        compacted = compact_rlm_system_prompt(part["text"])
                        if compacted != part["text"]:
                            part["text"] = compacted
                            changed = True
    instructions = body.get("instructions")
    if isinstance(instructions, str):
        compacted = compact_rlm_system_prompt(instructions)
        if compacted != instructions:
            body["instructions"] = compacted
            changed = True
    return changed
