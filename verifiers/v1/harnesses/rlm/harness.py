"""RLM over ACP, with MCP tools exposed as pre-imported IPython skills."""

import hashlib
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
from verifiers.v1.configs.harness import HarnessConfig
from verifiers.v1.configs.runtime import NetworkPolicyConfig
from verifiers.v1.harness import ExecutionEnv
from verifiers.v1.harnesses.utils.install import (
    install_python_worker_bundle,
    python_worker_command,
)
from verifiers.v1.harnesses.utils.launch import stage_supervisor, stdio_gate_command
from verifiers.v1.runtimes import Runtime
from verifiers.v1.runtimes.execution import ExecutionConnection
from verifiers.v1.trace import Trace
from verifiers.v1.utils.logging import clip

BuiltinSkill = Literal["bash", "edit", "fetch", "search"]
BuiltinTool = Literal["bash", "edit", "fetch", "ipython"]

RLM_TARBALL_URL = "https://github.com/PrimeIntellect-ai/nano-rlm/archive"
RLM_CACHE_DIR = "/var/tmp/vf-rlm"
EXECUTOR_DIR = "/var/tmp/agent-tools/rlm-worker-{digest}"
WORKER_PYTHON_VERSION = "3.14"
RLM_RUNTIME_METADATA_KEY = "ai.prime.rlm/runtime-v1"
RLM_SESSION_METADATA_KEY = "ai.prime.rlm/session-v1"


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
    """Compact at this token count. When unset, compact when the summary budget plus 8k
    tokens remain below the model context window when the provider advertises it."""
    summary_budget_tokens: PositiveInt | None = None
    """Longest accepted summary, reasoning included; `None` = nano-rlm's default (24,576).
    In training mode a longer summary ends the rollout with a format violation."""
    max_compactions: PositiveInt | None = None
    """Compactions per session before the engine stops compacting; `None` =
    nano-rlm's default."""
    max_attempts: PositiveInt | None = None
    """Summary-generation attempts within one compaction cycle; `None` =
    nano-rlm's default (5). Training mode uses one attempt."""


class RLMHarnessConfig(HarnessConfig):
    dialect: Literal["chat_completions"] = "chat_completions"
    version: str = Field(
        default="d536846044f5a7a3ee1f11f3d3046774124cef2b", min_length=1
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
    builtin_skills: list[BuiltinSkill] = Field(default=["edit"])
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
    append_to_system_prompt: str | None = None
    """Appended to the root engine's system prompt, after the taskset's system prompt."""
    subagent_append_to_system_prompt: str | None = None
    """Append for sub-agent engines that can still delegate (depth >= 1, below
    `max_depth`); unset falls back to `append_to_system_prompt`."""
    leaf_append_to_system_prompt: str | None = None
    """Append for depth-capped leaf engines; unset falls back to the sub-agent append."""

    @model_validator(mode="after")
    def reject_disabled_tools(self) -> "RLMHarnessConfig":
        if self.disabled_tools:
            raise ValueError(
                "the rlm harness does not support `disabled_tools`; select the tool "
                "set with `builtin_tools` and skills with `builtin_skills` instead."
            )
        return self


class RLMHarness(ACPHarness[RLMHarnessConfig]):
    HARNESS_TARGET = "rlm"
    APPENDS_SYSTEM_PROMPT = True
    SUPPORTS_MCP = True
    SUPPORTS_SKILLS = True
    SUPPORTS_TOOL_INTERCEPTION = True
    _python_skills: str | None = None
    _worker_python: list[str] | None = None

    def _worker_cache_id(self, skill_packages: list[Path]) -> str:
        hasher = hashlib.sha256(f"rlm:{self.config.version}\0".encode())
        for pkg in skill_packages:
            hasher.update(f"skill:{pkg.name}\0".encode())
            for file in sorted(pkg.rglob("*")):
                if file.is_file():
                    hasher.update(f"{file.relative_to(pkg).as_posix()}\0".encode())
                    hasher.update(file.read_bytes())
                    hasher.update(b"\0")
        return hasher.hexdigest()[:24]

    async def setup_worker(self, connection: ExecutionConnection) -> None:
        workspace = connection.runtime
        skill_packages = [
            skill.resolve()
            for skill in self.config.skills
            if isinstance(skill, Path) and (skill / "pyproject.toml").is_file()
        ]
        directory = EXECUTOR_DIR.format(digest=self._worker_cache_id(skill_packages))
        python = await install_python_worker_bundle(
            workspace.with_user(None),
            directory=directory,
            python_version=WORKER_PYTHON_VERSION,
            requirements=lambda _: [
                f"rlm @ {RLM_TARBALL_URL}/{self.config.version}.tar.gz",
                "mcp~=1.28",
                *map(str, skill_packages),
            ],
        )
        # Never build or import workspace packages in the harness. Only the
        # IPython worker needs them, and it advertises its tools by name.
        runtime_skills = [
            skill["runtime"] for skill in self.config.skills if isinstance(skill, dict)
        ]
        if runtime_skills:
            # Editable installs must never mutate the reusable workspace bundle.
            home = connection.worker_home
            python[-1] = f"{home}/venv"
            script = """
                cache=$1; home=$2; shift 2
                mkdir -m 700 "$home"
                ln -s "$cache/py" "$home/py"
                dir="$home/venv"
                cp -R "$cache/venv" "$dir"
                for root do
                    for skill in "$root" "$root"/*; do
                        [ -f "$skill/pyproject.toml" ] || continue
                        "$dir/bin/uv" pip install --python "$dir/bin/python" -e "$skill"
                    done
                done
            """
            result = await workspace.run(
                ["sh", "-ec", script, "sh", directory, home, *runtime_skills], {}
            )
            if result.exit_code:
                raise RuntimeError(
                    f"RLM skill installation failed: {clip(result.stderr)}"
                )
        if skill_packages or runtime_skills:
            discover = "from rlm.tools.skills import get_installed_skills; print(*get_installed_skills())"
            result = await workspace.run([*python, "-c", discover], {})
            names = result.stdout.split()
            if result.exit_code or not all(name.isidentifier() for name in names):
                raise RuntimeError(f"RLM skill discovery failed: {clip(result.stderr)}")
            if names:
                self._python_skills = (
                    f"Async tools pre-imported in IPython: {', '.join(names)}. "
                    "Use help(tool) for its signature."
                )
        self._worker_python = python

    def _policy(self, runtime: Runtime) -> dict[str, Any]:
        # Omit unset options so nano-rlm supplies its own defaults.
        policy = self.config.model_dump(
            include={
                "max_depth",
                "max_concurrent_subagents",
                "max_subagent_calls",
                "delegation_prompt",
                "exec_timeout",
                "allow_git",
                "network_guidance",
                "max_total_turns",
                "max_total_tokens",
                "max_tool_output_bytes",
            },
            exclude_none=True,
        )
        network = runtime.config
        if isinstance(network, NetworkPolicyConfig) and not network.allow:
            policy.setdefault("network_guidance", False)
        if self.config.max_total_tokens == 0:
            policy["max_total_tokens"] = None  # explicit null means unbounded
        if self.config.vision:
            policy["vision"] = True
        if self.config.training_mode:
            policy["training_mode"] = True
        compaction = self.config.compaction
        if isinstance(compaction, bool):
            policy["compaction"] = compaction
        elif compaction is not None:
            options = compaction.model_dump(exclude_none=True)
            if "max_attempts" in options:
                options["max_compaction_attempts"] = options.pop("max_attempts")
            policy.update(compaction=True, **options)
        return policy

    async def prepare_acp(self, env: ExecutionEnv) -> ACPConfig:
        config = self.config
        system_prompt, prompt = self.resolve_prompt(env.data)
        home = env.bridge.worker_home
        await self.install_skills(env, f"{home}/skills")
        python = self._worker_python
        if python is None:
            skill_packages = [
                skill.resolve()
                for skill in config.skills
                if isinstance(skill, Path) and (skill / "pyproject.toml").is_file()
            ]
            directory = EXECUTOR_DIR.format(
                digest=self._worker_cache_id(skill_packages)
            )
            python = python_worker_command(f"{directory}/venv")
        worker_argv = ["env", f"RLM_HOME={home}", *python, "-m", "rlm.execution"]
        process_env = {**config.resolved_env, "RLM_HOME": home}
        provider: JsonObject = {"base_url": env.endpoint, "api_key": env.secret}
        if config.provider_max_retries is not None:
            provider["max_retries"] = config.provider_max_retries
        appends = (system_prompt, config.append_to_system_prompt, self._python_skills)
        payload: JsonObject = {
            "session_id": env.trace.id,
            "model": env.ctx.model,
            "provider": provider,
            "policy": self._policy(env.workspace),
            "system_prompt_path": None,
            "append_to_system_prompt": "\n\n".join(filter(None, appends)) or None,
            "subagent_append_to_system_prompt": config.subagent_append_to_system_prompt,
            "leaf_append_to_system_prompt": config.leaf_append_to_system_prompt,
            "skills": list(config.builtin_skills),
            "kernel_env": dict(env.workspace.env),
            "execution_command": list(
                await stdio_gate_command(env, worker_argv, protocol="rlm")
            ),
            "execution_cwd": env.workspace.info.workdir,
            "search_api_key": process_env.get("SERPER_API_KEY"),
        }
        network = env.workspace.config
        if (
            isinstance(network, NetworkPolicyConfig)
            and network.block
            and "search" in config.builtin_skills
        ):
            payload["network_block"] = network.block
        if config.builtin_tools is not None:
            payload["builtin_tools"] = list(config.builtin_tools)
        version = hashlib.sha256(config.version.encode()).hexdigest()
        command = await stage_supervisor(
            env,
            [f"{RLM_CACHE_DIR}-{version}/bin/rlm", "--acp"],
            shared=self.readable_roots,
        )
        return ACPConfig(
            env=process_env,
            command=command,
            prompt=prompt,
            required_agent_metadata="ai.prime.rlm/execution-v1",
            session_meta={RLM_RUNTIME_METADATA_KEY: payload},
        )

    def _consume_snapshot(self, trace: Trace, metadata: dict[str, Any]) -> None:
        snapshot = _SessionSnapshot.model_validate(
            metadata.get(RLM_SESSION_METADATA_KEY)
        )
        if snapshot.session_id != trace.id:
            raise ValueError("RLM session snapshot does not match the rollout")
        trace.record_metrics(snapshot.metrics)
        if trace.is_format_violation:
            trace.stop("format_violation")
        if condition := _TRUNCATION_STOPS.get(snapshot.last_stop_reason or ""):
            trace.stop(condition)

    def acp_turn_result(self, trace: Trace, result: ACPTurn) -> None:
        self._consume_snapshot(trace, result.response_metadata)

    def acp_close_result(self, trace: Trace, response_metadata: dict[str, Any]) -> None:
        if RLM_SESSION_METADATA_KEY in response_metadata:
            self._consume_snapshot(trace, response_metadata)
