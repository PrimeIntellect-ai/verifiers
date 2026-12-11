"""RLM over ACP, with MCP tools exposed as pre-imported IPython skills."""

import hashlib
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
from verifiers.v1.harness import ExecutionEnv
from verifiers.v1.harnesses.utils.install import (
    download_and_extract_tar_gz,
    install_python_worker_bundle,
    require_prebaked,
)
from verifiers.v1.harnesses.utils.remote_runtime import prepare_remote_bridge
from verifiers.v1.runtimes import Runtime
from verifiers.v1.runtimes.deployment import ExecutionConnection
from verifiers.v1.task import TaskData
from verifiers.v1.trace import Trace
from verifiers.v1.utils.logging import clip

BuiltinSkill = Literal["bash", "edit", "fetch", "search"]
BuiltinTool = Literal["bash", "edit", "fetch", "ipython"]

RLM_TARBALL_URL = "https://codeload.github.com/PrimeIntellect-ai/nano-rlm/tar.gz"
RLM_CACHE_DIR = "/var/tmp/vf-rlm"
EXECUTOR_DIR = "/var/tmp/agent-tools/rlm-worker-{digest}"
WORKER_PYTHON_VERSION = "3.14"
RLM_STATE_DIR = "/tmp/vf-rlm-state"
_RLM_PRECOMPILE_MODULES = (
    "rlm",
    "openai",
    "mcp",
    "pydantic",
    "yaml",
    "httpx",
    "httpcore",
    "anyio",
    "IPython",
    "ipykernel",
    "jupyter_client",
    "jupyter_core",
    "tornado",
    "traitlets",
    "zmq",
    "nest_asyncio",
)
RLM_RUNTIME_METADATA_KEY = "ai.prime.rlm/runtime-v1"
RLM_SESSION_METADATA_KEY = "ai.prime.rlm/session-v1"

_WORKER_EXECUTION_SHIM = r"""
import os, runpy, sys

_venv_bin = os.path.dirname(os.path.abspath(sys.executable))
_path = os.environ.get("PATH", "")
if _venv_bin not in _path.split(os.pathsep):
    os.environ["PATH"] = f"{_path}{os.pathsep}{_venv_bin}" if _path else _venv_bin
os.environ.setdefault("VIRTUAL_ENV", os.path.dirname(_venv_bin))
sys.argv = ["rlm.execution", *sys.argv[1:]]
runpy.run_module("rlm.execution", run_name="__main__")
"""

_WORKER_CONNECTION = r"""
import contextlib
import os
import re
import socket
import sys
import threading
import time

from rlm.config import TcpExecutionConfig
from rlm.execution_transport import TcpTransport

def _read_port(arg):
    if arg.isdigit():
        return int(arg)
    deadline = time.monotonic() + 60.0
    pattern = re.compile(r"^listening on \S+:(\d+)$", re.MULTILINE)
    while time.monotonic() < deadline:
        try:
            with open(arg, "r", errors="replace") as fh:
                output = fh.read()
        except OSError:
            output = ""
        if "vf-exec: worker exited" in output:
            raise RuntimeError(f"rlm execution listener exited: {output[-2000:]}")
        match = pattern.search(output)
        if match:
            return int(match.group(1))
        time.sleep(0.05)
    raise TimeoutError(f"rlm execution listener did not start: {output[-2000:]}")

transport = TcpTransport(TcpExecutionConfig(
    host="127.0.0.1", port=_read_port(sys.argv[1]),
    token=os.environ.pop("RLM_EXECUTION_TOKEN"),
))
transport.connect()
connection = transport.connection

def forward_input():
    try:
        while data := os.read(sys.stdin.fileno(), 65536):
            connection.sendall(data)
    except OSError:
        pass  # the execution session has closed
    finally:
        with contextlib.suppress(OSError):
            connection.shutdown(socket.SHUT_WR)

threading.Thread(target=forward_input, daemon=True).start()
try:
    while data := connection.recv(65536):
        sys.stdout.buffer.write(data)
        sys.stdout.buffer.flush()
finally:
    transport.close()
"""
"""Workspace-side stdio for one native execution session. The loopback listener
serves execution sessions while detached jobs remain available for grading."""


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
    nano-rlm's default (5). Set 1 for training without summary resampling."""


class RLMHarnessConfig(HarnessConfig):
    dialect: Literal["chat_completions"] = "chat_completions"
    version: str = Field(
        default="b0e934c3262c84682667293c31f4978d7bc4d51e", min_length=1
    )
    """Git ref (branch, tag, or commit) of nano-rlm to install. Must know every
    field this harness puts on the wire, i.e. be at least the default ref."""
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
    _skills_install_dir: str | None = None

    def _ensure_skills_dir(self, runtime: Runtime) -> None:
        if self.config.skills and self._skills_install_dir is None:
            self._skills_install_dir = runtime.temp_path(
                f"rlm-skills-{secrets.token_hex(16)}", env=self.config.resolved_env
            )

    async def setup(self, runtime: Runtime) -> None:
        # When skills are configured, `setup_execution` stages them first (using
        # the workspace runtime) and then runs `_install` so RLM picks them up.
        if not self.config.skills:
            directory = self._prebaked_dir()
            await require_prebaked(
                runtime,
                check=(
                    f"[ -f {shlex.quote(f'{directory}/.ready')} ] && "
                    f"[ -x {shlex.quote(f'{directory}/bin/rlm')} ]"
                ),
                label="RLM",
                version=self.config.version,
            )
        await super().setup(runtime)

    async def _install(self, runtime: Runtime, install_env: dict[str, str]) -> None:
        """Install RLM with skill-provided Python packages into a per-run venv."""
        directory, prebaked = self._install_dir(), self._prebaked_dir()
        ready = f"{directory}/.ready"
        home = self._skills_home() or ""
        root = (
            runtime.with_user(None)
            if getattr(
                getattr(runtime, "backend", None), "SUPPORTS_USER_SWITCHING", False
            )
            else runtime
        )
        await require_prebaked(
            root,
            check=f"[ -f {shlex.quote(f'{prebaked}/.ready')} ] && [ -d {shlex.quote(f'{prebaked}/checkout')} ]",
            label="RLM",
            version=self.config.version,
        )
        cache = runtime.backend.cache
        key = f"rlm-skills:{directory}"
        async with cache.setup_lock:
            if key in cache.installed:
                return
            script = (
                "set -e\n"
                f"if [ -f {shlex.quote(ready)} ] && [ -x {shlex.quote(f'{directory}/bin/rlm')} ]; then exit 0; fi\n"
                f"rm -f {shlex.quote(ready)}\n"
                "SKILL_ARGS=''\n"
                f"for sd in {shlex.quote(home + '/skills')}/*/; do\n"
                '  [ -f "$sd/pyproject.toml" ] || continue\n'
                "  sn=$(grep '^name' \"$sd/pyproject.toml\" | head -1 | sed 's/.*\"\\(.*\\)\".*/\\1/')\n"
                '  SKILL_ARGS="$SKILL_ARGS --with-editable $sd --with-executables-from $sn"\n'
                "done\n"
                f"{f'RLM_HOME={shlex.quote(home)} ' if home else ''}"
                f"UV_PYTHON_INSTALL_DIR={shlex.quote(directory + '/python')} "
                f"UV_CACHE_DIR={shlex.quote(directory + '/uv-cache')} "
                f"UV_TOOL_BIN_DIR={shlex.quote(directory + '/bin')} "
                f"UV_TOOL_DIR={shlex.quote(directory + '/tools')} "
                'uv tool install --python "$(command -v python3 || command -v python)" '
                f"--editable {shlex.quote(f'{prebaked}/checkout')} $SKILL_ARGS $RLM_EXTRA_UV_ARGS\n"
                f"rm -rf {shlex.quote(directory + '/uv-cache')}\n"
                f"chmod -R a+rX {shlex.quote(directory)}\n"
                f"touch {shlex.quote(ready)}"
            )
            env = {
                **install_env,
                "RLM_EXTRA_UV_ARGS": f"{install_env.get('RLM_EXTRA_UV_ARGS', '')} --with mcp~=1.28".strip(),
            }
            res = await root.run(["sh", "-c", script], env)
            if res.exit_code != 0:
                raise RuntimeError(
                    f"rlm install failed: {(res.stderr or res.stdout).strip()[-500:]}"
                )
            cache.installed.add(key)

    def _python_skill_packages(self) -> list[Path]:
        """Host-side skill folders that define a Python package (`pyproject.toml`)."""
        packages: list[Path] = []
        for skill in self.config.skills:
            if isinstance(skill, Path):
                resolved = skill.resolve()
                if (resolved / "pyproject.toml").is_file():
                    packages.append(resolved)
        return packages

    def _worker_cache_id(self, skill_packages: list[Path]) -> str:
        hasher = hashlib.sha256()
        hasher.update(f"rlm:{self.config.version}\0".encode())
        for pkg in skill_packages:
            hasher.update(f"skill:{pkg.name}\0".encode())
            for file in sorted(pkg.rglob("*")):
                if not file.is_file():
                    continue
                hasher.update(file.relative_to(pkg).as_posix().encode())
                hasher.update(b"\0")
                hasher.update(file.read_bytes())
                hasher.update(b"\0")
        return hasher.hexdigest()[:24]

    async def setup_execution(
        self, runtime: Runtime, connection: ExecutionConnection
    ) -> None:
        # The native listener lives only inside B. A always uses the gated execution
        # connection; keeping the listener apart from that session lets detached
        # jobs survive until grading on every runtime.
        self._ensure_skills_dir(runtime)
        if self.config.skills:
            await self._install_skills_between(
                runtime,
                connection.runtime,
                f"{self._skills_home()}/skills",
                mirror=True,
            )
            await self._install(runtime, self.config.resolved_env)
        target_root = connection.runtime.with_user(None)
        skill_packages = self._python_skill_packages()
        digest = self._worker_cache_id(skill_packages)
        directory = EXECUTOR_DIR.format(digest=digest)
        archive_url = f"{RLM_TARBALL_URL}/{self.config.version}"

        def prepare_requirements(sources_dir: Path) -> list[str]:
            checkout = sources_dir / "nano-rlm"
            download_and_extract_tar_gz(
                archive_url,
                checkout,
                strip_components=1,
                label="rlm worker",
            )
            return [str(checkout), "mcp~=1.28", *(str(p) for p in skill_packages)]

        python = await install_python_worker_bundle(
            target_root,
            directory=directory,
            cache_id=f"rlm:{digest}",
            python_version=WORKER_PYTHON_VERSION,
            prepare_requirements=prepare_requirements,
            precompile=_RLM_PRECOMPILE_MODULES,
            include_uv=True,
            label="rlm",
        )
        # Install any workspace-resident (`{runtime: path}`) Python skill packages
        # into the staged worker venv using the bundled `uv` binary.
        runtime_skills = [
            skill["runtime"] for skill in self.config.skills if isinstance(skill, dict)
        ]
        if runtime_skills:
            uv_bin = f"{directory}/venv/bin/uv"
            install_script = (
                "set -e\n"
                'py="$1"; uv="$2"; shift 2\n'
                'for sd in "$@"; do\n'
                '  [ -f "$sd/pyproject.toml" ] || continue\n'
                '  "$uv" pip install --python "$py" --editable "$sd"\n'
                "done\n"
                f"chmod -R a+rX {shlex.quote(directory)}\n"
            )
            res = await target_root.run(
                [
                    "sh",
                    "-c",
                    install_script,
                    "vf-rlm-skills",
                    python,
                    uv_bin,
                    *runtime_skills,
                ],
                {},
            )
            if res.exit_code:
                raise RuntimeError(
                    "failed to install workspace RLM skill packages - "
                    + (clip(res.stderr or res.stdout) or "unknown error")
                )
        token = secrets.token_urlsafe(32)
        home = self._skills_home()
        # Start the listener in the background without blocking setup_execution on
        # its import/bind time; _WORKER_CONNECTION reads the announced port locally.
        log = await connection.start_background(
            connection.runtime,
            [
                python,
                "-c",
                _WORKER_EXECUTION_SHIM,
                "--listen",
                "127.0.0.1",
                "--port",
                "0",
            ],
            {
                "RLM_EXECUTION_TOKEN": token,
                "VIRTUAL_ENV": f"{directory}/venv",
                **({"RLM_HOME": home} if home else {}),
            },
            # A session that closes stops what is still attached to its kernel; a
            # daemon the agent started outlives the harness.
            keep_detached=True,
        )
        connection.register(
            "rlm",
            [python, "-u", "-c", _WORKER_CONNECTION, log],
            {"RLM_EXECUTION_TOKEN": token},
        )

    def _runtime_metadata(
        self,
        ctx: ModelContext,
        trace: Trace,
        runtime: Runtime,
        endpoint: str,
        secret: str,
        system_prompt: str | None,
        worker_command: list[str],
        workspace: Runtime,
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
        if isinstance(compaction, bool):
            policy_knobs["compaction"] = compaction
        elif compaction is not None:
            policy_knobs["compaction"] = True
            policy_knobs["summarize_at_tokens"] = compaction.summarize_at_tokens
            policy_knobs["max_compactions"] = compaction.max_compactions
            policy_knobs["max_compaction_attempts"] = compaction.max_attempts
        appends = [
            text
            for text in (system_prompt, self.config.append_to_system_prompt)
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
            "kernel_env": dict(workspace.env),
            "execution_command": worker_command,
            "execution_cwd": workspace.info.workdir,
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
        env: ExecutionEnv,
        endpoint: str,
        secret: str,
        data: TaskData,
    ) -> ACPConfig:
        system_prompt, prompt = self.resolve_prompt(data)
        rlm_home = self._home(trace)
        result = await env.harness.run(["mkdir", "-p", f"{rlm_home}/sessions"], {})
        if result.exit_code:
            raise RuntimeError(
                "cannot prepare RLM session directory - "
                + (clip(result.stderr or result.stdout) or "unknown error")
            )
        root = endpoint.removesuffix("/v1").rstrip("/")
        worker_command = await prepare_remote_bridge(
            env.harness,
            f"{root}/execution",
            secret,
            "rlm",
            protocol="rlm",
            tool_url=env.gate_url,
        )
        return ACPConfig(
            env={**self.config.resolved_env, "RLM_HOME": rlm_home},
            command=[f"{self._install_dir()}/bin/rlm", "--acp"],
            prompt=prompt,
            required_agent_metadata="ai.prime.rlm/execution-v1",
            session_meta=self._runtime_metadata(
                ctx,
                trace,
                env.harness,
                endpoint,
                secret,
                system_prompt,
                worker_command,
                env.workspace,
            ),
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

    def _home(self, trace: Trace) -> str:
        return self._skills_home() or f"{RLM_STATE_DIR}/{trace.id}/home"

    def _skills_home(self) -> str | None:
        """rlm's home for a run that carries skills: they sit in its `skills/`, where
        rlm installs and lists them, so the install and the process share it."""
        if self._skills_install_dir is None:
            return None
        return f"{self._skills_install_dir}/home"

    def _prebaked_dir(self) -> str:
        cache_key = hashlib.sha256(self.config.version.encode()).hexdigest()
        return f"{RLM_CACHE_DIR}-{cache_key}"

    def _install_dir(self) -> str:
        return self._skills_install_dir or self._prebaked_dir()
