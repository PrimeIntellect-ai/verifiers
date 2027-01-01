"""Run Codex through its App Server-backed ACP adapter."""

import asyncio
import hashlib
import json
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import tomli_w

from verifiers.v1.acp import ACPConfig, ACPHarness, ACPTurn, JsonObject
from verifiers.v1.configs.client import TrainClientConfig
from verifiers.v1.configs.harness import HarnessConfig, PinnedVersion
from verifiers.v1.configs.runtime import NetworkPolicyConfig, RuntimeConfig
from verifiers.v1.errors import HarnessError
from verifiers.v1.harness import ExecutionEnv
from verifiers.v1.harnesses.utils.launch import (
    stage_node_gate,
    stage_supervisor,
    stdio_gate_command,
)
from verifiers.v1.runtimes.execution import ExecutionConnection
from verifiers.v1.runtimes.worker_install import install_worker
from verifiers.v1.trace import Trace
from verifiers.v1.types import ToolCall

if TYPE_CHECKING:
    from verifiers.v1.clients import ModelContext

CODEX_DIR = "/var/tmp/vf-codex-{version}-{acp_version}"
PACKAGES_DIR = f"{CODEX_DIR}/acp"
ACP_VERSION = "2.16.1"
ACP_BIN = f"{PACKAGES_DIR}/node_modules/.bin/codex-acp"
EXECUTOR_DIR = "/var/tmp/agent-tools/codex-executor-{version}"
NATIVE_EXECUTOR_BIN = f"{EXECUTOR_DIR}/bin/codex"
_LINUX_VENDOR = {"x86_64": "x64", "amd64": "x64", "aarch64": "arm64", "arm64": "arm64"}
_EXECUTOR_FILES = ("bin/codex", "codex-resources/bwrap", "codex-path/rg")


GATE_HANDLER = {
    "type": "command",
    "command": 'node "$CODEX_HOME/tool-gate/index.mjs"',
    "timeout": 120,
    "async": False,
}


class CodexHarnessConfig(HarnessConfig):
    # Codex accepts no other wire API:
    # https://github.com/openai/codex/blob/rust-v0.179.0/codex-rs/model-provider-info/src/lib.rs#L122
    dialect: Literal["responses"] = "responses"
    version: PinnedVersion = "0.179.0"
    """Codex release used by the harness image."""
    code_mode: bool = False
    """Enable Code Mode when the model's metadata does not select its tool mode."""
    multi_agent: bool = False
    """Enable Codex's native multi-agent v2 tools."""
    web_search: Literal["disabled", "cached", "live"] = "cached"
    """Codex's native web search tool (Codex's own `web_search` setting). Defaults to
    `"cached"`. Set `"disabled"` for providers without the Responses `web_search`
    tool or, for Responses Lite models, the standalone `alpha/search` endpoint."""

    def supports_standalone_search(
        self,
        ctx: "ModelContext",
        policy: RuntimeConfig | NetworkPolicyConfig | object,
    ) -> bool:
        # The standalone endpoint can open URLs as well as search. Its commands
        # cannot enforce the rollout's domain restrictions.
        return (
            self.web_search != "disabled"
            and not isinstance(ctx.client, TrainClientConfig)
            and not (
                isinstance(policy, NetworkPolicyConfig) and policy.network_restricted
            )
        )


class CodexHarness(ACPHarness[CodexHarnessConfig]):
    HARNESS_TARGET = "codex"
    APPENDS_SYSTEM_PROMPT = True
    SUPPORTS_MCP = True
    SUPPORTS_TOOL_INTERCEPTION = True
    SUPPORTS_SKILLS = True

    def can_gate_tool(self, call: ToolCall) -> bool:
        # 0.166.0 deliberately omits PreToolUse for write_stdin. Only these
        # native tools have a synchronous veto hook that can carry a replacement.
        return call.name in {"exec_command", "shell", "shell_command", "apply_patch"}

    def check_tool_call(self, call: ToolCall, *, intercepted: bool) -> None:
        if intercepted and call.name in {"exec", "wait"}:
            raise HarnessError(
                "Codex Code Mode cannot enforce request interception on nested "
                "write_stdin calls; use a model with direct tools for this task"
            )

    def acp_turn_result(self, trace: Trace, result: ACPTurn) -> None:
        # codex-acp returns terminal failures in metadata with stop_reason=end_turn; a
        # `warning` is a retry it already recovered from.
        air = result.response_metadata.get("jetbrains", {}).get("air", {})
        failure = air.get("sessionFailure")
        if failure and failure["severity"] == "error":
            raise RuntimeError(f"Codex {failure['category']}: {failure['title']}")

    async def setup_worker(self, connection: ExecutionConnection) -> None:
        """Install the static musl Codex binary in the worker sandbox without Node or npm."""
        target_root = connection.runtime.with_user(None)
        arch = (await target_root.run(["uname", "-m"], {})).stdout.strip()
        if not (vendor := _LINUX_VENDOR.get(arch)):
            raise HarnessError(
                f"unsupported worker architecture for Codex executor: {arch!r}"
            )
        cpu = "x86_64" if vendor == "x64" else "aarch64"
        version = self.config.version
        directory = EXECUTOR_DIR.format(version=version)
        await install_worker(
            target_root,
            directory=directory,
            url=f"https://registry.npmjs.org/@openai/codex/-/codex-{version}-linux-{vendor}.tgz",
            prefix=f"package/vendor/{cpu}-unknown-linux-musl/",
            files=_EXECUTOR_FILES,
        )

    async def prepare_acp(self, env: ExecutionEnv) -> ACPConfig:
        system_prompt, prompt = self.resolve_prompt(env.data)
        process_env = await self.build_env(env)
        versions = {"version": self.config.version, "acp_version": ACP_VERSION}
        air: JsonObject = {"version": 1, "capabilities": ["sessionFailure"]}
        hook = str(GATE_HANDLER["command"])
        launches = [
            [shell, flag, hook]
            for shell in ("/bin/bash", "/usr/bin/bash", "bash", "/bin/sh", "sh")
            for flag in ("-c", "-lc")
        ]
        command = await stage_supervisor(
            env,
            ["node", ACP_BIN.format(**versions)],
            *launches,
            shared=self.readable_roots,
        )
        return ACPConfig(
            env=process_env,
            command=command,
            prompt=prompt,
            # Codex reads MCP servers from the config written by build_env().
            mcp={},
            system_prompt=system_prompt,
            gate_probe=f"vf-codex-gate-probe:{env.trace.id}",
            # An untitled session starts a separate model turn to generate a UI title.
            session_title=f"Verifiers rollout {env.trace.id}",
            client_capabilities={"_meta": {"jetbrains": {"air": air}}},
        )

    async def _configure_worker(self, env: ExecutionEnv) -> None:
        # The pinned native environment provider routes every filesystem and
        # process operation through this stdio worker. Removing the local
        # environment also prevents explicit environment_id="local" fallback.
        version = self.config.version
        directory = EXECUTOR_DIR.format(version=version)
        native_bin = NATIVE_EXECUTOR_BIN.format(version=version)
        worker_argv = [
            "env",
            f"CODEX_MANAGED_PACKAGE_ROOT={directory}",
            "CODEX_MANAGED_BY_NPM=1",
            native_bin,
            "exec-server",
            "--listen",
            "stdio",
        ]
        program, *args = await stdio_gate_command(env, worker_argv, protocol="codex")
        environments = {
            "default": "task",
            "include_local": False,
            "environments": [{"id": "task", "program": program, "args": args}],
        }
        await env.write_agent_file("environments.toml", tomli_w.dumps(environments))

    async def build_env(self, env: ExecutionEnv) -> dict[str, str]:
        home = env.agent_dir
        await self.install_skills(env)
        policy = getattr(env.workspace, "config", None)
        if isinstance(policy, NetworkPolicyConfig) and env.data.network is not None:
            policy = policy.with_task_network_policy(env.data.network)
        # The app server and its ACP sessions must start with the same provider.
        provider = {
            "name": "Verifiers",
            "base_url": env.endpoint,
            "wire_api": "responses",
            "supports_standalone_web_search": self.config.supports_standalone_search(
                env.ctx, policy
            ),
            "env_key": "CODEX_INTERCEPT_KEY",
            "http_headers": {"X-Client-Feature-ID": "codex"},
        }
        settings: dict[str, object] = {
            "model_provider": "custom-gateway",
            "model_providers": {"custom-gateway": provider},
            "features": {"mcp_2026_07_28": True},
            "web_search": self.config.web_search,
            "mcp_servers": self.config.mcp_servers(
                env.mcp,
                header_key="http_headers",
                required=True,
                omit_tools_from=["deferred", "code_mode"],
                startup_timeout_sec=60.0,
                tool_timeout_sec=self.config.tool_timeout,
            ),
        }
        # Codex asks its ACP client only when a command escapes the sandbox, and never in
        # full access, so the gate is a PreToolUse hook instead.
        hook = {"hooks": [GATE_HANDLER]}
        identity = {"event_name": "pre_tool_use", **hook}
        digest = hashlib.sha256(
            json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        key = f"{home}/config.toml:pre_tool_use:0:0"
        settings["hooks"] = {
            "PreToolUse": [hook],
            "state": {key: {"trusted_hash": f"sha256:{digest}"}},
        }
        await asyncio.gather(
            stage_node_gate(
                env, f"{home}/tool-gate", Path(__file__).with_name("gate.mjs")
            ),
            self._configure_worker(env),
            env.write_agent_file("config.toml", tomli_w.dumps(settings)),
        )
        disabled = set(self.config.disabled_tools or ())
        features: dict[str, object] = {
            "apps": False,
            "plugins": False,
            "code_mode": self.config.code_mode,
            "multi_agent": False,
            "multi_agent_v2": {"enabled": self.config.multi_agent},
            **{tool: False for tool in disabled - {"web_search"}},
        }
        config: dict[str, object] = {
            "model": env.ctx.model,
            "features": features,
            **({"web_search": "disabled"} if "web_search" in disabled else {}),
        }
        return {
            **self.config.resolved_env,
            # A rollout has no interactive composer that needs suggested follow-ups.
            "CODEX_ACP_PROMPT_SUGGESTIONS": "false",
            "CODEX_CONFIG": json.dumps(config),
            "CODEX_HOME": home,
            "CODEX_INTERCEPT_KEY": env.secret,
            "INITIAL_AGENT_MODE": "agent-full-access",
            "NO_BROWSER": "1",
        }
