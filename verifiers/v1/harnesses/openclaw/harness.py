"""Run OpenClaw's Gateway-backed ACP agent against interception."""

import asyncio
import json
from pathlib import Path
from typing import Literal

from verifiers.v1.acp import ACPConfig
from verifiers.v1.configs.harness import HarnessConfig, PinnedVersion
from verifiers.v1.harness import ExecutionEnv
from verifiers.v1.harnesses.utils.launch import (
    MountedACPHarness,
    stage_node_gate,
)
from verifiers.v1.runtimes import Runtime

GATE_MANIFEST = {
    "id": "execution-gate",
    "activation": {"onStartup": True},
    "configSchema": {"type": "object", "additionalProperties": False},
}

# OpenClaw exceeds the small /tmp tmpfs in some VMs.
OPENCLAW_DIR = "/var/tmp/vf-openclaw-{version}"
OPENCLAW_BIN = f"{OPENCLAW_DIR}/node_modules/.bin/openclaw"
OPENCLAW_PACKAGE = f"{OPENCLAW_DIR}/node_modules/openclaw"

# OpenClaw rejects a model it cannot resolve as the primary model, which makes setting
# it in a scratch config a check for whether its catalog knows the model.
CATALOG_CHECK = r"""
mkdir -p "$OPENCLAW_STATE_DIR"
printf '{}' >"$OPENCLAW_CONFIG_PATH"
exec "$VF_OPENCLAW_BIN" config set agents.defaults.model.primary "$VF_OPENCLAW_MODEL"
"""

OPENCLAW_COMMAND = [
    "sh",
    "-c",
    r"""
set -eu
# Every gateway owns its harness sandbox and loopback port. Give each
# OpenClaw process tree a separate group so cleanup reaches Node's children.
exec 3<&0
log="$OPENCLAW_STATE_DIR/gateway.log"
setsid "$VF_OPENCLAW_BIN" gateway run </dev/null >"$log" 2>&1 &
gateway=$!
groups="-$gateway"
cleanup() {
    trap - EXIT HUP INT TERM
    kill -TERM $groups 2>/dev/null || true
    sleep 1
    kill -KILL $groups 2>/dev/null || true
}
trap cleanup EXIT
trap 'exit 143' HUP INT TERM
attempt=0
until curl -fs --noproxy '*' --max-time 2 "http://127.0.0.1:$OPENCLAW_GATEWAY_PORT/readyz" >/dev/null; do
    attempt=$((attempt + 1))
    if [ "$attempt" -ge 120 ] || ! kill -0 "$gateway" 2>/dev/null; then
        tail -100 "$log" >&2
        exit 1
    fi
    sleep 1
done
setsid "$VF_OPENCLAW_BIN" acp --verbose --session "agent:main:acp-bridge:$OPENCLAW_GATEWAY_TOKEN" --no-prefix-cwd <&3 &
acp=$!
groups="$groups -$acp"
wait "$acp"
""",
]


class OpenClawHarnessConfig(HarnessConfig):
    version: PinnedVersion = "2026.12.17"
    """OpenClaw release used by the harness image."""
    dialect: Literal["auto"] = "auto"
    use_bundled_skill: bool = True
    """Enable OpenClaw's bundled skill catalog in addition to uploaded harness skills."""


class OpenClawHarness(MountedACPHarness[OpenClawHarnessConfig]):
    HARNESS_TARGET = "openclaw"

    def _state(self, directory: str) -> dict[str, str]:
        return {
            "OPENCLAW_STATE_DIR": directory,
            "OPENCLAW_CONFIG_PATH": f"{directory}/openclaw.json",
            "VF_OPENCLAW_BIN": OPENCLAW_BIN.format(version=self.config.version),
        }

    async def _in_catalog(self, runtime: Runtime, model: str, state_dir: str) -> bool:
        """Whether OpenClaw's model catalog knows `model`, checked once per model."""
        if not hasattr(self, "_cataloged"):
            self._cataloged: dict[str, bool] = {}
        if model not in self._cataloged:
            result = await runtime.run(
                ["sh", "-c", CATALOG_CHECK],
                {
                    **self.config.resolved_env,
                    **self._state(f"{state_dir}/catalog-check"),
                    "VF_OPENCLAW_MODEL": json.dumps(model),
                },
            )
            self._cataloged[model] = result.exit_code == 0
        return self._cataloged[model]

    async def prepare_acp(self, env: ExecutionEnv) -> ACPConfig:
        provider, _, model_id = env.ctx.model.partition("/")
        gate_dir = f"{env.agent_dir}/execution-gate"
        provider_config = {
            "baseUrl": env.endpoint,
            "apiKey": "${OPENCLAW_INTERCEPT_KEY}",
            "request": {"allowPrivateNetwork": True},
        }
        if not await self._in_catalog(env.harness, env.ctx.model, env.agent_dir):
            # Catalog models keep OpenClaw's defaults. Others need a declared model, and
            # OpenClaw's chat completions default for them rewrites replayed turns.
            provider_config["api"] = "openai-responses"
            provider_config["models"] = [{"id": model_id, "name": model_id}]
        config: dict = {
            "gateway": {
                "mode": "local",
                "bind": "loopback",
                "auth": {"mode": "token", "token": "${OPENCLAW_GATEWAY_TOKEN}"},
            },
            "messages": {"queue": {"mode": "interrupt"}},
            "agents": {
                "defaults": {
                    "workspace": ".",
                    "skipBootstrap": True,
                    "sandbox": {"mode": "off"},
                    "model": {"primary": env.ctx.model},
                    "models": {env.ctx.model: {"codeMode": False}},
                    "utilityModel": "",  # Disable background recap model calls.
                }
            },
            "tools": {
                "profile": "coding",
                "fs": {"workspaceOnly": True},
                "exec": {"host": "gateway", "mode": "full"},
                "deny": self.config.disabled_tools or [],
                # This adapter preserves the native coding surface and any configured MCP
                # servers. Code Mode uses the same "exec" name for JavaScript, and requires a
                # different nested-result transport; keep the shell surface explicit here.
                "allow": [
                    "read",
                    "write",
                    "edit",
                    "exec",
                    "process",
                    "bundle-mcp",
                    "group:plugins",
                ],
                "codeMode": False,
                "toolSearch": False,
            },
            "models": {"providers": {provider: provider_config}},
            "plugins": {
                "load": {"paths": [gate_dir]},
                "entries": {"execution-gate": {"enabled": True}},
            },
            "mcp": {
                "servers": self.config.mcp_servers(
                    env.mcp,
                    transport="streamable-http",
                    connectionTimeoutMs=60_000,
                    requestTimeoutMs=int(self.config.tool_timeout * 1000),
                )
            },
        }
        if self.config.skills:
            config["skills"] = {"load": {"extraDirs": [f"{env.agent_dir}/skills"]}}
        bundled = None
        if self.config.use_bundled_skill:
            # OpenClaw's npm install resolves bundled skills at <package>/skills.
            # Stage them into the workspace too so bundled helper scripts resolve.
            package = OPENCLAW_PACKAGE.format(version=self.config.version)
            bundled = f"{package}/skills"
        else:
            config.setdefault("skills", {})["allowBundled"] = []
        plugin = Path(__file__).with_name("gate.mjs")
        tasks = [
            stage_node_gate(env, gate_dir, plugin),
            env.write_agent_file("execution-gate/openclaw.plugin.json", GATE_MANIFEST),
            env.write_agent_file("openclaw.json", config),
            self.install_skills(env),
        ]
        if bundled is not None:
            tasks.append(self.mirror_harness_skills(env, bundled))
        await asyncio.gather(*tasks)

        process_env = {
            **self._state(env.agent_dir),
            "OPENCLAW_GATEWAY_TOKEN": env.trace.id,
            "OPENCLAW_INTERCEPT_KEY": env.secret,
            "OPENCLAW_HIDE_BANNER": "1",
            "OPENCLAW_SUPPRESS_NOTES": "1",
            "NO_COLOR": "1",
            "OPENCLAW_GATEWAY_PORT": "18789",
        }
        # The launcher script waits for its gateway with these system programs.
        ready = f"http://127.0.0.1:{process_env['OPENCLAW_GATEWAY_PORT']}/readyz"
        launches = (
            ["curl", "-fs", "--noproxy", "*", "--max-time", "2", ready],
            ["sleep", "1"],
            ["tail", "-100", f"{env.agent_dir}/gateway.log"],
        )
        # OpenClaw rejects ACP per-session MCP declarations; the isolated Gateway
        # config owns the equivalent task-scoped server definitions.
        return await self._acp(
            env,
            OPENCLAW_COMMAND,
            process_env,
            *launches,
            ready_file=f"{gate_dir}/ready",
            mcp={},
        )
