"""Run OpenClaw's Gateway-backed ACP agent against interception."""

import asyncio
import json
from pathlib import Path
from typing import Literal

from verifiers.v1.acp import ACPConfig
from verifiers.v1.configs.harness import PinnedVersion
from verifiers.v1.errors import HarnessError
from verifiers.v1.harness import ExecutionEnv
from verifiers.v1.harnesses.utils.launch import (
    LocalExec,
    MountedACPHarness,
    SyscallProxyConfig,
    local_exec,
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


class OpenClawHarnessConfig(SyscallProxyConfig):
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

    async def _launchers(
        self, env: ExecutionEnv, process_env: dict[str, str]
    ) -> list[LocalExec]:
        # The gateway owns a broker and a process-group anchor. Their IPC
        # stays local; the command spawned by the anchor crosses /execution.
        node = "/usr/local/bin/node"
        cli = process_env["VF_OPENCLAW_BIN"]
        ready = f"http://127.0.0.1:{process_env['OPENCLAW_GATEWAY_PORT']}/readyz"
        dist = f"{OPENCLAW_PACKAGE.format(version=self.config.version)}/dist"
        script = f"import {{CLI_PARENT_BOUND_PRELOAD as data}} from '{dist}/../cli-parent-lifetime.mjs'; console.log(data)"
        preload = await env.harness.run([node, "--input-type=module", "-e", script], {})
        if preload.exit_code:
            raise HarnessError("Cannot identify OpenClaw's ACP launcher")
        session = f"agent:main:acp-bridge:{env.trace.id}"
        acp = ["acp", "--verbose", "--session", session, "--no-prefix-cwd"]
        flags = [
            "--import",
            preload.stdout.strip(),
            "--disable-warning=ExperimentalWarning",
        ]
        broker = f"{dist}/process/spawn-broker/worker.js"
        anchor = f"{dist}/process/supervisor/service-child-group-anchor.js"
        limited_anchor = ["/usr/bin/prlimit", "--core=0:0", "--", node, anchor]
        state = f"{dist}/state/openclaw-state-ownership.worker.js"
        schema = f"{dist}/state/openclaw-agent-schema-inspection.worker.js"
        database = f"{env.agent_dir}/state/openclaw.sqlite"
        readonly = f"{dist}/infra/sqlite-readonly-location.worker.js"
        probe = ["curl", "-fs", "--noproxy", "*", "--max-time", "2", ready]
        edges = [
            local_exec("root", "health", *probe),
            local_exec("root", "delay", "sleep", "1"),
            local_exec("root", "log", "tail", "-100", f"{env.agent_dir}/gateway.log"),
            local_exec("acp", "bridge", node, *flags, cli, *acp),
            local_exec("gateway", "broker", node, broker),
            local_exec("broker", "anchor", node, anchor),
            local_exec("gateway", "prlimit", *limited_anchor),
            local_exec("prlimit", "anchor", node, anchor),
            local_exec("gateway", "state", node, state, database),
            local_exec("gateway", "schema", node, schema),
            local_exec("gateway", "schema", node, schema, "--preload-state-schema"),
        ]
        reader = [readonly, "--openclaw-sqlite-readonly-child", "session"]
        for src in ("gateway", "broker", "acp"):
            for args in (reader, [*reader, "--openclaw-sqlite-readonly-ready"]):
                edges.append(local_exec(src, "readonly", node, *args))
        for args in (["gateway", "run"], acp):
            role = args[0]
            edges += [
                local_exec("root", "setsid", "setsid", cli, *args),
                local_exec("setsid", "env", cli, *args),
                local_exec("env", role, "node", cli, *args),
                local_exec(role, role, node, cli, *args),
            ]
        return edges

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
        if self.config.use_bundled_skill:
            # OpenClaw's npm install resolves bundled skills at <package>/skills.
            # The host gate permits reads here, just as for uploaded skills.
            package = OPENCLAW_PACKAGE.format(version=self.config.version)
            self.skill_roots = (*self.skill_roots, f"{package}/skills")
        else:
            config.setdefault("skills", {})["allowBundled"] = []
        plugin = Path(__file__).with_name("gate.mjs")
        await asyncio.gather(
            stage_node_gate(env, gate_dir, plugin, shell=self.HARNESS_TARGET),
            env.write_agent_file("execution-gate/openclaw.plugin.json", GATE_MANIFEST),
            env.write_agent_file("openclaw.json", config),
            self.install_skills(env),
        )

        process_env = {
            **self._state(env.agent_dir),
            "OPENCLAW_GATEWAY_TOKEN": env.trace.id,
            "OPENCLAW_INTERCEPT_KEY": env.secret,
            "OPENCLAW_HIDE_BANNER": "1",
            "OPENCLAW_SUPPRESS_NOTES": "1",
            "NO_COLOR": "1",
            "OPENCLAW_GATEWAY_PORT": "18789",
        }
        edges = await self._launchers(env, process_env) if self._proxy else []
        # OpenClaw rejects ACP per-session MCP declarations; the isolated Gateway
        # config owns the equivalent task-scoped server definitions.
        return await self._acp(
            env,
            OPENCLAW_COMMAND,
            process_env,
            *edges,
            ready_file=f"{gate_dir}/ready",
            mcp={},
        )
