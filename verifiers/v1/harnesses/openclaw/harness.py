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
    stage_node_gate,
    stage_supervisor,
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
    version: PinnedVersion = "2026.11.5"
    """OpenClaw release used by the harness image."""
    dialect: Literal["auto"] = "auto"
    use_bundled_skill: bool = True
    """Enable OpenClaw's bundled skill catalog in addition to uploaded harness skills."""


class OpenClawHarness(MountedACPHarness[OpenClawHarnessConfig]):
    HARNESS_TARGET = "openclaw"

    async def _in_catalog(self, runtime: Runtime, model: str, state_dir: str) -> bool:
        """Whether OpenClaw's model catalog knows `model`, checked once per model."""
        cataloged: dict[str, bool] = getattr(self, "_cataloged", {})
        self._cataloged = cataloged
        if model not in cataloged:
            check_dir = f"{state_dir}/catalog-check"
            result = await runtime.run(
                ["sh", "-c", CATALOG_CHECK],
                {
                    **self.config.resolved_env,
                    "OPENCLAW_STATE_DIR": check_dir,
                    "OPENCLAW_CONFIG_PATH": f"{check_dir}/openclaw.json",
                    "VF_OPENCLAW_BIN": OPENCLAW_BIN.format(version=self.config.version),
                    "VF_OPENCLAW_MODEL": json.dumps(model),
                },
            )
            cataloged[model] = result.exit_code == 0
        return cataloged[model]

    async def _supervise(
        self, env: ExecutionEnv, process_env: dict[str, str]
    ) -> list[str]:
        # The gateway owns a broker and a process-group anchor. Their IPC
        # stays local; the command spawned by the anchor crosses /execution.
        node = "/usr/local/bin/node"
        cli = process_env["VF_OPENCLAW_BIN"]
        port = process_env["OPENCLAW_GATEWAY_PORT"]
        dist = f"{OPENCLAW_DIR.format(version=self.config.version)}/node_modules/openclaw/dist"
        preload = await env.harness.run(
            [
                node,
                "--input-type=module",
                "-e",
                f"import {{CLI_PARENT_BOUND_PRELOAD as data}} from '{dist}/../cli-parent-lifetime.mjs'; console.log(data)",
            ],
            {},
        )
        if preload.exit_code:
            raise HarnessError("Cannot identify OpenClaw's ACP launcher")
        acp = [
            "acp",
            "--verbose",
            "--session",
            f"agent:main:acp-bridge:{env.trace.id}",
            "--no-prefix-cwd",
        ]
        edges: list[LocalExec] = [
            (
                "root",
                "/usr/bin/curl",
                [
                    "curl",
                    "-fs",
                    "--noproxy",
                    "*",
                    "--max-time",
                    "2",
                    f"http://127.0.0.1:{port}/readyz",
                ],
                "health",
            ),
            ("root", "/usr/bin/sleep", ["sleep", "1"], "delay"),
            (
                "root",
                "/usr/bin/tail",
                ["tail", "-100", f"{env.agent_dir}/gateway.log"],
                "log",
            ),
            (
                "acp",
                node,
                [
                    node,
                    "--import",
                    preload.stdout.strip(),
                    "--disable-warning=ExperimentalWarning",
                    cli,
                    *acp,
                ],
                "bridge",
            ),
            (
                "gateway",
                node,
                [node, f"{dist}/process/spawn-broker/worker.js"],
                "broker",
            ),
            (
                "broker",
                node,
                [node, f"{dist}/process/supervisor/service-child-group-anchor.js"],
                "anchor",
            ),
            (
                "gateway",
                node,
                [
                    node,
                    f"{dist}/state/openclaw-state-ownership.worker.js",
                    f"{env.agent_dir}/state/openclaw.sqlite",
                ],
                "state",
            ),
        ]
        for src in ("gateway", "broker"):
            edges.append(
                (
                    src,
                    node,
                    [
                        node,
                        f"{dist}/infra/sqlite-readonly-location.worker.js",
                        "--openclaw-sqlite-readonly-child",
                        "session",
                    ],
                    "readonly",
                )
            )
        for args in (["gateway", "run"], acp):
            role = args[0]
            edges.extend(
                [
                    ("root", "/usr/bin/setsid", ["setsid", cli, *args], "setsid"),
                    ("setsid", cli, [cli, *args], "env"),
                    ("env", node, ["node", cli, *args], role),
                    (role, node, [node, cli, *args], role),
                ]
            )
        return await stage_supervisor(env, OPENCLAW_COMMAND, edges)

    async def prepare_acp(self, env: ExecutionEnv) -> ACPConfig:
        system_prompt, prompt = self.resolve_prompt(env.data)
        provider, _, model_id = env.ctx.model.partition("/")
        state_dir = env.agent_dir
        config_path = f"{state_dir}/openclaw.json"
        skills_dir = f"{state_dir}/skills"
        provider_config = {
            "baseUrl": env.endpoint,
            "apiKey": "${OPENCLAW_INTERCEPT_KEY}",
            "request": {"allowPrivateNetwork": True},
        }
        if not await self._in_catalog(env.harness, env.ctx.model, state_dir):
            # Catalog models keep OpenClaw's defaults. Others need a declared model, and
            # OpenClaw's chat completions default for them rewrites replayed turns.
            provider_config["api"] = "openai-responses"
            provider_config["models"] = [{"id": model_id, "name": model_id}]
        config: dict = {
            "gateway": {
                "mode": "local",
                "bind": "loopback",
                "auth": {
                    "mode": "token",
                    "token": "${OPENCLAW_GATEWAY_TOKEN}",
                },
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
            "models": {
                "providers": {provider: provider_config},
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
            config["skills"] = {"load": {"extraDirs": [skills_dir]}}
        if not self.config.use_bundled_skill:
            # OpenClaw treats an empty allowlist as all; a no-match key disables the catalog.
            config.setdefault("skills", {})["allowBundled"] = ["__none__"]
        gate_dir = f"{state_dir}/execution-gate"
        config["plugins"] = {
            "load": {"paths": [gate_dir]},
            "entries": {"execution-gate": {"enabled": True}},
        }
        await asyncio.gather(
            stage_node_gate(
                env,
                gate_dir,
                Path(__file__).with_name("gate.mjs"),
                shell=self.HARNESS_TARGET,
            ),
            env.harness.write(
                f"{gate_dir}/openclaw.plugin.json", json.dumps(GATE_MANIFEST).encode()
            ),
            env.harness.write(config_path, json.dumps(config).encode()),
            self.install_skills(env),
        )

        process_env = {
            **self.config.resolved_env,
            "OPENCLAW_CONFIG_PATH": config_path,
            "OPENCLAW_STATE_DIR": state_dir,
            "OPENCLAW_GATEWAY_TOKEN": env.trace.id,
            "OPENCLAW_INTERCEPT_KEY": env.secret,
            "OPENCLAW_HIDE_BANNER": "1",
            "OPENCLAW_SUPPRESS_NOTES": "1",
            "NO_COLOR": "1",
            "VF_OPENCLAW_BIN": OPENCLAW_BIN.format(version=self.config.version),
            "OPENCLAW_GATEWAY_PORT": "18789",
        }
        # OpenClaw rejects ACP per-session MCP declarations; the isolated Gateway
        # config owns the equivalent task-scoped server definitions.
        return ACPConfig(
            env=process_env,
            command=await self._supervise(env, process_env)
            if self.config.process_proxy
            else OPENCLAW_COMMAND,
            ready_file=f"{gate_dir}/ready",
            prompt=prompt,
            mcp={},
            system_prompt=system_prompt,
        )
