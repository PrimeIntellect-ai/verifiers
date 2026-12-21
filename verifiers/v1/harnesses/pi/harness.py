"""Pi harness using the upstream pi-acp adapter."""

from pathlib import Path
from typing import Literal

from verifiers.v1.acp import ACPConfig
from verifiers.v1.configs.harness import DialectName, PinnedVersion
from verifiers.v1.errors import HarnessError
from verifiers.v1.harness import ExecutionEnv
from verifiers.v1.harnesses.utils.launch import (
    MountedACPHarness,
    ProcessProxyConfig,
    local_exec,
    stage_process_proxy,
)
from verifiers.v1.harnesses.utils.pi import install_wrapper, prepare_pi_args
from verifiers.v1.harnesses.utils.replay import drop_blank_text
from verifiers.v1.types import Message

KEY_VAR = "PI_INTERCEPT_KEY"

PI_DIR = "/var/tmp/vf-pi"
PACKAGES_DIR = f"{PI_DIR}/mcp"
PI_BIN = f"{PACKAGES_DIR}/node_modules/.bin/pi"
ACP_BIN = f"{PACKAGES_DIR}/node_modules/.bin/pi-acp"
ACP_COMMAND = ["node", ACP_BIN]

GATE_EXTENSION = (Path(__file__).resolve().parent / "gate.mjs").read_text()


class PiHarnessConfig(ProcessProxyConfig):
    version: PinnedVersion = "1.10.0"
    """Pi release used by the harness image."""
    dialect: Literal[
        "chat_completions",
        "responses",
        "anthropic_messages",
        "gemini_generate_content",
    ] = "chat_completions"
    supports_developer_role: bool | None = None
    """Override Pi's chat-completions role detection for custom model endpoints."""


class PiHarness(MountedACPHarness[PiHarnessConfig]):
    HARNESS_TARGET = "pi"

    # pi-ai drops whitespace-only assistant text on replay over chat completions and
    # Anthropic messages, not over Responses. Recheck on version bumps:
    # https://github.com/earendil-works/pi/blob/v1.10.0/packages/ai/src/api/openai-completions.ts#L1222
    # https://github.com/earendil-works/pi/blob/v1.10.0/packages/ai/src/api/anthropic-messages.ts#L1621
    def replay_view(self, message: Message, dialect: DialectName | None) -> Message:
        if dialect in ("chat_completions", "anthropic_messages"):
            return drop_blank_text(message)
        return message

    async def prepare_acp(self, env: ExecutionEnv) -> ACPConfig:
        dialect = self.config.dialect
        api = {
            "chat_completions": "openai-completions",
            "responses": "openai-responses",
            "anthropic_messages": "anthropic-messages",
            "gemini_generate_content": "google-generative-ai",
        }[dialect]
        openai = dialect in ("chat_completions", "responses")
        base_url = env.endpoint if openai else env.base_url
        developer = self.config.supports_developer_role
        compat = None
        if dialect == "responses":
            compat = {"sessionAffinityFormat": "openai-nosession"}
        elif dialect == "chat_completions" and developer is not None:
            compat = {"supportsDeveloperRole": developer}
        elif dialect == "anthropic_messages" and "claude" not in env.ctx.model.lower():
            compat = {"allowEmptySignature": True}
        args, prompt = await prepare_pi_args(
            self, env, api_key=f"${KEY_VAR}", base_url=base_url, api=api, compat=compat
        )
        if self._proxy and self.config.version != "1.10.0":
            raise HarnessError("native process routing requires Pi 1.10.0")
        if self._proxy is True:
            command = await stage_process_proxy(env)
            shell = await install_wrapper(
                env, "workspace-shell", [*command, "/bin/bash"]
            )
            await env.write_agent_file("settings.json", {"shellPath": shell})
        if env.mcp:
            mcp = {"mcpServers": self.config.mcp_servers(env.mcp, exposure="direct")}
            await env.write_agent_file("mcp.json", mcp)
        if self.config.disabled_tools:
            args += ["--exclude-tools", ",".join(self.config.disabled_tools)]
        gate_path = await env.write_agent_file("gate.mjs", GATE_EXTENSION)
        pi = ["node", PI_BIN, "--no-approve", *args, "--extension", gate_path]
        wrapper = await install_wrapper(env, "pi", pi)
        # Match the image's pi-acp session launcher exactly:
        # https://github.com/svkozak/pi-acp/blob/v0.0.36/src/pi-rpc/process.ts#L260
        rpc = ["--mode", "rpc", "--no-themes"]
        return await self._acp(
            env,
            ACP_COMMAND,
            {
                KEY_VAR: env.secret,
                "PI_CODING_AGENT_DIR": env.agent_dir,
                "PI_OFFLINE": "1",
                "PI_ACP_PI_COMMAND": wrapper,
            },
            local_exec("root", "launcher", wrapper, *rpc),
            local_exec("launcher", "pi", *pi, *rpc),
            prompt=prompt,
            # Pi reads the task-scoped MCP configuration from its agent directory.
            mcp={},
        )
