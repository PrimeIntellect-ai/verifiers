"""Pi harness using the upstream pi-acp adapter."""

import json
from pathlib import Path
from typing import Literal

from verifiers.v1.acp import ACPConfig
from verifiers.v1.configs.harness import (
    DialectName,
    PinnedVersion,
)
from verifiers.v1.errors import HarnessError
from verifiers.v1.harness import ExecutionEnv
from verifiers.v1.harnesses.utils.launch import (
    MountedACPHarness,
    ProcessProxyConfig,
    stage_process_proxy,
    stage_supervisor,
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
    version: PinnedVersion = "1.5.2"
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
    # https://github.com/earendil-works/pi/blob/v1.5.2/packages/ai/src/api/openai-completions.ts#L1295
    # https://github.com/earendil-works/pi/blob/v1.5.2/packages/ai/src/api/anthropic-messages.ts#L1704
    def replay_view(self, message: Message, dialect: DialectName | None) -> Message:
        if dialect in ("chat_completions", "anthropic_messages"):
            return drop_blank_text(message)
        return message

    async def prepare_acp(self, env: ExecutionEnv) -> ACPConfig:
        api = {
            "chat_completions": "openai-completions",
            "responses": "openai-responses",
            "anthropic_messages": "anthropic-messages",
            "gemini_generate_content": "google-generative-ai",
        }[self.config.dialect]
        base_url = (
            env.base_url
            if self.config.dialect in ("anthropic_messages", "gemini_generate_content")
            else env.endpoint
        )
        compat = None
        if self.config.dialect == "responses":
            compat = {"sessionAffinityFormat": "openai-nosession"}
        elif (
            self.config.dialect == "chat_completions"
            and self.config.supports_developer_role is not None
        ):
            compat = {"supportsDeveloperRole": self.config.supports_developer_role}
        elif (
            self.config.dialect == "anthropic_messages"
            and "claude" not in env.ctx.model.lower()
        ):
            compat = {"allowEmptySignature": True}
        args, prompt = await prepare_pi_args(
            self, env, api_key=f"${KEY_VAR}", base_url=base_url, api=api, compat=compat
        )
        if self.config.process_proxy and self.config.version != "1.5.2":
            raise HarnessError("native process routing requires Pi 1.5.2")
        if self.config.process_proxy is True:
            command = await stage_process_proxy(env)
            shell = await install_wrapper(
                env, "workspace-shell", [*command, "/bin/bash"]
            )
            await env.harness.write(
                f"{env.agent_dir}/settings.json",
                json.dumps({"shellPath": shell}).encode(),
            )
        if env.mcp:
            mcp = {"mcpServers": self.config.mcp_servers(env.mcp, exposure="direct")}
            await env.harness.write(
                f"{env.agent_dir}/mcp.json", json.dumps(mcp).encode()
            )

        process_env = {
            **self.config.resolved_env,
            KEY_VAR: env.secret,
            "PI_CODING_AGENT_DIR": env.agent_dir,
            "PI_OFFLINE": "1",
            "PI_TELEMETRY": "0",
        }
        if self.config.disabled_tools:
            args += ["--exclude-tools", ",".join(self.config.disabled_tools)]
        gate_path = f"{env.agent_dir}/gate.mjs"
        await env.harness.write(gate_path, GATE_EXTENSION.encode())
        pi = ["node", PI_BIN, "--no-approve", *args, "--extension", gate_path]
        wrapper = await install_wrapper(env, "pi", pi)
        process_env["PI_ACP_PI_COMMAND"] = wrapper
        acp = ACP_COMMAND
        if self.config.process_proxy == "syscall":
            rpc = ["--mode", "rpc", "--no-themes"]
            acp = await stage_supervisor(
                env,
                acp,
                [
                    ("root", wrapper, [wrapper, *rpc], "launcher"),
                    ("launcher", "/usr/local/bin/node", [*pi, *rpc], "pi"),
                ],
            )
        return ACPConfig(
            env=process_env,
            command=acp,
            prompt=prompt,
            # Pi reads the task-scoped MCP configuration from its agent directory.
            mcp={},
        )
