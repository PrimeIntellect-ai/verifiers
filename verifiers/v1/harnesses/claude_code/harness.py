"""Run Claude Code through the Claude Agent SDK ACP adapter."""

import json
from typing import Literal

from verifiers.v1.acp import ACPConfig
from verifiers.v1.configs.harness import DialectName, HarnessConfig, PinnedVersion
from verifiers.v1.harness import ExecutionEnv
from verifiers.v1.harnesses.utils.launch import MountedACPHarness
from verifiers.v1.harnesses.utils.replay import drop_blank_text_blocks
from verifiers.v1.types import Message

CLAUDE_ACP_DIR = "/var/tmp/vf-claude-agent-acp-{version}-{acp_version}"
PACKAGES_DIR = f"{CLAUDE_ACP_DIR}/packages"
ACP_VERSION = "0.108.1"
CLAUDE_BIN = f"{PACKAGES_DIR}/node_modules/.bin/claude"
ACP_BIN = f"{PACKAGES_DIR}/node_modules/.bin/claude-agent-acp"


class ClaudeCodeHarnessConfig(HarnessConfig):
    dialect: Literal["anthropic_messages"] = "anthropic_messages"
    version: PinnedVersion = "2.1.327"
    """Claude Code release used by the harness image."""


class ClaudeCodeHarness(MountedACPHarness[ClaudeCodeHarnessConfig]):
    HARNESS_TARGET = "claude-code"

    # Claude Code 2.1.327 filters each whitespace-only text block on replay.
    def replay_view(self, message: Message, dialect: DialectName | None) -> Message:
        return drop_blank_text_blocks(message)

    async def prepare_acp(self, env: ExecutionEnv) -> ACPConfig:
        system_prompt, prompt = self.resolve_prompt(env.data)
        config_dir = env.agent_dir
        # Manual mode routes tool approvals to ACP.
        permissions = {"defaultMode": "default", "ask": ["*"]}
        await env.harness.write(
            f"{config_dir}/settings.json",
            json.dumps({"permissions": permissions, "disableAllHooks": True}).encode(),
        )
        await self.install_skills(env)
        versions = {"version": self.config.version, "acp_version": ACP_VERSION}
        session_meta = {
            "claudeCode": {
                "options": {
                    # Only the private CLAUDE_CONFIG_DIR is trusted. The mounted
                    # workspace can contain project and local startup settings.
                    "settingSources": ["user"],
                    "strictMcpConfig": True,
                    # Monitor and Workflow can start code outside the Bash gate.
                    "disallowedTools": [
                        "Monitor",
                        "Workflow",
                        *(self.config.disabled_tools or ()),
                    ],
                    # Evaluations do not need a model-generated next-user prompt.
                    "promptSuggestions": False,
                    # A supplied title prevents the adapter's background title-model call.
                    "extraArgs": {"name": env.trace.id},
                }
            },
        }
        process_env = {
            **self.config.resolved_env,
            "ANTHROPIC_BASE_URL": env.base_url,
            "ANTHROPIC_API_KEY": env.secret,
            "ANTHROPIC_MODEL": env.ctx.model,
            "CLAUDE_CODE_EXECUTABLE": CLAUDE_BIN.format(**versions),
            "CLAUDE_CONFIG_DIR": config_dir,
            "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
            # Discovering deferred tools changes the tool schema mid-trace.
            "ENABLE_TOOL_SEARCH": "false",
            "DISABLE_AUTOUPDATER": "1",
            "IS_SANDBOX": "1",
        }
        return ACPConfig(
            env=process_env,
            command=["node", ACP_BIN.format(**versions)],
            prompt=prompt or "",
            system_prompt=system_prompt,
            session_meta=session_meta,
        )
