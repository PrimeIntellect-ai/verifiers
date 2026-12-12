"""Run Claude Code through the Claude Agent SDK ACP adapter."""

import json
from typing import Literal

from verifiers.v1.acp import ACPConfig
from verifiers.v1.clients import ModelContext
from verifiers.v1.configs.harness import DialectName, HarnessConfig, PinnedVersion
from verifiers.v1.harness import ExecutionEnv
from verifiers.v1.harnesses.utils.launch import PrebakedACPHarness
from verifiers.v1.harnesses.utils.replay import drop_blank_text_blocks
from verifiers.v1.task import TaskData
from verifiers.v1.trace import Trace
from verifiers.v1.types import Message

CLAUDE_ACP_DIR = "/var/tmp/vf-claude-agent-acp-{version}-{acp_version}"
PACKAGES_DIR = f"{CLAUDE_ACP_DIR}/packages"
ACP_VERSION = "0.108.1"
CLAUDE_BIN = f"{PACKAGES_DIR}/node_modules/.bin/claude"
ACP_BIN = f"{PACKAGES_DIR}/node_modules/.bin/claude-agent-acp"
CLAUDE_CONFIG_ROOT = "/tmp/vf-claude"
# Manual mode routes tool approvals to ACP. Auto needs a separate classifier.
CLAUDE_PERMISSIONS = {"defaultMode": "default"}


class ClaudeCodeHarnessConfig(HarnessConfig):
    dialect: Literal["anthropic_messages"] = "anthropic_messages"
    version: PinnedVersion = "2.1.327"
    """Claude Code release to install, pinned for reproducibility."""


class ClaudeCodeHarness(PrebakedACPHarness[ClaudeCodeHarnessConfig]):
    HARNESS_TARGET = "claude-code"
    IMAGE_LABEL = "Claude Agent ACP"
    READY_DIR = CLAUDE_ACP_DIR
    EXECUTABLES = (CLAUDE_BIN, ACP_BIN)
    ADAPTER_VERSION = ACP_VERSION
    NEEDS_WORKSPACE_FS = True
    SUPPORTS_SKILLS = True

    # Claude Code 2.1.327 filters each whitespace-only text block on replay.
    def replay_view(self, message: Message, dialect: DialectName | None) -> Message:
        return drop_blank_text_blocks(message)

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
        config_dir = f"{CLAUDE_CONFIG_ROOT}/{trace.id}"
        permissions = {**CLAUDE_PERMISSIONS, "ask": ["*"]}
        await env.harness.write(
            f"{config_dir}/settings.json",
            json.dumps({"permissions": permissions}).encode(),
        )
        await self.install_skills(env, f"{config_dir}/skills")
        versions = {"version": self.config.version, "acp_version": ACP_VERSION}
        session_meta = {
            "claudeCode": {
                "options": {
                    "strictMcpConfig": True,
                    "disallowedTools": self.config.disabled_tools or [],
                    # Evaluations do not need a model-generated next-user prompt.
                    "promptSuggestions": False,
                    # A supplied title prevents the adapter's background title-model call.
                    "extraArgs": {"name": trace.id},
                }
            },
        }
        process_env = {
            **self.config.resolved_env,
            "ANTHROPIC_BASE_URL": endpoint.removesuffix("/v1"),
            "ANTHROPIC_API_KEY": secret,
            "ANTHROPIC_MODEL": ctx.model,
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
