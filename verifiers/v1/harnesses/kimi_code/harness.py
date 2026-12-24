"""Run Kimi Code's native ACP server against interception."""

from typing import Literal

import tomli_w

from verifiers.v1.acp import ACPConfig
from verifiers.v1.configs.harness import DialectName, HarnessConfig, PinnedVersion
from verifiers.v1.errors import HarnessError
from verifiers.v1.harness import ExecutionEnv
from verifiers.v1.harnesses.utils.launch import MountedACPHarness
from verifiers.v1.harnesses.utils.replay import drop_blank_text
from verifiers.v1.types import Message

KIMI_DIR = "/var/tmp/vf-kimi-code"
KIMI_BIN = f"{KIMI_DIR}/node_modules/.bin/kimi"
ACP_COMMAND = ["node", KIMI_BIN, "acp"]


class KimiCodeHarnessConfig(HarnessConfig):
    version: PinnedVersion = "2.10.2"
    """Kimi Code release used by the harness image."""
    dialect: Literal[
        "chat_completions",
        "responses",
        "anthropic_messages",
        "gemini_generate_content",
    ] = "chat_completions"


class KimiCodeHarness(MountedACPHarness[KimiCodeHarnessConfig]):
    HARNESS_TARGET = "kimi-code"

    # Kimi Code drops whitespace-only assistant text when it stores a step, so every
    # transport replays it without. Recheck on version bumps:
    # https://github.com/MoonshotAI/kimi-code/blob/@moonshot-ai/kimi-code@2.10.2/packages/core/src/llm/policy/settle.ts#L30
    # https://github.com/MoonshotAI/kimi-code/blob/@moonshot-ai/kimi-code@2.10.2/packages/core/src/llm/message.ts#L390-L396
    def replay_view(self, message: Message, dialect: DialectName | None) -> Message:
        return drop_blank_text(message)

    async def prepare_acp(self, env: ExecutionEnv) -> ACPConfig:
        skills_dir = await self.install_skills(env)
        provider_type = {
            "chat_completions": "openai",
            "responses": "openai_responses",
            "anthropic_messages": "anthropic",
            "gemini_generate_content": "google-genai",
        }[self.config.dialect]
        openai = self.config.dialect in ("chat_completions", "responses")
        rules = [
            {
                "decision": "deny",
                "scope": "user",
                "pattern": tool,
                "reason": "Disabled by the current configuration.",
            }
            for tool in self.config.disabled_tools or []
        ]
        rules.append({"decision": "ask", "scope": "user", "pattern": "*"})
        config = {
            "extra_skill_dirs": [skills_dir] if self.config.skills else [],
            # Kimi waits 2 s for MCP servers by default. It only announces tools from
            # later servers, and models without dynamic tool loading cannot call them.
            # Wait up to Kimi's 30 s connect timeout instead. Recheck on version bumps:
            # https://github.com/MoonshotAI/kimi-code/blob/@moonshot-ai/kimi-code@2.10.2/packages/agent-core-v2/src/features/toolSelect/toolSelectService.ts#L185-L189
            "mcp": {"startup_wait_ms": 30_000},
            "permission": {"rules": rules},
        }
        await env.write_agent_file("config.toml", tomli_w.dumps(config))
        # Kimi looks here before it downloads ripgrep. Images built before the
        # binary was added still fall back to that download.
        link = 'mkdir -p "$2" && { [ ! -x "$1" ] || ln -s "$1" "$2/rg"; }'
        linked = await env.harness.run(
            ["sh", "-c", link, "sh", f"{KIMI_DIR}/bin/rg", f"{env.agent_dir}/bin"], {}
        )
        if linked.exit_code:
            raise HarnessError(f"could not install ripgrep: {linked.stderr.strip()}")

        return await self._acp(
            env,
            ACP_COMMAND,
            {
                "KIMI_CODE_HOME": env.agent_dir,
                "KIMI_MODEL_NAME": env.ctx.model,
                "KIMI_MODEL_API_KEY": env.secret,
                "KIMI_MODEL_BASE_URL": env.endpoint if openai else env.base_url,
                "KIMI_MODEL_PROVIDER_TYPE": provider_type,
                "KIMI_DISABLE_TELEMETRY": "1",
                "KIMI_CODE_NO_AUTO_UPDATE": "1",
            },
        )
