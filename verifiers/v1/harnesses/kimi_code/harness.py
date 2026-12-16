"""Run Kimi Code's native ACP server against interception."""

from typing import Literal

import tomli_w

from verifiers.v1.acp import ACPConfig
from verifiers.v1.configs.harness import DialectName, PinnedVersion
from verifiers.v1.harness import ExecutionEnv
from verifiers.v1.harnesses.utils.launch import (
    MountedACPHarness,
    SyscallProxyConfig,
    stage_supervisor,
)
from verifiers.v1.harnesses.utils.replay import drop_blank_text
from verifiers.v1.types import Message

KIMI_DIR = "/var/tmp/vf-kimi-code"
KIMI_BIN = f"{KIMI_DIR}/node_modules/.bin/kimi"
ACP_COMMAND = ["node", KIMI_BIN, "acp"]


class KimiCodeHarnessConfig(SyscallProxyConfig):
    version: PinnedVersion = "2.6.3"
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
    # https://github.com/MoonshotAI/kimi-code/blob/@moonshot-ai/kimi-code@2.6.3/packages/agent-core-v2/src/human/llm/policy/settle.ts#L26
    # https://github.com/MoonshotAI/kimi-code/blob/@moonshot-ai/kimi-code@2.6.3/packages/agent-core-v2/src/human/llm/message.ts#L162-L169
    def replay_view(self, message: Message, dialect: DialectName | None) -> Message:
        return drop_blank_text(message)

    async def prepare_acp(self, env: ExecutionEnv) -> ACPConfig:
        kimi_home = env.agent_dir
        skills_dir = await self.install_skills(env)
        provider_type = {
            "chat_completions": "openai",
            "responses": "openai_responses",
            "anthropic_messages": "anthropic",
            "gemini_generate_content": "google-genai",
        }[self.config.dialect]
        base_url = (
            env.base_url
            if self.config.dialect in ("anthropic_messages", "gemini_generate_content")
            else env.endpoint
        )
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
            **({"permission": {"rules": rules}} if rules else {}),
        }
        await env.harness.write(
            f"{kimi_home}/config.toml", tomli_w.dumps(config).encode()
        )

        system_prompt, prompt = self.resolve_prompt(env.data)
        return ACPConfig(
            env={
                **self.config.resolved_env,
                "KIMI_CODE_HOME": kimi_home,
                "KIMI_MODEL_NAME": env.ctx.model,
                "KIMI_MODEL_API_KEY": env.secret,
                "KIMI_MODEL_BASE_URL": base_url,
                "KIMI_MODEL_PROVIDER_TYPE": provider_type,
                "KIMI_DISABLE_TELEMETRY": "1",
                "KIMI_CODE_NO_AUTO_UPDATE": "1",
            },
            command=await stage_supervisor(env, ACP_COMMAND)
            if self.config.process_proxy
            else ACP_COMMAND,
            prompt=prompt,
            system_prompt=system_prompt,
        )
