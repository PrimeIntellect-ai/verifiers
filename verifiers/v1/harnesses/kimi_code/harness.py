"""Run Kimi Code's native ACP server against interception."""

import tomllib
from typing import Literal

from verifiers.v1.acp import ACPConfig, ACPHarness
from verifiers.v1.clients import ModelContext
from verifiers.v1.configs.harness import DialectName, HarnessConfig, PinnedVersion
from verifiers.v1.harnesses.node import NodePackages
from verifiers.v1.harnesses.utils.install import remove_dir
from verifiers.v1.harnesses.utils.replay import drop_blank_text
from verifiers.v1.runtimes import Runtime
from verifiers.v1.task import TaskData
from verifiers.v1.trace import Trace
from verifiers.v1.types import Message
from verifiers.v1.utils.logging import get_logger
from verifiers.v1.utils.toml import dumps as dumps_toml

logger = get_logger(__name__)

KIMI_HOME = ".vf-kimi-code"


class KimiCodeHarnessConfig(HarnessConfig):
    version: PinnedVersion = "2.10.2"
    """Kimi Code release to install, pinned for reproducibility."""
    dialect: Literal[
        "chat_completions",
        "responses",
        "anthropic_messages",
        "gemini_generate_content",
    ] = "chat_completions"


class KimiCodeHarness(ACPHarness[KimiCodeHarnessConfig]):
    APPENDS_SYSTEM_PROMPT = True
    SUPPORTS_MCP = True
    SUPPORTS_SKILLS = True
    SUPPORTS_TOOL_INTERCEPTION = True

    # Kimi Code drops whitespace-only assistant text when it stores a step, so every
    # transport replays it without. Recheck on version bumps:
    # https://github.com/MoonshotAI/kimi-code/blob/@moonshot-ai/kimi-code@2.10.2/packages/core/src/llm/policy/settle.ts#L30
    # https://github.com/MoonshotAI/kimi-code/blob/@moonshot-ai/kimi-code@2.10.2/packages/core/src/llm/message.ts#L390-L396
    def replay_view(self, message: Message, dialect: DialectName | None) -> Message:
        return drop_blank_text(message)

    @property
    def _packages(self) -> NodePackages:
        return NodePackages(f"/var/tmp/vf-kimi-code-{self.config.version}")

    async def setup(self, runtime: Runtime) -> None:
        logger.debug("Ensuring Kimi Code %s is installed", self.config.version)
        # Use npm because some sandbox networks cannot reach Kimi's installer.
        await self._packages.install(
            runtime,
            {"kimi": f"@moonshot-ai/kimi-code@{self.config.version}"},
            label="Kimi Code",
        )
        await super().setup(runtime)

    async def prepare_acp(
        self,
        ctx: ModelContext,
        trace: Trace,
        runtime: Runtime,
        endpoint: str,
        secret: str,
        mcp_urls: dict[str, str],
        data: TaskData,
    ) -> ACPConfig:
        kimi_home = f"{KIMI_HOME}/{trace.id}"
        skills_dir = f"{kimi_home}/skills"
        await self.install_skills(runtime, skills_dir)
        provider_type = {
            "chat_completions": "openai",
            "responses": "openai_responses",
            "anthropic_messages": "anthropic",
            "gemini_generate_content": "google-genai",
        }[self.config.dialect]
        base_url = (
            endpoint.removesuffix("/v1")
            if self.config.dialect in ("anthropic_messages", "gemini_generate_content")
            else endpoint
        )
        config = {
            "extra_skill_dirs": [skills_dir] if self.config.skills else [],
            # Kimi waits 2 s for MCP servers by default. It only announces tools from
            # later servers, and models without dynamic tool loading cannot call them.
            # Wait up to Kimi's 30 s connect timeout instead. Recheck on version bumps:
            # https://github.com/MoonshotAI/kimi-code/blob/@moonshot-ai/kimi-code@2.10.2/packages/agent-core-v2/src/features/toolSelect/toolSelectService.ts#L185-L189
            "mcp": {"startup_wait_ms": 30_000},
            **(
                {
                    "permission": {
                        "rules": [
                            {
                                "decision": "deny",
                                "scope": "user",
                                "pattern": tool,
                                "reason": "Disabled by the current configuration.",
                            }
                            for tool in self.config.disabled_tools
                        ]
                    }
                }
                if self.config.disabled_tools
                else {}
            ),
        }
        await runtime.write(f"{kimi_home}/config.toml", dumps_toml(config).encode())

        system_prompt, prompt = self.resolve_prompt(data)
        return ACPConfig(
            env={
                **self.config.resolved_env,
                "KIMI_CODE_HOME": kimi_home,
                "KIMI_MODEL_NAME": ctx.model,
                "KIMI_MODEL_API_KEY": secret,
                "KIMI_MODEL_BASE_URL": base_url,
                "KIMI_MODEL_PROVIDER_TYPE": provider_type,
                "KIMI_DISABLE_TELEMETRY": "1",
                "KIMI_CODE_NO_AUTO_UPDATE": "1",
            },
            command=self._packages.command("kimi", "acp"),
            prompt=prompt,
            system_prompt=system_prompt,
        )

    async def cleanup(self, trace: Trace, runtime: Runtime) -> None:
        await remove_dir(runtime, f"{KIMI_HOME}/{trace.id}", "Kimi Code state")

    async def gate_tools(
        self, config: ACPConfig, runtime: Runtime, url: str, secret: str
    ) -> None:
        # An `ask` rule for every tool routes each call through Kimi's approval bridge,
        # which its ACP server turns into a permission request for the runner.
        path = f"{config.env['KIMI_CODE_HOME']}/config.toml"
        settings = tomllib.loads((await runtime.read(path)).decode())
        settings.setdefault("permission", {}).setdefault("rules", []).append(
            {"decision": "ask", "scope": "user", "pattern": "*"}
        )
        await runtime.write(path, dumps_toml(settings).encode())
