from typing import Literal

from pydantic import PositiveInt, model_validator

from verifiers.v1.acp import ACPConfig
from verifiers.v1.configs.harness import HarnessConfig, PinnedVersion
from verifiers.v1.harness import ExecutionEnv
from verifiers.v1.harnesses.utils.launch import MountedACPHarness, stage_tool_program
from verifiers.v1.types import ToolCall

STIRRUP_DIR = "/var/tmp/vf-stirrup"
STIRRUP_PYTHON = f"{STIRRUP_DIR}/venv/bin/python"


class StirrupHarnessConfig(HarnessConfig):
    dialect: Literal["chat_completions"] = "chat_completions"
    version: PinnedVersion = "c092cee80ce09cd1dfb93aef053296a9ecd9dbb6"
    """Stirrup Git revision used by the harness image."""
    context_window_tokens: PositiveInt = 128_000
    """Model context capacity used by Stirrup's native history summarization."""

    @model_validator(mode="after")
    def reject_disabled_finish(self) -> "StirrupHarnessConfig":
        if "finish" in (self.disabled_tools or []):
            raise ValueError("Stirrup requires its finish tool to terminate the run")
        return self


class StirrupHarness(MountedACPHarness[StirrupHarnessConfig]):
    HARNESS_TARGET = "stirrup"

    def can_gate_tool(self, call: ToolCall) -> bool:
        # program.py's run_tool asks the gate only for these. MCP and finish
        # calls run in-process, so a denial there must end the rollout.
        return call.name in {"code_exec", "fetch_web_page"}

    async def prepare_acp(self, env: ExecutionEnv) -> ACPConfig:
        system_prompt, prompt = self.resolve_text_prompt(env.data)
        program = await stage_tool_program(
            env,
            self.HARNESS_TARGET,
            python=STIRRUP_PYTHON,
            base_url=env.endpoint,
            model=env.ctx.model,
            context_window_tokens=self.config.context_window_tokens,
            max_tokens=env.ctx.sampling.max_tokens or 8192,
            skills_dir="skills" if self.config.skills else None,
            system_prompt=system_prompt,
            servers=self.config.mcp_servers(
                env.mcp,
                timeout=self.config.tool_timeout,
                sse_read_timeout=self.config.tool_timeout,
            ),
            disabled_tools=self.config.disabled_tools or [],
        )
        await self.install_skills(env, "skills")
        return ACPConfig(
            env=self.config.resolved_env,
            command=program,
            prompt=prompt,
            mcp={},
        )
