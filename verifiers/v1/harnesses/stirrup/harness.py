from typing import Literal

from pydantic import PositiveInt, model_validator

from verifiers.v1.acp import ACPConfig
from verifiers.v1.configs.harness import PinnedVersion
from verifiers.v1.harness import ExecutionEnv
from verifiers.v1.harnesses.utils.launch import (
    MountedACPHarness,
    SyscallProxyConfig,
    stage_supervisor,
    stage_tool_program,
)

STIRRUP_DIR = "/var/tmp/vf-stirrup"
STIRRUP_PYTHON = f"{STIRRUP_DIR}/venv/bin/python"


class StirrupHarnessConfig(SyscallProxyConfig):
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
        if self.config.process_proxy:
            # MoviePy checks its bundled binary at import time.
            ffmpeg = f"{STIRRUP_DIR}/venv/lib/python3.13/site-packages/imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v9.0.2"
            program = await stage_supervisor(
                env, program, [("root", ffmpeg, [ffmpeg, "-version"], "version")]
            )
        return ACPConfig(
            env=self.config.resolved_env,
            command=program,
            prompt=prompt,
            mcp={},
        )
