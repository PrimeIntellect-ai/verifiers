import json
from pathlib import Path
from typing import Literal

from pydantic import PositiveInt, model_validator

from verifiers.v1.acp import ACPConfig
from verifiers.v1.configs.harness import HarnessConfig, PinnedVersion
from verifiers.v1.harness import ExecutionEnv
from verifiers.v1.harnesses.utils.launch import MountedACPHarness, stage_program
from verifiers.v1.harnesses.utils.remote_runtime import REMOTE_TOOL_CLIENT_SOURCE

PROGRAM_SOURCE = (Path(__file__).resolve().parent / "program.py").read_text()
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

    async def prepare_acp(self, env: ExecutionEnv) -> ACPConfig:
        system_prompt, prompt = self.resolve_text_prompt(env.data)
        program = await stage_program(
            env.harness,
            PROGRAM_SOURCE.replace("# REMOTE_TOOL_CLIENT", REMOTE_TOOL_CLIENT_SOURCE),
            python=STIRRUP_PYTHON,
        )
        await self.install_skills(env, "skills")
        return ACPConfig(
            env=self.config.resolved_env,
            command=[
                *program,
                f"--base-url={env.endpoint}",
                f"--api-key={env.secret}",
                f"--model={env.ctx.model}",
                f"--context-window-tokens={self.config.context_window_tokens}",
                f"--max-tokens={env.ctx.sampling.max_tokens or 8192}",
                *(["--skills-dir=skills"] if self.config.skills else []),
                f"--tool-timeout={self.config.tool_timeout}",
                "--disabled-tools=" + json.dumps(self.config.disabled_tools or []),
                f"--tool-interception-url={env.gate_url}",
            ],
            prompt=prompt,
            system_prompt=system_prompt,
        )
