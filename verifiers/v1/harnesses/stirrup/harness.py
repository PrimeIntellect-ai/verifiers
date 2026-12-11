import hashlib
import json
import shlex
from pathlib import Path
from typing import Literal

from pydantic import PositiveInt, model_validator

from verifiers.v1.acp import ACPConfig, ACPHarness
from verifiers.v1.clients import ModelContext
from verifiers.v1.configs.harness import HarnessConfig, PinnedVersion
from verifiers.v1.errors import HarnessError
from verifiers.v1.harness import ExecutionEnv
from verifiers.v1.harnesses.utils.install import require_prebaked
from verifiers.v1.harnesses.utils.remote_runtime import REMOTE_TOOL_CLIENT_SOURCE
from verifiers.v1.runtimes import Runtime
from verifiers.v1.runtimes.deployment import ExecutionConnection
from verifiers.v1.task import TaskData
from verifiers.v1.trace import Trace

PROGRAM_SOURCE = (Path(__file__).resolve().parent / "program.py").read_text()
STIRRUP_DIR = "/var/tmp/vf-stirrup"


class StirrupHarnessConfig(HarnessConfig):
    dialect: Literal["chat_completions"] = "chat_completions"
    version: PinnedVersion = "c092cee80ce09cd1dfb93aef053296a9ecd9dbb6"
    """Stirrup Git revision to install, pinned for reproducibility."""
    context_window_tokens: PositiveInt = 128_000
    """Model context capacity used by Stirrup's native history summarization."""

    @model_validator(mode="after")
    def reject_disabled_finish(self) -> "StirrupHarnessConfig":
        if "finish" in (self.disabled_tools or []):
            raise ValueError("Stirrup requires its finish tool to terminate the run")
        return self


class StirrupHarness(ACPHarness[StirrupHarnessConfig]):
    HARNESS_TARGET = "stirrup"
    NEEDS_WORKSPACE_FS = True
    APPENDS_SYSTEM_PROMPT = True
    SUPPORTS_MCP = True
    SUPPORTS_SKILLS = True
    SUPPORTS_TOOL_INTERCEPTION = True

    def _source(self) -> str:
        return PROGRAM_SOURCE.replace("{version}", self.config.version).replace(
            "# REMOTE_TOOL_CLIENT", REMOTE_TOOL_CLIENT_SOURCE
        )

    async def _prepare_runner(self, runtime: Runtime) -> list[str]:
        source = self._source()
        ver_q = shlex.quote(self.config.version)
        dir_q = shlex.quote(STIRRUP_DIR)
        digest = hashlib.sha256(source.encode()).hexdigest()[:16]
        script_path = f"{STIRRUP_DIR}/program-{self.config.version}-{digest}.py"
        cache = getattr(getattr(runtime, "backend", None), "cache", None)
        if cache is not None:
            await require_prebaked(
                runtime,
                check=(
                    f"[ -x {dir_q}/venv/bin/python ] && "
                    f'[ "$(cat {dir_q}/.version 2>/dev/null)" = {ver_q} ]'
                ),
                label="Stirrup",
                version=self.config.version,
            )
            acp_key = "stirrup-acp:1.1.0"
            if acp_key not in cache.installed:
                acp_res = await runtime.run(
                    [
                        "sh",
                        "-c",
                        (
                            f"{dir_q}/venv/bin/python -c 'from acp.schema import SessionSystemPromptCapabilities' 2>/dev/null || "
                            f"uv pip install --python {dir_q}/venv/bin/python --no-cache 'agent-client-protocol==1.1.0'"
                        ),
                    ],
                    {},
                )
                if acp_res.exit_code != 0:
                    raise HarnessError(
                        "failed to prepare Stirrup ACP dependencies: "
                        f"{(acp_res.stderr or acp_res.stdout).strip()[-500:]}"
                    )
                cache.installed.add(acp_key)
        script_key = f"stirrup-script:{script_path}"
        if cache is None or script_key not in cache.installed:
            await runtime.write(script_path, source.encode())
            await runtime.run(["chmod", "644", script_path], {})
            if cache is not None:
                cache.installed.add(script_key)
        return [f"{STIRRUP_DIR}/venv/bin/python", "-P", "-u", script_path]

    async def setup(self, runtime: Runtime) -> None:
        await self._prepare_runner(runtime)
        await super().setup(runtime)

    async def setup_execution(
        self, runtime: Runtime, connection: ExecutionConnection
    ) -> None:
        del runtime
        connection.register(
            "vf_stirrup_check",
            [
                "sh",
                "-c",
                (
                    "tab=$(printf '\\t'); "
                    "while IFS= read -r line; do "
                    'nonce="${line%%"$tab"*}"; p="${line#*"$tab"}"; '
                    'if [ -f "$p" ]; then printf "%s\\t1\\n" "$nonce"; '
                    'else printf "%s\\t0\\n" "$nonce"; fi; '
                    "done"
                ),
            ],
            {},
        )

    async def prepare_acp(
        self,
        ctx: ModelContext,
        trace: Trace,
        env: ExecutionEnv,
        endpoint: str,
        secret: str,
        data: TaskData,
    ) -> ACPConfig:
        system_prompt, prompt = self.resolve_text_prompt(data)
        state_dir = f"/tmp/vf-stirrup-{trace.id}"
        skills_dir = f"{state_dir}/skills"
        program = await self._prepare_runner(env.harness)
        cwd = env.workspace.info.workdir
        created = await env.harness.run(["mkdir", "-p", "--", cwd], {})
        if created.exit_code:
            raise HarnessError(
                "could not prepare the Stirrup supervisor working directory"
            )
        await self.install_skills(env, skills_dir, mirror=True)
        return ACPConfig(
            env=self.config.resolved_env,
            cwd=cwd,
            command=[
                *program,
                f"--base-url={endpoint}",
                f"--api-key={secret}",
                f"--model={ctx.model}",
                f"--context-window-tokens={self.config.context_window_tokens}",
                f"--max-tokens={ctx.sampling.max_tokens or 8192}",
                f"--skills-dir={skills_dir}",
                f"--tool-timeout={self.config.tool_timeout}",
                "--disabled-tools=" + json.dumps(self.config.disabled_tools or []),
                f"--tool-interception-url={env.gate_url}",
                f"--execution-url={endpoint.removesuffix('/v1')}/execution",
            ],
            prompt=prompt,
            system_prompt=system_prompt,
        )
