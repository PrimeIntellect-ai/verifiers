"""DeepSeek's minimal coding agent, driven through its native ACP bridge."""

import asyncio
from pathlib import Path
from typing import Literal

from verifiers.v1.acp import ACPConfig
from verifiers.v1.configs.harness import PinnedVersion
from verifiers.v1.harness import ExecutionEnv
from verifiers.v1.harnesses.utils.launch import MountedACPHarness, SyscallProxyConfig

DEEPSEEK_DIR = "/var/tmp/vf-deepseek-{version}"
USAGE_COMPAT = (Path(__file__).parent / "usage.mjs").read_bytes()
GATE = (Path(__file__).parent / "gate.mjs").read_bytes()


class DeepSeekHarnessConfig(SyscallProxyConfig):
    # The `deepseek-official` route speaks Anthropic messages:
    # https://github.com/deepseek-ai/deepseek-harness/blob/dsh-v0.3.0-rc.4/packages/llm/llm-deepseek/src/messages-api.ts#L14-L17
    dialect: Literal["anthropic_messages"] = "anthropic_messages"
    version: PinnedVersion = "0.3.0-rc.4"
    """DeepSeek CLI release, pinned to its shipped sdk-minimal composition."""


class DeepSeekHarness(MountedACPHarness[DeepSeekHarnessConfig]):
    HARNESS_TARGET = "deepseek"
    SUPPORTS_SKILLS = False

    async def prepare_acp(self, env: ExecutionEnv) -> ACPConfig:
        if self.config.disabled_tools:
            raise ValueError("DeepSeek minimal ACP does not support disabling tools")

        system_prompt, prompt = self.resolve_prompt(env.data)
        # Keep the upstream minimal tree; replace only its SDK stdio front door.
        # https://github.com/deepseek-ai/deepseek-harness/tree/dsh-v0.3.0-rc.4/packages/bundle/sdk-minimal
        patches: list[dict] = [
            {"id": "sdk-app-startup", "disabled": True},
            {"id": "sdk-jsonrpc-server", "disabled": True},
        ]
        if not self._proxy:
            # One working directory for the FUSE mount and shell. Do not
            # advertise session state that workspace commands cannot preserve.
            description = "Run a fresh Bash command in the workspace. Use cd and export in the same command. Shell state does not persist."
            patches += [
                {"id": "tool-working-directory", "disabled": True},
                {"id": "persistent-bash", "config": {"description": description}},
            ]
        acp = {
            "id": "acp",
            "name": "@deepseek-ai/dsh-acp",
            "inject": ["acpAppStartup"],
            "config": {"provider": "deepseek-official", "model": env.ctx.model},
        }
        startup = {"id": "acp-app-startup", "name": "@deepseek-ai/dsh-acp-app"}
        patches += [
            # Provider metadata is captured by verifiers, not uploaded by DSH.
            {"id": "session-log-deepseek", "disabled": True},
            {"id": "plugin-package-inventory-deepseek", "disabled": True},
            {"insert": [startup, acp]},
        ]
        if self._proxy:
            # The local foreground process is the relay: it polls stdin even
            # while the remote command runs. Rely on DSH's prompt marker until
            # sdk-minimal's 300s command deadline, not the local stdin probe.
            patches.append(
                {"id": "terminal-bash", "config": {"exactProbeAfterMs": 300_000}}
            )
        if system_prompt:
            system = {
                "includeHarnessIdentity": False,
                "includeRuntimeContext": False,
                "personaPrefix": f"You are a helpful software engineer assistant.\n\n{system_prompt}",
            }
            patches.append({"id": "system-prompt", "config": system})
        approval = {"id": "vf-approval", "name": "@deepseek-ai/dsh-user-approval"}
        gate = {"id": "vf-tool-gate", "name": f"{env.agent_dir}/gate.mjs"}
        patches.append({"insert": [approval, gate]})
        # JSON is valid YAML and preserves arbitrary task prompt text verbatim.
        _, patch, usage = await asyncio.gather(
            env.write_agent_file("gate.mjs", GATE),
            env.write_agent_file("acp.patch.json", patches),
            env.write_agent_file("usage.mjs", USAGE_COMPAT),
        )
        root = DEEPSEEK_DIR.format(version=self.config.version)
        cli = f"{root}/node_modules/@deepseek-ai/dsh/lib/bin.js"
        return await self._acp(
            env,
            [
                "node",
                "--import",
                usage,
                cli,
                "--profile",
                "sdk-minimal",
                "--patch",
                patch,
            ],
            {
                "DSH_HOME": env.agent_dir,
                "DEEPSEEK_BASE_URL": env.endpoint,
                "DEEPSEEK_API_KEY": env.secret,
            },
            prompt=prompt,
        )
