"""DeepSeek's minimal coding agent, driven through its native ACP bridge."""

import asyncio
import json
from pathlib import Path
from typing import Literal

from verifiers.v1.acp import ACPConfig
from verifiers.v1.configs.harness import PinnedVersion
from verifiers.v1.harness import ExecutionEnv
from verifiers.v1.harnesses.utils.launch import (
    MountedACPHarness,
    SyscallProxyConfig,
    stage_supervisor,
)

DEEPSEEK_DIR = "/var/tmp/vf-deepseek-{version}"
USAGE_COMPAT = (Path(__file__).parent / "usage.mjs").read_bytes()
GATE = (Path(__file__).parent / "gate.mjs").read_bytes()


class DeepSeekHarnessConfig(SyscallProxyConfig):
    # The `deepseek-official` route speaks Anthropic messages:
    # https://github.com/deepseek-ai/deepseek-harness/blob/dsh-v0.2.2-rc.1/packages/llm/llm-deepseek/src/messages-api.ts#L14-L17
    dialect: Literal["anthropic_messages"] = "anthropic_messages"
    version: PinnedVersion = "0.2.2-rc.1"
    """DeepSeek CLI release, pinned to its shipped sdk-minimal composition."""


class DeepSeekHarness(MountedACPHarness[DeepSeekHarnessConfig]):
    HARNESS_TARGET = "deepseek"
    SUPPORTS_SKILLS = False

    async def prepare_acp(self, env: ExecutionEnv) -> ACPConfig:
        if self.config.disabled_tools:
            raise ValueError("DeepSeek minimal ACP does not support disabling tools")

        home = env.agent_dir
        system_prompt, prompt = self.resolve_prompt(env.data)
        # Keep the upstream minimal tree; replace only its SDK stdio front door.
        # https://github.com/deepseek-ai/deepseek-harness/tree/dsh-v0.2.2-rc.1/packages/bundle/sdk-minimal
        patches: list[dict] = [
            {"id": "sdk-app-startup", "disabled": True},
            {"id": "sdk-jsonrpc-server", "disabled": True},
            # One working directory for the FUSE mount and shell. Do not
            # advertise session state that workspace commands cannot preserve.
            {"id": "tool-working-directory", "disabled": True},
            {
                "id": "persistent-bash",
                "config": {
                    "description": "Run a fresh Bash command in the workspace. Use cd and export in the same command. Shell state does not persist."
                },
            },
            # Provider metadata is captured by verifiers, not uploaded by DSH.
            {"id": "session-log-deepseek", "disabled": True},
            {"id": "plugin-package-inventory-deepseek", "disabled": True},
            {
                "insert": [
                    {
                        "id": "acp-app-startup",
                        "name": "@deepseek-ai/dsh-acp-app",
                    },
                    {
                        "id": "acp",
                        "name": "@deepseek-ai/dsh-acp",
                        "inject": ["acpAppStartup"],
                        "config": {
                            "provider": "deepseek-official",
                            "model": env.ctx.model,
                        },
                    },
                ]
            },
        ]
        if self.config.process_proxy:
            patches = [
                p
                for p in patches
                if p.get("id") not in ("persistent-bash", "tool-working-directory")
            ]
            # The local foreground process is the relay: it polls stdin even
            # while the remote command runs. Rely on DSH's prompt marker until
            # sdk-minimal's 300s command deadline, not the local stdin probe.
            patches.append(
                {"id": "terminal-bash", "config": {"exactProbeAfterMs": 300_000}}
            )
        if system_prompt:
            patches.append(
                {
                    "id": "system-prompt",
                    "config": {
                        "includeHarnessIdentity": False,
                        "includeRuntimeContext": False,
                        "personaPrefix": "You are a helpful software engineer assistant."
                        + "\n\n"
                        + system_prompt,
                    },
                }
            )
        gate_path = f"{home}/gate.mjs"
        patch_path = f"{home}/acp.patch.json"
        usage_path = f"{home}/usage.mjs"
        patches.append(
            {
                "insert": [
                    {"id": "vf-approval", "name": "@deepseek-ai/dsh-user-approval"},
                    {"id": "vf-tool-gate", "name": gate_path},
                ]
            }
        )
        # JSON is valid YAML and preserves arbitrary task prompt text verbatim.
        await asyncio.gather(
            env.harness.write(gate_path, GATE),
            env.harness.write(patch_path, json.dumps(patches).encode()),
            env.harness.write(usage_path, USAGE_COMPAT),
        )
        command = [
            "node",
            "--import",
            usage_path,
            f"{DEEPSEEK_DIR.format(version=self.config.version)}/node_modules/@deepseek-ai/dsh/lib/bin.js",
            "--profile",
            "sdk-minimal",
            "--patch",
            patch_path,
        ]
        return ACPConfig(
            command=await stage_supervisor(env, command)
            if self.config.process_proxy
            else command,
            env={
                **self.config.resolved_env,
                "DSH_HOME": home,
                "DEEPSEEK_BASE_URL": env.endpoint,
                "DEEPSEEK_API_KEY": env.secret,
            },
            prompt=prompt,
        )
