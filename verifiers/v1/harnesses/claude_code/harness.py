"""Run Claude Code through the Claude Agent SDK ACP adapter."""

import json
import shlex
from functools import partial
from typing import Literal

from verifiers.v1.acp import ACPConfig
from verifiers.v1.configs.harness import DialectName, PinnedVersion
from verifiers.v1.errors import HarnessError
from verifiers.v1.harness import ExecutionEnv
from verifiers.v1.harnesses.claude_code import proxy
from verifiers.v1.harnesses.utils.launch import (
    MountedACPHarness,
    ProcessProxyConfig,
    stage_process_proxy,
    stage_supervisor,
)
from verifiers.v1.harnesses.utils.pi import install_wrapper
from verifiers.v1.harnesses.utils.replay import drop_blank_text_blocks
from verifiers.v1.types import AssistantMessage, Message

CLAUDE_ACP_DIR = "/var/tmp/vf-claude-agent-acp-{version}-{acp_version}"
PACKAGES_DIR = f"{CLAUDE_ACP_DIR}/packages"
ACP_VERSION = "0.108.1"
CLAUDE_BIN = f"{PACKAGES_DIR}/node_modules/.bin/claude"
ACP_BIN = f"{PACKAGES_DIR}/node_modules/.bin/claude-agent-acp"


class ClaudeCodeHarnessConfig(ProcessProxyConfig):
    dialect: Literal["anthropic_messages"] = "anthropic_messages"
    version: PinnedVersion = "2.1.327"
    """Claude Code release used by the harness image."""


class ClaudeCodeHarness(MountedACPHarness[ClaudeCodeHarnessConfig]):
    HARNESS_TARGET = "claude-code"

    def replay_view_for(self, workdir: str | None):
        cd = f"cd {workdir} && " if workdir and shlex.quote(workdir) == workdir else ""
        return partial(self.replay_view, cd=cd)

    def replay_view(
        self, message: Message, dialect: DialectName | None, *, cd: str = ""
    ) -> Message:
        message = drop_blank_text_blocks(message)
        if not isinstance(message, AssistantMessage) or not message.tool_calls:
            return message
        # Claude Code strips a redundant cd and fills in Edit's default.
        # Match the sampled turn to recover its pinned workspace results.
        calls = message.tool_calls.copy()
        for i, call in enumerate(calls):
            if call.type != "function" or call.name not in ("Bash", "Edit"):
                continue
            try:
                args = json.loads(call.arguments)
            except ValueError:
                continue
            match call.name, args:
                case "Bash", {"command": str(cmd)} if cd and cmd.startswith(cd):
                    start = len(cd)
                    while cmd.startswith(cd, start):
                        start += len(cd)
                    args["command"] = cmd[start:]
                case "Edit", {"replace_all": False}:
                    del args["replace_all"]
                case _:
                    continue
            calls[i] = call.model_copy(update={"arguments": json.dumps(args)})
        if calls == message.tool_calls:
            return message
        return message.model_copy(update={"tool_calls": calls})

    async def prepare_acp(self, env: ExecutionEnv) -> ACPConfig:
        system_prompt, prompt = self.resolve_prompt(env.data)
        config_dir = env.agent_dir
        # Manual mode routes tool approvals to ACP.
        permissions = {"defaultMode": "default", "ask": ["*"]}
        await env.harness.write(
            f"{config_dir}/settings.json",
            json.dumps({"permissions": permissions, "disableAllHooks": True}).encode(),
        )
        await self.install_skills(env)
        versions = {"version": self.config.version, "acp_version": ACP_VERSION}
        session_meta = {
            "claudeCode": {
                "options": {
                    # Only the private CLAUDE_CONFIG_DIR is trusted. The mounted
                    # workspace can contain project and local startup settings.
                    "settingSources": ["user"],
                    "strictMcpConfig": True,
                    # Monitor and Workflow can start code outside the Bash gate.
                    "disallowedTools": [
                        "Monitor",
                        "Workflow",
                        *(self.config.disabled_tools or ()),
                    ],
                    # Evaluations do not need a model-generated next-user prompt.
                    "promptSuggestions": False,
                    # A supplied title prevents the adapter's background title-model call.
                    "extraArgs": {"name": env.trace.id},
                }
            },
        }
        process_env = {
            **self.config.resolved_env,
            "ANTHROPIC_BASE_URL": env.base_url,
            "ANTHROPIC_API_KEY": env.secret,
            "ANTHROPIC_MODEL": env.ctx.model,
            "CLAUDE_CODE_EXECUTABLE": CLAUDE_BIN.format(**versions),
            "CLAUDE_CONFIG_DIR": config_dir,
            "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
            # Discovering deferred tools changes the tool schema mid-trace.
            "ENABLE_TOOL_SEARCH": "false",
            "DISABLE_AUTOUPDATER": "1",
            "IS_SANDBOX": "1",
        }
        acp = ["node", ACP_BIN.format(**versions)]
        if self.config.process_proxy and self.config.version != "2.1.327":
            raise HarnessError("native process routing requires Claude Code 2.1.327")
        if self.config.process_proxy == "syscall":
            acp = await stage_supervisor(
                env,
                acp,
                [
                    (
                        "root",
                        process_env["CLAUDE_CODE_EXECUTABLE"],
                        {"prefix": [process_env["CLAUDE_CODE_EXECUTABLE"]]},
                        "claude",
                    ),
                ],
                proxy,
            )
            # Claude checks for an executable file before it calls execve.
            # The supervisor intercepts this path; never render locally.
            await install_wrapper(env, "bin/pdftoppm", ["/bin/false"])
        elif self.config.process_proxy:
            command = await stage_process_proxy(env, proxy)
            process_env["CLAUDE_CODE_SHELL_PREFIX"] = await install_wrapper(
                env, "workspace-shell", [*command, "bash"]
            )
            await install_wrapper(env, "bin/pdftoppm", [*command, "pdftoppm"])
        if self.config.process_proxy:
            process_env["PATH"] = f"{config_dir}/bin:/usr/local/bin:/usr/bin:/bin"
        return ACPConfig(
            env=process_env,
            command=acp,
            prompt=prompt or "",
            system_prompt=system_prompt,
            session_meta=session_meta,
        )
