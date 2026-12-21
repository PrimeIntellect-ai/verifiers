"""Run Google Antigravity CLI's native ACP server (`agy acp`) against interception."""

import shlex
from math import ceil
from typing import Literal

from verifiers.v1.acp import ACPConfig, ACPTurn
from verifiers.v1.configs.harness import DialectName, PinnedVersion
from verifiers.v1.errors import HarnessError, InterceptionError
from verifiers.v1.harness import ExecutionEnv
from verifiers.v1.harnesses.utils.launch import (
    MountedACPHarness,
    SyscallProxyConfig,
    local_exec,
    stage_tool_program,
)
from verifiers.v1.harnesses.utils.remote_shell import WorkspaceShellTools
from verifiers.v1.harnesses.utils.replay import drop_blank_text
from verifiers.v1.runtimes.runtime import run_control
from verifiers.v1.trace import Trace
from verifiers.v1.types import AssistantMessage, Message

ANTIGRAVITY_DIR = "/var/tmp/vf-antigravity"
ANTIGRAVITY_BIN = f"{ANTIGRAVITY_DIR}/{{version}}/bin/agy"
ANTIGRAVITY_RELEASE = "1.5.23-4790387785728000"
# Gateway model IDs matching Antigravity's built-in Gemini family receive a 1M-token
# context window and 65536 max output tokens; unrecognized IDs fall back to a small
# context window and a 4096-token output cap. Interception rewrites the wire model
# to `ctx.model`, so non-Gemini models still reach their configured upstream target.
GATEWAY_FAMILY_FALLBACK_MODEL = "gemini-4-neon"
# `agy acp` spawns a background title-generation call on the first turn using the
# FLASH_LITE tier (`ResolveUtilityModel`). Pointing that tier at a `gemini-api://`
# custom model URL while clearing `GEMINI_API_KEY`/`GOOGLE_API_KEY` makes the Go
# Gemini client fail locally before any HTTP request is issued, keeping auxiliary
# title traffic out of the interception trace. Built-in `search_web` also resolves
# its model ID from this tier (`web_search_model_ids`), but routes through the
# gateway (`GenerateContentFromGateway`), where interception matches the request
# and rewrites the wire model to `ctx.model`.
DISABLED_UTILITY_MODEL = "gemini-api://127.0.0.1:1/models/disabled"
TRANSPORT_ERROR_MARKER = "⚠ There was a network issue connecting to the server"

# agy acp 1.5.23 has no workspace-only hook switch. Unlike the interactive
# CLI, ACP can load hooks without a trust prompt. Refuse executable workspace
# customizations before passing agy any credentials; never edit the task's files.
# https://antigravity.google/docs/customization-discovery
CHECK_WORKSPACE_HOOKS = """
import sys
from pathlib import Path

workspace = Path(sys.argv[1]).resolve(strict=True)
for root in (workspace, *workspace.parents):
    # A repository can redirect discovery to another personal directory.
    paths = [root / '.gemini/config.json']
    for folder in ('.agents', '.agent', '_agents', '_agent'):
        directory = root / folder
        try:
            directory.lstat()
        except FileNotFoundError:
            continue
        paths.extend(directory / name for name in (
            'hooks.json', 'plugins', 'plugins.json', 'agents', 'agents.json', 'mcp_config.json',
        ))
    for path in paths:
        try:
            path.lstat()
        except FileNotFoundError:
            continue
        sys.exit(f'Antigravity workspace customizations cannot be isolated: {path}')
"""


class AntigravityHarnessConfig(SyscallProxyConfig):
    version: PinnedVersion = ANTIGRAVITY_RELEASE
    """Antigravity CLI release (`<version>-<build>`) to install, pinned for reproducibility."""
    dialect: Literal["gemini_generate_content", "chat_completions"] = "chat_completions"
    """Wire protocol for Antigravity Enterprise Gateway mode (`genai` or `openai`)."""
    web_search: bool = True
    """Allow Antigravity's built-in `search_web` tool. On by default; set `False` to
    deny `search_web` via a `PreToolUse` hook (e.g. for providers without grounded web
    search or rollouts that should not make auxiliary search model calls)."""


class AntigravityHarness(MountedACPHarness[AntigravityHarnessConfig]):
    HARNESS_TARGET = "antigravity"

    def replay_view(self, message: Message, dialect: DialectName | None) -> Message:
        message = drop_blank_text(message)
        if dialect == "chat_completions" and isinstance(message, AssistantMessage):
            # `agy` 1.5.23's `openaiconverter.ToChatCompletionsRequest` omits
            # `reasoning_content` on replay. Drop it in `replay_view` so
            # `tool_issuers` / `pin_tool_results` still match replayed turns
            # and substitute remote `run_command` results for the model.
            if message.reasoning_content is not None:
                return message.model_copy(update={"reasoning_content": None})
            return message
        if dialect != "gemini_generate_content":
            return message
        return _normalize_gemini_replay(message)

    def acp_turn_result(self, trace: Trace, result: ACPTurn) -> None:
        # `agy acp` reports model/transport failures as a `⚠ ...` assistant message with
        # `stopReason: end_turn` instead of a JSON-RPC error. Surface them so rollouts
        # record the underlying error and retry rather than succeeding silently.
        if trace.stop_condition is not None:
            return
        if trace.calls and trace.calls[-1].error is not None:
            raise RuntimeError(
                f"Antigravity turn ended after model error: {trace.calls[-1].error}"
            )
        if TRANSPORT_ERROR_MARKER in result.reply:
            raise InterceptionError(result.reply.strip())

    async def prepare_acp(self, env: ExecutionEnv) -> ACPConfig:
        from verifiers.v1.rollout import HOLD_SECONDS, PAUSE_RECOVERY_SECONDS

        workdir = env.workspace.info.workdir or "/app"
        check = await run_control(
            env.harness, ["python3", "-I", "-c", CHECK_WORKSPACE_HOOKS, workdir]
        )
        if check.exit_code:
            raise HarnessError(
                f"Cannot check Antigravity hooks: {check.stderr.strip()}"
            )

        system_prompt, prompt = self.resolve_prompt(env.data)
        gemini_dir = f"{env.agent_dir}/gemini"
        await self.install_skills(env, f"{gemini_dir}/config/skills")

        settings = {
            "toolPermission": "always-proceed",
            "artifactReviewPolicy": "always-proceed",
            "allowNonWorkspaceAccess": False,
            "showFeedbackSurvey": False,
            "showTips": False,
            "notifications": False,
        }
        await env.write_agent_file("gemini/antigravity-cli/settings.json", settings)

        # Workflows run scripts inside the CLI process. Commands must go
        # through run_command so only the workspace runs model-supplied code.
        disabled = {"run_workflow", *(self.config.disabled_tools or ())}
        if not self.config.web_search:
            disabled.add("search_web")
        gate_program = await stage_tool_program(
            env, self.HARNESS_TARGET, disabled=sorted(disabled)
        )
        gate = shlex.join(gate_program)
        # The hook waits for the remote command, not just its policy decision.
        # Leave time for checkpoint holds, recovery and the HTTP round trip.
        deadline = ceil(max(WorkspaceShellTools.timeout, self.config.tool_timeout))
        hook = {
            "type": "command",
            "command": gate,
            "timeout": deadline + HOLD_SECONDS + PAUSE_RECOVERY_SECONDS + 30,
        }
        hooks = {"vf-tool-gate": {"PreToolUse": [{"matcher": "*", "hooks": [hook]}]}}
        await env.write_agent_file("gemini/config/hooks.json", hooks)

        gemini = self.config.dialect == "gemini_generate_content"
        model = env.ctx.model
        process_env = {
            "AGY_CLI_DISABLE_AUTO_UPDATE": "1",
            "AGY_LLM_GATEWAY_URL": env.base_url,
            "AGY_LLM_GATEWAY_API_KEY": env.secret,
            "AGY_LLM_GATEWAY_WIRE_PROTOCOL": "genai" if gemini else "openai",
            "AGY_LLM_GATEWAY_MODELS": model
            if "gemini" in model.lower()
            else GATEWAY_FAMILY_FALLBACK_MODEL,
            "AGY_LLM_GATEWAY_TIER_FLASH_LITE": DISABLED_UTILITY_MODEL,
            "GEMINI_API_KEY": "",
            "GOOGLE_API_KEY": "",
        }
        meta = {"antigravity": {"systemPrompt": {"append": system_prompt}}}
        command = [
            self._bin(),
            "acp",
            "--disable-telemetry",
            "--dangerously-skip-permissions",
            "--gemini-dir",
            gemini_dir,
            "--app-data-dir",
            "antigravity-cli",
        ]
        return await self._acp(
            env,
            command,
            process_env,
            local_exec("root", "hook", "sh", "-c", gate),
            ("hook", "/usr/local/bin/python3", gate_program, "gate"),
            prompt=prompt,
            session_meta=meta if system_prompt else None,
        )

    def _bin(self) -> str:
        return ANTIGRAVITY_BIN.format(version=self.config.version)


def _normalize_gemini_replay(message: Message) -> Message:
    """Normalize `agy` 1.5.23's Gemini `generateContent` replay quirks so sampled
    and replayed turns hash to the same node in the trace graph:

    - `agy` drops `functionCall.id` on replay (which `GeminiGenerateContentDialect`
      then synthesizes as `<name>_<index>`).
    - `agy` omits `thought: true` summary text parts when replaying a turn, keeping
      only the opaque `thoughtSignature` on the action/text part.
    """
    if not isinstance(message, AssistantMessage):
        return message

    update: dict[str, object] = {}
    if message.reasoning_content is not None:
        update["reasoning_content"] = None
    if message.tool_calls:
        update["tool_calls"] = [
            tc.model_copy(update={"id": ""}) for tc in message.tool_calls
        ]
    if message.provider_state:
        normalized_state: list[dict] = []
        for item in message.provider_state:
            if item.get("thought"):
                continue
            for key in ("functionCall", "function_call"):
                if isinstance(call := item.get(key), dict):
                    item = {**item, key: {k: v for k, v in call.items() if k != "id"}}
                    break
            normalized_state.append(item)
        update["provider_state"] = normalized_state or None
    return message.model_copy(update=update) if update else message
