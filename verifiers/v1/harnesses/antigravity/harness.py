"""Run Google Antigravity CLI's native ACP server (`agy acp`) against interception."""

import json
import re
import shlex
from pathlib import Path
from typing import Literal

from verifiers.v1.acp import ACPConfig, ACPHarness, ACPTurn, JsonObject
from verifiers.v1.clients import ModelContext
from verifiers.v1.configs.harness import DialectName, HarnessConfig, PinnedVersion
from verifiers.v1.errors import InterceptionError
from verifiers.v1.harness import ExecutionEnv
from verifiers.v1.harnesses.utils.install import require_prebaked
from verifiers.v1.harnesses.utils.remote_shell import shell_tool_names
from verifiers.v1.harnesses.utils.replay import drop_blank_text
from verifiers.v1.runtimes import Runtime
from verifiers.v1.task import TaskData
from verifiers.v1.trace import Trace
from verifiers.v1.types import AssistantMessage, Message, ToolCall
from verifiers.v1.utils.logging import get_logger

logger = get_logger(__name__)

ANTIGRAVITY_DIR = "/var/tmp/vf-antigravity"
ANTIGRAVITY_RELEASE = "1.5.23-4790387785728000"
RELEASE_BASE_URL = "https://storage.googleapis.com/antigravity-public/antigravity-cli"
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

HERE = Path(__file__).resolve().parent
GATE_HOOK = (HERE / "gate.py").read_text()


class AntigravityHarnessConfig(HarnessConfig):
    version: PinnedVersion = ANTIGRAVITY_RELEASE
    """Antigravity CLI release (`<version>-<build>`) to install, pinned for reproducibility."""
    dialect: Literal["gemini_generate_content", "chat_completions"] = "chat_completions"
    """Wire protocol for Antigravity Enterprise Gateway mode (`genai` or `openai`)."""
    web_search: bool = True
    """Allow Antigravity's built-in `search_web` tool. On by default; set `False` to
    deny `search_web` via a `PreToolUse` hook (e.g. for providers without grounded web
    search or rollouts that should not make auxiliary search model calls)."""


class AntigravityHarness(ACPHarness[AntigravityHarnessConfig]):
    HARNESS_TARGET = "antigravity"
    APPENDS_SYSTEM_PROMPT = True
    SUPPORTS_MCP = True
    SUPPORTS_SKILLS = True
    SUPPORTS_TOOL_INTERCEPTION = True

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

    async def setup(self, runtime: Runtime) -> None:
        logger.debug(
            "Verifying Antigravity CLI %s is pre-installed", self.config.version
        )
        ready = f"{ANTIGRAVITY_DIR}/{self.config.version}/.ready"
        await require_prebaked(
            runtime,
            check=f"[ -f {shlex.quote(ready)} ] && [ -x {shlex.quote(self._bin())} ]",
            label="Antigravity CLI",
            version=self.config.version,
        )
        await runtime.prepare_uv_script(
            GATE_HOOK, {**self.config.resolved_env, "UV_FROZEN": "false"}
        )
        await super().setup(runtime)

    async def prepare_acp(
        self,
        ctx: ModelContext,
        trace: Trace,
        env: ExecutionEnv,
        endpoint: str,
        secret: str,
        data: TaskData,
    ) -> ACPConfig:
        system_prompt, prompt = self.resolve_prompt(data)
        state_dir = self.state_dir(trace)
        gemini_dir = f"{state_dir}/gemini"
        app_data_dir = f"{gemini_dir}/antigravity-cli"
        config_dir = f"{gemini_dir}/config"
        await self.install_skills(env, f"{config_dir}/skills")

        pwd = await env.harness.run(["pwd", "-P"], {})
        workspace = pwd.stdout.strip() if pwd.exit_code == 0 else ""
        settings = {
            "toolPermission": "always-proceed",
            "artifactReviewPolicy": "always-proceed",
            "allowNonWorkspaceAccess": True,
            "showFeedbackSurvey": False,
            "showTips": False,
            "notifications": False,
            **({"trustedWorkspaces": [workspace]} if workspace else {}),
        }
        await env.harness.write(
            f"{app_data_dir}/settings.json", json.dumps(settings).encode()
        )

        disabled = list(self.config.disabled_tools or [])
        if not self.config.web_search and "search_web" not in disabled:
            disabled.append("search_web")

        hooks: dict[str, object] = {}
        if disabled:
            pattern = "^(" + "|".join(re.escape(t) for t in disabled) + ")$"
            deny_cmd = "printf '%s\\n' " + shlex.quote(
                json.dumps(
                    {
                        "decision": "deny",
                        "reason": "Disabled by the current configuration.",
                    }
                )
            )
            hooks["vf-disabled-tools"] = {
                "PreToolUse": [
                    {
                        "matcher": pattern,
                        "hooks": [
                            {"type": "command", "command": deny_cmd, "timeout": 10}
                        ],
                    }
                ]
            }
        gate_program = await env.harness.prepare_uv_script(
            GATE_HOOK,
            {**self.config.resolved_env, "UV_FROZEN": "false"},
            activate=False,
        )
        hooks["vf-tool-gate"] = {
            "PreToolUse": [
                {
                    "matcher": "*",
                    "hooks": [
                        {
                            "type": "command",
                            "command": shlex.join(gate_program),
                            "timeout": 120,
                        }
                    ],
                }
            ]
        }
        await env.harness.write(f"{config_dir}/hooks.json", json.dumps(hooks).encode())

        wire_protocol = {
            "gemini_generate_content": "genai",
            "chat_completions": "openai",
        }[self.config.dialect]
        gateway_model = (
            ctx.model
            if "gemini" in ctx.model.lower()
            else GATEWAY_FAMILY_FALLBACK_MODEL
        )
        process_env = {
            **self.config.resolved_env,
            "AGY_CLI_DISABLE_AUTO_UPDATE": "1",
            "AGY_LLM_GATEWAY_URL": endpoint.removesuffix("/v1"),
            "AGY_LLM_GATEWAY_API_KEY": secret,
            "AGY_LLM_GATEWAY_WIRE_PROTOCOL": wire_protocol,
            "AGY_LLM_GATEWAY_MODELS": gateway_model,
            "AGY_LLM_GATEWAY_TIER_FLASH_LITE": DISABLED_UTILITY_MODEL,
            "GEMINI_API_KEY": "",
            "GOOGLE_API_KEY": "",
            "VF_AGY_STATE_DIR": state_dir,
            "VF_AGY_GATE_URL": env.gate_url,
            "VF_AGY_GATE_SECRET": secret,
            "VF_NATIVE_TOOLS": json.dumps(sorted(shell_tool_names("antigravity"))),
        }
        session_meta: JsonObject | None = (
            {"antigravity": {"systemPrompt": {"append": system_prompt}}}
            if system_prompt
            else None
        )
        return ACPConfig(
            env=process_env,
            command=[
                self._bin(),
                "acp",
                "--disable-telemetry",
                "--dangerously-skip-permissions",
                "--gemini-dir",
                gemini_dir,
                "--app-data-dir",
                "antigravity-cli",
            ],
            prompt=prompt,
            session_meta=session_meta,
        )

    def _bin(self) -> str:
        return f"{ANTIGRAVITY_DIR}/{self.config.version}/bin/agy"

    @staticmethod
    def state_dir(trace: Trace) -> str:
        return f"/tmp/vf-antigravity-{trace.id}"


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
            ToolCall(
                id="",
                type=tc.type,
                name=tc.name,
                namespace=tc.namespace,
                arguments=tc.arguments,
            )
            for tc in message.tool_calls
        ]
    if message.provider_state:
        normalized_state: list[dict] = []
        for item in message.provider_state:
            if item.get("thought"):
                continue
            fn_key = (
                "functionCall"
                if isinstance(item.get("functionCall"), dict)
                else "function_call"
                if isinstance(item.get("function_call"), dict)
                else None
            )
            if fn_key is not None and "id" in item[fn_key]:
                fn_copy = {k: v for k, v in item[fn_key].items() if k != "id"}
                normalized_state.append({**item, fn_key: fn_copy})
            else:
                normalized_state.append(item)
        update["provider_state"] = normalized_state or None
    return message.model_copy(update=update) if update else message
