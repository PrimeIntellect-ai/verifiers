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
from verifiers.v1.harnesses.utils.install import ensure_installed, remove_dir
from verifiers.v1.harnesses.utils.replay import drop_blank_text
from verifiers.v1.runtimes import Runtime
from verifiers.v1.task import TaskData
from verifiers.v1.trace import Trace
from verifiers.v1.types import AssistantMessage, Message, ToolCall, ToolMessage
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

INSTALL = r"""
set -e
prefix="$AGENT_AGY_DIR/$AGENT_AGY_RELEASE"
rm -f "$prefix/.ready"
if [ ! -x "$prefix/bin/agy" ]; then
    case "$(uname -s)" in
        Darwin) os=darwin ;;
        Linux) os=linux ;;
        *) echo "unsupported antigravity platform: $(uname -s)" >&2; exit 1 ;;
    esac
    case "$(uname -m)" in
        x86_64|amd64) arch=amd64 ;;
        arm64|aarch64) arch=arm64 ;;
        *) echo "unsupported antigravity arch: $(uname -m)" >&2; exit 1 ;;
    esac
    musl=
    if [ "$os" = linux ]; then
        if [ -f /lib/libc.musl-x86_64.so.1 ] || [ -f /lib/libc.musl-aarch64.so.1 ] || ldd /bin/ls 2>&1 | grep -q musl; then
            musl=_musl
        fi
    fi
    case "${os}_${arch}${musl}" in
        linux_amd64)
            relpath="linux-x64/cli_linux_x64.tar.gz"
            sha="cc4e39f1b45ea810ffebb0616d0d411202462429078fc95bd70ca944f6d9845c55b07c2a768107b19460aa8b7cdd83ec6894d050d43eba56dcee36414ca88397"
            ;;
        linux_arm64)
            relpath="linux-arm/cli_linux_arm64.tar.gz"
            sha="88cae256113f33260a6bff218c23e69724f07d2e62a50637b0195b5082abd73e7d2189fde58ed7ee8d6014b1720e71feab529f9a3579ddc26834c3c9eeeaa4e3"
            ;;
        linux_amd64_musl)
            relpath="linux-x64-musl/cli_linux_x64_musl.tar.gz"
            sha="3961d85550a72b5f4a38b095fdcb13fd6ca3a407e2e7bed3b7096be8c32d545a751af2f729f990db9eb5b57946c67b7496f33596759b7d26ef4d158c10abeeb0"
            ;;
        linux_arm64_musl)
            relpath="linux-arm-musl/cli_linux_arm64_musl.tar.gz"
            sha="9445fbd6c82a7a8f3e3caaae802ce70f85aa297475fcacbc7133f904ec44fd3ff53a9309bb1dd1db0aa9361e0b751968d646269e59da6b97a23c83db0f0c1925"
            ;;
        darwin_amd64)
            relpath="darwin-x64/cli_mac_x64.tar.gz"
            sha="ad6fe054c3a8023e2d6faed5bc40b493a86173bfe5ea8e93fcfd4c64c620da8201dd2acef128ef49f11379080852d16188d6d587a0a8ce37f0d39b4de4b64dcf"
            ;;
        darwin_arm64)
            relpath="darwin-arm/cli_mac_arm64.tar.gz"
            sha="cb909cb8f3d72d2681b7f024fb7d95b58ef7fdffbca8f762bb839685b3f17ad537c15b4633aa3fb33fbd41f3414f59e14d7d637582a9186e817d901cf0e1ff90"
            ;;
        *) echo "unsupported antigravity platform: ${os}_${arch}${musl}" >&2; exit 1 ;;
    esac
    command -v curl >/dev/null || { apt-get update -qq && apt-get install -y -qq curl ca-certificates >/dev/null; } || apk add --no-cache curl ca-certificates >/dev/null
    url="$AGENT_AGY_RELEASE_BASE/$AGENT_AGY_RELEASE/$relpath"
    download_dir="$(mktemp -d "$AGENT_AGY_DIR/install.XXXXXX")"
    trap 'rm -rf "$download_dir"' EXIT
    curl -fsSL --retry 5 --retry-all-errors "$url" -o "$download_dir/agy.tar.gz"
    if [ "$AGENT_AGY_RELEASE" = "$AGENT_AGY_DEFAULT_RELEASE" ]; then
        printf '%s  %s\n' "$sha" "agy.tar.gz" > "$download_dir/SHA512SUMS"
        if command -v sha512sum >/dev/null; then
            (cd "$download_dir" && sha512sum -c SHA512SUMS >/dev/null)
        else
            (cd "$download_dir" && shasum -a 512 -c SHA512SUMS >/dev/null)
        fi
    fi
    mkdir -p "$download_dir/bin"
    tar -xzf "$download_dir/agy.tar.gz" -C "$download_dir/bin" antigravity
    mv "$download_dir/bin/antigravity" "$download_dir/bin/agy"
    chmod +x "$download_dir/bin/agy"
    mkdir -p "$prefix"
    mv "$download_dir/bin" "$prefix/bin"
fi
touch "$prefix/.ready"
"""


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
    APPENDS_SYSTEM_PROMPT = True
    SUPPORTS_MCP = True
    SUPPORTS_SKILLS = True
    SUPPORTS_TOOL_INTERCEPTION = True

    def replay_view(self, message: Message, dialect: DialectName | None) -> Message:
        message = drop_blank_text(message)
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
        logger.debug("Ensuring Antigravity CLI %s is installed", self.config.version)
        ready = f"{ANTIGRAVITY_DIR}/{self.config.version}/.ready"
        await ensure_installed(
            runtime,
            directory=ANTIGRAVITY_DIR,
            ready=f"[ -f {ready} ] && [ -x {self._bin()} ]",
            install=INSTALL,
            env={
                **self.config.resolved_env,
                "AGENT_AGY_DIR": ANTIGRAVITY_DIR,
                "AGENT_AGY_RELEASE": self.config.version,
                "AGENT_AGY_DEFAULT_RELEASE": ANTIGRAVITY_RELEASE,
                "AGENT_AGY_RELEASE_BASE": RELEASE_BASE_URL,
            },
            label="Antigravity CLI",
        )
        await runtime.prepare_uv_script(
            GATE_HOOK, {**self.config.resolved_env, "UV_FROZEN": "false"}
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
        system_prompt, prompt = self.resolve_prompt(data)
        state_dir = self.state_dir(trace)
        gemini_dir = f"{state_dir}/gemini"
        app_data_dir = f"{gemini_dir}/antigravity-cli"
        config_dir = f"{gemini_dir}/config"
        await self.install_skills(runtime, f"{config_dir}/skills")

        pwd = await runtime.run(["pwd", "-P"], {})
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
        await runtime.write(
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
        await runtime.write(f"{config_dir}/hooks.json", json.dumps(hooks).encode())

        wire_protocol = {
            "gemini_generate_content": "genai",
            "chat_completions": "openai",
        }[self.config.dialect]
        gateway_model = (
            ctx.model
            if "gemini" in ctx.model.lower()
            else GATEWAY_FAMILY_FALLBACK_MODEL
        )
        env = {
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
        }
        session_meta: JsonObject | None = (
            {"antigravity": {"systemPrompt": {"append": system_prompt}}}
            if system_prompt
            else None
        )
        return ACPConfig(
            env=env,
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

    async def gate_tools(
        self, config: ACPConfig, runtime: Runtime, url: str, secret: str
    ) -> None:
        state_dir = config.env["VF_AGY_STATE_DIR"]
        gemini_dir = f"{state_dir}/gemini"
        hooks_path = f"{gemini_dir}/config/hooks.json"
        gate_program = await runtime.prepare_uv_script(
            GATE_HOOK,
            {**self.config.resolved_env, "UV_FROZEN": "false"},
            activate=False,
        )
        config.env["VF_AGY_GATE_URL"] = url
        config.env["VF_AGY_GATE_SECRET"] = secret
        existing = await runtime.read(hooks_path)
        hooks = json.loads(existing.decode()) if existing else {}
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
        await runtime.write(hooks_path, json.dumps(hooks).encode())

    async def cleanup(self, trace: Trace, runtime: Runtime) -> None:
        await remove_dir(runtime, self.state_dir(trace), "Antigravity state")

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
    if isinstance(message, ToolMessage):
        return (
            message.model_copy(update={"tool_call_id": ""})
            if message.tool_call_id
            else message
        )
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
