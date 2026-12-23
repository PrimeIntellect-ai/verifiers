import json
import os
from typing import Literal

from verifiers.v1.clients import ModelContext
from verifiers.v1.configs.harness import HarnessConfig
from verifiers.v1.configs.runtime import NetworkPolicyConfig
from verifiers.v1.harness import Harness
from verifiers.v1.harnesses.utils.launch import (
    CHAT_PROGRAM_SOURCE,
    CompactionConfig,
    compaction_args,
    launch_chat_program,
)
from verifiers.v1.runtimes import ProgramResult, Runtime
from verifiers.v1.task import TaskData
from verifiers.v1.trace import Trace

# Frames the model as a coding agent and names its local tools (a pure-text chat loop gets no
# harness-injected prompt). The edit clause is appended only when the `edit` tool is enabled.
BASH_SYSTEM_PROMPT = (
    "You are a coding agent. You have access to a bash tool for running shell commands."
)
EDIT_SYSTEM_PROMPT = (
    "You also have an edit tool for single-occurrence string replacement in a file."
)
# Appended when search is enabled, so the model knows the extra tool exists.
SEARCH_PROMPT = (
    "You also have a search tool that returns Google results (title, URL, snippet) for a query; "
    "use it to research, and use bash (e.g. curl) to read result pages in full when needed."
)
OFFLINE_SEARCH_PROMPT = (
    "You also have a search tool backed by an offline web snapshot (title, URL, snippet) for a query; "
    "live internet access is disabled, so refine your queries if a result is missing."
)


class BashHarnessConfig(HarnessConfig):
    dialect: Literal["chat_completions"] = "chat_completions"
    edit: bool = True
    """Offer the local `edit` tool (single-occurrence string replacement in a file) alongside
    `bash`. On by default; set `--env.agent.harness.edit false` for a bash-only agent."""

    search: bool = False
    """Offer a `search` tool. With `search_backend="live"` (default), uses Google web results via
    serper.dev (`SERPER_API_KEY` required). With `search_backend="offline"`, queries an offline-web
    HTTP daemon (`offline_search_url` or `OFFLINE_WEB_URL`) with no live internet dependency."""

    search_backend: Literal["live", "offline"] = "live"
    """Which backend serves the `search` tool when `search=True`: `"live"` (Serper) or
    `"offline"` (offline-web daemon)."""

    offline_search_url: str | None = None
    """HTTP base URL of the offline-web daemon when `search_backend="offline"` (falls back to
    `OFFLINE_WEB_URL` in the harness or host environment)."""

    compaction: CompactionConfig | None = CompactionConfig()
    """Context compaction. Auto-compaction by default; set `summarize_at_tokens`
    for a fixed threshold, and `null` (`"None"` in TOML) to disable it."""


class BashHarness(Harness[BashHarnessConfig]):
    APPENDS_SYSTEM_PROMPT = True
    SUPPORTS_MCP = True
    SUPPORTS_RESUME = True
    SUPPORTS_MEMORY_RESTORE = True
    SUPPORTS_TOOL_INTERCEPTION = True
    NEEDS_CONTAINER = False

    async def setup(self, runtime: Runtime) -> None:
        await runtime.prepare_uv_script(CHAT_PROGRAM_SOURCE, self.config.resolved_env)

    def _launch_system_prompt(self, system: str | None) -> str:
        fragments = [BASH_SYSTEM_PROMPT]
        if self.config.edit:
            fragments.append(EDIT_SYSTEM_PROMPT)
        if self.config.search:
            fragments.append(
                OFFLINE_SEARCH_PROMPT
                if self.config.search_backend == "offline"
                else SEARCH_PROMPT
            )
        return "\n\n".join(p for p in (" ".join(fragments), system) if p)

    async def launch(
        self,
        ctx: ModelContext,
        trace: Trace,
        runtime: Runtime,
        endpoint: str,
        secret: str,
        mcp_urls: dict[str, str],
        data: TaskData,
        tool_interception_url: str | None = None,
    ) -> ProgramResult:
        system_prompt, prompt = self.resolve_prompt(data)
        system_prompt = self._launch_system_prompt(system_prompt)
        env: dict[str, str] = {**self.config.resolved_env}
        args = ["--bash"]
        if tool_interception_url:
            args.append(f"--tool-interception-url={tool_interception_url}")
        args += compaction_args(self.config.compaction)
        if self.config.edit:
            args.append("--edit")
        if self.config.search:
            if self.config.search_backend == "offline":
                # Keep SERPER_API_KEY and OFFLINE_WEB_URL out of the program env in
                # offline mode so model shell commands cannot inspect a forwarded key
                # or discover and call the offline-web daemon directly (bypassing
                # --search-block).
                env.pop("SERPER_API_KEY", None)
                env_offline_url = env.pop("OFFLINE_WEB_URL", None)
                offline_url = self.config.offline_search_url
                if not offline_url:
                    offline_url = (
                        env_offline_url
                        if env_offline_url is not None
                        else os.environ.get("OFFLINE_WEB_URL")
                    )
                if not offline_url:
                    raise ValueError(
                        "bash search=true with search_backend='offline' requires "
                        "offline_search_url or OFFLINE_WEB_URL in the environment"
                    )
                args += [
                    "--search",
                    "--search-backend=offline",
                    f"--offline-search-url={runtime.host_url(offline_url.rstrip('/'))}",
                ]
            else:
                # Resolve the key and keep it OUT of the program env: it's handed to the program over
                # argv (--serper-key), so popping it here stops the agent's `bash` subprocesses from
                # inheriting it via $SERPER_API_KEY / /proc/self/environ. Prefer a key set in the harness
                # env (harness config env / forward_env); fall back to the host env only when the key is
                # *absent* (None), not present-but-empty — a rollout setting SERPER_API_KEY="" is
                # deliberately masking the host secret, so honor that (the check below then fails loudly
                # rather than leaking the host key). The pop is scoped to search=true, so an unrelated
                # key forwarded for the agent's own bash-side use is left untouched.
                serper_key = env.pop("SERPER_API_KEY", None)
                if serper_key is None:
                    serper_key = os.environ.get("SERPER_API_KEY")
                if not serper_key:
                    raise ValueError(
                        "bash search=true requires SERPER_API_KEY in the eval environment "
                        "(the host env or the harness config's env)"
                    )
                args += ["--search", f"--serper-key={serper_key}"]
            if isinstance(runtime.config, NetworkPolicyConfig) and runtime.config.block:
                search_block = (
                    [r for r in runtime.config.block if r != "*"]
                    if self.config.search_backend == "offline"
                    else runtime.config.block
                )
                if search_block:
                    args.append(f"--search-block={json.dumps(search_block)}")
        return await launch_chat_program(
            CHAT_PROGRAM_SOURCE,
            self.config,
            ctx,
            trace,
            runtime,
            endpoint,
            secret,
            mcp_urls,
            system_prompt,
            prompt,
            extra_args=args,
            env=env,
            activate=False,
        )
