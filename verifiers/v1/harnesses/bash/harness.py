import json
import os
from dataclasses import dataclass, field
from typing import Literal

import httpx
from pydantic import AnyHttpUrl, ValidationError

from verifiers.v1.clients import ModelContext
from verifiers.v1.configs.harness import HarnessConfig
from verifiers.v1.configs.runtime import NetworkPolicyConfig
from verifiers.v1.harness import ExecutionEnv, Harness
from verifiers.v1.harnesses.utils.launch import (
    CHAT_PROGRAM_SOURCE,
    CompactionConfig,
    compaction_args,
    launch_chat_program,
)
from verifiers.v1.harnesses.utils.remote import NativeRemoteTools
from verifiers.v1.runtimes import ProgramResult, Runtime
from verifiers.v1.task import TaskData
from verifiers.v1.trace import Trace
from verifiers.v1.types import ToolCall, ToolMessage
from verifiers.v1.utils.network import network_rule_matches

SERPER_URL = "https://google.serper.dev/search"

# Frames the model as a coding agent and names its local tools (a pure-text chat loop gets no
# harness-injected prompt). The edit and search clauses are appended only when enabled.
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


def _format_results(results: list[dict], query: str) -> str:
    """Format Serper organic results as title/URL/snippet blocks."""
    sections = []
    for i, result in enumerate(results, 1):
        title = (result.get("title") or "").strip() or "Untitled"
        lines = [f"Result {i}: {title}"]
        link = (result.get("link") or "").strip()
        if link:
            lines.append(f"URL: {link}")
        snippet = (result.get("snippet") or "").strip()
        if snippet:
            lines.append(f"  - {snippet}")
        sections.append("\n".join(lines))
    if not sections:
        return f"No results returned for query: {query}"
    return "\n\n---\n\n".join(sections)


@dataclass
class _BashRemoteTools(NativeRemoteTools):
    harness: str = "bash"
    serper_key: str = field(default="", repr=False)
    search_block: tuple[str, ...] = ()
    _http: httpx.AsyncClient | None = field(default=None, init=False, repr=False)

    async def aclose(self, *, abandon: bool = False) -> None:
        try:
            await super().aclose(abandon=abandon)
        finally:
            if self._http is not None:
                await self._http.aclose()
                self._http = None

    async def _run_search(self, query: str, num_results: object = 5) -> str:
        """Serper Google web search -> formatted organic results."""
        if not self.serper_key:
            return "Error: no Serper API key (SERPER_API_KEY was not set in the eval environment)"
        try:
            if isinstance(num_results, bool):
                limit = 5
            else:
                limit = max(1, int(num_results))  # type: ignore[arg-type]
        except (TypeError, ValueError):
            limit = 5
        if self._http is None:
            self._http = httpx.AsyncClient(timeout=45)
        try:
            response = await self._http.post(
                SERPER_URL,
                json={"q": query},
                headers={
                    "X-API-KEY": self.serper_key,
                    "Content-Type": "application/json",
                },
            )
            response.raise_for_status()
            organic = response.json().get("organic") or []
            if self.search_block:
                filtered = []
                for result in organic:
                    try:
                        url = AnyHttpUrl(result.get("link", ""))
                    except ValidationError:
                        continue
                    assert url.host is not None and url.port is not None
                    if not any(
                        network_rule_matches(
                            rule,
                            url.scheme,
                            url.host.strip("[]"),
                            url.port,
                            subdomains=True,
                        )
                        for rule in self.search_block
                    ):
                        filtered.append(result)
                organic = filtered
            return _format_results(organic[:limit], query)
        except Exception as e:  # noqa: BLE001 - tool failures are returned to the model
            return f"search failed ({e}). Try again or rephrase the query."

    async def __call__(self, call: ToolCall) -> ToolMessage:
        if call.name != "search" or "search" not in self.native_tools:
            return await super().__call__(call)
        if self._is_disabled(call.name):
            return ToolMessage(
                tool_call_id=call.id,
                name=call.name,
                content=f"error: tool {call.name!r} is disabled",
            )
        try:
            tool_args = json.loads(call.arguments or "{}")
        except json.JSONDecodeError as e:
            content = f"error: invalid JSON in tool arguments ({e}); resend the call with valid JSON"
        else:
            if not isinstance(tool_args, dict):
                content = (
                    f"error: tool arguments must be a JSON object, got "
                    f"{type(tool_args).__name__}; resend as an object"
                )
            else:
                query = tool_args.get("query", "")
                if not isinstance(query, str):
                    content = "error: invalid search arguments (query must be a string)"
                else:
                    content = await self._run_search(
                        query, tool_args.get("num_results", 5)
                    )
        return ToolMessage(tool_call_id=call.id, name=call.name, content=content)


class BashHarnessConfig(HarnessConfig):
    dialect: Literal["chat_completions"] = "chat_completions"
    edit: bool = True
    """Offer the local `edit` tool (single-occurrence string replacement in a file) alongside
    `bash`. On by default; set `--env.agent.harness.edit false` for a bash-only agent."""

    search: bool = False
    """Offer a `search` tool (Google web results via serper.dev). Requires `SERPER_API_KEY` in the
    eval environment; calls run on the evaluator host so neither sandbox receives the key.
    Results matching the workspace runtime's network blocklist are excluded."""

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

    def _resolve_serper_key(self) -> str:
        # Prefer a key set in the harness env (harness config env / forward_env); fall back to the
        # host env only when the key is *absent* (None), not present-but-empty — a rollout setting
        # SERPER_API_KEY="" is deliberately masking the host secret, so honor that and fail loudly.
        serper_key = self.config.resolved_env.get("SERPER_API_KEY")
        if serper_key is None:
            serper_key = os.environ.get("SERPER_API_KEY")
        if not serper_key:
            raise ValueError(
                "bash search=true requires SERPER_API_KEY in the eval environment "
                "(the host env or the harness config's env)"
            )
        return serper_key

    async def remote_tools(self, runtime: Runtime, data: TaskData):
        tools = {"bash"}
        if self.config.edit:
            tools.add("edit")
        serper_key = ""
        search_block: tuple[str, ...] = ()
        if self.config.search:
            serper_key = self._resolve_serper_key()
            tools.add("search")
            if isinstance(runtime.config, NetworkPolicyConfig) and runtime.config.block:
                search_block = tuple(runtime.config.block)
        return _BashRemoteTools(
            runtime=runtime,
            disabled_tools=() if self.config.edit else ("edit",),
            native_tools=frozenset(tools),
            serper_key=serper_key,
            search_block=search_block,
        )

    async def setup(self, runtime: Runtime) -> None:
        env = {**self.config.resolved_env}
        if self.config.search:
            env.pop("SERPER_API_KEY", None)
        await runtime.prepare_uv_script(CHAT_PROGRAM_SOURCE, env)

    async def launch(
        self,
        ctx: ModelContext,
        trace: Trace,
        env: ExecutionEnv,
        endpoint: str,
        secret: str,
        data: TaskData,
    ) -> ProgramResult:
        system_prompt, prompt = self.resolve_prompt(data)
        fragments = [BASH_SYSTEM_PROMPT]
        if self.config.edit:
            fragments.append(EDIT_SYSTEM_PROMPT)
        if self.config.search:
            fragments.append(SEARCH_PROMPT)
        harness_prompt = " ".join(fragments)
        system_prompt = "\n\n".join(p for p in (harness_prompt, system_prompt) if p)
        # Default resume replays the transcript. If there was no task system
        # prompt, that transcript already contains this harness prompt.
        if (
            data.system_prompt is None
            and prompt is not None
            and not isinstance(prompt, str)
            and any(
                message.role == "system" and message.content == harness_prompt
                for message in prompt
            )
        ):
            system_prompt = None
        process_env = {**self.config.resolved_env}
        args = [
            "--bash",
            f"--tool-interception-url={env.gate_url}",
            *compaction_args(self.config.compaction),
        ]
        if self.config.edit:
            args.append("--edit")
        if self.config.search:
            # Keep SERPER_API_KEY out of the harness process env when search=true; the host
            # remote_tools handler uses it directly. Scoped to search=true so an unrelated key
            # explicitly forwarded for the agent's own use is left untouched.
            process_env.pop("SERPER_API_KEY", None)
            args.append("--search")
        return await launch_chat_program(
            CHAT_PROGRAM_SOURCE,
            self.config,
            ctx,
            trace,
            env.harness,
            endpoint,
            secret,
            env.mcp,
            system_prompt,
            prompt,
            extra_args=args,
            env=process_env,
            activate=False,
        )
