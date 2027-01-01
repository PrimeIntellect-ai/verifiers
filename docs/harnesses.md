# Harnesses

verifiers ships with a range of harnesses out of the box, including Claude Code, Codex, Pi, Prime-Agent, the tool-enabled `bash` harness, the CDP-driven `browser-use` harness, and the minimal `null` harness (which has no built-in shell tools of its own, though it can still call task MCP tools). Most third-party CLI harnesses must run inside a container runtime, and individual harnesses vary in which optional features they support (such as MCP tools, follow-up messages, image input, and skills).

## Antigravity web search on OpenRouter

Antigravity allows `search_web` by default, but its Chat Completions request only sends a prompt. When evaluating through OpenRouter, opt into [server-side web search](https://openrouter.ai/docs/guides/features/server-tools/web-search) on that request alone:

```toml
[env.agent.harness]
id = "antigravity"
openrouter_search_engine = "native"
```

On Gemini, `native` requests Google Search and `auto` normally uses Exa. OpenRouter can fall back to another engine on spend-limited keys. The model decides whether to search, and searches cost extra. Check `usage.server_tool_use_details.web_search_requests` in the provider response to see how many searches ran.

Omit `openrouter_search_engine` to leave requests unchanged. Set `web_search = false` to disable Antigravity's tool entirely. Restricted network policies block provider-side search.

## Bash harness

The built-in `bash` harness provides shell execution and file-editing tools, and supports task MCP servers, multi-turn conversation resume, and tool interception (though not harness skills). Because it runs an in-house loop rather than installing an external CLI, it can run either on `subprocess` for trusted local work or inside a container.

Context compaction is enabled by default: when the model provider reports a context window size, `bash` automatically summarizes older context once roughly 16,000 tokens remain. You can set a fixed token threshold in your config, or set `compaction = "None"` to disable compaction altogether:

```toml
[env.agent.harness]
id = "bash"
compaction = { summarize_at_tokens = 100000 }
```

Web search is disabled by default; setting `search = true` enables it and requires `SERPER_API_KEY` on the evaluator host.

## Persistent reasoning with Astra

For GPT-6.3 Astra, set `--sampling.reasoning-effort persistent` with a harness that uses the Responses API, such as Codex. To use OpenAI directly, set `OPENAI_API_KEY` and add these settings to your run config:

```toml
model = "gpt-6.3-astra"

[client]
base_url = "https://api.openai.com/v1"
api_key_var = "OPENAI_API_KEY"

[sampling]
reasoning_effort = "persistent"

[env.agent.harness]
id = "codex"
```

Verifiers requests [persistent reasoning](https://developers.openai.com/api/docs/guides/persistent-reasoning) with a hosted clock and a 24-hour deadline instead of a fixed effort. Tool calls count toward that deadline. Your rollout timeout and token limits still apply, and longer runs can cost more.

## Codex web search

Codex defaults to `web_search = "cached"`. Set `web_search = "live"` in `[env.agent.harness]` for live results, or `"disabled"` if your provider doesn't support search.

Codex chooses the search API by model. Some models use the hosted Responses `web_search` tool. Responses Lite models use a separate `POST /alpha/search` under the same provider base URL, with the same credentials. Verifiers disables this standalone route for training and for rollouts with network restrictions because the route can open URLs outside the allowed domains.

## A minimal harness implementation

If you want to integrate a custom agent loop or another third-party CLI harness, subclass `Harness` and `HarnessConfig`:

```python
from verifiers.v1.clients import ModelContext
from verifiers.v1.configs.harness import HarnessConfig
from verifiers.v1.harness import Harness
from verifiers.v1.runtimes import (
    ProgramResult,
    Runtime,
)
from verifiers.v1.task import TaskData
from verifiers.v1.trace import Trace


class MyHarnessConfig(HarnessConfig):
    # Users can override these settings in CLI flags or TOML.
    version: str = "0.0.1"


class MyHarness(Harness[MyHarnessConfig]):
    # Pass the task's system prompt as a system message.
    APPENDS_SYSTEM_PROMPT = True

    async def setup(self, runtime: Runtime) -> None:
        # Replace this with the program's installation command.
        await runtime.run(["sh", "-c", "echo installing..."], {})

    async def launch(
        self,
        ctx: ModelContext,
        trace: Trace,
        runtime: Runtime,
        endpoint: str,
        secret: str,
        mcp_urls: dict[str, str],
        data: TaskData,
    ) -> ProgramResult:
        system, prompt = self.resolve_text_prompt(data)

        # Route model calls through verifiers so they are recorded.
        env = {
            **self.config.resolved_env,
            "HARNESS_BASE_URL": endpoint,
            "HARNESS_API_KEY": secret,
            "HARNESS_BASE_MODEL": ctx.model,
            "HARNESS_SYSTEM_PROMPT": system or "",
        }
        return await runtime.run(["<HARNESS_BINARY>", str(prompt or "")], env)
```

Replace the placeholder installation command, binary, and environment variable names with the ones your program expects. Every model call must be routed through the interception server at `endpoint` (authenticated with `secret`) so verifiers can record the conversation and build the `Trace` from the returned `ProgramResult`. Merging `self.config.resolved_env` into the process environment ensures any variables configured via `env` and `forward_env` are passed through. When a task sets `agent_user`, `setup` runs as that user too, so install the harness into a writable path and leave system package installation to the container image or task `setup`.

Class-level capability flags declare which optional features your harness implements:

- `APPENDS_SYSTEM_PROMPT`: passes `TaskData.system_prompt` as a separate system message; when `False`, `resolve_prompt` prepends it to the first user message instead.
- `SUPPORTS_MCP`: indicates that `launch` wires `mcp_urls` into the program.
- `SUPPORTS_RESUME`: indicates that a multi-turn exchange can restart from the conversation so far (programs with native session state should override `resume` or `session` instead). Note that live mid-turn steering requires a `HarnessSession` that implements `steer`; conversation resume support alone is not enough (see [message delivery](agent.md#messages-during-an-active-turn)).
- `SUPPORTS_MEMORY_RESTORE`: indicates that a box restored from a memory snapshot continues the harness (`agent.checkpoint`). The program must run as a job of the box that the host only waits for (`runtime.run(..., program=current_program.get())`), keep no connection to the host open, and reach the host only through the endpoint it was given: the box's relay follows a restored box to its new interception server.
- `SUPPORTS_SKILLS`: indicates that the harness calls `install_skills` to copy configured skills into the directory where the program discovers them.
- `SUPPORTS_TOOL_INTERCEPTION`: indicates that the harness checks tool calls against the rollout's tool gate (`tool_interception_url`) before executing them.

Every MCP server Verifiers starts requires its own bearer credential, including local servers. Call `headers = self.config.resolve_mcp_headers(mcp_urls)` before converting the URLs to strings or JSON. Give each client its URL and `headers.get(name, {})`. For external URLs, the resolver uses only the headers configured in `mcp_header_env`.

If you launch a Verifiers tool server manually with `ServerBase.run()`, set `TOOL_SERVICE_MCP_SECRET` to a fresh random value and send it as a bearer token on MCP requests.

For programs that speak the Agent Client Protocol (ACP), you can subclass `vf.ACPHarness` in [`acp/__init__.py`](../verifiers/v1/acp/__init__.py). If a harness deterministically reformats earlier messages when re-sending conversation history (for example, dropping whitespace-only text blocks), override `replay_view(message, dialect)` so replayed turns match the existing trace branch rather than forking the message graph. If your harness writes files or session state outside the temporary runtime (or runs inside an environment-owned runtime), override `cleanup(trace, runtime)` to remove per-rollout state after scoring completes; `cleanup` runs before the runtime is released and should be idempotent.
