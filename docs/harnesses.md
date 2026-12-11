# Harnesses

verifiers ships with a range of harnesses out of the box, including Claude Code, Codex, Pi, Prime-Agent, the tool-enabled `bash` harness, the CDP-driven `browser-use` harness, and the minimal `null` harness (which has no built-in shell tools of its own, though it can still call task MCP tools). Most third-party CLI harnesses must run inside a container runtime, and individual harnesses vary in which optional features they support (such as MCP tools, follow-up messages, image input, and skills).

## Bash harness

The built-in `bash` harness provides shell execution and file-editing tools, task MCP support, multi-turn conversation resume, and tool interception (though not harness skills). On Docker and Prime, its model loop and Bash/edit execution run in separate sandboxes; it can also run on `subprocess` for trusted local work.

Context compaction is enabled by default: when the model provider reports a context window size, `bash` automatically summarizes older context once roughly 16,000 tokens remain. You can set a fixed token threshold in your config, or set `compaction = "None"` to disable compaction altogether:

```toml
[env.agent.harness]
id = "bash"
compaction = { summarize_at_tokens = 100000 }
```

Web search is disabled by default; setting `search = true` enables it and requires `SERPER_API_KEY` on the evaluator host.

## Split execution

The harness runs the model loop in its own sandbox. Claude Code, Pi, OpenCode, Kimi Code, DeepSeek, OpenClaw, Hermes Agent, and Antigravity run their native file, search, patch, and media tools against a mounted workspace (FUSE on Prime, a shared volume on Docker). They send shell and background-job calls to `WorkspaceShellTools` in the workspace sandbox.

Bash, Stirrup, Mini-SWE-Agent, and Browser Use execute commands in the workspace over `/tool` without a filesystem mount. Bash also routes `edit` through `/tool`. Stirrup checks output files in the workspace over `/execution` and stages skills in both sandboxes. Codex uses its native exec-server in the workspace, RLM its execution worker, and Prime Agent its remote kernel over `/execution`. `null` runs a tool-less model loop.

On Prime, `HarnessSessionServer` runs inside the harness VM and reaches the co-located workspace VM's `sandboxd` directly over the rollout's private LAN on port `49983` (`AsyncSandboxClient(direct_lan=True)` with pooled HTTP/2 `h2c` streams), keeping shell tools, worker streams, and FUSE operations off both the evaluator tunnel and the public sandbox gateway.

For mounted workspaces, the Prime filesystem worker holds open files across renames and replacements. Without Python 3 in the workspace, the shell fallback reopens files and returns `ESTALE` if it detects a replacement. The mount uses direct I/O, so run programs that require shared `mmap` in the workspace through the shell tool.

Prime starts workspace commands through `/bin/bash`. When building a worker image from stock Alpine, include Bash (`RUN apk add --no-cache bash`). For Codex, RLM, and Prime Agent, the evaluator stages their prebuilt workers under `/var/tmp/agent-tools` without installing packages inside the workspace. The setup user needs write access there and the task user needs execute access. The worker can keep outbound network access disabled.

Request interceptors check calls before execution without changing the transport. A native gate can return a replacement tool result; where a tool has no such gate, a blocked call ends the rollout before delivery. Codex Code Mode is rejected when request interception is active because its nested `write_stdin` calls have no upstream gate. OpenCode and OpenClaw expose direct tools instead of Code Mode. RLM's framed connection always checks its execution gate and preserves nano-rlm's capability-checked, cell-scoped supervisor callbacks. Its native listener is reachable only over loopback inside the workspace and keeps detached jobs alive for grading after the session closes. Prime Agent workers block supervisor callbacks.

The default coding tools, skills, composed services, and separate MCP servers are supported. Harbor task-local MCP servers run in the workspace and use the execution relay to reach the harness. Adapters reject optional tools they cannot isolate, including agent delegation, provider integrations, and interactive questions; an unsupported tool never falls back to running in the harness sandbox.

## A minimal harness implementation

If you want to integrate a custom agent loop or another third-party CLI harness, subclass `Harness` and `HarnessConfig`:

```python
from verifiers.v1.clients import ModelContext
from verifiers.v1.configs.harness import HarnessConfig
from verifiers.v1.harness import ExecutionEnv, Harness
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
        env: ExecutionEnv,
        endpoint: str,
        secret: str,
        data: TaskData,
    ) -> ProgramResult:
        system, prompt = self.resolve_text_prompt(data)

        # Route model calls through verifiers so they are recorded.
        process_env = {
            **self.config.resolved_env,
            "HARNESS_BASE_URL": endpoint,
            "HARNESS_API_KEY": secret,
            "HARNESS_BASE_MODEL": ctx.model,
            "HARNESS_SYSTEM_PROMPT": system or "",
        }
        return await env.harness.run(
            ["<HARNESS_BINARY>", str(prompt or "")], process_env
        )
```

Replace the placeholder installation command, binary, and environment variable names with the ones your program expects. Every model call must be routed through the interception server at `endpoint` (authenticated with `secret`) so verifiers can record the conversation and build the `Trace` from the returned `ProgramResult`. Merging `self.config.resolved_env` into the process environment ensures any variables configured via `env` and `forward_env` are passed through. The harness runs in its own sandbox (as root); `agent_user` applies only to commands in the workspace sandbox.

Class-level capability flags declare which optional features your harness implements:

- `APPENDS_SYSTEM_PROMPT`: passes `TaskData.system_prompt` as a separate system message; when `False`, `resolve_prompt` prepends it to the first user message instead.
- `SUPPORTS_MCP`: indicates that `launch` wires `env.mcp` (`Mapping[str, MCPEndpoint]`) into the program.
- `SUPPORTS_RESUME`: indicates that a multi-turn exchange can restart from the conversation so far (programs with native session state should override `resume` or `session` instead). Note that live mid-turn steering requires a `HarnessSession` that implements `steer`; conversation resume support alone is not enough (see [message delivery](agent.md#messages-during-an-active-turn)).
- `SUPPORTS_MEMORY_RESTORE`: indicates that a box restored from a memory snapshot continues the harness (`agent.checkpoint`). The program must run as a job of the box that the host only waits for (`runtime.run(..., program=current_program.get())`), keep no connection to the host open, and reach the host only through the endpoint it was given: the box's relay follows a restored box to its new interception server.
- `SUPPORTS_SKILLS`: indicates that the harness calls `install_skills` to copy configured skills into the directory where the program discovers them.
- `SUPPORTS_TOOL_INTERCEPTION`: indicates that the harness checks tool calls against the rollout's tool gate (`env.gate_url`) before executing them.

To bind model-controlled shell execution to the worker sandbox, override `remote_tools(runtime, data)` (returning a `RemoteToolHandler` such as `WorkspaceShellTools` — file/search/media tools run natively in the harness sandbox over the mounted workspace) or `setup_execution(runtime, connection)` (registering native worker-sandbox processes with `ExecutionConnection`, which is also exposed on `ExecutionEnv.bridge`).

For programs that speak the Agent Client Protocol (ACP), you can subclass `vf.ACPHarness` in [`acp/__init__.py`](../verifiers/v1/acp/__init__.py). If a harness deterministically reformats earlier messages when re-sending conversation history (for example, dropping whitespace-only text blocks), override `replay_view(message, dialect)` so replayed turns match the existing trace branch rather than forking the message graph.
