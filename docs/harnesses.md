# Harnesses

verifiers ships with a range of harnesses out of the box, including Claude Code, Codex, Pi, Prime-Agent, the tool-enabled `bash` harness, the CDP-driven `browser-use` harness, the minimal `null` harness (which has no built-in shell tools of its own, though it can still call task MCP tools), and the multi-agent `team` meta-harness (which runs a team of peers over any other harness). Most third-party CLI harnesses must run inside a container runtime, and individual harnesses vary in which optional features they support (such as MCP tools, follow-up messages, image input, and skills).

## Bash harness

The built-in `bash` harness provides shell execution and file-editing tools, and supports task MCP servers, multi-turn conversation resume, and tool interception (though not harness skills). Because it runs an in-house loop rather than installing an external CLI, it can run either on `subprocess` for trusted local work or inside a container.

Context compaction is enabled by default: when the model provider reports a context window size, `bash` automatically summarizes older context once roughly 16,000 tokens remain. You can set a fixed token threshold in your config, or set `compaction = "None"` to disable compaction altogether:

```toml
[env.agent.harness]
id = "bash"
compaction = { summarize_at_tokens = 100000 }
```

Web search is disabled by default; setting `search = true` enables it and requires `SERPER_API_KEY` on the evaluator host.

## Team harness (multi-agent)

The built-in `team` meta-harness (`id = "team"`) runs a symmetric peer-to-peer team of `N` concurrent peers (`peer_0 .. peer_{N-1}`) inside **one rollout, one runtime, and one multi-branch `Trace`**, wrapping any inner v1 harness that supports MCP (`bash`, `null`, `claude-code`, `codex`, `pi`, `opencode`, `prime-agent`, etc.).

```toml
[env.agent]
max_turns = 120                     # shared team-wide turn budget

[env.agent.harness]
id = "team"
size = 4                            # number of symmetric peers (1 = solo fast path)
harness = { id = "bash" }           # any MCP-capable v1 harness
workspace_mode = "shared"           # or "isolated" (git worktree / hash-tracked snapshot)
```

Or on the CLI:

```bash
vf-eval my-env \
  --env.agent.harness.id team \
  --env.agent.harness.size 4 \
  --env.agent.harness.harness.id bash
```

When `size = 1`, `team` delegates directly to the inner harness with zero team MCP or prompt overhead while still recording `team_size = 1.0`.

### How a team rollout works

```text
                    ┌─ peer_0 (peer)  ──▶ /team/peer_0/v1 ─┐
  1 Runtime         ├─ peer_1 (peer)  ──▶ /team/peer_1/v1 ─┼─▶ Interception Server ─▶ 1 Trace
  (shared or        │                     ...              │   (continuation + agent_message DAG)
   isolated workdir)└─ peer_{N-1}     ──▶ /team/peer_k/v1 ─┘
                           │
                           ▼  MCP server "team" (/mcp/{peer_id}, proxied via session)
                      TeamBus (DMs, broadcasts, board notes, references/supersedes,
                               canonical resource leases, wake-on-DM, quiescence)
```

1. **Symmetric peers & KV-cache sharing**: All peers launch concurrently with the shared task prompt plus a short, identical peer-to-peer coordination addendum appended at the end (preserving KV-cache prefix sharing across peers, with no privileged `peer_0` lead role).
2. **Workspace modes & isolated `$HOME`**: Every peer gets its own `$HOME`, `$XDG_*`, and `$TMPDIR` under a rollout temp directory (`isolated_home = true`). With `workspace_mode = "shared"` (default), all peers share the canonical workspace directory and coordinate file edits via canonical resource leases. With `workspace_mode = "isolated"`, each peer gets its own detached `git worktree` (for clean git repositories) or hash-tracked snapshot copy (for non-git or dirty workspaces) and merges verified changes back into the canonical workspace via `publish_workspace` (with conflict rejection and optional `publish_check_cmd` rollback). When `peer_transcripts = true`, each peer's committed turns are mirrored to read-only JSONL files outside the workspace so peers can inspect teammates' tool outputs without polluting `git diff`.
3. **Idle parking, wake-on-DM, and symmetric quiescence**: Any peer that finishes a turn without tool calls parks idle at zero inference cost (`wake_idle_peers = true`) and wakes automatically on its own trace branch if another peer sends it a DM, broadcast, or `supersedes` invalidation notice. The outer turn concludes automatically once **all peers are simultaneously quiescent** (idle/done with empty inboxes), or immediately when any peer calls `submit_final_answer`.
4. **Shared limits & clean failure**: `RolloutLimits` (`max_turns`, `max_total_tokens`, etc.) apply across the whole team trace. Any peer infra/provider error aborts the entire team attempt cleanly.

### Tools available to every peer

Every peer keeps **all tools from the inner harness** (e.g. `bash` shell/file tools) and **all task MCP tools**, plus a peer-scoped **`team`** MCP server exposing coordination tools:

| Tool | Parameters | What it does |
| --- | --- | --- |
| `send_message` | `to: str`, `text: str`, `references: list[int] \| None`, `supersedes: int \| None` | Send a DM (`"peer_0"`, `"peer_1"`, ...), a broadcast (`"all"`), or a silent shared blackboard note (`"board"`). Pass `references` to cite earlier message seqs, or `supersedes` to replace/correct an earlier message — which automatically pushes/wakes the original author and every peer that read or referenced it (even on `"board"`). Returns a JSON delivery receipt plus previews of unread messages. Supports retry deduplication via `X-Idempotency-Key` or MCP `_meta.idempotency_key`. |
| `wait_messages` | `timeout_s: float = 60.0` | Block until a new message arrives for this peer. Returns immediately if unread messages are already queued, or unblocks immediately (`status: "quiescent"`) if all other peers are idle/waiting/done to prevent deadlocks. |
| `read_messages` | `after: int = 0`, `limit: int = 50`, `offset_chars: int = 0`, `query: str \| None`, `sender: str \| None`, `kind: str \| None` | Read or search visible messages (DMs, broadcasts, `"board"` notes, and targeted `supersedes` updates) with `seq > after`. Superseded entries are annotated with `superseded-by="<seq>"`. Use `offset_chars` to paginate long messages. |
| `claim_resource` | `resource: str`, `note: str \| None` | Acquire or renew an exclusive lease on a canonical resource (e.g. `"src/auth.py"` or a test target). Uses deterministic lazy expiry (`resource_lease_seconds` when a modeled clock is attached, otherwise `resource_lease_turns` committed team turns) refreshed on peer activity; expired leases transfer cleanly with any handoff note. |
| `release_resource` | `resource: str`, `note: str \| None` | Release an owned resource lease and optionally store a handoff note for the next peer that claims it. |
| `list_resources` | `prefix: str \| None` | List currently active (non-expired) resource leases and their owners, optionally filtered by prefix. |
| `submit_final_answer` | `answer: str` | Optionally record the team's final response (`trace.root_reply`) and conclude the current turn immediately; callable by any peer. |
| `publish_workspace` *(only when `workspace_mode = "isolated"`)* | `message: str = ""`, `paths: list[str] \| None` | Serialized merge of the peer's isolated workspace changes into the canonical workspace. Rejects on base-hash conflict without corrupting shared files, runs `publish_check_cmd` if configured (rolling back cleanly on failure), and syncs non-conflicting canonical updates back into the peer's directory. |

Messages are rendered to peers as XML blocks carrying sequence numbers and causal metadata:

```xml
<peer-message seq="5" from="peer_2" to="board" type="note" references="2" supersedes="2">
Corrected parser edge case: empty input returns [] instead of raising.
</peer-message>
```

**How messages are delivered**:
- **Push notices**: When the inner harness supports live steering (`HarnessSession.steer`), incoming DMs, broadcasts, and `supersedes` invalidations push directly into active peers without waiting for a poll.
- **Mid-turn inbox drain**: Built-in chat harnesses without `steer` (`bash`, `null`) automatically drain unread messages from the peer-scoped team MCP endpoint after each tool-calling turn and append them to the tool result, so active peers receive teammate updates on their very next turn without polling.
- **Piggybacked unreads**: Calling `send_message` also returns any unread messages waiting for the caller.
- **Blocking wait & wake-on-DM**: Active peers can call `wait_messages`; idle peers wake automatically on their own branch as soon as a DM, broadcast, or `supersedes` update arrives.
- **Bounded payloads**: Push notices, piggybacked unreads, `wait_messages`, and wake turns cap each message preview at `notification_preview_chars` (default `1000`) and cap every response at `max_response_bytes` (default `12000`), printing an exact `read_messages(after=..., offset_chars=...)` continuation hint when truncated and requeuing any overflow messages without loss.

### Logged metrics

At scoring time `TeamHarness` records collaboration telemetry on the trace (`trace.info["team"]` and `trace.metrics`):

- `team_size`: resolved number of peers for the rollout
- `team_messages_sent`: total DMs, broadcasts, and blackboard notes sent
- `team_notes`: count of silent `to="board"` notes
- `team_supersedes`: count of `supersedes` invalidation updates posted
- `team_resource_claims`: count of canonical resource leases acquired
- `team_lease_expirations`: count of leases reclaimed after lazy expiry
- `team_workspace_publishes`: count of successful `publish_workspace` merges
- `team_workspace_conflicts`: count of rejected `publish_workspace` merge conflicts
- `team_silent_peer_rate`: fraction of peers that sent zero messages
- `team_silent_team`: `1.0` if no peer sent any message, else `0.0`
- `team_wake_ups`: number of times parked peers were woken by follow-up messages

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

When wiring MCP servers into a program, pass the per-server request headers from `self.config.resolve_mcp_headers(mcp_urls)`. Tunneled host MCP servers require those bearer credentials.

For programs that speak the Agent Client Protocol (ACP), you can subclass `vf.ACPHarness` in [`acp/__init__.py`](../verifiers/v1/acp/__init__.py). If a harness deterministically reformats earlier messages when re-sending conversation history (for example, dropping whitespace-only text blocks), override `replay_view(message, dialect)` so replayed turns match the existing trace branch rather than forking the message graph. If your harness writes files or session state outside the temporary runtime (or runs inside an environment-owned runtime), override `cleanup(trace, runtime)` to remove per-rollout state after scoring completes; `cleanup` runs before the runtime is released and should be idempotent.
