# Harnesses

A harness runs the agent loop, sends model requests to the interception server, and connects the agent to its tools. Use `bash` for shell and file editing, `null` for chat with optional MCP tools, or a bundled CLI harness such as Pi, Claude Code, or Codex.

## Bash harness

`bash` runs commands in the workspace. Its `edit` tool replaces a single occurrence of a string in an existing UTF-8 file up to 10 MiB in size. Both tools pass through the rollout’s tool gate. Set `edit = false` to run shell commands without a filesystem mount. Bash also supports MCP tools and conversation resume.

By default, context compaction starts when roughly 16,000 tokens remain in the model’s reported context window. Set a fixed threshold as shown below, or set `compaction = "None"` to disable it.

```toml
[env.agent.harness]
id = "bash"
compaction = { summarize_at_tokens = 100000 }
```

## Split execution

Prime is the default. Each rollout gets a **harness sandbox** for the agent and its credentials and a **workspace sandbox** for the task, shell commands, and grading. The pair shares a private LAN. The harness session server talks directly to the workspace’s `sandboxd` on port `49983`. File tools see the workspace working directory through FUSE. On Docker, the same two roles run in separate containers and share a named volume at that directory.

Use Prime for untrusted tasks. Third-party native file tools on Docker require `trust_workspace_files = true` under `[env.agent.runtime]`. A workspace process can change a symlink after a path check and before an external tool opens it. Bash’s built-in editor checks the opened descriptor and needs no opt-in.

When using native file tools, choose an absolute working directory such as `/app` or `/workspace`. The shared mount must leave system directories, `/root` and its hidden configuration directories, and the staging areas under `/tmp` and `/var/tmp` private. The task’s `agent_user` applies to commands and file access in the workspace. FUSE issues requests as that user. Docker runs the harness process with the corresponding numeric UID and GID when sharing the volume.

The `/tool` gate returns `allow`, `deny` or `stop`. It never runs a tool. After approval, the harness uses the mount for file access or `/execution` for workspace processes. A retry of a gate request cannot start another process.

| Harness | Workspace access |
| --- | --- |
| Bash | Direct process worker for commands, mounted files for `edit` |
| Browser Use | A fresh Python worker per call, sharing the rollout's Chromium session |
| Claude Code, Codex, Pi, OpenCode, Kimi Code, DeepSeek, OpenClaw, Hermes Agent, Antigravity | Mounted files and a process proxy for native commands |
| Stirrup | Process proxy, mounted skills and output files |
| Mini-SWE-Agent | Process proxy without a mount |
| RLM, Prime Agent | Process proxy for persistent Python kernels, without a mount |
| Null | Optional task MCP servers |

DeepSeek keeps its native Bash session across commands. Claude Code ignores project and local settings in the mounted directory and disables startup hooks.

The evaluator uploads one static Linux executable for the Prime filesystem, process proxy and runtime skill reader. These features need no Python in the workspace. The worker supports x86-64 and Arm64, on both glibc and musl images. The harness VM still runs Python and FUSE. The mount keeps files open across renames and replacements and uses direct I/O, so run programs that require shared `mmap` through the workspace shell.

Published packages include `vf-worker` for both architectures. To build from a Git checkout, install stable Rust and run `rustup target add x86_64-unknown-linux-musl aarch64-unknown-linux-musl` on the evaluator. Editable installs build only the target they use.

The Prime mount caches successful lookups and directory listings for up to 15 seconds. It can also fetch metadata for nearby files for half a second. File contents and missing names are never cached. A completed workspace tool refreshes the mount, so run a shell command to check the latest output from an active background job.

Each Prime filesystem request has a five-second budget. After a timeout, new requests fail fast with `EIO` for up to five seconds before one probes for recovery. The harness does not replay a write when a reply is lost. Check the workspace before retrying a failed edit, since a write may already have taken effect. A memory checkpoint skips a busy session if its commands cannot settle within five seconds.

Use workspace shell commands for named pipes. Prime rejects native file opens on pipes. Docker checks the paths supplied to native tools in the harness container, including symlink targets, before opening files. Foreground shell tools retain the beginning and end of long output. For a full log, redirect the command to a workspace file.

Prime starts workspace commands through `/bin/bash`. When building a worker image from stock Alpine, include Bash (`RUN apk add --no-cache bash`). Setup uses `uname -m` and `chmod` to stage the worker under `/var/tmp/agent-tools`, alongside the RLM and Prime Agent kernels. Codex also needs its Code Mode host under `/var/tmp/vf-codex-*`. The setup user needs write access there and the task user needs execute access.

The evaluator still uses `uv` to build Python workers and to supply an interpreter for extracting other tool archives on images without `tar` or `gzip`. It caches the results, so the workspace can keep outbound network access disabled. RLM installs Python skills in the workspace kernel. To include a skill and its dependencies in an offline bundle, provide its directory on the evaluator. A `{runtime: path}` skill with a `pyproject.toml` builds in the workspace during setup.

Request interceptors can deny a call and supply a replacement message. Where a tool has no gate, a blocked call ends the rollout before delivery. Codex Code Mode is rejected when request interception is active because its nested `write_stdin` calls have no upstream gate. OpenCode and OpenClaw expose direct tools instead of Code Mode.

RLM and Prime Agent keep their ACP servers in the harness VM. The process proxy starts their Python kernels in the workspace and relays standard input and output. The harnesses own the protocols on those streams:

- nano-rlm checks each cell and workspace job before dispatch. A denied cell updates history without running code. Detached jobs stay alive in the workspace for grading after the session closes.
- Prime Agent's kernel launcher handles MCP requests in the harness, keeps credentials out of the workspace and refuses unrelated supervisor callbacks.

The default coding tools, skills, composed services, and separate MCP servers are supported. Harbor task-local MCP servers run in the workspace and use the execution relay to reach the harness. Adapters reject optional tools they cannot isolate, including agent delegation, provider integrations, and interactive questions; an unsupported tool never falls back to running in the harness sandbox.

### Native process proxy

The harnesses listed with a process proxy use `process_proxy = "syscall"` by default. Remove any explicit `process_proxy = false` from their configurations. Codex uses the mount for native file tools and runs `codex-code-mode-host` in the workspace whether the model selects Code Mode or you enable it with `code_mode = true`.

Syscall tracing requires a Linux x86-64 harness VM that allows `ptrace` of child processes and seccomp filters. If tracing is unavailable, the supervisor fails to start. It never falls back to running task commands in the harness. Only the harness entry point and specific launcher, helper, and gate invocations run locally. Other `exec` calls start a relay in place of the child. The relay sends the executable, arguments, and current directory over `/execution`. The command inherits the workspace environment without the harness's credentials.

Keep the supervisor's `PATH` when launching tools by name. It uses directory aliases so the workspace can look up `python3` in its own `PATH` even if the launcher first calls `which`. If a launcher replaces `PATH` or resolves the alias to `/usr/bin/python3`, the supervisor sees the same call as an explicit path and runs that exact path in the workspace. To find a workspace-only tool that the launcher checks before `exec`, run the lookup inside a workspace shell.

`/tool` still checks proposed calls. On approval, the native tool runs once, without a replacement shell command from the gate. The relay forwards terminal or pipe I/O and exit status, and stops the attached process group on cancellation. If the harness kills the relay outright, the server allows two seconds for a stream reconnect before stopping the group. Detached processes can survive until rollout cleanup.

For interactive shells, the workspace terminal handles input and echo. The proxy forwards only the terminal settings the harness changes for its child (`TERM`, `PAGER`, `GIT_PAGER`, `PS1`, `PROMPT_COMMAND`). DeepSeek uses its shell prompt to detect when the remote command finishes. The local relay can accept input even while that command is running.

FUSE shares files, not a process's working directory. Claude Code reads its shell's directory report after a successful command, so `cd sub` affects subsequent commands and relative file reads. Only directories inside the shared mount persist. Pi keeps its own working-directory behavior.

On Prime, a child inherits regular files opened on the workspace FUSE mount, including redirected stdin, stdout, and stderr. FUSE identifies the open file. The filesystem worker passes it directly to the process worker inside the workspace VM, without copying bytes or reopening a path. Reads and writes follow the original file across renames, with the same access mode, append behavior, and starting offset. The relay updates the harness offset on normal completion if the harness hasn't moved it. Concurrent seeks across VMs and cursor updates after cancellation or detached writes are not synchronized. Without FUSE, only explicitly referenced read-only inputs can be copied (64 MiB per launch).

Claude Code runs `pdftoppm` in the workspace for PDF page reads. Install Poppler there. The renderer writes pages under a temporary directory on the shared mount. If the workdir is read-only, the worker returns the files from workspace `/tmp` instead. The adapter accepts up to 128 files totaling 16 MiB and publishes only page JPEGs in Claude's private result directory.

The supervisor routes process launches. It does not move in-process code, mirror the harness's private filesystem, or forward arbitrary sockets. Tools that exchange private paths still need an adapter such as Claude's. Keep the two VMs separate: tracing is not an isolation boundary. Recheck launcher rules when upgrading a harness.

Claude Code 2.1.353 and Pi 1.10.0 also accept `process_proxy = true` to use explicit launch hooks instead of syscall tracing. Those hooks cover the shell and, on Claude Code, `pdftoppm`.

## A minimal harness implementation

Subclass `vf.Harness` and `vf.HarnessConfig` to integrate an agent program. The example assumes the program is available in the harness image and accepts a prompt file.

```python
import verifiers.v1 as vf


class MyHarnessConfig(vf.HarnessConfig):
    executable: str = "my-agent"


class MyHarness(vf.Harness[MyHarnessConfig]):
    APPENDS_SYSTEM_PROMPT = True

    async def launch(self, env: vf.ExecutionEnv) -> vf.ProgramResult:
        system, prompt = self.resolve_text_prompt(env.data)
        path = env.harness.temp_path(f"prompt-{env.trace.id}.txt")
        await env.harness.write(path, (prompt or "").encode())
        return await env.harness.run(
            [self.config.executable, "--prompt-file", path],
            {
                **self.config.resolved_env,
                "HARNESS_BASE_URL": env.endpoint,
                "HARNESS_API_KEY": env.secret,
                "HARNESS_BASE_MODEL": env.ctx.model,
                "HARNESS_SYSTEM_PROMPT": system or "",
            },
        )
```

Use `env.harness` for the agent and `env.workspace` for task commands. Only the harness receives `env.secret`. Route every model call through `env.endpoint` so the rollout can record the trace. The current prompt comes from `env.data` and can change on resume. `env.trace.task.data` holds the original task.

Declare the capabilities your harness implements.

- `NEEDS_WORKSPACE_FS` mounts the workspace working directory for native file tools.
- `APPENDS_SYSTEM_PROMPT` keeps `TaskData.system_prompt` separate. Otherwise `resolve_prompt` prepends it to the first user message.
- `SUPPORTS_MCP` means `launch` connects the program to the endpoints in `env.mcp`.
- `SUPPORTS_RESUME` restarts from the conversation history. Override `resume` or `session` for native session state. Live [steering](agent.md#messages-during-an-active-turn) requires `HarnessSession.steer`.
- `SUPPORTS_MEMORY_RESTORE` means the harness process survives a Prime checkpoint. Use `env.harness.run(..., program=env.program)` and send model calls to `env.endpoint`. The harness session server reconnects to the evaluator after restore.
- `SUPPORTS_SKILLS` means the harness calls `install_skills` where the program discovers them.
- `SUPPORTS_TOOL_INTERCEPTION` means the harness consults `env.gate_url` before executing tools.
- `REQUIRES_SAMPLED_TOOLS` rejects calls that cannot be matched to a model turn. Leave it off for clients that also gate nested operations, such as RLM.

Use `self.config.mcp_servers(env.mcp)` to send each URL with its headers. Clients with a different configuration format can use `self.config.resolve_mcp_headers(env.mcp)`. Managed servers require their bearer credentials, even on a private LAN.

ACP clients prepare their private configuration under `env.agent_dir`. The runner starts in the workspace working directory. Only harnesses with `NEEDS_WORKSPACE_FS` see the task files there.

Register workspace processes in `async def setup_worker(self, connection)`. This runs once on the evaluator and receives the rollout's `ExecutionConnection`, also available as `env.bridge`. Call `await connection.register_process_worker()` and stage any required executables in the workspace. In `prepare_acp`, wrap the agent command with `await stage_supervisor(env, command, edges)`. List only trusted harness launches in `edges`. Keep per-call authorization, credentials and callback filtering in the harness. For a fixed task program such as a Harbor MCP server, `connection.register(name, argv, env)` and `await worker_command(env, name)` provide a standard-input and output relay.

For programs that speak the Agent Client Protocol (ACP), you can subclass `vf.ACPHarness` in [`acp/__init__.py`](../verifiers/v1/acp/__init__.py). If a harness deterministically reformats earlier messages when re-sending conversation history (for example, dropping whitespace-only text blocks), override `replay_view(message, dialect)` so replayed turns match the existing trace branch rather than forking the message graph.
