# Architecture

verifiers is built out of the following parts:

An orchestrator creates worker processes and distributes rollout requests among them. The client owns the taskset: it loads the tasks once and ships each task to the workers, which own the runtime containing the agent(s), score the result, and return the episode and its traces.

The orchestrator and workers are managed by verifiers themselves and thus are less configurable.

A model in its harness solving a task produces a **rollout**. Each rollout has an independent trace and runtime state. verifiers supports several [runtimes](runtimes.md) that you can use for most tasksets:

- The `subprocess` runtime runs rollouts in local Python subprocesses. It is meant for debugging, since processes share your machine and can have side effects on one another (such as altering a harness's config files).
- The `docker` runtime runs rollouts in Docker containers on your local machine.
- The `prime` runtime runs rollouts in remote Prime sandboxes. It is meant for production workloads like training or high-concurrency evaluation.
- A `custom` runtime loads another provider from your own package, without upstreaming it. See [runtime plugins](runtimes.md#runtime-plugins).

The `subprocess` and `docker` runtimes are for quick local testing without billing, and support fewer features. `subprocess` refuses tasks that need an image, a network policy, or Compose services. Docker runs Compose services only for trusted tasks, with unrestricted networking. On Linux, an unrestricted Docker container shares the host network. On other platforms, Docker containers reach host services through `host.docker.internal`. A Docker container with a network policy runs on the bridge network, and its traffic goes through a verifiers proxy that enforces the policy.

Every rollout runs the harness in its own dedicated sandbox, separated from the task workspace sandbox. Rather than calling the model provider directly, the harness sends model traffic and tool calls through verifiers' **interception server** over a local connection or [Prime Tunnel](https://docs.primeintellect.ai/sandboxes/tunnel), and the evaluator host executes approved tools or proxies registered workers in the workspace sandbox.

The interception server receives these requests and forwards them to the upstream provider using the API surface that the harness expects, such as OpenAI Responses for Codex or Anthropic Messages for Claude Code.

Routing traffic through the interception server enables several things beyond forwarding the provider response:

- Building traces live so trajectories and token usage are recorded as they happen. This also prevents agents tampering with their own traces
- Applying sampling parameters in harnesses that don't expose those settings directly
- Running the task's [stop and interception hooks](tasksets.md#stops-and-interception) to inspect or rewrite tool responses and server-side web search results (for example, to block reward hacks)

## Harness session server

A Prime tunnel can drop for a while (its client reconnects) or for good (the tunnel service drops its registration). On Prime, the harness VM runs `HarnessSessionServer` on `127.0.0.1`, which handles tool gating, workspace execution (directly against the co-located workspace VM's `sandboxd` over the rollout's private LAN on port `49983`), and FUSE mounts locally inside the harness VM while sending model turns (`POST /gateway/turn`) across the tunnel to the host `InterceptionServer`:

- While the tunnel cannot be reached, `HarnessSessionServer` retries the model call for up to 5 minutes, so the harness does not see a tunnel that reconnects.
- When a tunnel is lost for good, its interception server opens a new tunnel and reconfigures each session server with the new URL. A model call that was in flight retries with the same idempotency key; the host joins it to the call it already serves, so the trace gets no second turn.

A harness VM restored from a memory snapshot (`agent.checkpoint`) still runs `HarnessSessionServer`. The new rollout reconfigures it with its own host gateway URL, gateway token, and restored workspace auth (and updates any `/tool-vm/<name>/*` proxies to the restored tool VMs), so the harness process keeps its loopback URL and secret across the restore. A session server that fails to start or exits unexpectedly fails the rollout with a `RelayError`.

## Finishing a rollout

When the agent finishes its turn normally, the rollout collects artifacts and runs in-place grading before closing the harness session:

1. `task.finalize` runs and declared artifacts are collected, including the main service's `[[verifier.collect]]` commands.
2. When grading runs in the agent's own runtime (`shared` scoring), the task scores the workspace (`task.score`, followed by `on_score`).
3. The harness session closes, followed by the tool servers and the interception server.
4. Harness metrics (`harness.score`) run.

If a rollout is stopped mid-turn by a timeout or a stop condition, the harness session closes first so an still-active agent cannot mutate the workspace while grading runs. Rollouts that fail with an unhandled error are not scored.
