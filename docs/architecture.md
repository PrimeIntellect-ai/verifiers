# Architecture

verifiers is built out of the following parts:

An orchestrator creates worker processes and distributes rollout requests among them. The client owns the taskset: it loads the tasks once and ships each task to the workers, which own the runtime containing the agent(s), score the result, and return the episode and its traces.

The orchestrator and workers are managed by verifiers themselves and thus are less configurable.

A model in its harness solving a task produces a **rollout**. Each rollout has an independent trace and runtime state. verifiers supports several [runtimes](runtimes.md) that you can use for most tasksets:

- The `subprocess` runtime runs non-agent commands (`vf-validate`, `vf-debug`, and host-side MCP tool servers) in local subprocesses. Agent rollouts reject `subprocess` because host processes share the evaluator's machine and credentials.
- The `docker` runtime runs rollouts in Docker containers on your local machine.
- The `prime` runtime runs rollouts in remote Prime sandboxes. It is meant for production workloads like training or high-concurrency evaluation.
- A `custom` runtime loads another provider from your own package, without upstreaming it. See [runtime plugins](runtimes.md#runtime-plugins).

`docker` is for quick local rollout testing without billing, while `subprocess` is limited to non-agent validation, debugging, and host tool servers (`subprocess` also refuses tasks that need an image, a network policy, or Compose services). Docker runs Compose services only for trusted tasks, with unrestricted networking. On Linux, an unrestricted Docker container shares the host network. On other platforms, Docker containers reach host services through `host.docker.internal`. A Docker container with a network policy runs on the bridge network, and its traffic goes through a verifiers proxy that enforces the policy.

Docker and Prime run the harness and the task workspace in separate sandboxes. The harness sends model requests through the **interception server**. Docker uses the evaluator’s authenticated relay for workspace tools. On Prime, the harness VM handles workspace tools locally and sends model turns to the evaluator through [Prime Tunnel](https://docs.primeintellect.ai/sandboxes/tunnel).

The interception server receives these requests and forwards them to the upstream provider using the API surface that the harness expects, such as OpenAI Responses for Codex or Anthropic Messages for Claude Code.

Routing traffic through the interception server enables several things beyond forwarding the provider response:

- Building traces live so trajectories and token usage are recorded as they happen. This also prevents agents tampering with their own traces
- Applying sampling parameters in harnesses that don't expose those settings directly
- Running the task's [stop and interception hooks](tasksets.md#stops-and-interception) to inspect or rewrite tool responses and server-side web search results (for example, to block reward hacks)

## Harness session server

On Prime, the Python `HarnessSessionServer` listens on the harness VM’s loopback interface. It checks tool calls against the local conversation and runs the task’s hooks there. The evaluator forwards requests to the model provider, records the trace and keeps the training tokens. The session server sends hook outcomes with the next model request to `POST /gateway/turn`, reports stops immediately and flushes pending outcomes at checkpoint or rollout end.

The server uses workspace-scoped credentials to connect over the private network. The evaluator stages one static Rust binary, `vf-worker`, for filesystem operations (`vf-worker fs`), supervised subprocess execution (`vf-worker relay` and `vf-worker exec`), and reading runtime skills (`vf-worker skills`). None of these operations uses the workspace’s Python interpreter. The FUSE mount and its cache stay in the harness VM. Harnesses with workspace kernels such as Codex, RLM, and Prime Agent launch those kernels through the same supervised subprocess path behind a harness-local `stdio_gate`.

The evaluator and session server handle a dropped tunnel as follows.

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
