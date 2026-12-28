# Agent

An `Agent` pairs a configured harness and model with a `Runtime`, configured through `AgentConfig`. Calling `agent.run(task)` executes a full rollout on a `Task` and returns its `Trace`:

```python
import verifiers.v1 as vf


async with vf.make_agent(vf.AgentConfig(model="z-ai/glm-5.2")) as solver:
    trace = await solver.run(vf.Task(vf.TaskData(prompt="What is 2+2?")))
```

If you want to drive a conversation turn by turn instead of running to completion in one shot, `agent.interaction(task)` holds the rollout open as an async context manager. The caller acts as the user, and each call to `turn()` runs one harness segment (which may span several model and tool calls) and returns a `Segment`. If the task already defines a `prompt`, call `turn()` with no arguments to run the opening turn; if `prompt=None`, pass the first user message to `turn(message)`.

You can keep sending follow-up messages until `segment.terminated` is true (subsequent calls after termination return an empty terminated segment without consuming the message), or exit the `async with` block early to end the exchange yourself. Leaving the block finalizes and scores the rollout so `interaction.trace` is ready to inspect:

```python
import verifiers.v1 as vf


task = vf.Task(vf.TaskData(prompt=None))
config = vf.AgentConfig(model="z-ai/glm-5.2", max_turns=3)
async with vf.make_agent(config) as solver:
    async with solver.interaction(task) as interaction:
        segment = await interaction.turn("hello")
        while not segment.terminated:
            segment = await interaction.turn(f"you said: {segment.last_reply}")

trace = interaction.trace
```

See [Runtimes](runtimes.md) for execution handles, resource ownership, and deployment of the harness, task workspace, and supporting services.

## Messages during an active turn

`turn()` is designed for sequential exchanges where each user message waits for the previous segment to finish. When you need to send input while the agent is still working, or wake an idle interaction with new input, use `interaction.send()`:

```python
receipt = await interaction.send(
    "Also check the empty-input case.", mode="queue", message_id="followup-1"
)
```

- `mode="steer"` (the default) injects the message at the harness's next safe point during active work, which requires a harness that supports live steering.
- `mode="queue"` holds the message until the current turn yields, then delivers any pending messages together in order at the start of the next turn. Because it waits for a turn boundary rather than interrupting an active tool or model call, it does not require steering support.

For tasks that define an initial `prompt`, start the opening `turn()` before calling `send()`. Note that the returned receipt confirms whether the message was accepted for delivery, not that the agent has finished acting on it. Keep the `interaction` context open while the agent works, since exiting the block cancels outstanding deliveries and finishes the rollout.

Use `agent.start(task)` to send input during a one-shot rollout. It schedules the same execution as `agent.run(task)` and returns an `AgentRun` immediately. Keep the agent context open until `wait()` returns the final trace.

```python
run = agent.start(task)
# An operator supplies input while this run is working.
message = await next_operator_message()
receipt = await run.steer(message, message_id="op-1")
trace = await run.wait()
```

A steerable harness accepts input during the active turn. An accepted receipt includes the one-based rollout attempt, for example `{"outcome": "injected", "attempt": 1}`. Before the turn opens, between retries, and after completion, a fresh message receives `{"outcome": "promptRequired", "reason": "noRunningTurn"}`. Each retry starts a fresh conversation. Repeating an accepted message ID returns its original receipt, even on a later attempt. Use a new ID to intentionally deliver the instruction again. Cancelling `wait()` cancels the rollout and runs its cleanup.

## Verification placement

`agent.scoring.mode` selects whether task scoring runs in the agent's workspace (`shared`) or in a fresh container (`isolated`). Tasks can declare their own defaults on `TaskData.scoring` via `ScoringConfig`, and any fields explicitly set on `agent.scoring` override the task defaults (falling back to `shared` when neither sets a mode).

When `mode="isolated"`, verifiers restores the task's collected artifacts into a fresh runtime before running task metrics, rewards, and judge plugins:

- `agent.scoring.runtime` optionally overrides the runtime configuration used for the isolated verifier.
- `agent.scoring.env` merges over `TaskData.scoring.env` in both `shared` and `isolated` modes, resolving `${VAR}` and `${VAR:-default}` templates from the host environment when scoring starts.
- `agent.scoring.network` sets the task's network policy while scoring runs, replacing `TaskData.scoring.network`; see [network policies](runtimes.md#network-policies).
- `agent.scoring.retries` configures `RetryConfig` for isolated scoring (defaulting to `max_retries = 2`), reusing the completed submission in a fresh scoring environment whenever a retryable error occurs. Shared scoring is not retried.

### Skip scoring for cut-off runs

A truncated or timed-out run is often not worth grading. `agent.scoring.skip` maps each skip reason to a fixed reward. A reason in the map skips task scoring, and the trace records the value as a reward named after the reason:

- `truncated` — `Trace.is_truncated` is true (a turn or token cap, or a length-finished response).
- `timeout` — a stage deadline expired before scoring (`Trace.is_timeout`).
- `format_violation` — the harness rejected the run as a format violation. Task scoring always skips such a run, so this key only sets its reward.
- A framework limit's stop condition — `max_turn_tokens`, `max_turns`, `max_input_tokens`, `max_output_tokens`, `max_total_tokens`, or `compaction_failed`. The key matches only a run that this limit stopped, and wins over `truncated`. Use it to set a reward for one limit, for example only the per-turn cap.

A skipped trace keeps no task rewards, metrics, or judge scores, so its reward is the mapped value. Use 0 for a plain skip, or a negative value to rank such runs below runs that finished and failed. `trace.info["scoring_skipped"]` records the reason. Task finalization and harness metrics still run. A `skip_scoring` stop sets its own reward (see [tasksets](tasksets.md)).

`Trace.is_truncated` only checks the run's last model response. Some harnesses keep going after a response hits its per-turn token cap: they compact, or answer a cut-off tool call. Set `agent.max_turn_tokens` to cap each response and stop the run as soon as a response hits that cap. The stop condition is `max_turn_tokens`, also when that response is the run's last. The run is then truncated, so `skip.truncated` applies, unless `skip.max_turn_tokens` sets its own reward.

```toml
[env.agent]
max_turns = 10
max_turn_tokens = 4096

[env.agent.scoring.skip]
truncated = -0.5
timeout = 0.0
format_violation = -1.0
```

## Retries and checkpoints

`[env.agent.retries]` sets a retry budget per error type: `rules` are checked in order, and the first rule where all fields match sets the budget for that error; unmatched errors use the top-level `max_retries` budget.

Rollout checkpointing is on by default: a rollout can be snapshotted, and a retry restores the newest snapshot of the box and continues the trace from there, instead of starting over.

By default a rollout takes a snapshot only when its owner saves it (`save_all`, below). `interval` (in seconds) schedules periodic snapshots during harness execution, including long stretches without model calls. This covers failures that leave no box to snapshot: the box died, or the harness program crashed.

Without a snapshot, a retry starts over.

A snapshot holds the box's files and its memory. The restored box continues every process where the snapshot stopped it: the harness program, its sub-agents and shells, and the task's own processes. The harness gets no notice and starts no new process; a model call that was open is asked again. The snapshot stops the box for a few seconds.

A rollout takes snapshots only when all of these hold. Otherwise a retry starts over, with a warning once per harness and runtime:

- The runtime takes memory snapshots (`SUPPORTS_MEMORY_SNAPSHOTS`: prime).
- The harness runs detached from the host (`SUPPORTS_MEMORY_RESTORE`: every built-in harness but browser-use).
- The rollout runs in a box of its own, or in a borrowed box (an agentic judge in the box of the run it scores) that is not on a private network.
- Each of the rollout's tool servers runs on a Prime VM of its own (a Prime `runtime` on its toolset, beside a Prime box), or the rollout has none. The rollout has no shared tools and no services of its own: they reach the host at an address that does not follow the box to its restore.

A tool server on a VM of its own is snapshotted with the box in one pause of their private network, and restored beside it with its memory. The harness reaches each tool server VM through a relay in the box at `127.0.0.1`, so its connections survive a restore. The snapshot waits until no call between the box and a tool server VM is open, for at most 60 s, and the relays send no new call until the stop ends. These limits remain:

- A tool server that changes its state on its own (a timer, a background job) can change it while the box and its VMs stop one after the other.
- A restore does not undo what a tool server or the box did outside: a write to an outside service before the restore stays.
- After a restore, a tool server VM has a new address: its own connections to outside services break, and it must open new ones.
- After a restore, the clocks of the box and its VMs jump forward: a session or token that expires by time may have expired.
- Traffic from the box to a tool server VM that bypasses the relay (a shell command that calls the VM by its LAN name) is not held, and after a restore that name reaches no VM.

A retry also starts over when a restore fails before the restored attempt's first new turn. When the run ends, the rollout deletes the snapshots it still owns. Set `--no-env.agent.checkpoint` to turn checkpointing off.

```toml
[env.agent.checkpoint]
# interval = 600   # capture every ten minutes during execution
keep = "last"  # snapshots kept while the rollout runs: "last", or every k-th plus the newest
```

### Continuing a run in another process

Use explicit imports for checkpoints and artifacts. Loading `Agent` imports the checkpoint module, which can replace the artifact function at `vf.restore`.

```python
from verifiers.v1.restore import episode_restore_point, release_all, save_all
from verifiers.v1.utils.artifacts import restore as restore_artifacts
```

`await save_all(skipped)` returns a list of saved traces for this process. Pass an empty dictionary as `skipped` to count omissions by reason. A rollout without an active harness segment or a usable snapshot can be missing from the list. With `timeout`, late saves return their snapshots to the rollout.

- **One rollout.** Store its trace and pass it to `RunSlot(task, id=..., restore=trace)` or `Agent.run(task, restore=trace)`. The harness continues in a new box.
- **An episode.** Unpack `point, reason = episode_restore_point(slot, saved)`, where `saved` is the list from `save_all`. If `point` is `None`, `reason` explains why the episode must start over. Examples include an interaction or a running call that made turns but has no saved trace. Otherwise, use `RunSlot(task, id=..., restore=point)`. The environment replays its program. Finished calls return their saved traces, running calls resume, and calls that had yet to start run fresh. A saved agentic judge resumes in the box it borrowed and the parent resumes scoring there.

With `hold=True`, saved rollouts wait for `release_all()` or the watchdog. A save can reuse a recent periodic snapshot within the configured interval, so resuming repeats work done since that capture. A fresh capture resets the periodic timer. The caller owns every snapshot it receives, including any the episode leaves out. Delete those snapshots with `PrimeBackend.discard` when they are no longer needed.

A transferred rollout keeps the retries it has already spent. Retry counters follow the matching criteria of each rule, even if you reorder rules or adjust their limits. The default budget has its own counter. A failed restore of an offered snapshot still permits a fresh start in a new box.

New episode restore points compare the task class, data, task configuration and effective scoring policy before replaying a call. A mismatch restarts the episode. Older points retain their original checks and lack retry counts. Start fresh if the grading policy changed since an older save.
