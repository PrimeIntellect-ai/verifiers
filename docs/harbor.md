# Harbor

verifiers supports single-step Harbor 0.24.0 tasks through the `HarborTaskset` class. Install the `harbor` extra on Python 3.12 or later to get started:

```bash
uv sync --extra harbor
```

Creating a Harbor-based taskset only requires pointing `HarborConfig` at a dataset:

```python
import verifiers.v1 as vf
from verifiers.v1.tasksets.harbor import HarborConfig, HarborTask, HarborTaskset


# Set the dataset to the same name as registered in the Harbor registry
class TerminalBench2Config(HarborConfig):
    dataset: str = "terminal-bench/terminal-bench-2"


# The data will get loaded automatically
class TerminalBench2Taskset(
    HarborTaskset, vf.Taskset[HarborTask, TerminalBench2Config]
):
    pass
```

`dataset` accepts a Harbor Hub ID such as `org/name@ref` (you can pin a tag, revision, or digest to keep the dataset fixed), or a bare `name@version` paired with `repo`, `registry_path`, or `registry_url` when loading from a custom registry. `path` reads a local folder of Harbor tasks instead, with nothing downloaded: every folder under it that holds a `task.toml` is a task. All of these settings live under `env.taskset`, including `tasks` for filtering specific task names.

Verifiers caches the downloaded export by the full dataset reference and registry settings under `~/.cache/harbor/verifiers-v2`. The first load after upgrading downloads a new copy. Older cache directories are left untouched. Pin a revision or digest if you need a reproducible export.

Export the taskset in your package's `__init__.py` and install the package before running it by taskset ID:

```python
from terminal_bench_2.taskset import TerminalBench2Taskset

__all__ = ["TerminalBench2Taskset"]
```

Harbor is a task-format adapter: its tasks work directly under `SingleAgentEnv`, `BestOfNEnv`, `AgenticJudgeEnv`, and other standard environments.

## Host environment variables

By default, Harbor tasks cannot read host variables through environment templates. When a task loads, Verifiers checks whole values such as `${DATA_REGION}` and `${DATA_REGION:-local}` in `[environment.env]`, `[verifier.env]`, and the active separate verifier's `[verifier.environment.env]`. If any name lacks approval, loading stops and lists the missing names. A default still requires approval because the host value takes precedence when present. Literal values and partial templates stay unchanged.

Review the task and pin the dataset by digest before sharing host variables. Approve only names whose values every task you load may receive. Use `--env.taskset.allow-host-env DATA_REGION` with `vf-run` or `--taskset.allow-host-env DATA_REGION` with `vf-validate` and `vf-debug`. You can also set the list in your `vf-run` configuration file.

```toml
[env.taskset]
allow_host_env = ["DATA_REGION"]
```

Evaluator settings such as `agent.scoring.env` and `harness.forward_env` retain their own behavior.

## Task images

For standard single-container tasks, verifiers requires a pullable container image rather than building Dockerfiles on the fly. To prepare images for your tasks, build each Dockerfile, push it to a registry, and set the resulting image reference on the task data. Compose tasks can build service images on the evaluator's Docker host. Harbor's Compose template variables are set as Harbor sets them: `CPUS` and `MEMORY` from the task's resources, `TEST_DIR`, and the log mount paths, whose mounts become project volumes shared by every service that mounts them. Local Docker runs the containers; Prime imports their filesystems and starts native service processes for the supported Compose subset (see [Deployment and services](runtimes.md#deployment-and-services)). Task subclasses can also declare prepared native VM services with `ServicesSpec` and start their processes during setup.

When a Compose task's `main` service has no `image` or `build`, verifiers builds `environment/Dockerfile`. Setting `ignore_dockerfile = true` uses the runtime image instead; an explicit task image also takes precedence over the implicit build.

You can override each task's `image` and `verifier_image` in `load()` using `task.with_data(...)`, which returns a copy of the task with only the specified fields updated:

```python
from pathlib import Path
from typing import Literal

import verifiers.v1 as vf
from verifiers.v1.tasksets.harbor import HarborConfig, HarborTask, HarborTaskset

IMAGE_TEMPLATE = "registry.example.com/openthoughts/{task}:latest"
VERIFIER_IMAGE_TEMPLATE = "registry.example.com/openthoughts/{task}-verifier:latest"


class OpenThoughtsTBLiteConfig(HarborConfig):
    dataset: Literal["openthoughts/openthoughts-tblite"] = (
        "openthoughts/openthoughts-tblite"
    )
    # Load Dockerfile-only tasks before replacing their images below.
    ignore_dockerfile: bool = True


class OpenThoughtsTBLiteTaskset(
    HarborTaskset, vf.Taskset[HarborTask, OpenThoughtsTBLiteConfig]
):
    def load(self) -> list[HarborTask]:
        return [
            task.with_data(
                image=IMAGE_TEMPLATE.format(task=Path(task.data.task_dir).name),
                verifier_image=VERIFIER_IMAGE_TEMPLATE.format(
                    task=Path(task.data.task_dir).name
                ),
            )
            for task in super().load()
        ]
```

Set `ignore_dockerfile = true` when loading tasks that only ship a Dockerfile so `super().load()` accepts them before you swap in your pre-built image references. These overrides only update the in-memory `TaskData` and leave `task.toml` untouched.

`verifier_image` applies to tasks that declare a separate verifier and must contain the complete `/tests` suite, including `/tests/test.sh`.

## Timeouts and resources

**By default, each task's declared agent timeout is ignored while its verifier timeout is preserved** (`ignore_timeouts = true`): Harbor agent timeouts are authored against Harbor's own runtime, so enforcing them directly can confound model capability with the speed of your inference stack, whereas verifier test suites do not call the model and still need their declared `[verifier].timeout_sec` bound so hung tests fail instead of stalling a run. Set `ignore_timeouts = false` (or pass `--no-env.taskset.ignore-timeouts`) to enforce each task's agent timeout as well, for example when running a direct comparison against Harbor. Override either limit at the run level with `--env.<agent>.timeout.rollout` or `--env.<agent>.timeout.scoring`.

You can also scale task timeouts and resource requests across a Harbor taskset with `timeout_multiplier` and `resource_multiplier`:

```toml
[env.taskset]
id = "MY_TASKSET"
ignore_timeouts = false
timeout_multiplier = 2.0
resource_multiplier = 2.0
```

`timeout_multiplier` scales the task's verifier timeout (and its agent timeout whenever `ignore_timeouts = false`), while `resource_multiplier` scales the task's CPU, memory, and disk requests regardless of the timeout setting. Both are useful when tasks specify tight resource bounds or when you are evaluating a slower model or harness.

## Network policies

Harbor's effective agent network policy is applied on Docker and Prime VM runtimes. An `[agent].network_mode` setting overrides the baseline policy in `[environment]`, and legacy `[environment].allow_internet` flags are normalized through Harbor's schema:

| Harbor mode | Task network setting |
| --- | --- |
| `public` | `network.allow = ["*"]`, leaving the evaluator runtime policy intact |
| `no-network` | `network.allow = []`, allowing only framework connections |
| `allowlist` | `network.allow = allowed_hosts` |

Task and harness setup runs online before network restrictions take effect. The policy is applied immediately before the agent launches and stays active through finalization and artifact collection, with model interception and MCP endpoints added automatically in allowlist and `no-network` modes.

Grading follows Harbor's verifier phase policy: `[verifier].network_mode`, or the `[environment]` baseline when the verifier declares none. A separate verifier runs under it. A shared-box verifier grades under it when it restricts the network and the agent phase is restricted too, since the box must start with a policy to take one; otherwise shared grading opens the network. A task's `scoring.network` replaces it.

When both the task and the runtime specify allowlists, only destinations permitted by both remain; blocklists combine across both, an empty allowlist (`no-network`) takes precedence, and nonempty allowlists cannot be combined with blocklists (see [runtimes](runtimes.md#network-policies) for runtime support).

Because provider-hosted web tools execute outside the sandbox, verifiers translates supported host allowlists into provider domain rules for OpenAI Responses web search and Anthropic web search/fetch, disabling those tools whenever a policy cannot be translated without widening access; all other hosted tools and provider-held resources remain disabled under network restrictions. This prevents [certain reward hacks](https://www.primeintellect.ai/blog/universal-offline-sandbox-escape).

## Packaged LLM graders

Set `scoring.judge = vf.ScoringJudgeConfig(...)` on a task, or configure the agent's scoring defaults, to route a packaged grader's model calls through host inference:

```toml
[env.agent.scoring.network]
allow = []

[env.agent.scoring.judge]
base_url = "https://api.pinference.ai/api/v1"
api_key_var = "PRIME_API_KEY"

[env.agent.scoring.judge.sampling]
reasoning_effort = "low"
```

During scoring, `OPENAI_BASE_URL`, `OPENAI_API_BASE`, and `OPENAI_API_KEY` point to a temporary inference endpoint and token. The proxy keeps provider credentials and configured `headers` / `headers_from_env` on the host. A task can still receive a credential through an [approved host variable](#host-environment-variables), even under another name. The three judge variables are blank during verifier setup, and the token is revoked when scoring finishes or fails. The endpoint is a framework connection, so it works with `allow = []` without allowing public internet access. Shared scoring, separate verifier environments, and `vf-validate`'s noop check use the same lifecycle.

The grader keeps its requested model unless `scoring.judge.model` is set. Only explicitly configured sampling fields override its requests; structured outputs, tool calls, and streaming responses retain the provider's format. Judge calls appear in `trace.info["judge_calls"]` and `trace.extra_usage`, separately from the solver's turns and token limits. Call failures and network-policy changes are recorded under `trace.info["scoring_diagnostics"]["judge"]`.

For a grader with different variable names, map them to `base_url` or `api_key` under `scoring.judge.env`. Its SDK must honor those variables and use a supported API dialect (Chat Completions, Responses, or Anthropic Messages). Configure any grader-specific model or provider prefix through `scoring.env`; the proxy does not rewrite the grader's implementation.

## Task-declared MCP servers

When a Harbor task declares `mcp_servers` in `task.toml`, a Harbor-specific adapter exposes them inside the task runtime and passes an HTTP MCP endpoint to the harness (which requires a harness that supports MCP).

The bridge supports `stdio`, `sse`, and `streamable-http` servers, forwarding their tools and schemas automatically without any task-specific wrapper code. For `stdio` servers, make sure the server command and its dependencies are installed in the image or during task `setup`; URL-based entries connect to an existing service rather than launching one.

## Artifacts and collect hooks

`artifacts = [...]` and `[[verifier.collect]]` are read from `task.toml` ([Harbor artifact docs](https://www.harborframework.com/docs/run-jobs/results-and-artifacts)). Each entry's `service` selects the source runtime, defaulting to `main`, with additional services resolved from the deployment's native VMs or local Compose project. Missing Harbor artifacts are treated as optional during collection, so your test suite should fail if a required output file is absent (by contrast, native `vf.Artifact` declarations default to required).

Saving a trace writes its collected files alongside `traces.jsonl`, under `artifacts/<trace-id>/`; artifact bytes are excluded from the JSON. `destination` sets the saved path relative to that directory. Without it, files mirror their source paths with the leading `/` removed. For example, `{ source = "/app/report.json", destination = "report.json" }` saves `artifacts/<trace-id>/report.json` and restores `/app/report.json` for grading.

Each trace's artifact directory contains a `manifest.json` recording the source, service, destination, and status (`ok`, `empty`, `skipped`, or `failed`). Conflicting destinations keep the first saved artifact and skip the later one; source-mirrored directories may merge without overwriting files. Artifact roots from different services must not overlap, since they share the grader's filesystem.

One behavioral difference from `harbor run` is worth noting: **A failing collect hook fails the rollout.** Harbor logs a collection failure and continues because it treats collected files as observability artifacts; in verifiers, collected files are inputs to the grader, and ignoring a failed hook would let the verifier score stale or incomplete state.

## Separate verifier environments

Setting `[verifier].environment_mode = "separate"` grades the task in a fresh container that the agent never touched ([Harbor verifier docs](https://www.harborframework.com/docs/tasks/verifier)). The rollout lifecycle collects the solver's declared artifacts and `/logs/artifacts/` while its deployment is alive, stops the workspace before collecting sidecar evidence, tears down the solver deployment, and provisions a fresh grading target. It then restores the artifacts, stages the verifier tests, and records the resulting rewards and metrics onto the solver's trace. Setup, artifact restoration, and scoring retry in fresh targets according to `agent.scoring.retries` (defaulting to two retries) before failing the attempt.

A `[verifier.environment]` that relies on `tests/Dockerfile` without a pre-built `docker_image` must be built, pushed to a registry, and referenced via `docker_image` (or `verifier_image`). Setting `ignore_dockerfile = true` falls back to running the verifier inside the solver's image and logs a warning since that diverges from the task's declared verifier environment. Setting `ignore_separate_verifier = true` forces every task back into shared grading inside the solver's container, trading grading isolation for a single sandbox per task.

## ATIF trajectory export

Some Harbor verifiers (such as RewardKit trajectory checks or benchmarks like APEX-Agents Pro) grade `/logs/agent/trajectory.json` or `/logs/agent/trajectory.atif.jsonl`. By default (`trajectory_source = "harness"`), `HarborTask` leaves trajectory files to the harness program running inside the sandbox.

Set `trajectory_source = "verifiers"` on `HarborTaskConfig` (for example `--env.taskset.task.trajectory-source verifiers`) to export the recorded `vf.Trace` directly into the grading runtime before `/tests/test.sh` runs, so any Verifiers harness works with trajectory-grading verifiers:

```toml
[env.taskset.task]
trajectory_source = "verifiers"
trajectory_format = "both"  # "v1" (default), "v2", or "both"
```

- `v1` writes `/logs/agent/trajectory.json` in `ATIF-v1.8` single-document JSON (compatible with Harbor 0.24+ verifiers and `rubric_inputs.py` readers). Multi-branch traces emit each physical node once without duplicating shared prefixes.
- `v2` writes `/logs/agent/trajectory.atif.jsonl` in `ATIF-v2.0` consolidated `trajectories` NDJSON (`meta` with `manifest`, `session`, `trajectory`, and `step` lines). Each branch in `trace.nodes` maps onto its own ATIF v2.0 `trajectory` with Delta Mode (`parent_steps_excluded: true`) for shared-prefix forks and semantic parent links for compaction/subagent roots.
- `both` writes both files so a single grading box supports v1.x and v2.0 consumers simultaneously.

The underlying converters are also exported directly as `vf.trace_to_atif_v1(trace)`, `vf.trace_to_atif_v2(trace)`, and `vf.encode_atif(trace, version="v1" | "v2")`.

## Limitations

verifiers does not yet support every Harbor feature. The main current limitations are:

- Outside Compose, container `ENTRYPOINT`s are replaced with a keepalive process, so services required by the task or by `[environment.healthcheck]` must be started during setup rather than relying on the image entrypoint.
- A restricted shared-box verifier beside a public agent phase grades with open network: the box started without a policy. Use separate verification (`environment_mode = "separate"`) when such a grader needs its own policy or runtime.
- Verifier images defined via `tests/Dockerfile` must be built and published in advance.
- [Multi-step tasks](https://www.harborframework.com/docs/tasks/multi-step) are not supported.
