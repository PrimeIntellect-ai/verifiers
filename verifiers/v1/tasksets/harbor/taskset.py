"""Harbor tasksets backed by Harbor Hub packages.

The Harbor CLI downloads and caches each task directory. Its verifier runs in the
runtime the harness edited — or, when the task asks for it with
``[verifier].environment_mode = "separate"``, in a second box the agent never
touched, carrying only what the task declared — the rollout provisions and
grades that box. Either way the score lands in
``/logs/verifier/reward.json`` or the legacy ``reward.txt``.

A pullable ``[environment].docker_image`` becomes ``TaskData.image``. Compose can build
its workspace from ``environment/Dockerfile``. Single-container Dockerfile-only
environments are rejected unless ``ignore_dockerfile``
deliberately uses the harness runtime image. Tasks without an environment also use that
image unless ``require_image`` is set. Separate verifiers prefer their own image
or tests build definition, then fall back to the agent environment. Unsupported verifier builds are rejected unless
``ignore_dockerfile`` explicitly selects the fallback image.
"""

import asyncio
import hashlib
import io
import json
import posixpath
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from collections.abc import Iterator
from functools import lru_cache
from pathlib import Path, PurePosixPath
from typing import Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    TypeAdapter,
    ValidationError,
    model_validator,
)

from verifiers.v1.configs.runtime import NetworkPolicyConfig
from verifiers.v1.configs.scoring import ScoringConfig
from verifiers.v1.configs.task import TaskConfig
from verifiers.v1.configs.taskset import TasksetConfig
from verifiers.v1.errors import SandboxError, TaskError
from verifiers.v1.runtimes import Runtime
from verifiers.v1.runtimes.deployment import Deployment
from verifiers.v1.state import State
from verifiers.v1.task import Task, TaskData, TaskResources, TaskTimeout
from verifiers.v1.taskset import Taskset
from verifiers.v1.trace import Trace
from verifiers.v1.utils.artifacts import (
    ARTIFACTS_DIR,
    MAX_ARTIFACT_BYTES,
    Artifact,
    collect,
)
from verifiers.v1.utils.atif import ATIF_V1_PATH, ATIF_V2_PATH, encode_atif
from verifiers.v1.utils.decorators import reward
from verifiers.v1.utils.env import env_references, resolve_env
from verifiers.v1.utils.logging import get_logger

logger = get_logger(__name__)

CACHE = Path.home() / ".cache" / "harbor"
HARBOR_INSTALL_HINT = "uv sync --python 3.12 --extra harbor"
REWARD_JSON = "/logs/verifier/reward.json"
MAX_REWARD_BYTES = 1024 * 1024
MAX_VERIFIER_OUTPUT_CHARS = 16 * 1024
REWARD_JSON_ADAPTER = TypeAdapter(
    dict[str, float],
    config=ConfigDict(strict=True, allow_inf_nan=False),
)

REWARD_SCALAR_ADAPTER = TypeAdapter(
    float, config=ConfigDict(strict=True, allow_inf_nan=False)
)


class HarborTaskConfig(TaskConfig):
    reward_key: str = Field("reward", min_length=1)
    """Named verifier value used as the training reward; other values remain metrics."""
    mcp_servers: list[dict] = Field(default_factory=list)
    """Task-declared connections, bound from HarborData during construction."""
    trajectory_source: Literal["harness", "verifiers"] = "harness"
    """Where verifier-facing ATIF files under ``/logs/agent/`` come from. ``"harness"``
    leaves trajectory export to the harness program; ``"verifiers"`` exports the
    recorded ``vf.Trace`` into the grading runtime before ``/tests/test.sh`` runs."""
    trajectory_format: Literal["v1", "v2", "both"] = "v1"
    """ATIF wire format(s) written when ``trajectory_source == "verifiers"``:
    ``"v1"`` writes ``/logs/agent/trajectory.json`` (ATIF-v1.8 JSON), ``"v2"`` writes
    ``/logs/agent/trajectory.atif.jsonl`` (ATIF-v2.0 NDJSON), and ``"both"`` writes both."""


class HarborConfig(TasksetConfig):
    artifact_max_bytes: int = Field(MAX_ARTIFACT_BYTES, gt=0)
    """Total archive bytes collected from one solver, across all its services."""
    task: HarborTaskConfig = HarborTaskConfig()
    dataset: str = "harbor/hello-world"
    """A Harbor Hub package id ("org/name" or "org/name@ref"), where ref is a
    tag, integer revision, or sha256 digest. Legacy registries selected with `repo`,
    `registry_path`, or `registry_url` use a bare dataset name ("name" or "name@version")."""
    repo: str | None = None
    """Optional Harbor `--repo` registry selector, e.g. "org/repo@ref"."""
    registry_path: Path | None = None
    """Optional Harbor `--registry-path` selector. Local unless `repo` is also set."""
    registry_url: str | None = None
    """Optional Harbor `--registry-url` selector for a raw registry.json URL."""
    path: Path | None = None
    """A local folder of Harbor tasks, read in place of downloading `dataset`: every
    folder under it that holds a `task.toml` is a task."""
    tasks: list[str] | None = None
    """Optional subset of task names to load (None = all)."""
    allow_host_env: list[str] = Field(default_factory=list)
    """Host variable names that task environment and verifier templates may read.
    Even templates with defaults require explicit permission."""
    ignore_timeouts: bool = True
    """Drop each task's declared agent timeout so rollouts use only the configured
    `--env.<agent>.timeout.*` and `--env.timeout.*` limits (none by default). Task agent
    timeouts are authored against Harbor's runtime and confound model capability with inference
    speed; set False to apply them anyway. Verifier timeouts (`[verifier].timeout_sec`) are
    always preserved unless overridden by `--env.<agent>.timeout.scoring`."""
    timeout_multiplier: float = Field(1.0, gt=0)
    """Scale each task's declared verifier timeout, and its agent timeout when
    `ignore_timeouts=False`."""
    resource_multiplier: float = Field(1.0, gt=0)
    """Scale each task's CPU, memory, and disk requests. GPU requests are unchanged."""
    require_image: bool = False
    """For a task with NO declared environment at all (no docker_image, no Dockerfile),
    whether to reject it (True) or run it on the runtime's default image (False). A task
    whose environment is only a `Dockerfile` without Compose is rejected too,
    unless `ignore_dockerfile`."""
    ignore_dockerfile: bool = False
    """Run a task whose environment is only a `Dockerfile` on the harness runtime's image
    instead of rejecting it. The Dockerfile is NOT built, so the task scores against the
    harness image rather than its declared environment — only correct when that image already
    has what the task needs (e.g. you've pointed the runtime at the right image)."""
    ignore_separate_verifier: bool = False
    """Grade every task in the agent's own box, even one whose `[verifier]` asks for a
    separate one. Trades the isolation for a sandbox per task; useful when provisioning
    is the bottleneck. Note what it gives up: the grader becomes reachable by the agent
    that just ran."""

    @model_validator(mode="after")
    def _one_source(self) -> "HarborConfig":
        if self.path is None:
            return self
        # Compared by value: a run's saved config names every field, defaults too.
        others = []
        if self.dataset != type(self).model_fields["dataset"].default:
            others.append("dataset")
        selectors = ("repo", "registry_path", "registry_url")
        others += [name for name in selectors if getattr(self, name) is not None]
        if others:
            raise ValueError(
                "path names where the tasks come from, so it can't be combined with "
                f"{', '.join(others)}"
            )
        return self


class Author(BaseModel):
    name: str | None = None
    email: str | None = None


class CollectHook(BaseModel):
    """One `[[verifier.collect]]` command, run in its service by `finalize`."""

    command: str
    timeout_sec: float = 600.0
    service: str = "main"


class HarborArtifact(Artifact):
    service: str = "main"
    """The Compose service to collect from; the grader restores at the same path."""


class VerifierConfig(BaseModel):
    """The box this task's verifier wants, when it wants one of its own.

    `None` on `HarborData` means shared — grade where the agent worked, which is still
    Harbor's default and every task that says nothing."""

    resources: TaskResources = TaskResources()
    workdir: str | None = None
    env: dict[str, str] = Field(default_factory=dict)
    healthcheck: dict | None = None
    fresh_copy: bool = False
    """Whether this came from Harbor's fresh copy of `[environment]` rather than a
    declared `[verifier.environment]`. A fresh copy inherits the agent box's resolved
    resources; a declared environment states its own, and what it omits falls back to
    the run's rather than to the agent's task-derived values."""
    network: NetworkPolicyConfig = Field(default_factory=NetworkPolicyConfig)
    """What the verifier may reach, from the verifier's network mode. `allow=["*"]` is
    unrestricted; `allow=[]` is Harbor's `no-network` / `allow_internet = false`."""


class HarborData(TaskData):
    """Parsed ``task.toml`` metadata plus the host-side verifier directory.

    Base ``TaskData`` fields hold the prompt, resolved image, timeout, resources,
    name, and description. The remaining fields mirror Harbor metadata.
    """

    keywords: list[str] = Field(default_factory=list)
    authors: list[Author] = Field(default_factory=list)
    difficulty: str | None = None
    category: str | None = None
    tags: list[str] = Field(default_factory=list)
    task_dir: str = ""
    """Host path to the task dir; used to stage tests/ to verify."""
    upload_environment: bool = False
    """Whether to stage environment/ into the workdir."""
    env: dict[str, str] = Field(default_factory=dict)
    """Raw `[environment.env]` templates, resolved only when the runtime starts."""
    healthcheck: dict | None = None
    mcp_servers: list[dict] = Field(default_factory=list)
    """Task-declared MCP servers, preserved for served-task reconstruction."""
    compose_build_dockerfile: bool = False
    """Use environment/Dockerfile when Compose's workspace has no image or build."""
    verifier_image: str | None = None
    """Pullable image for a separate verifier, containing the complete `/tests` suite.
    None keeps the solver image and stages the task package's tests."""
    verifier_env: dict[str, str] = Field(default_factory=dict)
    """Raw [verifier.env] entries (literals or `${VAR}`/`${VAR:-default}` templates).
    Approved host variables are resolved only at scoring time."""
    artifacts: list[HarborArtifact] = Field(default_factory=list)
    collect: list[CollectHook] = Field(default_factory=list)
    """`[[verifier.collect]]` blocks: commands that snapshot runtime state into files
    after the agent stops, so the files can travel to a grading box as artifacts."""
    verifier: VerifierConfig | None = None
    """The verifier's own box, when `[verifier].environment_mode` asks for one. None
    grades in the agent's box."""


class HarborTask(Task[HarborData, State, HarborTaskConfig]):
    """Stage and run Harbor's verifier inside the task's live runtime."""

    config: HarborTaskConfig
    verifier_staged: bool = False

    def __init__(self, data: HarborData, config: HarborTaskConfig | None = None):
        super().__init__(data, config)
        # Each reconstructed row gets its own connections without mutating worker config.
        self.config = self.config.model_copy(update={"mcp_servers": data.mcp_servers})

    @classmethod
    def toolsets(cls, config: HarborTaskConfig):
        from .toolset import HarborMCPAdapter, HarborMCPConfig

        return super().toolsets(config) + [
            HarborMCPAdapter(HarborMCPConfig(server=server))
            for server in config.mcp_servers
        ]

    def deployment_spec(self):
        from verifiers.v1.runtimes.compose import ComposeSpec

        if (Path(self.data.task_dir) / "environment/docker-compose.yaml").is_file():
            return ComposeSpec(
                self.data.task_dir,
                image_override=self.data.image is not None,
                build_dockerfile=self.data.compose_build_dockerfile,
            )
        return super().deployment_spec()

    @property
    def scoring(self) -> ScoringConfig:
        # Keep tasksets that populate verifier_env compatible with the common policy.
        return self.data.scoring.model_copy(
            update={"env": {**self.data.verifier_env, **(self.data.scoring.env or {})}}
        )

    def grading_task(self, runtime: Runtime, *, scoring: ScoringConfig):
        # Custom Harbor verifiers may still pass verifier_env explicitly to run().
        # Give them the merged raw values, without resolving or mutating solver data.
        task = self.with_data(verifier_env=dict(scoring.env or {}), scoring=scoring)
        if scoring.mode == "shared":
            return task.with_data(verifier=None, verifier_image=None)
        if task.data.verifier is None:
            task = task.with_data(
                verifier=VerifierConfig(fresh_copy=True, env=task.data.env)
            )
        if task.data.verifier_image is None:
            task = task.with_data(
                image=runtime.config.image, workdir=runtime.config.workdir
            )
        return type(self)(verifier_box_data(task.data), self.config)

    async def finalize_services(
        self, trace: Trace, targets: dict[str, Runtime]
    ) -> None:
        declared = dict.fromkeys(
            entry.service for entry in (*self.data.collect, *self.data.artifacts)
        )
        if missing := declared.keys() - targets.keys():
            raise TaskError(f"Unknown services: {sorted(missing)}")
        sidecars = {name: targets[name] for name in declared if name != "main"}
        if sidecars:
            await self.finalize(trace, targets["main"], sidecars)

    def runtime_env(self) -> dict[str, str]:
        return resolve_env(self.data.env)

    async def setup(
        self, runtime: Runtime, deployment: Deployment | None = None
    ) -> None:
        if deployment is not None:
            declared = {
                entry.service for entry in (*self.data.collect, *self.data.artifacts)
            }
            if missing := declared - deployment.target_backends.keys():
                raise TaskError(f"Unknown services: {sorted(missing)}")
        if self.data.upload_environment:
            await runtime.write(
                "/tmp/environment.tgz",
                make_tar(Path(self.data.task_dir) / "environment"),
            )
            result = await runtime.run(
                [
                    "sh",
                    "-c",
                    "tar --no-same-owner -xzf /tmp/environment.tgz && rm /tmp/environment.tgz",
                ],
                {},
            )
            if result.exit_code:
                raise RuntimeError(
                    f"environment setup failed (exit {result.exit_code}): "
                    f"{(result.stderr or result.stdout).strip()[-500:]}"
                )
        if self.data.healthcheck is not None:
            await self.wait_for_health(runtime, self.data.healthcheck)

    async def wait_for_health(self, runtime: Runtime, healthcheck: dict) -> None:
        from harbor.environments.base import HealthcheckError
        from harbor.models.task.config import HealthcheckConfig

        healthcheck = HealthcheckConfig.model_validate(healthcheck)
        start_period_end = time.monotonic() + healthcheck.start_period_sec
        failures = 0
        while True:
            in_start_period = time.monotonic() < start_period_end
            try:
                async with asyncio.timeout(healthcheck.timeout_sec):
                    if (
                        await runtime.run(["sh", "-c", healthcheck.command], {})
                    ).exit_code == 0:
                        return
            except TimeoutError:
                pass

            if not in_start_period:
                failures += 1
                if failures >= healthcheck.retries:
                    raise HealthcheckError(
                        f"Healthcheck failed after {healthcheck.retries} consecutive "
                        f"retries: {healthcheck.command}"
                    )
            await asyncio.sleep(
                healthcheck.start_interval_sec
                if in_start_period
                else healthcheck.interval_sec
            )

    async def finalize(
        self,
        trace: Trace,
        runtime: Runtime,
        sidecars: dict[str, Runtime] | None = None,
    ) -> None:
        """Run collect hooks in authored order, then add artifacts to the trace, for
        main or, when given, the named sidecars.

        Harbor runs main's after the agent phase, which is exactly what `finalize`
        means. The rollout collects sidecars once main has stopped.

        Strict, unlike `harbor run`, which logs a failed hook and carries on: there the
        output is observability, here it is a grading input, and a silently absent file
        makes the verifier score a stale state instead of failing loudly.
        """
        runtimes = sidecars or {"main": runtime}
        for hook in [hook for hook in self.data.collect if hook.service in runtimes]:
            try:
                result = await asyncio.wait_for(
                    runtimes[hook.service].run(["sh", "-c", hook.command], {}),
                    hook.timeout_sec,
                )
            except TimeoutError as exc:
                raise RuntimeError(
                    f"collect hook timed out after {hook.timeout_sec}s: {hook.command}"
                ) from exc
            if result.exit_code:
                detail = (result.stderr or result.stdout).strip()[-500:]
                raise RuntimeError(
                    f"collect hook failed (exit {result.exit_code}): "
                    f"{hook.command}\n{detail}"
                )
        for service, source_runtime in runtimes.items():
            used = sum(len(data or b"") for data in trace.state.artifacts.values())
            artifacts: list[Artifact] = [
                artifact
                for artifact in self.data.artifacts
                if artifact.service == service
            ]
            if self.config.trajectory_source == "verifiers" and service == "main":
                # Verifiers exports ATIF directly into the grading box, so skip
                # collecting harness-written trajectory files from the solver
                # (both direct declarations and ancestor directory artifacts).
                workdir = PurePosixPath(
                    getattr(source_runtime.config, "workdir", "") or "/"
                )
                skipped = (
                    PurePosixPath(ATIF_V1_PATH),
                    PurePosixPath(ATIF_V2_PATH),
                )
                filtered: list[Artifact] = []
                for artifact in artifacts:
                    resolved = PurePosixPath(
                        posixpath.normpath(str(workdir / artifact.source))
                    )
                    if resolved in skipped:
                        continue
                    extra_excludes = [
                        str(target).lstrip("/")
                        for target in skipped
                        if target.is_relative_to(resolved)
                        and str(target).lstrip("/") not in artifact.exclude
                    ]
                    if extra_excludes:
                        artifact = artifact.model_copy(
                            update={"exclude": [*artifact.exclude, *extra_excludes]}
                        )
                    filtered.append(artifact)
                artifacts = filtered
            collected = await collect(
                source_runtime,
                artifacts,
                max_bytes=self.data.artifact_max_bytes - used,
                sweep=service == "main",
            )
            # Every service restores into the grader's one filesystem.
            roots = [PurePosixPath(root) for root in trace.state.artifacts]
            for source in map(PurePosixPath, collected):
                if any(
                    source.is_relative_to(root) or root.is_relative_to(source)
                    for root in roots
                ):
                    raise RuntimeError(
                        f"artifact {str(source)!r} overlaps another service's"
                    )
            trace.state.artifacts.update(collected)

    async def stage_verifier(self, trace: Trace, runtime: Runtime) -> None:
        if self.scoring.mode == "isolated" and any(
            PurePosixPath(root).is_relative_to("/tests")
            for root in trace.state.artifacts
        ):
            raise TaskError("Harbor artifacts cannot restore into /tests")
        await self.stage_tests(runtime, wipe=self.data.verifier is not None)
        await self.stage_trajectory(trace, runtime)
        self.verifier_staged = True

    async def stage_trajectory(self, trace: Trace, runtime: Runtime) -> None:
        """Export ``trace`` to ``/logs/agent/`` when ``trajectory_source == "verifiers"``."""
        if self.config.trajectory_source != "verifiers":
            return
        targets: list[tuple[str, bytes]] = []
        try:
            if self.config.trajectory_format in ("v1", "both"):
                targets.append((ATIF_V1_PATH, encode_atif(trace, version="v1")))
            if self.config.trajectory_format in ("v2", "both"):
                targets.append((ATIF_V2_PATH, encode_atif(trace, version="v2")))
        except ValueError as exc:
            raise TaskError(f"Harbor ATIF trajectory export failed: {exc}") from exc

        total_bytes = sum(len(payload) for _, payload in targets) + sum(
            len(data or b"") for data in trace.state.artifacts.values()
        )
        if total_bytes > self.data.artifact_max_bytes:
            raise TaskError(
                "Harbor ATIF trajectory and artifacts exceed artifact_max_bytes"
            )

        setup = (
            runtime.with_user("root")
            if runtime.backend.SUPPORTS_USER_SWITCHING
            else runtime
        )
        # In shared grading, the agent controls /logs and /logs/agent. Refuse a
        # symlinked /logs (which stage_tests shares with /logs/verifier) and
        # replace any symlink or non-directory at /logs/agent before chmod/write.
        prepare = (
            "if [ -L /logs ] || { [ -e /logs ] && [ ! -d /logs ]; }; then "
            'echo "/logs must be a real directory" >&2; exit 1; fi && '
            "mkdir -p /logs && "
            "if [ -L /logs/agent ] || { [ -e /logs/agent ] && [ ! -d /logs/agent ]; }; "
            "then rm -f /logs/agent || exit 1; fi && "
            "mkdir -p /logs/agent && chmod 777 /logs/agent && "
            f"rm -rf {ATIF_V1_PATH} {ATIF_V2_PATH}"
        )
        result = await setup.run(["sh", "-c", prepare], {})
        if result.exit_code:
            raise TaskError(
                f"staging trajectory directory failed (exit {result.exit_code}): "
                f"{(result.stderr or result.stdout).strip()[-500:]}"
            )
        for path, payload in targets:
            await setup.write(path, payload)
        chmod = await setup.run(["chmod", "a+r", *(path for path, _ in targets)], {})
        if chmod.exit_code:
            raise TaskError(
                f"staging trajectory permissions failed (exit {chmod.exit_code}): "
                f"{(chmod.stderr or chmod.stdout).strip()[-500:]}"
            )

    async def stage_tests(self, runtime: Runtime, wipe: bool = False) -> None:
        """Use a dedicated verifier image's tests, or stage the task package's tests.

        Raises rather than scoring stale state: a leftover reward file — planted by
        the agent or shipped in the image — must be gone before `test.sh` runs, so a
        removal that fails must not fall through to reading it.
        """
        # Harbor's dedicated verifier image owns the complete test suite and its
        # dependencies. Mixing it with packaged tests can retain obsolete helpers.
        stage = "test -f /tests/test.sh"
        clear = ""
        setup = (
            runtime.with_user("root")
            if runtime.backend.SUPPORTS_USER_SWITCHING
            else runtime
        )
        if self.data.verifier is None or self.data.verifier_image is None:
            owner = ""
            if runtime.backend.SUPPORTS_USER_SWITCHING:
                identity = await runtime.run(["sh", "-c", "id -u; id -g"], {})
                ids = identity.stdout.split()
                if (
                    identity.exit_code
                    or len(ids) != 2
                    or not all(value.isdigit() for value in ids)
                ):
                    raise TaskError(
                        f"staging tests failed: could not resolve staging user "
                        f"(exit {identity.exit_code}): "
                        f"{(identity.stderr or identity.stdout).strip()[-500:]}"
                    )
                owner = f" && chown {ids[0]}:{ids[1]} /tests && chmod u+rwx /tests"
            # The packaged tests must be all that is in /tests: in a shared box the
            # agent may have left a conftest.py or pytest.ini there, which the tests
            # would load. An existing directory is emptied in place using POSIX sh
            # (preserving any mount point); anything else (a symlink, a file, nothing)
            # is replaced by a fresh directory. Ownership is set to the staging user
            # when switching from root, so a pre-existing /tests (e.g. mode 0700 owned
            # by agent_user) or missing /tests never blocks the non-root unpack.
            # Also clear /tmp/tests.tgz first so an agent-planted file or symlink at
            # that path cannot be written through by `runtime.write`.
            clear = (
                "if [ -d /tests ] && [ ! -L /tests ]; then "
                "for p in /tests/* /tests/.[!.]* /tests/..?*; do "
                'if [ -e "$p" ] || [ -L "$p" ]; then rm -rf -- "$p" || exit 1; fi; '
                "done; "
                "else rm -f /tests && mkdir /tests; fi"
                f"{owner} && rm -rf /tmp/tests.tgz && "
            )
            # The archive holds the hidden tests: left in /tmp, it stays readable by
            # whatever `test.sh` runs as another user, however /tests is protected.
            stage = "tar -xzf /tmp/tests.tgz -C /tests && rm -f /tmp/tests.tgz"
        # Verifier subprocesses can use different users; opening their log directory
        # requires its owner or root, even when it is already writable. A grading box
        # of its own starts with an empty log directory: anything already there came
        # from the image or from the agent's restored artifacts, not from this grader.
        isolated = wipe or self.scoring.mode == "isolated"
        prepare = (
            f"{clear}{'rm -rf /logs/verifier && ' if isolated else ''}"
            f"mkdir -p /logs/verifier {ARTIFACTS_DIR} && "
            f"chmod 777 /logs/verifier {ARTIFACTS_DIR}"
        )
        result = await setup.run(["sh", "-c", prepare], {})
        if result.exit_code:
            raise TaskError(
                f"staging tests failed (exit {result.exit_code}): "
                f"{(result.stderr or result.stdout).strip()[-500:]}"
            )
        if clear:
            await runtime.write(
                "/tmp/tests.tgz", make_tar(Path(self.data.task_dir) / "tests")
            )
        result = await runtime.run(
            [
                "sh",
                "-c",
                f"rm -f /logs/verifier/reward.json /logs/verifier/reward.txt && {stage}",
            ],
            {},
        )
        if result.exit_code:
            raise TaskError(
                f"staging tests failed (exit {result.exit_code}): "
                f"{(result.stderr or result.stdout).strip()[-500:]}"
            )

    def passed(self, trace: Trace) -> bool:
        # Harbor verifiers write 1 for a solved task; a partial score passes only at full credit.
        reward = trace.rewards.get(self.config.reward_key)
        return reward is not None and reward.score >= 1.0

    @reward(weight=1.0)
    async def solved(self, runtime: Runtime, trace: Trace) -> float | dict[str, float]:
        if self.data.verifier is not None:
            if not self.verifier_staged:
                raise TaskError(
                    f"task {self.data.name!r} declares a separate verifier "
                    '([verifier].environment_mode = "separate"); grade it through '
                    "the standard task execution lifecycle, or force shared "
                    "grading with --taskset.ignore-separate-verifier"
                )
        else:
            # Grading is trusted: unless scoring declares its network, a shared-box
            # verifier must not inherit the agent phase's network restrictions (Harbor
            # test scripts install their tools).
            if self.scoring.network is None:
                await runtime.set_network(NetworkPolicyConfig())
            if not self.verifier_staged:
                await self.stage_tests(runtime)
                await self.stage_trajectory(trace, runtime)
        return await self.run_verifier(runtime, trace)

    async def run_verifier(
        self, runtime: Runtime, trace: Trace
    ) -> float | dict[str, float]:
        # By absolute path, in the runtime's configured workdir: Harbor execs the
        # script the same way, and scripts do grade the agent's work at `$PWD`.
        # The reward file is authoritative even when the script exits nonzero.
        result = await runtime.run(
            ["bash", "/tests/test.sh"],
            resolve_env(
                {
                    key: value
                    for key, value in (self.scoring.env or {}).items()
                    if key not in runtime.env
                }
            ),
        )
        trace.info.setdefault("scoring_diagnostics", {})["harbor"] = {
            "exit_code": result.exit_code,
            "stdout": result.stdout[-MAX_VERIFIER_OUTPUT_CHARS:],
            "stderr": result.stderr[-MAX_VERIFIER_OUTPUT_CHARS:],
            "stdout_truncated": len(result.stdout) > MAX_VERIFIER_OUTPUT_CHARS,
            "stderr_truncated": len(result.stderr) > MAX_VERIFIER_OUTPUT_CHARS,
        }
        scores = await self.read_reward_json(runtime)
        if scores is None:
            try:
                value = (
                    (
                        await runtime.read(
                            "/logs/verifier/reward.txt", max_bytes=MAX_REWARD_BYTES
                        )
                    )
                    .decode()
                    .strip()
                )
                scores = {"reward": REWARD_SCALAR_ADAPTER.validate_python(float(value))}
            except (SandboxError, OSError, ValueError) as exc:
                raise TaskError(
                    "Harbor verifier produced no reward.json and no valid reward.txt "
                    f"(exit {result.exit_code}): "
                    f"{(result.stderr or result.stdout).strip()[-500:]}"
                ) from exc
        key = self.config.reward_key
        if key not in scores:
            raise TaskError(
                f"Harbor verifier reward key {key!r} is missing; "
                f"available keys: {sorted(scores)}. "
                "Set task.reward_key to select a named verifier reward."
            )
        trace.record_metrics(
            {name: value for name, value in scores.items() if name != key}
        )
        return {key: scores[key]}

    async def read_reward_json(self, runtime: Runtime) -> dict[str, float] | None:
        """JSON takes precedence whenever present; invalid or unreadable JSON fails.

        Only absence permits text fallback. Reads remain bounded at the source.
        """
        exists = await runtime.run(
            ["sh", "-c", 'test -e "$1" || test -L "$1"', "vf-reward", REWARD_JSON], {}
        )
        if exists.exit_code == 1:
            return None
        if exists.exit_code:
            raise TaskError(f"Cannot inspect Harbor reward file {REWARD_JSON}")
        try:
            return REWARD_JSON_ADAPTER.validate_json(
                await runtime.read(REWARD_JSON, max_bytes=MAX_REWARD_BYTES)
            )
        except (SandboxError, OSError, ValidationError) as exc:
            raise TaskError(
                "Harbor verifier produced invalid or unreadable reward.json; "
                "expected an object of finite numeric rewards"
            ) from exc


def verifier_box_data(data: HarborData) -> HarborData:
    """The verifier's box, declared as task data — the rollout resolves the
    grading runtime from it (image, workdir, resources, network policy), exactly
    as the solver's box resolves from the solver task's.

    Which box follows Harbor: a declared `[verifier.environment]` states its own
    image, workdir, and resources, and what it omits is the run's default; a
    fresh copy of `[environment]` keeps the task's own. The verifier's network
    policy applies either way."""
    verifier = data.verifier
    if verifier is None:
        raise TaskError(f"task {data.name!r} declares no separate verifier")
    fresh = verifier.fresh_copy
    return data.model_copy(
        update={
            "name": f"{data.name} (verifier)",
            "image": data.verifier_image
            if data.verifier_image is not None
            else data.image,
            "workdir": data.workdir if fresh else verifier.workdir,
            "resources": data.resources if fresh else verifier.resources,
            "upload_environment": data.upload_environment
            if data.verifier_image is None
            else False,
            "env": {
                **verifier.env,
                **(
                    dict.fromkeys(data.scoring.judge.env, "")
                    if data.scoring.judge is not None
                    else {}
                ),
            },
            "healthcheck": verifier.healthcheck,
            "skills": [],
            "mcp_servers": [],
            "network": verifier.network,
        }
    )


def harbor_network(network) -> NetworkPolicyConfig:
    """A Harbor network mode as a network policy: `public` is unrestricted, and the
    other modes allow only their hosts (none for `no-network`)."""
    from harbor.models.task.config import NetworkMode

    if network.network_mode == NetworkMode.PUBLIC:
        return NetworkPolicyConfig()
    return NetworkPolicyConfig(allow=list(network.allowed_hosts))


def shared_grading_network(parsed) -> NetworkPolicyConfig | None:
    """The network a shared-box verifier grades under: Harbor's verifier phase policy,
    or the `[environment]` baseline when the phase declares none. None opens the box for
    grading, as for a public verifier. A restricted verifier beside a public agent phase
    also grades open: its box started without a policy, so it cannot take one."""
    from harbor.models.task.config import NetworkMode

    baseline = parsed.environment.resolve_baseline()
    grading = parsed.verifier.explicit_phase_policy() or baseline
    if grading.network_mode == NetworkMode.PUBLIC:
        return None
    agent = parsed.agent.explicit_phase_policy() or baseline
    if agent.network_mode == NetworkMode.PUBLIC:
        logger.warning(
            "Harbor task declares a %s verifier beside a public agent phase; shared "
            "grading cannot restrict a box that started open, so it grades with open "
            "network",
            grading.network_mode.value,
        )
        return None
    return harbor_network(grading)


def task_resources(environment, multiplier: float) -> TaskResources:
    """Harbor environment resource requests, scaled, as `TaskResources`.

    Harbor declares CPU counts and MB sizes; `TaskResources` wants counts and GB.
    GPU requests are never scaled.
    """
    return TaskResources(
        cpu=environment.cpus * multiplier if environment.cpus else None,
        memory=environment.memory_mb / 1024 * multiplier
        if environment.memory_mb
        else None,
        gpu=(
            f"{environment.gpu_types[0]}:{environment.gpus}"
            if environment.gpu_types
            else str(environment.gpus)
        )
        if environment.gpus
        else None,
        disk=environment.storage_mb / 1024 * multiplier
        if environment.storage_mb
        else None,
    )


def harbor_cli() -> str:
    scripts_dir = Path(sys.executable).parent
    harbor_bin = shutil.which("harbor", path=str(scripts_dir))
    if harbor_bin is None:
        raise RuntimeError(
            "Harbor tasksets require the Harbor CLI from the `harbor` extra. "
            f"Install it with: `{HARBOR_INSTALL_HINT}`"
        )
    return harbor_bin


def cache_dir(config: HarborConfig) -> Path:
    selector_parts = [config.dataset]
    if config.repo is not None:
        selector_parts.extend(("repo", config.repo))
    if config.registry_path is not None:
        registry_path = (
            config.registry_path
            if config.repo is not None
            else config.registry_path.expanduser().resolve()
        )
        selector_parts.extend(("registry_path", str(registry_path)))
    if config.registry_url is not None:
        selector_parts.extend(("registry_url", config.registry_url))

    # The readable prefix alone cannot distinguish e.g. org/data_set from
    # org/data@set. Never trust an older directory without a selector digest.
    prefix = re.sub(r"[^A-Za-z0-9_-]", "_", config.dataset)[:64]
    digest = hashlib.sha256(json.dumps(selector_parts).encode()).hexdigest()
    return CACHE / "verifiers-v2" / f"{prefix}-{digest}"


def download_command(config: HarborConfig, output_dir: Path) -> list[str]:
    command = [
        harbor_cli(),
        "download",
        config.dataset,
        "--export",
        "-o",
        str(output_dir),
    ]
    if config.repo is not None:
        command.extend(["--repo", config.repo])
    if config.registry_path is not None:
        registry_path = (
            config.registry_path
            if config.repo is not None
            else config.registry_path.expanduser()
        )
        command.extend(["--registry-path", str(registry_path)])
    if config.registry_url is not None:
        command.extend(["--registry-url", config.registry_url])
    return command


def dataset_dir(config: HarborConfig) -> Path:
    """Download/cache a Hub or legacy-registry package selected by the config."""
    out = cache_dir(config)
    if out.is_dir():
        return out

    out.parent.mkdir(parents=True, exist_ok=True)
    # Publish only a complete CLI export to the cache.
    with tempfile.TemporaryDirectory(dir=out.parent) as temp:
        export_dir = Path(temp) / "export"
        command = download_command(config, export_dir)
        try:
            subprocess.run(command, check=True, capture_output=True, text=True)
        except subprocess.CalledProcessError as exc:
            message = (
                f"Harbor download failed for {config.dataset!r} with exit code "
                f"{exc.returncode}"
            )
            outputs = [
                output.strip()
                for output in (exc.stdout, exc.stderr)
                if isinstance(output, str) and output.strip()
            ]
            if output := "\n".join(outputs):
                message = f"{message}:\n{output}"
            raise RuntimeError(message) from exc
        try:
            export_dir.rename(out)
        except OSError:
            if out.is_dir():
                return out
            raise
    return out


def local_dir(path: Path) -> Path:
    """The local folder `path` names, read where it is."""
    root = path.expanduser().resolve()
    if not root.is_dir():
        raise ValueError(f"path {str(path)!r} is not a folder")
    return root


def resolve_image(
    task_dir: Path,
    image: str | None,
    require_image: bool,
    ignore_dockerfile: bool = False,
    *,
    verifier: bool = False,
) -> str | None:
    """Choose a pullable image without silently ignoring a declared Dockerfile.

    ``None`` lets Compose select its workspace image, otherwise keeps the harness
    image for the solver, or the solver image for a separate verifier.
    A declared verifier environment without an image implies
    a dedicated build only when the resolved definition contains one.
    """
    if image:
        return image
    compose = task_dir / "environment" / "docker-compose.yaml"
    if not verifier and compose.is_file():
        from verifiers.v1.utils.compose import load_compose

        main = load_compose(compose.read_bytes())["services"].get("main", {})
        if (
            main.get("image")
            or "build" in main
            or (not ignore_dockerfile and (compose.parent / "Dockerfile").is_file())
        ):
            return None
    section = "verifier.environment" if verifier else "environment"
    dockerfile = "tests/Dockerfile" if verifier else "environment/Dockerfile"
    if verifier and not (task_dir / dockerfile).is_file():
        dockerfile = "tests/docker-compose.yaml"
    if verifier or (task_dir / dockerfile).exists():
        if ignore_dockerfile:
            if verifier:
                logger.warning(
                    "%s: [%s] names no docker_image — grading in the agent's "
                    "image rather than building %s, so the verifier runs somewhere "
                    "the task never declared",
                    task_dir.name,
                    section,
                    dockerfile,
                )
            return None
        raise ValueError(
            f"{task_dir.name}: [{section}] needs a pullable docker_image instead of "
            f"building {dockerfile} — building Dockerfiles isn't supported, so this "
            "task can't run (it would otherwise score against the wrong default image). "
            "Pass --env.taskset.ignore-dockerfile to load it with a fallback image, "
            "then override the task's image or verifier_image with a pre-built image."
        )
    if require_image:
        raise ValueError(
            f"{task_dir.name}: no [{section}].docker_image and require_image=True"
        )
    return None


def parse_task(task_dir: Path, idx: int, harbor_config: HarborConfig) -> HarborData:
    # Harbor is optional, so imports stay deferred until a Harbor task loads.
    from harbor.environments.definition import should_upload_environment_dir
    from harbor.models.task.task import Task as HarborModelTask
    from harbor.models.task.verifier_mode import resolve_verifier_environment_definition

    harbor_task = HarborModelTask(task_dir)
    parsed = harbor_task.config
    if parsed.steps:
        raise ValueError(
            f"{task_dir.name}: multi-step Harbor tasks are not supported; "
            "select single-step tasks with --taskset.tasks"
        )
    artifacts, hooks, verifier = parse_verifier_extras(task_dir, parsed, harbor_config)
    environment = parsed.environment
    # Check task declarations before scoring merges them with evaluator settings.
    requested = env_references(environment.env) | env_references(parsed.verifier.env)
    if verifier is not None:
        requested.update(env_references(verifier.env))
    unapproved = requested.difference(harbor_config.allow_host_env)
    if unapproved:
        raise ValueError(
            f"{task_dir.name}: Harbor task requests unapproved host environment "
            f"variables {sorted(unapproved)!r}. Review the task before allowing "
            "names with --env.taskset.allow-host-env (vf-run) or "
            "--taskset.allow-host-env (vf-validate and vf-debug)."
        )
    image = resolve_image(
        task_dir,
        environment.docker_image,
        harbor_config.require_image,
        harbor_config.ignore_dockerfile,
    )
    definition = (
        resolve_verifier_environment_definition(parsed, harbor_task.paths)
        if verifier is not None
        else None
    )
    verifier_image = (
        resolve_image(
            task_dir,
            definition.config.docker_image,
            require_image=True,
            ignore_dockerfile=harbor_config.ignore_dockerfile,
            verifier=True,
        )
        if definition is not None and definition.bundled_tests
        else None
    )
    environment_dir = task_dir / "environment"
    upload_environment = should_upload_environment_dir(
        environment_dir,
        docker_image=image,
    )
    network = parsed.agent.explicit_phase_policy() or environment.resolve_baseline()
    task, meta = parsed.task, parsed.metadata
    authors = (
        [Author(name=author.name, email=author.email) for author in task.authors]
        if task
        else []
    )
    agent_timeout = (
        None
        if harbor_config.ignore_timeouts
        else (
            parsed.agent.timeout_sec
            if "timeout_sec" in parsed.agent.model_fields_set
            else None
        )
    )
    scoring_timeout = (
        parsed.verifier.timeout_sec
        if "timeout_sec" in parsed.verifier.model_fields_set
        else None
    )
    return HarborData(
        idx=idx,
        scoring=ScoringConfig(
            mode="isolated" if verifier is not None else "shared",
            network=None if verifier is not None else shared_grading_network(parsed),
        ),
        artifact_max_bytes=harbor_config.artifact_max_bytes,
        name=harbor_task.name,
        description=task.description if task else None,
        prompt=harbor_task.instruction.strip(),
        image=image,
        workdir=environment.workdir,
        agent_user=None if parsed.agent.user is None else str(parsed.agent.user),
        network=harbor_network(network),
        timeout=TaskTimeout(
            agent=agent_timeout * harbor_config.timeout_multiplier
            if agent_timeout is not None
            else None,
            scoring=scoring_timeout * harbor_config.timeout_multiplier
            if scoring_timeout is not None
            else None,
        ),
        resources=task_resources(environment, harbor_config.resource_multiplier),
        keywords=task.keywords if task else [],
        authors=authors,
        difficulty=meta.get("difficulty"),
        category=meta.get("category"),
        tags=meta.get("tags", []),
        task_dir=str(task_dir),
        compose_build_dockerfile=not harbor_config.ignore_dockerfile,
        upload_environment=upload_environment,
        skills=[{"runtime": environment.skills_dir}] if environment.skills_dir else [],
        **environment.model_dump(
            include={"env", "healthcheck", "mcp_servers"}, mode="json"
        ),
        verifier_image=verifier_image,
        verifier_env=parsed.verifier.env,
        artifacts=artifacts,
        collect=hooks,
        verifier=verifier,
    )


def parse_verifier_extras(
    task_dir: Path, parsed, harbor_config: HarborConfig
) -> tuple[list[HarborArtifact], list[CollectHook], VerifierConfig | None]:
    """Harbor's `artifacts`, `[[verifier.collect]]` blocks, and verifier environment,
    narrowed to what verifiers' verifier-runtime integration can honor.

    The convention dir is deliberately not prepended here (Harbor's
    `with_convention_entry` would): collection injects it itself, as an optional sweep.
    Prepending it would make it an explicitly declared entry, and declared entries are
    required — which would fail every task that never writes there.
    """
    from harbor.models.task.artifacts import (
        effective_artifact_service,
        normalize_artifact_entries,
    )

    verifier = parsed.verifier
    if verifier.user is not None:
        raise ValueError(f"{task_dir.name}: [verifier].user is not supported")

    artifacts: list[HarborArtifact] = []
    for entry in normalize_artifact_entries(parsed.artifacts):
        artifacts.append(
            HarborArtifact(
                source=entry.source,
                destination=entry.destination,
                service=effective_artifact_service(entry),
                exclude=list(entry.exclude or []),
                required=False,
            )
        )

    hooks: list[CollectHook] = []
    for hook in verifier.collect:
        if hook.user is not None:
            raise ValueError(
                f"{task_dir.name}: collect hook `user` is not supported "
                "(commands run as the runtime's default user)"
            )
        hooks.append(
            CollectHook(
                command=hook.command, timeout_sec=hook.timeout_sec, service=hook.service
            )
        )
    services = {entry.service for entry in (*artifacts, *hooks)} - {"main"}
    if services:
        compose = task_dir / "environment" / "docker-compose.yaml"
        declared: set[str] = set()
        if compose.is_file():
            from verifiers.v1.utils.compose import load_compose

            declared = set(load_compose(compose.read_bytes())["services"])
        if missing := services - declared:
            raise ValueError(
                f"{task_dir.name}: artifacts or collect hooks target services "
                f"{sorted(missing)} that environment/docker-compose.yaml does not declare"
            )

    return artifacts, hooks, parse_verifier_environment(task_dir, parsed, harbor_config)


def parse_verifier_environment(
    task_dir: Path, parsed, harbor_config: HarborConfig
) -> VerifierConfig | None:
    """The box Harbor wants this task's verifier in, or None to grade in the agent's.

    Harbor resolves `[verifier.environment]` if declared, else a deep copy of
    `[environment]` — so a mode-only `separate` lands on the task's own image and needs
    nothing but a second box. A declared environment is the case that can name a
    different image or only override resources. Image selection is resolved separately
    by Harbor: verifier image, tests build definition, then the agent environment.
    """
    from harbor.models.task.config import TaskOS
    from harbor.models.task.paths import TaskPaths
    from harbor.models.task.verifier_mode import (
        VerifierEnvironmentMode,
        resolve_task_verifier_mode,
        resolve_verifier_environment_definition,
    )

    if resolve_task_verifier_mode(parsed) != VerifierEnvironmentMode.SEPARATE:
        return None
    if harbor_config.ignore_separate_verifier:
        logger.warning(
            "%s: asks for a separate verifier; grading in the agent's box anyway "
            "(--taskset.ignore-separate-verifier)",
            task_dir.name,
        )
        return None

    definition = resolve_verifier_environment_definition(parsed, TaskPaths(task_dir))
    if definition is None:  # unreachable while the mode is SEPARATE
        raise ValueError(f"{task_dir.name}: separate verifier resolved no environment")
    environment = definition.config
    declared = parsed.verifier.environment is not None
    unsupported = [field for field in ("tpu",) if getattr(environment, field, None)]
    if environment.os != TaskOS.LINUX or unsupported:
        raise ValueError(
            f"{task_dir.name}: verifier environment declares "
            f"{unsupported or environment.os}, which verifiers' verifier-runtime "
            "integration cannot honor"
        )

    network = parsed.verifier.explicit_phase_policy() or environment.resolve_baseline()
    return VerifierConfig(
        # A declared environment states its own resources; what it leaves out is the
        # run's default, not the agent task's. A fresh copy is the task's environment,
        # so it keeps whatever the agent box resolved to.
        resources=(
            task_resources(environment, harbor_config.resource_multiplier)
            if declared
            else TaskResources()
        ),
        workdir=environment.workdir if declared else None,
        **environment.model_dump(include={"env"}, mode="json"),
        # An agent service healthcheck does not apply to a separate grader image.
        healthcheck=(
            environment.healthcheck.model_dump(mode="json")
            if environment.healthcheck is not None
            and (declared or not definition.bundled_tests)
            else None
        ),
        fresh_copy=not declared,
        network=harbor_network(network),
    )


# Downloaded task directories are immutable. Cache the current task's environment
# and tests to bound memory while reusing both archives across rollouts.
@lru_cache(maxsize=2)
def make_tar(directory: Path) -> bytes:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as tar:
        for item in sorted(directory.iterdir()):
            tar.add(item, arcname=item.name)
    return buffer.getvalue()


class HarborTaskset(Taskset[HarborTask, HarborConfig]):
    def load(self) -> Iterator[HarborTask]:
        path = self.config.path
        root = local_dir(path) if path is not None else dataset_dir(self.config)
        task_dirs = [
            toml_path.parent
            for toml_path in sorted(root.rglob("task.toml"))
            if (self.config.tasks is None or toml_path.parent.name in self.config.tasks)
        ]
        if not task_dirs:
            raise ValueError(f"no harbor tasks found in {root}")
        for idx, task_dir in enumerate(task_dirs):
            yield HarborTask(parse_task(task_dir, idx, self.config), self.config.task)
