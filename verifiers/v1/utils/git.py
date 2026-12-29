"""Persist an agent's final git patch into `trace.info` at finalize time.

SWE-style tasksets call `capture_patch` from `Task.finalize` — after the harness
finishes, while the runtime is live, before scoring mutates the repo (restoring
test files, switching commits) — so the diff is exactly what the agent produced,
including edits to test files (intentional: they reveal reward hacking), and
excluding whatever `snapshot_untracked` recorded before the agent started.

The diff is taken against `base_commit` when the caller has one — a dataset row
field, or a SHA recorded with `resolve_head` at setup time and kept in host
memory (never the sandbox, where an agent could tamper with it) — so commits the
agent made are included. Bare `HEAD` is the fallback of last resort and misses
agent commits.
"""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING

from verifiers.v1.errors import SandboxError

if TYPE_CHECKING:
    from verifiers.v1.runtimes import Runtime
    from verifiers.v1.trace import Trace

PATCH_CAP_BYTES = 2_000_000
"""Truncate captured patches beyond this size; `info["patch_truncated"]` marks it."""

# Keep the first byte past the cap to detect truncation. Drain the rest so Git
# can finish and report errors even for patches larger than the pipe buffer.
_DIFF = r"""
patch=$1
limit=$2
shift 2
rm -f "$patch"
git add -A
add_rc=$?
# With no pathspec this would unstage everything. Exclusions are best effort.
if [ "$#" -gt 0 ]; then git --literal-pathspecs reset -q -- "$@"; fi

# POSIX sh reports only the last pipeline status. Return Git's status on fd 3.
diff_rc=$(
    exec 3>&1
    { git -c core.quotepath=off diff --cached --binary "$VF_DIFF_BASE"; echo "$?" >&3; } |
    { head -c "$limit" > "$patch"; rc=$?; cat >/dev/null; exit "$rc"; }
)
head_rc=$?
# Always unstage, including when add or diff failed, before another checkout.
git reset -q
reset_rc=$?
[ "$add_rc" -eq 0 ] || exit "$add_rc"
[ "$reset_rc" -eq 0 ] || exit "$reset_rc"
[ "$diff_rc" = 0 ] || exit "${diff_rc:-1}"
exit "$head_rc"
"""


async def resolve_head(runtime: Runtime, env: dict | None = None) -> str:
    """The repo's current commit SHA, or "" when unresolvable.

    Call at the end of `setup`, before the agent runs, and keep the result in
    host memory (e.g. a dict on the task keyed by `id(runtime)`) for `finalize`
    to pass as `base_commit` — diffing against a pre-agent SHA is what keeps
    commits the agent makes inside the captured patch.
    """
    result = await runtime.run(["git", "rev-parse", "HEAD"], env or {})
    if result.exit_code != 0:
        return ""
    return (result.stdout or "").strip()


async def snapshot_untracked(runtime: Runtime, env: dict | None = None) -> list[str]:
    """The repo's untracked files, to hand `capture_patch` as `ignore`.

    Call at the end of `setup`, before the agent runs, and keep the result in host
    memory beside `resolve_head`'s SHA. Whatever it lists came with the image, so the
    agent cannot be credited with it, and a patch that carries it fails `git apply` in
    a fresh container of that same image — which is what an isolated grading box is.
    """
    result = await runtime.run(
        ["sh", "-c", "git ls-files --others --exclude-standard -z"], env or {}
    )
    if result.exit_code != 0:
        return []
    return [path for path in (result.stdout or "").split("\0") if path]


async def capture_patch(
    trace: Trace,
    runtime: Runtime,
    base_commit: str = "",
    env: dict | None = None,
    write_path: str | None = None,
    ignore: list[str] | None = None,
) -> None:
    """Snapshot the agent's cumulative diff into `trace.info["patch"]`.

    `ignore` names paths to leave out — pass `snapshot_untracked`'s list from setup, or
    `git add -A` credits the agent with untracked files the image shipped. R2E-Gym boxes
    ship three (`datasets`, `install.sh`, `run_tests.sh`), and a patch carrying them
    fails `git apply` in a fresh container of that very image — which is what an
    isolated grading box is.

    Two failure modes, attributed differently, because they deserve different outcomes.

    A non-zero exit means the box answered and git refused: a stale `index.lock` from a
    killed agent command, a deleted `.git`, a `base_commit` the agent rewrote out of
    existence, a disk it filled. That is the agent's own environment, so it records
    `info["patch_error"]` and lets the rollout score — a run with no patch grades as a
    run that changed nothing, which is the right reward.

    An exception means the box never answered: the sandbox died, the exec timed out,
    the transport dropped. Nothing there is the policy's doing, so it raises. Scoring
    the rollout anyway would feed a zero to training that says only that our
    infrastructure failed.

    `write_path` additionally writes the patch to that path inside the box, for tasks
    graded in a second sandbox. Point it at `vf.ARTIFACTS_DIR` (e.g.
    `/logs/artifacts/patch.diff`) and collection picks it up with no declaration. Leave
    it on the convention sweep rather than declaring it as an `Artifact`: a declared
    path is collected strictly, which would turn an agent-broken repo into a rollout
    error instead of the low score it should earn.
    """
    # Concurrent rollouts can share /tmp. Give each one an unpredictable path.
    capped = f"/tmp/vf_agent_patch_{uuid.uuid4().hex}"
    try:
        result = await runtime.run(
            [
                "sh",
                "-c",
                _DIFF,
                "capture-patch",
                capped,
                str(PATCH_CAP_BYTES + 1),
                *(ignore or []),
            ],
            {**(env or {}), "VF_DIFF_BASE": base_commit or "HEAD"},
        )
        if result.exit_code != 0:
            # Not every runtime raises when the box is gone — Docker returns `docker
            # exec`'s own non-zero result, which is indistinguishable from git failing.
            # One probe on the failure path tells the two apart before we blame anyone.
            if (await runtime.run(["true"], {})).exit_code != 0:
                raise SandboxError(
                    f"patch capture failed and the box stopped answering: "
                    f"{(result.stderr or '').strip()[-300:]}"
                )
            trace.info["patch_error"] = (
                f"exit={result.exit_code} {(result.stderr or '').strip()[-500:]}"
            )
            return
        raw = await runtime.read(capped)
    finally:
        # Unique names don't overwrite each other, so leftovers would accumulate
        # on shared-filesystem runtimes; removal is best-effort by design.
        try:
            await runtime.run(["rm", "-f", capped], env or {})
        except Exception:  # noqa: BLE001, S110 - cleanup must never fail the rollout
            pass
    if len(raw) > PATCH_CAP_BYTES:
        raw = raw[:PATCH_CAP_BYTES]
        trace.info["patch_truncated"] = True
    trace.info["patch"] = raw.decode("utf-8", errors="replace")
    if write_path is not None:
        await runtime.write(write_path, raw)
