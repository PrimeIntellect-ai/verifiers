"""Host-side helpers for installing a harness's program into a runtime."""

import shlex
import time

from verifiers.v1.runtimes import Runtime
from verifiers.v1.utils.format import format_time
from verifiers.v1.utils.logging import get_logger

logger = get_logger(__name__)

INSTALLED_MARKER = "vf-install-ran-8f3c1d"
"""Printed after a successful install, so the host can tell it from a `ready` skip."""

# Run under the install lock with set -e. Give curl a file it can rewind on
# retry. Only unpack or execute complete downloads, and stage beside the cache
# so large releases stay off the runtime's small /tmp.
DOWNLOAD = r"""
download_release() {
    command -v curl >/dev/null || { apt-get update -qq && apt-get install -y -qq curl ca-certificates >/dev/null; } || apk add --no-cache curl ca-certificates >/dev/null
    download_dir="$(mktemp -d "$1/install.XXXXXX")"
    trap 'rm -rf "$download_dir"' EXIT
    download="$download_dir/$2"
    shift 2
    if [ "$1" != --retry-all-errors ]; then
        curl -fsSL --retry 5 -o "$download" "$@"
        return
    fi
    # Task images may have curl older than 7.71. Retry all errors in the shell.
    shift
    for attempt in 1 2 3 4 5 6; do
        curl -fsSL "$@" -o "$download" && return 0
        [ "$attempt" -lt 6 ] || return 1
        echo "Retrying ${download##*/} download in ${attempt}s (attempt $((attempt + 1))/6)" >&2
        sleep "$attempt"
    done
}
"""


RELEASE = (
    DOWNLOAD
    + r"""
verify_release() (
    cd "$download_dir"
    printf '%s  %s\n' "$2" "${download##*/}" | if command -v "sha${1}sum" >/dev/null; then
        "sha${1}sum" -c -
    else
        shasum -a "$1" -c -
    fi
)
"""
)


async def ensure_installed(
    runtime: Runtime,
    *,
    directory: str,
    install: str,
    env: dict[str, str],
    label: str,
    ready: str | None = None,
    lock: str | None = None,
    shell: tuple[str, ...] = ("sh", "-c"),
) -> bool:
    """Run `install` in `runtime` under a lock, so concurrent rollouts sharing the runtime
    install once and the rest wait. `ready` is a shell test that skips the install when it
    already holds. The lock is `directory/install.lock` unless the install replaces
    `directory` itself, in which case pass a `lock` path beside it. `shell` runs the script
    (e.g. `bash -o pipefail -c` for pipelines).

    Returns whether `install` ran (False when `ready` held). With a `ready` check, an
    install is logged at INFO with its duration, and at WARNING when this runtime had
    already completed it: something deleted or broke a working install, so it was
    reinstalled. Without one, `install` runs every time and checks for itself, so it
    returns True and logs nothing.

    The lock is `flock` (Linux, busybox) or `lockf` (macOS/BSD), both released when the holder
    dies; an image with neither falls back to a symlink spinlock whose owner is recorded as
    `pid:starttime` so a dead holder is reaped even if its pid was reused."""
    lock = shlex.quote(lock or f"{directory}/install.lock")
    ran = f"echo {INSTALLED_MARKER}"
    # Its own shell process: in a `( ... )` subshell left of `&&`, the shell ignores the
    # installer's `set -e`, so a failed step could still print the marker
    installer = f"{shlex.join(shell)} {shlex.quote(install)}"
    script = (
        f"{ready} || {{ {installer} && {ran}; }}" if ready else f"{installer} && {ran}"
    )
    run = f"{shlex.join(shell)} {shlex.quote(script)}"
    # The owner token is pid:starttime (starttime from /proc where readable), so a reused pid
    # does not pass as the live holder. A lock that is not a symlink (left behind by
    # flock/lockf) or whose owner is gone is stale and reaped; `kill -0 ""` succeeds under
    # busybox ash, hence the explicit -z.
    ident = (
        'ident() { if [ -r "/proc/$1/stat" ] && s=$(sed "s/^.*) //" "/proc/$1/stat" '
        '| cut -d" " -f20) && [ -n "$s" ]; then echo "$1:$s"; else echo "$1"; fi; }; '
        "me=$(ident $$); "
    )
    unlock = f'[ "$(readlink {lock} 2>/dev/null)" != "$me" ] || rm -f {lock}'
    spinlock = (
        f"{ident}"
        f'until ln -s "$me" {lock} 2>/dev/null; do owner=$(readlink {lock} 2>/dev/null); '
        f'pid=${{owner%%:*}}; if [ -z "$owner" ] || ! kill -0 "$pid" 2>/dev/null '
        f'|| [ "$(ident "$pid")" != "$owner" ]; then '
        f'[ "$(readlink {lock} 2>/dev/null)" != "$owner" ] || rm -f {lock}; fi; '
        f"sleep 0.1; done; "
        f'trap {shlex.quote(unlock)} EXIT; "$@"'
    )
    # Both lock paths run the same command. Include the installer script only once.
    guarded = (
        f"set -- {run}; "
        f'mkdir -p "$(dirname {lock})" && '
        f'if l=$(command -v flock || command -v lockf); then "$l" {lock} "$@"; else {spinlock}; fi'
    )
    start = time.monotonic()
    if runtime.user is None:
        result = await runtime.run(["sh", "-c", guarded], env)
    else:
        # Install as root (system packages), keeping uv's Python in `directory`, then
        # open it to the agent user: some installers leave it private.
        python_dir = {
            "UV_PYTHON_INSTALL_DIR": f"{directory}/python",
            "UV_CACHE_DIR": f"{directory}/uv-cache",
        }
        shareable = f"{guarded} && chmod -R a+rX {shlex.quote(directory)}"
        result = await runtime.with_user(None).run(
            ["sh", "-c", shareable], {**python_dir, **env}
        )
    if result.exit_code != 0:
        detail = (result.stderr.strip() or result.stdout.strip())[-500:]
        raise RuntimeError(f"{label} install failed: {detail}")
    installed = INSTALLED_MARKER in result.stdout
    if ready is None:
        return installed
    completed = runtime.backend.cache.installed
    if installed and directory in completed:
        logger.warning(
            "Reinstalled %s after its install in this runtime stopped passing its check "
            "in %s directory=%s",
            label,
            format_time(time.monotonic() - start),
            directory,
        )
    elif installed:
        logger.info(
            "Installed %s in %s directory=%s",
            label,
            format_time(time.monotonic() - start),
            directory,
        )
    completed.add(directory)
    return installed


async def remove_dir(runtime: Runtime, path: str, label: str) -> None:
    """Delete `path` in `runtime`; a failure names `label` (what the path held)."""
    result = await runtime.run(["rm", "-rf", path], {})
    if result.exit_code != 0:
        raise RuntimeError(
            f"failed to clean up {label}: {result.stderr.strip()[-500:]}"
        )
