# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "browser-harness=={version}",
# ]
# ///
"""Workspace-side browser executor driving a real Chromium over CDP.

Each invocation pipes the model's code to browser-harness, whose daemon holds the
CDP connection and pre-imports its page helpers. `chromium` launches and owns a
local browser; `cdp` attaches to an HTTP or WebSocket endpoint it does not own.
Trace-scoped state preserves tabs across calls and resume.
"""

import argparse
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from urllib.parse import urlsplit

BROWSER_TOOL_TIMEOUT = 3600
"""Matches the bash harness's command timeout."""

BROWSER_READY_TIMEOUT = 60
"""The documented Playwright image announced CDP in under one second from a
cold container; one minute leaves ample runtime startup headroom."""

_DEVTOOLS_LINE = re.compile(r"DevTools listening on ws://127\.0\.0\.1:(\d+)/")


def find_browser() -> str:
    """The Chromium binary to launch, where a machine keeps one.

    `PLAYWRIGHT_BROWSERS_PATH` before PATH: an image that installs browsers
    through Playwright puts nothing on PATH.
    """
    for key in ("BH_CHROME_PATH", "CHROME_PATH"):
        candidate = os.environ.get(key)
        if candidate and os.access(candidate, os.X_OK):
            return candidate
    registry = os.environ.get("PLAYWRIGHT_BROWSERS_PATH")
    if registry:
        builds = sorted(Path(registry).glob("chromium-*/chrome-linux*/chrome"))
        if builds:
            return str(builds[-1])
    for name in (
        "google-chrome-stable",
        "google-chrome",
        "chromium",
        "chromium-browser",
    ):
        found = shutil.which(name)
        if found:
            return found
    raise SystemExit(
        "no Chromium/Chrome found; run on a browser-capable image "
        "(e.g. mcr.microsoft.com/playwright/python) or set BH_CHROME_PATH"
    )


def _endpoint_alive(endpoint: str) -> bool:
    try:
        # browser-harness uses five seconds for this same DevTools HTTP probe.
        urllib.request.urlopen(f"{endpoint}/json/version", timeout=5).close()
        return True
    except OSError:
        return False


def ensure_chromium(state_dir: Path) -> str:
    """Reuse this trace's live Chromium or launch it."""
    endpoint_file = state_dir / "cdp-endpoint"
    if endpoint_file.exists():
        endpoint = endpoint_file.read_text().strip()
        if endpoint and _endpoint_alive(endpoint):
            return endpoint

    profile = state_dir / "profile"
    profile.mkdir(parents=True, exist_ok=True)
    log = state_dir / "browser.log"
    with open(log, "wb") as stderr:
        browser = subprocess.Popen(
            [
                find_browser(),
                "--remote-debugging-port=0",
                f"--user-data-dir={profile}",
                "--headless",
                "--no-first-run",
                "--no-default-browser-check",
                "--disable-dev-shm-usage",
                "--no-sandbox",
            ],
            stdout=subprocess.DEVNULL,
            stderr=stderr,
            stdin=subprocess.DEVNULL,
            start_new_session=True,
        )
        deadline = time.monotonic() + BROWSER_READY_TIMEOUT
        while time.monotonic() < deadline and browser.poll() is None:
            output = log.read_text(errors="replace")
            if match := _DEVTOOLS_LINE.search(output):
                endpoint = f"http://127.0.0.1:{match.group(1)}"
                endpoint_file.write_text(endpoint)
                return endpoint
            time.sleep(0.1)
        if browser.poll() is None:
            browser.kill()
        browser.wait()
    tail = log.read_text(errors="replace")[-2000:]
    raise SystemExit(
        f"browser did not announce a DevTools port within {BROWSER_READY_TIMEOUT}s: "
        f"{tail or '<no browser output>'}"
    )


def run_browser(code: str, env: dict[str, str]) -> str:
    """Run model code through the pinned browser-harness CLI."""
    try:
        result = subprocess.run(
            [sys.executable, "-m", "browser_harness.run"],
            input=code,
            capture_output=True,
            text=True,
            timeout=BROWSER_TOOL_TIMEOUT,
            env=env,
            check=False,
        )
        return (result.stdout + result.stderr) or "(no output)"
    except Exception as e:  # noqa: BLE001 - tool failures are returned to the model
        return f"error: {e}"


def read_staged(path: str) -> bytes:
    """Read and delete a file the harness staged for this launch; empty without one."""
    if not path:
        return b""
    file = Path(path)
    data = file.read_bytes()
    file.unlink()
    return data


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--state-dir", required=True)
    parser.add_argument("--browser", default="chromium")
    parser.add_argument("--cdp-url", default="")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--execute-code")
    group.add_argument("--execute-file")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    code = (
        read_staged(args.execute_file).decode()
        if args.execute_file is not None
        else args.execute_code
    )
    state_dir = Path(args.state_dir)
    state_dir.mkdir(parents=True, exist_ok=True)
    endpoint = (
        ensure_chromium(state_dir) if args.browser == "chromium" else args.cdp_url
    )
    browser_env = {
        **os.environ,
        "BH_HOME": str(state_dir / "bh-home"),
        "BH_TELEMETRY": "0",
        "BH_TAB_MARKER": "0",
        (
            "BU_CDP_WS" if urlsplit(endpoint).scheme in {"ws", "wss"} else "BU_CDP_URL"
        ): endpoint,
    }
    print(run_browser(code, browser_env), end="")


if __name__ == "__main__":
    main()
