"""Drive Chromium from a workspace process. Only the browser survives each call."""

import io
import json
import os
import runpy
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from urllib.parse import urlsplit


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


def ensure_chromium(state: Path) -> str:
    """Reuse the trace's browser, or start one with a private profile and dynamic port."""
    profile = state / "profile"
    profile.mkdir(parents=True, exist_ok=True)
    port = profile / "DevToolsActivePort"

    def endpoint() -> str | None:
        try:
            number = int(port.read_text().partition("\n")[0])
            url = f"http://127.0.0.1:{number}"
            urllib.request.urlopen(f"{url}/json/version", timeout=5).close()
            return url
        except (OSError, ValueError):
            return None

    if url := endpoint():
        return url
    log = state / "browser.log"
    with log.open("wb") as stderr:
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
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline and browser.poll() is None:
            if url := endpoint():
                return url
            time.sleep(0.1)
        browser.kill()
        browser.wait()
    raise SystemExit(
        f"Chromium did not start: {log.read_text(errors='replace')[-2000:]}"
    )


if __name__ == "__main__":
    state = Path(sys.argv[1])
    url = sys.argv[2] or ensure_chromium(state)
    os.environ.update(
        BH_HOME=str(state / "bh-home"),
        BH_TELEMETRY="0",
        BH_TAB_MARKER="0",
        BH_UPDATE_CHECK="0",
    )
    os.environ[
        "BU_CDP_WS" if urlsplit(url).scheme in {"ws", "wss"} else "BU_CDP_URL"
    ] = url
    sys.argv = ["browser-harness"]
    sys.stdin = io.StringIO(json.loads(sys.stdin.buffer.readline()))
    runpy.run_module("browser_harness.run", run_name="__main__")
