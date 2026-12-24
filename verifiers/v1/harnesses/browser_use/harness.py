from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

import httpx
from pydantic import model_validator

from verifiers.v1.configs.harness import HarnessConfig, PinnedVersion
from verifiers.v1.harnesses.utils.install import install_python_worker_bundle
from verifiers.v1.harnesses.utils.launch import ChatHarness
from verifiers.v1.runtimes.execution import ExecutionConnection

PROGRAM_SOURCE = Path(__file__).with_name("program.py").read_text()

# The helper names and persistence rules the model needs to use the local tool.
BROWSER_SYSTEM_PROMPT = """You are a browser automation agent. Your `browser` tool executes Python code that controls a real Chromium over CDP through browser-harness; its helpers are pre-imported.

Rules of the tool:
- Each call runs in a fresh Python process: variables do NOT persist between calls. The browser does persist — tabs, cookies, and page state carry over.
- Use print() for anything you want to see. Filter in Python before printing; a raw AX tree or DOM dump is huge.
- The first navigation is new_tab(url), not goto_url(url). After navigating, call wait_for_load().

Core helpers: new_tab(url), goto_url(url), page_info(), js(expression), click_at_xy(x, y), type_text(text), press_key(key), fill_input(selector, text), scroll(x, y, dy), wait_for_load(), wait_for_element(selector), wait_for_network_idle(), list_tabs(), switch_tab(target), close_tab(), ensure_real_tab(), capture_screenshot(path), upload_file(selector, path), and raw cdp("Domain.method", ...).

Finding elements: prefer the accessibility tree over screenshots. cdp("Accessibility.getFullAXTree")["nodes"] has every element's role, name, and backendDOMNodeId — filter in Python before printing. For coordinates: q = cdp("DOM.getBoxModel", backendNodeId=n)["model"]["content"]; x, y = sum(q[0::2])/4, sum(q[1::2])/4, then click_at_xy(x, y) and verify with a targeted js(...) or page_info() check. Fall back to js(...) over the DOM when the AX tree lacks the element."""


class BrowserUseHarnessConfig(HarnessConfig):
    dialect: Literal["chat_completions"] = "chat_completions"
    version: PinnedVersion = "0.1.13"
    """browser-harness release to install, pinned for reproducibility."""
    browser: Literal["chromium", "cdp"] = "chromium"
    """`chromium` launches locally; `cdp` attaches to `cdp_url` without owning it."""

    cdp_url: str | None = None
    """Rollout-scoped HTTP or WebSocket endpoint used with `browser = "cdp"`."""

    @model_validator(mode="after")
    def _require_cdp_url_iff_cdp(self) -> "BrowserUseHarnessConfig":
        if self.browser == "cdp" and not self.cdp_url:
            raise ValueError(
                "browser='cdp' needs cdp_url set to a CDP endpoint to attach to"
            )
        if self.browser != "cdp" and self.cdp_url:
            raise ValueError(
                f"cdp_url is only valid with browser='cdp', not browser={self.browser!r}"
            )
        return self


class BrowserUseHarness(ChatHarness[BrowserUseHarnessConfig]):
    REQUIRES_SAMPLED_TOOLS = True
    KEEP_DETACHED = False
    _browser_argv: list[str] | None = None

    async def setup_worker(self, connection: ExecutionConnection) -> None:
        workspace = connection.runtime
        python = await install_python_worker_bundle(
            workspace.with_user(None),
            directory=f"/var/tmp/agent-tools/browser-{self.config.version}",
            python_version="3.14",
            requirements=lambda _: [f"browser-harness=={self.config.version}"],
        )
        url = self.config.cdp_url
        endpoint = workspace.host_url(url) if url else ""
        if url and endpoint != url and urlsplit(url).scheme in ("http", "https"):
            # A Docker loopback callback must also route the advertised WebSocket.
            async with httpx.AsyncClient(trust_env=False) as client:
                version = await client.get(f"{url.rstrip('/')}/json/version")
                endpoint = workspace.host_url(
                    version.raise_for_status().json()["webSocketDebuggerUrl"]
                )
        extra_env = [
            f"{key}={value}"
            for key, value in self.config.resolved_env.items()
            if key in ("BH_CHROME_PATH", "CHROME_PATH", "PLAYWRIGHT_BROWSERS_PATH")
        ]
        prefix = ["env", *extra_env] if extra_env else []
        self._browser_argv = [
            *prefix,
            *python,
            "-c",
            PROGRAM_SOURCE,
            connection.worker_home,
            endpoint,
        ]

    def _browser_command(self) -> list[str]:
        return list(self._browser_argv or ())

    def _launch_system_prompt(self, system: str | None) -> str:
        return "\n\n".join(p for p in (BROWSER_SYSTEM_PROMPT, system) if p)

    def _chat_options(self):
        return None, ["browser"], None
