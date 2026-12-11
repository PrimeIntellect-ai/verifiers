import contextlib
import json
import secrets
from dataclasses import dataclass
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

import httpx
from pydantic import model_validator

from verifiers.v1.clients import ModelContext
from verifiers.v1.configs.harness import HarnessConfig, PinnedVersion
from verifiers.v1.harness import ExecutionEnv, Harness
from verifiers.v1.harnesses.utils.launch import (
    CHAT_PROGRAM_SOURCE,
    launch_chat_program,
)
from verifiers.v1.runtimes import ProgramResult, Runtime
from verifiers.v1.task import TaskData
from verifiers.v1.trace import Trace
from verifiers.v1.types import ToolCall, ToolMessage


@dataclass
class _BrowserRemoteTools:
    runtime: Runtime
    program: list[str]
    env: dict[str, str]
    native_tools: frozenset[str] = frozenset({"browser"})

    async def aclose(self, *, abandon: bool = False) -> None:
        return None

    async def __call__(self, call: ToolCall) -> ToolMessage:
        if call.name != "browser":
            return ToolMessage(
                tool_call_id=call.id,
                name=call.name,
                content=f"error: browser-use has no built-in tool {call.name!r}",
            )
        try:
            arguments = json.loads(call.arguments or "{}")
            if not isinstance(arguments, dict) or not isinstance(
                arguments.get("code"), str
            ):
                raise TypeError("browser code must be a string")
        except (json.JSONDecodeError, TypeError) as error:
            content = f"error: {error}"
        else:
            code = arguments["code"]
            if len(code.encode()) <= 65536 and "\x00" not in code:
                result = await self.runtime.run(
                    [*self.program, f"--execute-code={code}"], self.env
                )
            else:
                script_file = self.runtime.temp_path(
                    f"vf-browser-code-{call.id}.py", env=self.env
                )
                await self.runtime.write(script_file, code.encode())
                result = await self.runtime.run(
                    [*self.program, f"--execute-file={script_file}"], self.env
                )
            content = result.stdout + result.stderr
        return ToolMessage(tool_call_id=call.id, name=call.name, content=content)


PROGRAM_SOURCE = (Path(__file__).resolve().parent / "program.py").read_text()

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


class BrowserUseHarness(Harness[BrowserUseHarnessConfig]):
    HARNESS_TARGET = "browser-use"
    APPENDS_SYSTEM_PROMPT = True
    SUPPORTS_MCP = True
    SUPPORTS_RESUME = True
    SUPPORTS_TOOL_INTERCEPTION = True

    def _source(self) -> str:
        return PROGRAM_SOURCE.replace("{version}", self.config.version)

    async def setup(self, runtime: Runtime) -> None:
        await runtime.prepare_uv_script(CHAT_PROGRAM_SOURCE, self.config.resolved_env)

    async def remote_tools(self, runtime: Runtime, data: TaskData):
        # Keep harness-only credentials out of the untrusted workspace browser process.
        program = await runtime.prepare_uv_script(self._source(), {})
        state = runtime.temp_path(f"vf-browser-{secrets.token_hex(16)}")
        args = await self._browser_args(runtime, state)
        return _BrowserRemoteTools(runtime, [*program, *args], {})

    async def _browser_args(self, runtime: Runtime, state: str) -> list[str]:
        args = [f"--browser={self.config.browser}", f"--state-dir={state}"]
        if self.config.cdp_url:
            cdp_url = runtime.host_url(self.config.cdp_url)
            if cdp_url != self.config.cdp_url and urlsplit(
                self.config.cdp_url
            ).scheme in ("http", "https"):
                ws_url = ""
                with contextlib.suppress(Exception):
                    async with httpx.AsyncClient() as client:
                        response = await client.get(
                            f"{self.config.cdp_url.rstrip('/')}/json/version"
                        )
                        response.raise_for_status()
                    ws_url = response.json()["webSocketDebuggerUrl"]
                if not ws_url:
                    probe = await runtime.run(
                        [
                            "python3",
                            "-I",
                            "-c",
                            (
                                "import json, sys, urllib.request\n"
                                "with urllib.request.urlopen(sys.argv[1], timeout=10) as r:\n"
                                "    print(json.load(r)['webSocketDebuggerUrl'])\n"
                            ),
                            f"{cdp_url.rstrip('/')}/json/version",
                        ],
                        {},
                    )
                    if probe.exit_code == 0 and probe.stdout.strip():
                        ws_url = probe.stdout.strip()
                if ws_url:
                    cdp_url = runtime.host_url(ws_url)
            args.append(f"--cdp-url={cdp_url}")
        return args

    async def launch(
        self,
        ctx: ModelContext,
        trace: Trace,
        env: ExecutionEnv,
        endpoint: str,
        secret: str,
        data: TaskData,
    ) -> ProgramResult:
        system_prompt, prompt = self.resolve_prompt(data)
        system_prompt = "\n\n".join(
            p for p in (BROWSER_SYSTEM_PROMPT, system_prompt) if p
        )
        # Default resume replays the transcript. If there was no task system
        # prompt, that transcript already contains this harness prompt.
        replaying_browser_prompt = (
            data.system_prompt is None
            and prompt is not None
            and not isinstance(prompt, str)
            and any(
                message.role == "system" and message.content == BROWSER_SYSTEM_PROMPT
                for message in prompt
            )
        )
        args = ["--browser", f"--tool-interception-url={env.gate_url}"]
        return await launch_chat_program(
            CHAT_PROGRAM_SOURCE,
            self.config,
            ctx,
            trace,
            env.harness,
            endpoint,
            secret,
            env.mcp,
            None if replaying_browser_prompt else system_prompt,
            prompt,
            extra_args=args,
            activate=False,
        )
