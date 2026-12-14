import json
import sys
from contextlib import aclosing
from unittest.mock import AsyncMock

import verifiers.v1 as vf
from verifiers.v1.harnesses.browser_use import harness
from verifiers.v1.runtimes import SubprocessConfig, provision_runtime


async def test_browser_streams_multiline_code_to_registered_worker(monkeypatch):
    # Stand in for the pinned package. Its CLI consumes the full script on stdin.
    installer = AsyncMock(return_value=[sys.executable])
    monkeypatch.setattr(harness, "install_python_worker_bundle", installer)
    config = harness.BrowserUseHarnessConfig(
        browser="cdp",
        cdp_url="ws://example.invalid",
        env={"BH_CHROME_PATH": "/opt/chrome", "PRIVATE_KEY": "private"},
    )
    browser = harness.BrowserUseHarness(config)
    async with (
        provision_runtime(SubprocessConfig()) as runtime,
        aclosing(vf.ExecutionConnection(runtime)) as connection,
    ):
        await runtime.write(
            "browser_harness/run.py",
            b"import os, sys\nprint(os.environ['BU_CDP_WS'], len(sys.stdin.read()))",
        )
        await browser.setup_worker(connection)
        assert connection.commands["browser"][1] == {"BH_CHROME_PATH": "/opt/chrome"}
        code = "print('vf_code_sentinel_751cc7')\n#" + "a" * 180000 + "\nprint('after')"
        call = vf.ToolCall(
            id="code", name="browser", arguments=json.dumps({"code": code})
        )
        reply = await browser.remote_tools(connection)(call)
        assert reply.content.strip() == f"{config.cdp_url} {len(code)}"
        assert "vf_code_sentinel_751cc7" not in str(connection.commands)
        await runtime.write(
            "browser_harness/run.py",
            b"import sys\nfor fd in (sys.stdout,sys.stderr): print('head'+'x'*200000+'tail',file=fd)",
        )
        reply = await browser.remote_tools(connection)(call)
        assert reply.content.count("truncated") == 2
        assert reply.content.count("head") == reply.content.count("tail") == 2
