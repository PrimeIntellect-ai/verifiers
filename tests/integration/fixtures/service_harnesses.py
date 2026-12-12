"""Harnesses shipped to the Prime VM without the host test runner or its fixtures."""

import verifiers.v1 as vf


class _WorkspaceScript(vf.Harness):
    script: str

    async def launch(self, ctx, trace, env, endpoint, secret, data):
        return await env.workspace.run(["python", "-c", self.script], {})


class ComposeHarness(_WorkspaceScript):
    script = """
import os, urllib.request
from pathlib import Path

def read(url):
    return urllib.request.urlopen(url, timeout=15).read().decode().strip()

Path("/app").mkdir(exist_ok=True)
Path("/app/answer").write_text(read("http://web:8000/answer") + " " + read("http://vault:8000/secret"))
Path("/app/literal").write_text(os.environ["LITERAL"])
"""


class ServiceHarness(_WorkspaceScript):
    script = """
import urllib.request
from pathlib import Path

url = Path("/app/service-url").read_text()
Path("/app/answer").write_bytes(urllib.request.urlopen(url, timeout=15).read())
"""


# The workspace reaches the tool server (any HTTP status) but not the internet.
PROBE = """
import json, sys, urllib.error, urllib.request

def fetch(url):
    try:
        return urllib.request.urlopen(url, timeout=15).status
    except urllib.error.HTTPError as error:
        return error.code
    except Exception as error:
        return type(error).__name__

json.dump(
    {"tool": fetch(sys.argv[1]), "public": fetch("https://example.com")},
    open("/tmp/probe.json", "w"),
)
"""


class ProbeHarness(vf.Harness):
    SUPPORTS_MCP = True

    async def launch(self, ctx, trace, env, endpoint, secret, data):
        trace.info["url"] = env.mcp["fetch"].url
        return await env.workspace.run(
            ["python", "-c", PROBE, env.mcp["fetch"].url], {}
        )
