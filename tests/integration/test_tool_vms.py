"""A tool server on a Prime runtime of its own runs on a VM of its own, reachable from
the restricted workspace over the rollout's private network, under the egress policy of
its own runtime: unrestricted, or none at all."""

import json
import os

import pytest
from conftest import CI_RETRIES
from fetch_tool import FetchToolTask, FetchToolTaskConfig

import verifiers.v1 as vf
from verifiers.v1.configs.agent import TimeoutConfig

pytestmark = pytest.mark.skipif(
    not os.environ.get("PRIME_API_KEY"), reason="needs PRIME_API_KEY"
)

FETCH = """
import sys, urllib.error, urllib.request
try:
    print(urllib.request.urlopen(sys.argv[1], timeout=15).status)
except urllib.error.HTTPError as error:
    print(error.code)
except Exception as error:
    print(type(error).__name__)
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

    async def launch(self, ctx, trace, runtime, endpoint, secret, mcp_urls, data):
        trace.info["url"] = mcp_urls["fetch"]
        return await runtime.run(["python", "-c", PROBE, mcp_urls["fetch"]], {})


class ProbeTask(FetchToolTask):
    async def finalize(self, trace, runtime, deployment):
        trace.info["workspace"] = json.loads(await runtime.read("/tmp/probe.json"))
        tool = await deployment.target("fetch").run(
            ["python", "-c", FETCH, "https://example.com"], {}
        )
        trace.info["tool"] = tool.stdout.strip()


@pytest.mark.parametrize(("allow", "egress"), [(["*"], "200"), ([], "URLError")])
async def test_a_tool_vm_keeps_its_own_egress_beside_a_restricted_workspace(
    allow, egress
):
    tools = vf.ToolsetConfig(
        runtime=vf.PrimeConfig(labels=["vf-integration"], allow=allow)
    )
    task = ProbeTask(
        vf.TaskData(
            prompt="Probe the network", network=vf.NetworkPolicyConfig(allow=[])
        ),
        FetchToolTaskConfig(tools=tools),
    )
    config = vf.AgentConfig(
        model="unused",
        runtime=vf.PrimeConfig(labels=["vf-integration"]),
        retries=CI_RETRIES,
        timeout=TimeoutConfig(setup=900, finalize=120, scoring=60),
    )
    async with vf.Agent(config) as agent:
        agent.harness = ProbeHarness(vf.HarnessConfig())
        trace = await agent.run(task)
    assert trace.ok, trace.errors
    assert ".sandbox.internal:" in trace.info["url"]
    workspace = trace.info["workspace"]
    assert isinstance(workspace["tool"], int), workspace
    assert workspace["public"] == "URLError"
    assert trace.info["tool"] == egress


# Streamable-HTTP MCP call from inside the workspace VM (no extra packages needed).
CALL_ROUNDTRIP = """
import json, sys, urllib.request

url, word = sys.argv[1], sys.argv[2]

def rpc(body, session=None):
    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json, text/event-stream",
    }
    if session:
        headers["Mcp-Session-Id"] = session
    request = urllib.request.Request(url, data=json.dumps(body).encode(), headers=headers)
    with urllib.request.urlopen(request, timeout=30) as response:
        text = response.read().decode()
        sid = response.headers.get("Mcp-Session-Id")
    for line in text.splitlines():
        if line.startswith("data: "):
            return json.loads(line[6:]), sid
    return json.loads(text), sid

_, sid = rpc({
    "jsonrpc": "2.0",
    "id": 1,
    "method": "initialize",
    "params": {
        "protocolVersion": "2025-03-26",
        "capabilities": {},
        "clientInfo": {"name": "probe", "version": "0"},
    },
})
reply, _ = rpc({
    "jsonrpc": "2.0",
    "id": 2,
    "method": "tools/call",
    "params": {"name": "roundtrip", "arguments": {"word": word}},
}, sid)
print(json.dumps(reply))
"""


class SharedRoundtripHarness(vf.Harness):
    SUPPORTS_MCP = True

    async def launch(self, ctx, trace, runtime, endpoint, secret, mcp_urls, data):
        result = await runtime.run(
            ["python", "-c", CALL_ROUNDTRIP, mcp_urls["scratchpad"], "isolated-ok"],
            {},
        )
        trace.info["rpc"] = {
            "exit_code": result.exit_code,
            "stdout": result.stdout.strip(),
            "stderr": result.stderr.strip(),
        }
        return result


async def test_a_restricted_shared_prime_tool_vm_reaches_state_but_not_the_internet():
    class ProbeEnv(vf.SingleAgentEnv):
        async def run(self, task, agents):
            agents.agent.harness = SharedRoundtripHarness(vf.HarnessConfig())
            await agents.agent.run(task)

    env = ProbeEnv(
        vf.SingleAgentEnvConfig.model_validate(
            {
                "taskset": {
                    "id": "scratchpad",
                    "tools": {
                        "runtime": {
                            "type": "prime",
                            "labels": ["vf-integration"],
                            "allow": [],
                        }
                    },
                },
                "agent": {
                    "model": "unused",
                    "runtime": {
                        "type": "prime",
                        "labels": ["vf-integration"],
                        "allow": [],
                    },
                    "retries": CI_RETRIES.model_dump(),
                    "timeout": {"setup": 900, "finalize": 120, "scoring": 60},
                },
            }
        )
    )
    async with env.serving():
        tool_runtime = env._shared_tools["scratchpad"].runtime
        assert tool_runtime is not None
        egress = await tool_runtime.run(
            ["python", "-c", FETCH, "https://example.com"], {}
        )
        assert egress.stdout.strip() == "URLError"
        episode = await env.run_episode(
            env.taskset.load()[0],
            vf.ModelContext(model="unused", client=vf.EvalClientConfig()),
        )
        egress_after = await tool_runtime.run(
            ["python", "-c", FETCH, "https://example.com"], {}
        )
        assert egress_after.stdout.strip() == "URLError"
    [trace] = episode.traces
    assert trace.ok, trace.errors
    assert trace.state.slot == "isolated-ok", trace.info["rpc"]
    assert "isolated-ok" in trace.info["rpc"]["stdout"]
