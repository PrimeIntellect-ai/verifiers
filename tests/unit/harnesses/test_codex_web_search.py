"""Contract tests for `CodexHarnessConfig.web_search`: defaults to `"cached"` (matching
Codex itself), and lets callers switch to `"live"` or `"disabled"`."""

import tomllib

import httpx
import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer
from test_prompt_transport import RecordingRuntime

import verifiers.v1 as vf
from verifiers.v1.clients import EvalClientConfig, ModelContext, ModelRoute
from verifiers.v1.configs.runtime import PrimeConfig
from verifiers.v1.harnesses import CodexHarness, CodexHarnessConfig
from verifiers.v1.interception import InterceptionServer
from verifiers.v1.session import RolloutSession


@pytest.mark.parametrize(
    "config,expected,network",
    [
        ({}, "cached", {}),
        ({"web_search": "live"}, "live", {}),
        ({"web_search": "disabled"}, "disabled", {}),
        ({"web_search": "live"}, "live", {"allow": ["*.example.org"]}),
    ],
    ids=["default", "live", "disabled", "restricted"],
)
async def test_codex_web_search_through_gateway(config, expected, network, monkeypatch):
    monkeypatch.setenv("SEARCH_TEST_KEY", "provider-key")
    upstream = []

    async def search(request):
        upstream.append((request.headers["Authorization"], await request.json()))
        return web.json_response({"output": "search result"})

    app = web.Application()
    # Like /responses, the upstream path is relative even on unversioned providers.
    app.router.add_post("/api/alpha/search", search)
    harness = CodexHarness(CodexHarnessConfig(id="codex", **config))
    harness_rt = RecordingRuntime()
    workspace_rt = RecordingRuntime()
    workspace_rt.config = PrimeConfig(**network)
    data = vf.TaskData(idx=0, prompt="task")
    trace = vf.Trace(
        agent=vf.AgentInfo(config=vf.AgentConfig(harness=harness.config)),
        task=vf.TraceTask(type="Task", data=data),
    )
    async with TestServer(app) as provider, InterceptionServer() as server:
        ctx = ModelContext(
            model="gpt-6.3-astra",
            client=EvalClientConfig(
                base_url=str(provider.make_url("/api")),
                api_key_var="SEARCH_TEST_KEY",
            ),
        )
        session = RolloutSession(
            ModelRoute(ctx), trace, network_policy=workspace_rt.config
        )
        async with (
            server.acquire(session) as slot,
            httpx.AsyncClient(trust_env=False) as client,
        ):
            exec_env = vf.ExecutionEnv(
                harness=harness_rt,  # type: ignore[arg-type]
                bridge=vf.ExecutionConnection(workspace_rt),  # type: ignore[arg-type]
                ctx=ctx,
                trace=trace,
                data=data,
                base_url=slot.server.base_url,
                secret=slot.model_secret,
            )
            env = await harness.build_env(exec_env)
            settings = tomllib.loads(
                harness_rt.files[f"{env['CODEX_HOME']}/config.toml"].decode()
            )
            assert settings["web_search"] == expected
            gateway = settings["model_providers"][settings["model_provider"]]
            enabled = expected != "disabled" and not network
            assert gateway.get("supports_standalone_web_search", False) is enabled
            endpoint = gateway["base_url"] + "/alpha/search"
            # Even a direct request must respect the rollout's mode and network.
            body = {
                "model": "other",
                "commands": {"search_query": [{"q": "test"}]},
                "settings": {
                    "allowed_callers": ["direct"],
                    "external_web_access": True,
                },
            }
            assert (await client.post(endpoint, json=body)).status_code == 401
            response = await client.post(
                endpoint,
                json=body,
                headers={"Authorization": f"Bearer {env[gateway['env_key']]}"},
            )
            assert not trace.calls and not trace.num_turns
            if not enabled:
                assert response.status_code == 403
                assert not upstream
                return
            assert response.json() == {"output": "search result"}
            body["model"] = ctx.model
            body["settings"]["external_web_access"] = expected == "live"
            assert upstream == [("Bearer provider-key", body)]
