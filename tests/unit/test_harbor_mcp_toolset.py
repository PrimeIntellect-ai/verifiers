"""Tests for HarborMCPAdapter environment isolation."""

from contextlib import asynccontextmanager
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from verifiers.v1.tasksets.harbor.toolset import HarborMCPAdapter, HarborMCPConfig

WRAPPER_ENV_VARS = {
    "VF_CONFIG": "{}",
    "VF_STATE_URL": "http://127.0.0.1:9999",
    "VF_STATE_SECRET": "state-secret",
    "VF_STATE_FILE": "/tmp/vf-state-route.json",
    "TOOL_SERVICE_MCP_SECRET": "mcp-bearer-secret",
    "MCP_HOST": "0.0.0.0",
    "MCP_PORT": "8765",
    "MCP_PORT_FILE": "/tmp/mcp-port",
}


@pytest.mark.asyncio
async def test_harbor_mcp_stdio_strips_wrapper_env_vars(monkeypatch):
    for key, value in WRAPPER_ENV_VARS.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setenv("TASK_API_KEY", "keep-me")

    captured_params = []

    def fake_stdio_client(params):
        captured_params.append(params)
        return MagicMock()

    @asynccontextmanager
    async def fake_client(_transport):
        yield AsyncMock()

    adapter = HarborMCPAdapter(
        config=HarborMCPConfig(
            server={
                "name": "task-mcp",
                "transport": "stdio",
                "command": "echo",
                "args": ["ok"],
            }
        )
    )

    with (
        patch(
            "verifiers.v1.tasksets.harbor.toolset.stdio_client",
            side_effect=fake_stdio_client,
        ),
        patch(
            "verifiers.v1.tasksets.harbor.toolset.Client",
            side_effect=fake_client,
        ),
    ):
        await adapter.setup()
        await adapter._exit_stack.aclose()

    assert len(captured_params) == 1
    child_env = captured_params[0].env
    assert child_env is not None
    assert child_env["TASK_API_KEY"] == "keep-me"
    leaked = sorted(key for key in WRAPPER_ENV_VARS if key in child_env)
    assert leaked == [], f"leaked wrapper env vars: {leaked}"
