from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from verifiers.v1.runtimes.native_compose import NativeService
from verifiers.v1.tasksets.harbor.taskset import HarborTask


@pytest.mark.parametrize("failure", [False, True])
@pytest.mark.asyncio
async def test_verifier_hooks_surround_scoring(failure):
    events = []

    class Task(HarborTask):
        async def prepare_verifier(self, runtime, trace):
            events.append("stage")

        async def finalize_verifier(self, runtime, trace):
            events.append("collect")

        @property
        def scoring(self):
            return SimpleNamespace(env={})

        async def read_reward_json(self, runtime):
            events.append("score")
            if failure:
                raise OSError("read failed")
            return {"reward": 0.5, "extra": 1.0}

    task = object.__new__(Task)
    task.config = SimpleNamespace(reward_key="reward")
    runtime = SimpleNamespace(
        env={},
        run=AsyncMock(return_value=SimpleNamespace(exit_code=1, stdout="", stderr="")),
    )
    trace = SimpleNamespace(info={}, record_metrics=Mock())
    if failure:
        with pytest.raises(OSError, match="read failed"):
            await task.run_verifier(runtime, trace)
    else:
        assert await task.run_verifier(runtime, trace) == {"reward": 0.5}
        trace.record_metrics.assert_called_once_with({"extra": 1.0})
    assert events == ["stage", "score", "collect"]
    assert trace.info["scoring_diagnostics"]["harbor"]["exit_code"] == 1


@pytest.mark.parametrize(
    "health,expected",
    [
        ({}, None),
        ({"Test": ["NONE"]}, None),
        ({"Test": ["CMD", "true"]}, 20),
        ({"Test": ["CMD", "true"], "Timeout": 5}, 20),
        ({"Test": ["CMD", "true"], "Timeout": 30}, 30),
    ],
)
def test_process_service_timeout(health, expected):
    original = health.copy()
    args = {
        "argv": ["sleep", "1"],
        "env": {},
        "user": "app",
        "shell": ["sh", "-c"],
        "health": health,
        "depends_on": {},
        "aliases": ["app"],
    }
    service = NativeService.from_process(**args, min_health_timeout_ns=20)
    assert service.health.get("Timeout") == expected
    assert service.definition["networks"]["default"]["aliases"] == ["app"]
    assert NativeService.from_process(**args).health == original == health
