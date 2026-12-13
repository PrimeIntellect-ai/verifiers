from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from verifiers.v1.tasksets.harbor import HarborData, HarborTask


@pytest.mark.parametrize("failure", [False, True])
async def test_verifier_hooks_surround_scoring(failure: bool) -> None:
    events = []

    class Task(HarborTask):
        async def prepare_verifier(self, runtime, trace):
            events.append("stage")

        async def finalize_verifier(self, runtime, trace):
            events.append("collect")

        async def read_reward_json(self, runtime):
            events.append("score")
            if failure:
                raise OSError("read failed")
            return {"reward": 0.5, "extra": 1.0}

    task = Task(HarborData())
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
