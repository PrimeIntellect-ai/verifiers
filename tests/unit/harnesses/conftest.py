from contextlib import aclosing

import pytest

import verifiers.v1 as vf
from verifiers.v1.interception import InterceptionServer
from verifiers.v1.runtimes import SubprocessConfig, provision_runtime
from verifiers.v1.runtimes.execution import ExecutionConnection
from verifiers.v1.session import ModelContext, ModelRoute, RolloutSession


@pytest.fixture
async def workspace_session():
    """Exercise the same authenticated gate and worker streams as a split rollout."""
    ctx = ModelContext(model="scripted", client=vf.EvalClientConfig(api_key_var=""))
    trace = vf.Trace(
        agent=vf.AgentInfo(config=vf.AgentConfig()),
        task=vf.TraceTask(type="Task", data=vf.TaskData(prompt="x")),
    )
    async with (
        provision_runtime(SubprocessConfig()) as workspace,
        provision_runtime(SubprocessConfig()) as harness,
        aclosing(ExecutionConnection(workspace)) as connection,
        InterceptionServer() as server,
    ):
        session = RolloutSession(ModelRoute(ctx), trace, execution_bridge=connection)
        slot = server.register(session)
        env = vf.ExecutionEnv(
            harness=harness,
            bridge=connection,
            ctx=ctx,
            trace=trace,
            data=trace.task.data,
            base_url=server.base_url,
            secret=slot.model_secret,
        )
        yield session, env
        server.unregister(slot)
