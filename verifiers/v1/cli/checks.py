"""Task selection for the model-free CLI commands."""

import verifiers.v1 as vf
from verifiers.v1.configs.cli.debug import DebugConfig
from verifiers.v1.configs.cli.validate import ValidateConfig
from verifiers.v1.utils.interrupt import preparing_taskset


def selected_tasks(config: DebugConfig | ValidateConfig, command: str) -> list[vf.Task]:
    with preparing_taskset():
        taskset = vf.load_taskset(config.taskset).select(config.select)
        if not taskset.bounded:
            raise ValueError(
                f"{type(taskset).__name__} is infinite - bound the run with -n"
            )
        tasks = list(taskset)
    if isinstance(config.runtime, vf.SubprocessConfig) and any(
        type(t).NEEDS_CONTAINER or t.data.image for t in tasks
    ):
        raise SystemExit(
            f"taskset needs a container runtime to {command} - pass --runtime.type docker (or prime)"
        )
    return tasks
