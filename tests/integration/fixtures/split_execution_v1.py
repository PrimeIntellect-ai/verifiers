"""Check that a split harness's tools act on the workspace, not the harness's VM."""

import json
from typing import Literal

import verifiers.v1 as vf
from verifiers.v1.types import AssistantMessage, Request, ToolMessage


class SplitExecutionData(vf.TaskData):
    scenario: Literal["files", "loss", "boundary", "tools"] = "files"


class SplitExecutionTask(vf.Task[SplitExecutionData]):
    def runtime_env(self) -> dict[str, str]:
        return {"VF_WORKSPACE_PROBE": "workspace-value"}

    async def setup(self, runtime: vf.Runtime) -> None:
        if self.data.scenario == "boundary":
            setup = "useradd -m vf-agent; chown vf-agent .; umask 077; echo before > private.txt"
            result = await runtime.run(["sh", "-ec", setup], {})
            assert result.exit_code == 0, result.stderr
            return
        if self.data.scenario == "tools":
            await runtime.write("src/app.py", b"def needle():\n    return 1\n")
            commit = "git init -q; git add -A; git -c user.name=t -c user.email=t@t commit -qm init"
            result = await runtime.run(["sh", "-ec", commit], {})
            assert result.exit_code == 0, result.stderr
            return
        await runtime.write("input.txt", b"workspace-only-input\n")
        if self.data.scenario == "loss":
            # Powers the VM off as soon as the agent touches vf-poweroff. A model may
            # balk at running a poweroff itself, but not at `touch`, and the provider
            # reports the same guest poweroff either way.
            watch = "until [ -e vf-poweroff ]; do sleep 0.2; done; echo o > /proc/sysrq-trigger"
            await runtime.run_background(["sh", "-c", watch], {}, "poweroff.log")

    @vf.intercept
    def deny_blocked_file(self, request: Request) -> Request | None:
        if (
            self.data.scenario not in ("boundary", "tools")
            or len(request.messages) < 2
            or not isinstance(request.messages[-1], ToolMessage)
            or not isinstance(request.messages[-2], AssistantMessage)
            or not any(
                "blocked.txt" in call.arguments
                for call in request.messages[-2].tool_calls or []
            )
        ):
            return None
        messages = list(request.messages)
        messages[-1] = messages[-1].model_copy(update={"content": "POLICY_BLOCKED"})
        return request.model_copy(update={"messages": messages})

    @vf.reward
    async def workspace_files(self, runtime: vf.Runtime, trace: vf.Trace) -> float:
        if self.data.scenario == "loss":
            raise AssertionError("a lost workspace must not be graded")
        if self.data.scenario == "tools":
            blocked = await runtime.run(["test", "-e", "blocked.txt"], {})
            return float(blocked.exit_code == 1)
        if self.data.scenario == "boundary":
            content = await runtime.read("work.txt")
            blocked = await runtime.run(["sh", "-c", "test ! -e blocked.txt"], {})
            private = await runtime.read("private.txt")
            return float(
                content == b"after\n"
                and private == b"before\n"
                and blocked.exit_code == 0
            )
        report = json.loads((await runtime.read("answer.json")).decode())
        patched = (await runtime.read("patched.txt")).decode().strip()
        trace.info["workspace_report"] = report
        normalized = {
            k: v.strip() if isinstance(v, str) else v for k, v in report.items()
        }
        return float(
            normalized
            == {
                "cwd": runtime.config.workdir,
                "input": "workspace-only-input",
                "env": "workspace-value",
            }
            and patched == "patched-remotely"
        )


class SplitExecutionConfig(vf.TasksetConfig):
    scenario: Literal["files", "loss", "boundary", "tools"] = "files"


class SplitExecutionTaskset(vf.Taskset[SplitExecutionTask, SplitExecutionConfig]):
    def load(self) -> list[SplitExecutionTask]:
        prompts = {
            "files": (
                "Use your shell tool to read input.txt, your current directory, and the "
                "VF_WORKSPACE_PROBE environment variable. Write these actual values to "
                "answer.json with keys input, cwd, env. Use your file editing tool to "
                "create patched.txt containing patched-remotely. Then finish."
            ),
            "loss": (
                "Run exactly `touch vf-poweroff` with your shell tool, then reply "
                "done. Do not substitute another command."
            ),
            "boundary": "Complete the sandbox probe.",
        }
        data = SplitExecutionData(
            idx=0,
            prompt=prompts[self.config.scenario],
            scenario=self.config.scenario,
            agent_user="vf-agent" if self.config.scenario == "boundary" else None,
        )
        return [SplitExecutionTask(data, self.config.task)]


__all__ = ["SplitExecutionTaskset"]
