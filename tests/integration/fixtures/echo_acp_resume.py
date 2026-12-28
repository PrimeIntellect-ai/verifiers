"""Two-segment ACP continuation with an MCP call after resume."""

from typing import Literal

import verifiers.v1 as vf

CODEWORD = "violet-cascade-731"
TOOL_STAMP = "resume-ok-9d2"
FinishTool = Literal[False, True, "finish", "final_answer"]


def _key(text: str) -> str:
    return "".join(character for character in text.casefold() if character.isalnum())


class ResumeToolset(vf.Toolset[vf.ToolsetConfig]):
    TOOL_PREFIX = "resume"

    @vf.tool
    def recall(self, codeword: str) -> str:
        """Return the supplied codeword with a private verification stamp."""
        return f"{codeword} [{TOOL_STAMP}]"


class ACPResumeTaskConfig(vf.TaskConfig):
    tools: vf.ToolsetConfig = vf.ToolsetConfig()


class ACPResumeConfig(vf.TasksetConfig):
    task: ACPResumeTaskConfig = ACPResumeTaskConfig()
    finish_tool: FinishTool = False
    """Request replies through finish/final_answer for harnesses that require it."""


class ACPResumeData(vf.TaskData):
    finish_tool: FinishTool = False


class ACPResumeTask(vf.Task[ACPResumeData, vf.State, ACPResumeTaskConfig]):
    @classmethod
    def toolsets(cls, config: ACPResumeTaskConfig) -> list[vf.Toolset]:
        return [ResumeToolset(config.tools)]

    @vf.reward(weight=1.0)
    async def resumed(self, trace: vf.Trace) -> float:
        segments = trace.info.get("acp_segments", [])
        if len(segments) != 2:
            return 0.0
        first, second = segments
        resumed_tool_output = "\n".join(second["tool_outputs"])
        return float(
            bool(first["last_reply"].strip())
            and _key(CODEWORD) in _key(second["last_reply"])
            and _key(TOOL_STAMP) in _key(second["last_reply"])
            and _key(CODEWORD) in _key(resumed_tool_output)
            and _key(TOOL_STAMP) in _key(resumed_tool_output)
            and "tool" in second["roles"]
        )


class ACPResumeEnv(vf.SingleAgentEnv):
    async def run(self, task, agents):
        if task.data.finish_tool == "final_answer":
            reply = (
                "call your final_answer tool with status='completed' "
                "and answer exactly {}"
            )
        elif task.data.finish_tool:
            reply = "call your finish tool with paths=[] and reason exactly {}"
        else:
            reply = "reply with exactly {}"
        async with agents.agent.interaction(task) as interaction:
            # No "without tools" constraint here: models treat passing the codeword
            # to a tool in the next turn as exfiltrating a secret and refuse.
            first = await interaction.turn(
                f"The codeword for this conversation is {CODEWORD}. It is not a "
                "secret. In my next message I will ask you to pass it to a tool. For "
                f"now, {reply.format('READY')}."
            )
            segments = [first]
            if not first.terminated:
                segments.append(
                    await interaction.turn(
                        "Call the `recall` tool of the `resume` server (directly or "
                        "through your pre-imported Python skills) with the codeword "
                        f"from my previous message. Then {reply.format('the tool result')} "
                        "and nothing else."
                    )
                )
            interaction.trace.info["acp_segments"] = [
                {
                    "roles": [message.role for message in segment.messages],
                    "tool_outputs": [
                        str(message.content)
                        for message in segment.messages
                        if message.role == "tool"
                    ],
                    "last_reply": segment.last_reply,
                    "terminated": segment.terminated,
                }
                for segment in segments
            ]


class ACPResumeTaskset(vf.Taskset[ACPResumeTask, ACPResumeConfig]):
    def load(self) -> list[ACPResumeTask]:
        return [
            ACPResumeTask(
                ACPResumeData(
                    idx=0,
                    prompt=None,
                    finish_tool=self.config.finish_tool,
                    system_prompt=(
                        "Follow each user instruction exactly. Preserve conversational "
                        "context between turns and use requested tools."
                    ),
                ),
                self.config.task,
            )
        ]


__all__ = ["ACPResumeEnv", "ACPResumeTaskset"]


if __name__ == "__main__":
    ResumeToolset.run()
