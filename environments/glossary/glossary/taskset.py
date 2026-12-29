"""The simplest locally authored, task-scoped tool example.

`GlossaryToolset` is a vf-native class with an `@vf.tool` method. Verifiers launches
one server per rollout and exposes it as `facts_lookup`; compare `deepwiki` for a remote
server and `wiki_search` for an expensive worker-shared server.
"""

import verifiers.v1 as vf
from glossary.servers.facts import FACTS, GlossaryToolset


class GlossaryTaskConfig(vf.TaskConfig):
    tools: vf.ToolsetConfig = vf.ToolsetConfig()


class GlossaryTaskData(vf.TaskData):
    answer: str
    """The fact the `lookup` tool returns for this task's entity."""


class GlossaryTask(vf.Task[GlossaryTaskData, vf.State, GlossaryTaskConfig]):
    @classmethod
    def toolsets(cls, config: GlossaryTaskConfig) -> list[vf.Toolset]:
        return [GlossaryToolset(config.tools)]

    def passed(self, trace: vf.Trace) -> bool:
        reward = trace.rewards.get("looked_up")
        return reward is not None and reward.score == 1.0

    @vf.reward(weight=1.0)
    async def looked_up(self, trace: vf.Trace) -> float:
        return float(self.data.answer.lower() in trace.last_reply.lower())


class GlossaryConfig(vf.TasksetConfig):
    task: GlossaryTaskConfig = GlossaryTaskConfig()


class GlossaryTaskset(vf.Taskset[GlossaryTask, GlossaryConfig]):
    def load(self) -> list[GlossaryTask]:
        return [
            GlossaryTask(
                GlossaryTaskData(
                    name=entity.title(),
                    prompt=(
                        f'Use the `facts_lookup` tool to look up "{entity.title()}", then '
                        "reply with exactly what it returns inside <answer></answer> tags."
                    ),
                    answer=fact,
                ),
                self.config.task,
            )
            for entity, fact in FACTS.items()
        ]
