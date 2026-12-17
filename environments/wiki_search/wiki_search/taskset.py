"""Answer trivia with a worker-shared wiki corpus and a reference judge.

The tool server builds an expensive corpus/index in its process-level `setup`, so
`Taskset.toolsets` launches one instance per environment worker instead of rebuilding it
per rollout. The tools are read-only; grading comes from the plugged wiki-search judge
(class-level prompt; reject incoherent answers).
"""

from collections.abc import Iterator
from itertools import islice

from pydantic import Field

import verifiers.v1 as vf
from wiki_search.judge import WikiSearchJudgeConfig
from wiki_search.servers.wiki import WikiSearchToolset

SYSTEM = (
    "Use the Wikipedia search tools — `wiki_search_pages` to find relevant pages, "
    "`wiki_view_sections` to list a page's sections, and `wiki_read_section` to read "
    "one — to answer the question. When confident, reply with a concise final answer."
)

# The question bank and count are fixed properties of this env, not eval-time
# knobs (the searchable corpus is built in `WikiSearchToolset.setup`).
QUESTIONS_DATASET = "willcb/wiki-trivia-questions-v4"
NUM_QUESTIONS = 20


class WikiSearchTaskConfig(vf.TaskConfig):
    # Users can replace or reconfigure this judge through --taskset.task.judges.
    judges: vf.Judges = Field(default_factory=lambda: [WikiSearchJudgeConfig()])


class TriviaTaskData(vf.TaskData):
    # These fields feed the reference judge's question and answer template values.
    question: str
    answer: str


class TriviaTask(vf.Task[TriviaTaskData, vf.State, WikiSearchTaskConfig]):
    def passed(self, trace: vf.Trace) -> bool:
        # The reference judge scores 1 for a correct answer; it can be renamed or replaced from config.
        judges = [judge for judge in self.plugged_judges() if judge.config.weight]
        rewards = [trace.rewards.get(judge.reward_name) for judge in judges]
        return bool(rewards) and all(
            reward is not None and reward.score == 1.0 for reward in rewards
        )


class WikiSearchConfig(vf.TasksetConfig):
    tools: vf.SharedToolsetConfig = vf.SharedToolsetConfig()
    task: WikiSearchTaskConfig = WikiSearchTaskConfig()


class WikiSearchTaskset(vf.Taskset[TriviaTask, WikiSearchConfig]):
    @classmethod
    def toolsets(cls, config: WikiSearchConfig) -> list[vf.Toolset]:
        return [WikiSearchToolset(config.tools)]

    def load(self) -> Iterator[TriviaTask]:
        from datasets import load_dataset

        rows = load_dataset(QUESTIONS_DATASET, split="train")
        for row in islice(rows, NUM_QUESTIONS):
            yield TriviaTask(
                TriviaTaskData(
                    question=row["question"],
                    answer=str(row["answer"]),
                    prompt=f"{SYSTEM}\n\nQuestion: {row['question']}",
                ),
                self.config.task,
            )
