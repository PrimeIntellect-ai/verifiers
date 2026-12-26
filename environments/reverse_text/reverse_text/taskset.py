"""reverse-text: reverse a string character-by-character (single-turn).

The model is asked to reverse the prompt and wrap the answer in `<reversed_text>`
tags. The reward is the SequenceMatcher ratio between the parsed answer and the ground-truth
reversal. A pure-trace reward (no runtime needed) — the canonical tiny RL env, and
the starter for prime-rl training.
"""

import re
from collections.abc import Iterator
from difflib import SequenceMatcher

import verifiers.v1 as vf

SYSTEM = (
    "Reverse the text character-by-character. Put your answer in <reversed_text> tags."
)
_TAG = re.compile(r"<reversed_text>(.*?)</reversed_text>", re.DOTALL)


class ReverseTextData(vf.TaskData):
    answer: str
    """The ground-truth reversal of the prompt text."""


class ReverseTextTask(vf.Task[ReverseTextData]):
    @vf.stop
    async def single_turn(self, trace: vf.Trace) -> bool:
        # Reverse-text is single-turn: refuse a second turn so the model answers once.
        return trace.num_turns >= 1

    def passed(self, trace: vf.Trace) -> bool:
        # The reward is a sequence-match ratio; only the exact reversal solves it.
        reward = trace.rewards.get("lcs")
        return reward is not None and reward.score == 1.0

    @vf.reward(weight=1.0)
    async def lcs(self, trace: vf.Trace) -> float:
        match = _TAG.search(trace.last_reply)
        response = match.group(1).strip() if match else ""
        return SequenceMatcher(None, response, self.data.answer).ratio()


class ReverseTextConfig(vf.TasksetConfig):
    dataset_name: str = "PrimeIntellect/Reverse-Text-RL"
    dataset_split: str = "train"


class ReverseTextTaskset(vf.Taskset[ReverseTextTask, ReverseTextConfig]):
    def load(self) -> Iterator[ReverseTextTask]:
        from datasets import load_dataset

        rows = load_dataset(self.config.dataset_name, split=self.config.dataset_split)
        for row in rows:
            yield ReverseTextTask(
                ReverseTextData(
                    prompt=row["prompt"],
                    system_prompt=SYSTEM,
                    answer=row["prompt"][::-1],
                ),
                self.config.task,
            )
