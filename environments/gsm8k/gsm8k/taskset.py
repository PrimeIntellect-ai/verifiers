"""gsm8k: grade-school math word problems (single-turn, in-runtime verification).

The reward and gold validation run `verify.py` in the rollout's runtime using uv.
"""

from collections.abc import Iterator
from pathlib import Path
from typing import Literal

import verifiers.v1 as vf

SYSTEM = (
    "Solve the grade-school math problem. Reason step by step, then give the final "
    "answer as a single number on the last line, prefixed with '#### ' (e.g. '#### 42')."
)
VERIFY = (Path(__file__).parent / "verify.py").read_bytes()


class GSM8KData(vf.TaskData):
    answer: str
    """The ground-truth final answer (the value after GSM8K's `####`)."""


class GSM8KTask(vf.Task[GSM8KData]):
    async def setup(self, runtime: vf.Runtime) -> None:
        # Pre-provision the verifier's uv env while the runtime still has internet —
        # with a restricted allowlist it is cut before the agent runs, and
        # scoring happens after that.
        await runtime.prepare_uv_script(VERIFY)

    async def _verify(self, runtime: vf.Runtime, prediction: str) -> float:
        result = await runtime.run_uv_script(
            VERIFY, args=[self.data.answer, prediction]
        )
        if result.exit_code != 0:
            raise RuntimeError(f"verify.py failed: {result.stderr.strip()[-500:]}")
        lines = result.stdout.strip().splitlines()
        return float(lines[-1]) if lines else 0.0

    def passed(self, trace: vf.Trace) -> bool:
        reward = trace.rewards.get("correct")
        return reward is not None and reward.score == 1.0

    @vf.reward(weight=1.0)
    async def correct(self, trace: vf.Trace, runtime: vf.Runtime) -> float:
        return await self._verify(runtime, trace.last_reply)

    async def validate(self, runtime: vf.Runtime) -> bool:
        """Valid iff the verifier accepts the ground-truth answer: run `verify.py` on the gold
        answer as a well-formed `#### N` prediction and require a 1.0 score — catching rows the
        verifier can't parse or grade (the model-free counterpart of the `correct` reward)."""
        return await self._verify(runtime, f"#### {self.data.answer}") == 1.0


class GSM8KConfig(vf.TasksetConfig):
    split: Literal["train", "test"] = "test"


class GSM8KTaskset(vf.Taskset[GSM8KTask, GSM8KConfig]):
    def load(self) -> Iterator[GSM8KTask]:
        from datasets import load_dataset

        rows = load_dataset("openai/gsm8k", "main", split=self.config.split)
        for row in rows:
            yield GSM8KTask(
                GSM8KData(
                    prompt=f"{SYSTEM}\n\n{row['question']}",
                    answer=row["answer"].split("####")[-1].strip(),
                ),
                self.config.task,
            )
