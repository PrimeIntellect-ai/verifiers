"""Seeded TextArena games, the game engine playing the user.

The task prompt and the engine reset share a seed so an episode can be reproduced.
The env's `run()` steps the real engine host-side, as the run's user: each
assistant move advances the game, the next observation comes back as the user turn,
and a finished game ends the exchange (no more messages) — its outcome scored
directly off the engine, in scope, with nothing crossing a process boundary.
"""

import copy
import itertools
import random
from collections.abc import Iterator
from typing import Literal

import verifiers.v1 as vf

try:
    import nltk
    import textarena as ta
except ImportError as e:
    raise ImportError(
        "textarena requires nltk and textarena. Install with: uv add 'verifiers[ta]'"
    ) from e

SYSTEM_PROMPT = (
    "You are a competitive game player. Read the game instructions carefully and always "
    "use the exact move format the game requires. Think step-by-step first, then give your "
    "move as the only square-bracketed token in your reply — the game reads the first "
    "bracketed token, so don't put other words in brackets."
)


def _latest_feedback(observation: str) -> str:
    """Send the game's messages for the last move without repeating history."""
    _, player_marker, turn = observation.rpartition("\n[Player] ")
    if player_marker:
        messages = turn.split("\n[GAME] ")[1:]
        return "\n\n".join(message.strip() for message in messages)

    # Wordle logs the player's move under [GAME] and reports feedback in one block.
    latest = observation.rsplit("[GAME]", 1)[-1].strip()
    return latest.split("Feedback:")[-1].strip() if "Feedback:" in latest else latest


class TextArenaConfig(vf.TasksetConfig):
    game: Literal[
        "Wordle-v0",
        "Wordle-v0-long",
        "Hangman-v0",
        "WordLadder-v0",
        "WordSearch-v0",
    ]


class TextArenaData(vf.TaskData):
    info: dict
    """The game id and RNG seed the env reproduces the episode from."""


class TextArenaTask(vf.Task[TextArenaData, vf.State, vf.TaskConfig]):
    def passed(self, trace: vf.Trace) -> bool:
        # TextArena rewards a win above 0 (a loss or failed puzzle at or below it).
        reward = trace.rewards.get("game_reward")
        return reward is not None and reward.score > 0


class TextArenaEnvConfig(vf.EnvConfig):
    player: vf.AgentConfig = vf.AgentConfig()


class TextArenaEnv(vf.Env[TextArenaEnvConfig]):
    async def run(self, task, agents):
        # TextArena uses Python's process-global RNG during reset; seed + make + reset
        # run with no await between them, so concurrent rollouts can't interleave.
        random.seed(task.data.info["seed"])
        game = ta.make(env_id=task.data.info["game"])
        game.reset(num_players=1)
        outcome: dict = {}
        # The seeded board is the task prompt, so the model moves first (a bare
        # turn()); the engine steps host-side and answers with each observation.
        async with agents.player.interaction(task) as interaction:
            segment = await interaction.turn()
            while not segment.terminated:
                game.step(segment.last_reply)
                if game.state.done:
                    outcome["reward"] = float((game.state.rewards or {}).get(0, 0.0))
                    outcome["reason"] = str(game.state.game_info[0]["reason"])
                    break  # game over — end the exchange
                _, observation = game.get_observation()
                segment = await interaction.turn(_latest_feedback(str(observation)))
        trace = interaction.trace
        trace.record_reward("game_reward", outcome.get("reward", 0.0), 1.0)
        if "reason" in outcome:
            trace.info["game_outcome"] = outcome["reason"]


class TextArenaTaskset(vf.Taskset[TextArenaTask, TextArenaConfig]):
    INFINITE = True

    def load(self) -> Iterator[TextArenaTask]:
        nltk.download("words", quiet=True)
        nltk.download("averaged_perceptron_tagger_eng", quiet=True)
        template = ta.make(env_id=self.config.game)

        def observation(seed: int) -> str:
            random.seed(seed)
            env = copy.deepcopy(template)
            env.reset(num_players=1)
            return str(env.get_observation()[1])

        # Reuse the first prompt when a game's initial observation is
        # seed-invariant; otherwise each task must expose its seeded board.
        first = observation(0)
        seed_specific = observation(1) != first
        for i in itertools.count():
            yield TextArenaTask(
                TextArenaData(
                    name=f"{self.config.game}#{i}",
                    prompt=observation(i) if seed_specific else first,
                    system_prompt=SYSTEM_PROMPT,
                    info={"game": self.config.game, "seed": i},
                ),
                self.config.task,
            )
