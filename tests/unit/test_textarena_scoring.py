import pytest

from verifiers.v1.tasksets.textarena import TextArenaData, TextArenaTask


@pytest.mark.parametrize("score, solved", [(0.0, False), (0.8, False), (1.0, True)])
def test_wordle_requires_full_credit_to_pass(make_trace, score, solved):
    task = TextArenaTask(
        TextArenaData(
            idx=0, prompt="Guess the word", info={"game": "Wordle-v0", "seed": 0}
        )
    )
    trace = make_trace()
    # Four green letters on the last guess earn 0.8 even though the game is lost.
    trace.record_reward("game_reward", score)

    assert task.passed(trace) is solved
    assert trace.reward == score
