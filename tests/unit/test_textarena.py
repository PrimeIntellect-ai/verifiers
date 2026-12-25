from verifiers.v1.tasksets.textarena.taskset import _latest_feedback


def test_latest_feedback_keeps_all_game_messages_for_the_last_move() -> None:
    hangman = (
        "\n[Player] [X]"
        "\n[GAME] Your guess of X is not in the word. You have 5 lives left."
        "\n[GAME] \nC00 C01 C02 C03\n  _   _   _   _ "
        "\n[Player] [Q]"
        "\n[GAME] Your guess of Q is not in the word. You have 4 lives left."
        "\n[GAME] \nC00 C01 C02 C03\n  _   _   _   _ "
    )
    assert _latest_feedback(hangman) == (
        "Your guess of Q is not in the word. You have 4 lives left."
        "\n\nC00 C01 C02 C03\n  _   _   _   _"
    )

    wordle = (
        "\n[GAME] You are Playing Wordle."
        "\n[GAME] [apple]"
        "\n[GAME] You submitted [apple].\nFeedback:\nA P P L E\nX X X X X"
        "\nYou have 5 guesses left."
    )
    assert _latest_feedback(wordle) == "A P P L E\nX X X X X\nYou have 5 guesses left."
