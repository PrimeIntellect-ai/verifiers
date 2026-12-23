"""Offline checks for the infinite alphabet-sort loader."""

from itertools import islice
from unittest.mock import patch

import pytest
from alphabet_sort.taskset import AlphabetSortConfig, AlphabetSortTaskset


@pytest.mark.parametrize("size", [1, 4, 10])
def test_short_lists_keep_yielding_when_random_turns_do_not_fit(size: int) -> None:
    source = [{"names": [f"Name{i}" for i in range(size)]}]
    with patch("datasets.load_dataset", return_value=source):
        tasks = list(islice(AlphabetSortTaskset(AlphabetSortConfig()), 10))
    assert [task.data.idx for task in tasks] == list(range(10))
    for task in tasks:
        info = task.data.info
        assert (
            len(info["ground_truths"]) == len(info["user_turns"]) == info["num_turns"]
        )
        assert 1 <= len(info["ground_truths"][-1]) <= size


def test_impossible_turns_still_fail_after_deduplicating_names() -> None:
    config = AlphabetSortConfig(min_turns=2, min_names_per_turn=2)
    source = [{"names": ["A B", "AB", "CD", "EF"]}]
    with (
        patch("datasets.load_dataset", return_value=source),
        pytest.raises(ValueError, match="no source name list"),
    ):
        next(iter(AlphabetSortTaskset(config)))
