"""Configuration tests for the alphabet-sort reward."""

import pytest
from alphabet_sort.taskset import AlphabetSortTaskConfig
from pydantic import ValidationError


@pytest.mark.parametrize("power", [0, -1])
def test_similarity_power_must_be_positive(power: int) -> None:
    with pytest.raises(ValidationError, match="similarity_power"):
        AlphabetSortTaskConfig(similarity_power=power)


def test_similarity_power_allows_unscaled_scores() -> None:
    assert AlphabetSortTaskConfig(similarity_power=1).similarity_power == 1
