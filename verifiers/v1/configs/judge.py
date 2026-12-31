"""The judge plugin's config: an endpoint plus prompt/scoring knobs, and the
`judges` entries plugged into a task config."""

from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from pydantic import BaseModel, FiniteFloat, SerializeAsAny

from verifiers.v1.configs.client import BaseClientConfig
from verifiers.v1.configs.harness import ID
from verifiers.v1.configs.sampling import SamplingConfig


class JudgeConfig(BaseClientConfig):
    id: ID = ""
    """Plugin id; empty for a judge called directly by task code."""
    name: str = ""
    """Reward key override for a plugged judge."""
    weight: FiniteFloat = 1.0
    model: str = "openai/gpt-6-luna"
    sampling: SamplingConfig = SamplingConfig()
    prompt: Path | None = None
    """File whose text overrides the judge's default prompt template."""


Judges = list[SerializeAsAny[JudgeConfig]]
"""Config-plugged judges, resolved by id and serialized as their concrete types."""


def judge_key(config: JudgeConfig) -> str:
    return config.name or config.id


def resolve_judges(entries: Sequence[Any]) -> list[JudgeConfig]:
    from verifiers.v1.utils.loaders import judge_config_type

    resolved: list[JudgeConfig] = []
    for entry in entries:
        if isinstance(entry, BaseModel):
            ident = getattr(entry, "id", "")
        else:
            entry = dict(entry)
            ident = entry.get("id")
        if not ident:
            raise ValueError(
                "each `judges` entry needs an `id` (a judge plugin: `reference`, "
                "`rubric`, `decision`, or an installed package)"
            )
        target = judge_config_type(ident)
        if isinstance(entry, target):
            resolved.append(entry)
            continue
        raw = (
            {**entry.model_dump(exclude_unset=True), "id": ident}
            if isinstance(entry, BaseModel)
            else entry
        )
        resolved.append(target.model_validate(raw))
    return resolved


def check_judges(entries: Sequence[JudgeConfig]) -> None:
    for entry in entries:
        if not entry.id:
            raise ValueError(
                "each `judges` entry needs an `id` (a judge plugin: `reference`, "
                "`rubric`, `decision`, or an installed package)"
            )
    keys = Counter(map(judge_key, entries))
    if duplicates := [key for key, count in keys.items() if count > 1]:
        raise ValueError(
            f"`judges` entries share a reward key {sorted(duplicates)}; set a "
            "distinct `name` on each to keep both verdicts"
        )
