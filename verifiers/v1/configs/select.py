"""Which of a taskset's tasks a run uses: `Taskset.select(SelectConfig)`, under
`--select.*` on the run, debug and validate CLIs (`SelectCLIConfig`)."""

import math
import re
import sys
from collections.abc import Iterator
from pathlib import Path

from pydantic import AliasChoices, Field, field_validator, model_validator
from pydantic_config import BaseConfig

IDX_RANGE = re.compile(r"(\d*):(\d*)(?::(\d*))?")


class TaskMatchFilesConfig(BaseConfig):
    """Newline-delimited text files with more entries for each `TaskMatchConfig`
    list, one entry per line. Blank lines are skipped."""

    idx: Path | None = None
    ids: Path | None = None
    keys: Path | None = None
    names: Path | None = None


class TaskMatchConfig(BaseConfig):
    """Tasks named by position or identity; a task matches when any list names it."""

    idx: list[int | str] = Field(default_factory=list)
    """Positions in the taskset's `load()` stream (`TaskData.idx`): ints and Python
    slices `start:stop:step`, each part optional (`"100:"`, `":50"`, `"::2"`).
    Negative positions are not supported. A comma-separated string also works
    (`"0:10,17"`)."""
    ids: list[str] = Field(default_factory=list)
    """`TaskData.id` values."""
    keys: list[str] = Field(default_factory=list)
    """`Task.key` values, as recorded on each trace (`task.key`)."""
    names: list[str] = Field(default_factory=list)
    """`TaskData.name` values."""
    files: TaskMatchFilesConfig = TaskMatchFilesConfig()
    """Files whose lines extend the lists above, for selections too long to write
    inline (`files.ids = "ids.txt"`). Validation reads them into the lists and
    resets `files`."""

    @field_validator("idx", mode="before")
    @classmethod
    def _parse_idx(cls, value):
        if isinstance(value, (int, str)):
            value = [value]
        items: list[int | str] = []
        for item in value:
            if isinstance(item, str) and "," in item:
                items.extend(_parse_idx_item(part) for part in item.split(","))
            else:
                items.append(_parse_idx_item(item))
        return items

    @model_validator(mode="after")
    def _read_files(self):
        for field, path in self.files:
            if path is None:
                continue
            entries = filter(None, map(str.strip, path.read_text().splitlines()))
            if field == "idx":
                self.idx.extend(_parse_idx_item(entry) for entry in entries)
            else:
                getattr(self, field).extend(entries)
        self.files = TaskMatchFilesConfig()
        return self

    @property
    def empty(self) -> bool:
        return not (self.idx or self.ids or self.keys or self.names)

    def idx_ranges(self) -> list[range]:
        """`idx` as ranges; an open-ended slice stops at `sys.maxsize`."""
        return [
            range(item, item + 1) if isinstance(item, int) else _slice_range(item)
            for item in self.idx
        ]

    def idx_slices(self) -> Iterator[tuple[str, range]]:
        """Yield just the slices, leaving individual positions as integers."""
        for item in self.idx:
            if isinstance(item, str):
                yield item, _slice_range(item)

    def filter_tail(self, previous: bytes, *, keep: bool) -> bytes:
        """Possible positions in one repeating period, beyond all finite endpoints.

        Ignore identities and finite starts. An empty mask proves an unbounded
        stream would eventually have no matches, even after several filters.
        """
        classes = {
            (span.step, span.start % span.step)
            for item, span in self.idx_slices()
            if not item.split(":")[1]
        }
        # Include copies eligible positions. Exclude clears the matching ones.
        permitted = previous.translate(b"\x00" + b"\x01" * 255)
        if not classes:
            return bytes(len(previous)) if keep else permitted
        selected = bytearray(len(previous)) if keep else bytearray(permitted)
        for step, offset in sorted(classes):
            combined = math.lcm(len(selected), step)
            if combined > 65536:
                # Never allocate a mask proportional to arbitrary user strides.
                # Overestimate possible matches rather than reject a valid view.
                if keep:
                    return previous
                continue
            if combined != len(selected):
                copies = combined // len(selected)
                selected *= copies
                if keep:
                    permitted *= copies
            selected[offset::step] = (
                permitted[offset::step] if keep else bytes(combined // step)
            )
        del permitted  # Release the expanded input before copying the output.
        return bytes(selected)

    @property
    def idx_tail(self) -> bool:
        """Whether open slices provably name every position from some start on."""
        return 1 not in self.filter_tail(b"\x01", keep=False)

    def idx_bound(self, *, tight: bool) -> int | None:
        """Exclusive endpoint for a closed, position-only match."""
        if not self.idx or self.ids or self.keys or self.names:
            return None
        stop = 0
        for item in self.idx:
            if isinstance(item, int):
                end = item + 1
            else:
                if not item.split(":")[1]:
                    return None
                span = _slice_range(item)
                end = span[-1] + 1 if tight else span.stop
            stop = max(stop, end)
        return stop

    @property
    def idx_stop(self) -> int | None:
        """Largest configured exclusive endpoint for a closed, position-only match."""
        return self.idx_bound(tight=False)


def _slice_range(item: str) -> range:
    start, stop, step = (item.split(":") + [""])[:3]
    return range(int(start or 0), int(stop or sys.maxsize), int(step or 1))


def _parse_idx_item(item: int | str) -> int | str:
    if isinstance(item, int):
        if item < 0:
            raise ValueError(f"idx {item} is negative")
        return item
    text = item.strip()
    if text.isdigit():
        return int(text)
    match = IDX_RANGE.fullmatch(text)
    if match is None:
        raise ValueError(f"idx {item!r} is not an int or a 'start:stop:step' slice")
    start, stop, step = match.groups()
    if step and int(step) == 0:
        raise ValueError(f"idx slice {item!r} has step 0")
    if stop and int(start or 0) >= int(stop):
        raise ValueError(f"idx range {item!r} is empty")
    return text


class SelectConfig(BaseConfig):
    """The steps apply in a fixed order: `include` keeps tasks, `exclude` drops them,
    then `rqmc_from` (or `shuffle`), `skip` and `limit` pick from what is left."""

    include: TaskMatchConfig = TaskMatchConfig()
    """Keep only the tasks this names. Empty keeps all."""
    exclude: TaskMatchConfig = TaskMatchConfig()
    """Drop the tasks this names."""
    rqmc_from: Path | None = None
    """Path to prior task scores (`traces.jsonl`, a results/trace directory, or a JSON
    key-to-score mapping). When set, orders kept tasks with 1D Owen-scrambled dyadic
    stratification over those scores under `seed`, taking precedence over `shuffle`.
    Needs a finite stream: an infinite taskset must be bounded by closed `include.idx`
    ranges first."""
    shuffle: bool = False
    """Shuffle the kept tasks under `seed`. Ignored when `rqmc_from` is set. Needs a
    finite stream: an infinite taskset must be bounded by closed `include.idx` ranges
    first."""
    seed: int = 0
    """Seed for `rqmc_from` and `shuffle`, fixed so runs select the same tasks."""
    skip: int = Field(0, ge=0)
    """Drop this many tasks after ordering."""
    limit: int | None = Field(None, ge=1)
    """Take at most this many tasks after `skip` (None = all)."""


class SelectCLIConfig(SelectConfig):
    """`SelectConfig` with CLI short flags, for the one `select` block of an entrypoint:
    `-n` sets `limit` and `-s` sets `shuffle`."""

    shuffle: bool = Field(False, validation_alias=AliasChoices("shuffle", "s"))
    """Shuffle the kept tasks under `seed` (`-s`). Needs a finite stream: an infinite
    taskset must be bounded by closed `include.idx` ranges first."""
    limit: int | None = Field(None, ge=1, validation_alias=AliasChoices("limit", "n"))
    """Take at most this many tasks after `skip` (`-n`; None = all)."""
