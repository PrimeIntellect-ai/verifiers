"""The taskset: a thin loader that yields typed tasks.

A `Taskset` is the data half of an environment: config in, tasks out. `load()` is
the main hook that builds each task:

    def load(self) -> Iterable[MyTask]:
        for row in ...:
            yield MyTask(MyData(prompt=..., ...), self.config.task)

`load` may also be a generator for infinite tasksets. There is a one-to-one
mapping between taskset and task type, i.e. a taskset may only yield one task
type. Iterating the taskset sets each task's `idx` to its position in `load()`.

Lazy views pick which tasks an iteration yields, chainable in any order:

    taskset.include(idx=["0:100"]).exclude(names=["broken"]).shuffle(seed=0).take(5)

`select(SelectConfig)` chains them in the config's fixed order; the run, debug,
and validate entrypoints and prime-rl all select through it.
"""

from __future__ import annotations

import copy
import itertools
import random
from abc import ABC, abstractmethod
from bisect import bisect_right
from collections.abc import Callable, Iterable, Iterator, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any, Generic, Self

from typing_extensions import TypeVar

from verifiers.v1.configs.select import SelectConfig, TaskMatchConfig
from verifiers.v1.configs.taskset import TasksetConfig
from verifiers.v1.task import Task, TaskT
from verifiers.v1.utils.generic import concrete_type
from verifiers.v1.utils.logging import get_logger
from verifiers.v1.utils.rqmc import load_rqmc_scores, order_tasks_rqmc

if TYPE_CHECKING:
    from verifiers.v1.mcp import Toolset

logger = get_logger(__name__)

TasksetConfigT = TypeVar("TasksetConfigT", bound=TasksetConfig, default=TasksetConfig)

Transform = Callable[[Iterator[Any]], Iterator[Any]]


class Taskset(ABC, Generic[TaskT, TasksetConfigT]):
    INFINITE: bool = False
    """Whether `load()` yields tasks forever. A view can still bound the iteration
    (see `bounded`)."""

    transform: Transform | None = None
    """Iteration transform carried by the views (see `_view`)."""
    _bounded: bool | None = None
    _tail: bytes = b"\x01"
    """Possible positions modulo a period on an unbounded stream."""
    _ordered: bool = True
    """Whether the view still yields tasks in `load()` order (no shuffle yet)."""

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        if "__init__" in cls.__dict__:
            raise TypeError(
                f"{cls.__name__} must not override Taskset.__init__; implement load() instead"
            )

    def __init__(self, config: TasksetConfigT) -> None:
        self.config = config
        override = config.system_prompt
        self.system_prompt = override.read_text() if override is not None else None

    @abstractmethod
    def load(self) -> Iterable[TaskT]:
        """Build and yield the taskset's tasks; may be a generator (see module doc)."""

    @property
    def bounded(self) -> bool:
        """Whether iterating ends: `load()` is finite, or a view caps it (`take`, or
        `include` with only closed `idx` ranges)."""
        return not self.INFINITE if self._bounded is None else self._bounded

    def __iter__(self) -> Iterator[TaskT]:
        """Lazily iterate `load()` with each task's `idx` set to its position and the
        config-layer system prompt applied, then the views' transform. The views see
        the final task data, so a `keys` match compares the keys that traces record.
        This is the read path; `load` is the subclass hook."""
        update = (
            {} if self.system_prompt is None else {"system_prompt": self.system_prompt}
        )
        tasks: Iterator[TaskT] = (
            task.with_data(idx=idx, **update) for idx, task in enumerate(self.load())
        )
        return tasks if self.transform is None else self.transform(tasks)

    def include(self, **match: Any) -> Self:
        """A view keeping only the tasks `match` names by `idx`, `ids`, `keys` or
        `names` (see `TaskMatchConfig`). An identity match on an unbounded view could
        read forever waiting for a match, so it raises there."""
        config = TaskMatchConfig(**match)
        if not self.bounded and (config.ids or config.keys or config.names):
            raise ValueError(
                f"{type(self).__name__} is infinite - include by ids, keys or names "
                "may never end; bound it first with closed include idx ranges"
            )
        # Positions arrive in increasing order until a shuffle, so reading can stop
        # past the last closed idx range.
        stop = config.idx_bound(tight=True) if self._ordered else None
        view = self._view(lambda tasks: _match(tasks, config, True, "include", stop))
        if stop is not None:
            view._bounded = True
        elif not self.bounded:
            view._tail = config.filter_tail(self._tail, keep=True)
            if 1 not in view._tail:
                raise ValueError(
                    f"{type(self).__name__} is infinite - include leaves no matching positions in the tail"
                )
        return view

    def exclude(self, **match: Any) -> Self:
        """A view dropping the tasks `match` names (see `include`). Dropping every
        position from some start on leaves an unbounded view nothing to yield past
        it, so that raises there."""
        config = TaskMatchConfig(**match)
        view = self._view(lambda tasks: _match(tasks, config, False, "exclude", None))
        if not self.bounded:
            view._tail = config.filter_tail(self._tail, keep=False)
            if 1 not in view._tail:
                raise ValueError(
                    f"{type(self).__name__} is infinite - excluding these open idx ranges "
                    "eventually drops every task. Bound the source first."
                )
        return view

    def shuffle(self, seed: int = 0) -> Self:
        """A shuffled view under `seed` (materializes on iteration); raises on an
        unbounded view — bound it first with `take` or closed `include` idx ranges.
        `select` applies `limit` after the shuffle, so there only closed
        `include.idx` ranges can bound it."""
        if not self.bounded:
            raise ValueError(
                f"{type(self).__name__} is infinite - cannot shuffle; bound it first "
                "with closed include idx ranges (e.g. --select.include.idx 0:1000), "
                "or with take(n) before shuffle() in Python"
            )

        def shuffled(tasks: Iterator[TaskT]) -> Iterator[TaskT]:
            materialized = list(tasks)
            random.Random(seed).shuffle(materialized)
            return iter(materialized)

        view = self._view(shuffled)
        view._ordered = False
        return view

    def rqmc(self, scores: Mapping[str, float] | Path, seed: int = 0) -> Self:
        """An Owen-scrambled 1D RQMC stratified view over prior task `scores` under
        `seed` (materializes on iteration); raises on an unbounded view — bound it first
        with `take` or closed `include` idx ranges. `scores` may be a mapping from task
        key/hash to numeric score, or a path to a `traces.jsonl` file, trace directory,
        or JSON score map. Falls back to deterministic `shuffle(seed)` with a warning if
        no tasks match."""
        if not self.bounded:
            raise ValueError(
                f"{type(self).__name__} is infinite - cannot order with rqmc; bound it "
                "first with closed include idx ranges (e.g. --select.include.idx 0:1000), "
                "or with take(n) before rqmc() in Python"
            )
        resolved = (
            load_rqmc_scores(scores) if isinstance(scores, Path) else dict(scores)
        )

        def ordered(tasks: Iterator[TaskT]) -> Iterator[TaskT]:
            return iter(order_tasks_rqmc(list(tasks), resolved, seed=seed))

        view = self._view(ordered)
        view._ordered = False
        return view

    def skip(self, num_tasks: int) -> Self:
        """A view without the first `num_tasks` tasks."""
        return self._view(lambda tasks: itertools.islice(tasks, num_tasks, None))

    def take(self, num_tasks: int) -> Self:
        """A lazy, always-finite view of the first `num_tasks` tasks."""
        view = self._view(lambda tasks: itertools.islice(tasks, num_tasks))
        view._bounded = True
        return view

    def select(self, config: SelectConfig) -> Self:
        """The views `config` describes, chained in its fixed order: `include`,
        `exclude`, `rqmc` (or `shuffle`), `skip`, `take`."""
        view = self
        if not config.include.empty:
            view = view.include(**config.include.model_dump())
        if not config.exclude.empty:
            view = view.exclude(**config.exclude.model_dump())
        if config.rqmc_from is not None:
            view = view.rqmc(config.rqmc_from, config.seed)
        elif config.shuffle:
            view = view.shuffle(config.seed)
        if config.skip:
            view = view.skip(config.skip)
        if config.limit is not None:
            view = view.take(config.limit)
        return view

    def _view(self, transform: Transform) -> Self:
        """A shallow copy of this taskset iterating through `transform`, composed
        onto any transform this taskset already carries."""
        clone = copy.copy(self)
        prev = self.transform
        clone.transform = (
            transform if prev is None else lambda tasks: transform(prev(tasks))
        )
        return clone

    @classmethod
    def task_type(cls) -> type[Task]:
        return concrete_type(cls, Task, origin=Taskset) or Task

    @classmethod
    def toolsets(cls, config: TasksetConfigT) -> list[Toolset]:
        """Tool servers shared by all tasks in the taskset (one global instance
        per server, reused across an environment worker's rollouts), each
        constructed with its config off `config` — override and wire explicitly:

            @classmethod
            def toolsets(cls, config: MyConfig) -> list[vf.Toolset]:
                return [SearchToolset(config.tools)]
        """
        return []


def _match(
    tasks: Iterator[TaskT],
    match: TaskMatchConfig,
    keep: bool,
    label: str,
    stop: int | None,
) -> Iterator[TaskT]:
    """The tasks `match` names (`keep`) or does not name, reading no further than
    position `stop`. Once reading ends, warns about entries that matched no task, as
    these are usually typos."""
    # A file of individual positions can be as large as the taskset. Only slices
    # need a range check for each task.
    positions = {item for item in match.idx if isinstance(item, int)}
    slices = sorted(dict(match.idx_slices()).items(), key=lambda pair: pair[1].start)
    # Prefix maxima account for nested slices. A task can skip both slices that
    # have ended and ones that have not started, even after a shuffle.
    starts = [span.start for _, span in slices]
    stops = list(itertools.accumulate((span.stop for _, span in slices), max))
    wanted = {"ids": set(match.ids), "keys": set(match.keys), "names": set(match.names)}
    missing_values = {field: values.copy() for field, values in wanted.items()}
    hit_indices: set[int | str] = set()
    for task in tasks:
        idx = task.data.idx
        if stop is not None and idx >= stop:
            break
        matched = idx in positions
        if matched:
            hit_indices.add(idx)
        candidates = slices
        if len(slices) > 1 and not starts[-1] <= idx < stops[0]:
            candidates = slices[bisect_right(stops, idx) : bisect_right(starts, idx)]
        for item, span in candidates:
            if idx in span:
                hit_indices.add(item)
                matched = True
        if wanted["ids"] and task.data.id in wanted["ids"]:
            missing_values["ids"].discard(task.data.id)
            matched = True
        if wanted["names"] and task.data.name in wanted["names"]:
            missing_values["names"].discard(task.data.name)
            matched = True
        if wanted["keys"] and (key := task.key) in wanted["keys"]:
            missing_values["keys"].discard(key)
            matched = True
        if matched == keep:
            yield task
        if stop is not None and idx + 1 >= stop:
            break
    missing: dict[str, list] = {
        field: sorted(values) for field, values in missing_values.items() if values
    }
    if unmatched := [item for item in match.idx if item not in hit_indices]:
        missing["idx"] = unmatched
    if missing:
        logger.warning("%s matched no task for %s", label, missing)
