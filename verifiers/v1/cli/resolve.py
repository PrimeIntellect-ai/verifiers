"""Shared CLI resolution: select the environment (and its taskset) by id.

The ids are read from argv *before* the typed parse and the base config's `env`
field is narrowed to the selected env's config class, so the single `cli()` parse
stays typed and `-h` renders the real flags. Ids can also come from a `@ file.toml`:
validation narrows from the parsed data (`resolve_env_field`), so only what the CLI
states explicitly is pre-narrowed — never to a type a config file could contradict.
"""

import contextlib
import sys
from typing import TypeVar

from pydantic import BaseModel, create_model
from pydantic_config import cli

import verifiers.v1 as vf

ConfigT = TypeVar("ConfigT", bound=BaseModel)


@contextlib.contextmanager
def plugin_errors():
    """Surface a plugin-resolution failure (unknown taskset/env/harness id, a bad
    `__all__` export) as the clean one-line exit the CLI's config errors get,
    instead of a raw traceback. Wrap the id-driven narrowing and the typed parse;
    a `SystemExit` from inside passes through untouched."""
    try:
        yield
    except (ModuleNotFoundError, AttributeError, TypeError, ValueError) as e:
        raise SystemExit(str(e)) from e


def with_positional_taskset(
    argv: list[str], flag: str = "--env.taskset.id"
) -> list[str]:
    """A leading bare token is the taskset id — `vf-run gsm8k` == `vf-run --env.taskset.id
    gsm8k` (the taskset-first CLIs `vf-validate`/`vf-debug` pass their own root flag)."""
    if argv and not argv[0].startswith(("-", "@")):
        return [flag, argv[0], *argv[1:]]
    return argv


def references_config_file(argv: list[str]) -> bool:
    """Whether argv points at a `@ file.toml` (any token starting with `@`). Its ids
    are resolved from the parsed data at validation time, so the CLI needn't repeat
    them."""
    return any(arg.startswith("@") for arg in argv)


def extract_id(argv: list[str], field: str) -> str:
    """The chosen `<field>.id` from `--<field>.id <x>` (or `=<x>`) on the CLI, before
    the typed parse (the positional taskset shorthand is applied upstream). Two
    occurrences naming different ids are refused — narrowing would pin the first
    while the config merge takes the last. Absent here, the id can still come from
    a `@ file.toml` — validation resolves it from the parsed data."""
    flag = f"--{field}.id"
    prefix = flag + "="
    found = None
    for i, arg in enumerate(argv):
        if arg == flag and i + 1 < len(argv):
            value = argv[i + 1]
        elif arg.startswith(prefix):
            value = arg[len(prefix) :]
        else:
            continue
        if found is not None and value != found:
            hint = (
                " — the positional <taskset-id> shorthand sets it too"
                if field.endswith("taskset")
                else ""
            )
            raise SystemExit(
                f"{flag} is set twice, with different ids: {found!r} and "
                f"{value!r}{hint}; drop one"
            )
        found = value
    return found or ""


def narrow_taskset_config(base: type[ConfigT], taskset_id: str | None) -> type[ConfigT]:
    """Narrow a CLI config's taskset field to the selected plugin config."""
    if not taskset_id:
        return base
    taskset_type = vf.taskset_config_type(taskset_id)
    return create_model(
        base.__name__,
        __base__=base,
        taskset=(taskset_type, taskset_type(id=taskset_id)),
    )


def narrow_config(base: type[ConfigT], argv: list[str]) -> type[ConfigT]:
    """`base` with its `env` field narrowed to the config class of the env the CLI
    names (`--env.id`, else the taskset's own env, else the single-agent env),
    including its `taskset` sub-field. Ids a config file may set are left to the
    validator; an explicit CLI `--env.id` always narrows (the id is
    authoritative)."""
    taskset_id = extract_id(argv, "env.taskset")
    env_id = extract_id(argv, "env")
    if not env_id and (not taskset_id or references_config_file(argv)):
        return base
    env_type = vf.env_config_type(taskset_id, env_id)
    if taskset_id:
        # Nested narrowing: `--env.taskset.<knob>` parses typed and renders in -h.
        env_type = narrow_taskset_config(env_type, taskset_id)
    default = env_type(id=env_id) if env_id else env_type()
    return create_model(
        base.__name__,
        __base__=base,
        env=(env_type, default),
    )


def parse_cli(
    base: type[ConfigT], argv: list[str], usage: str, *, with_env: bool = False
) -> ConfigT:
    """Parse one command, narrowing plugin fields even when rendering help."""
    field = "env.taskset" if with_env else "taskset"
    argv = with_positional_taskset(argv, flag=f"--{field}.id")
    show_help = not argv or any(arg in ("-h", "--help") for arg in argv)
    if show_help:
        print(usage)
        sys.argv = [sys.argv[0], "--help"]

    # vf-run accepts an environment without an explicit taskset. narrow_config
    # reads the nested taskset id along with the environment id.
    taskset_id = None if with_env else extract_id(argv, "taskset")
    if not (
        show_help
        or taskset_id
        or references_config_file(argv)
        or (with_env and any(arg.startswith("--env.") for arg in argv))
    ):
        raise SystemExit(usage)

    with plugin_errors():
        config_type = (
            narrow_config(base, argv)
            if with_env
            else narrow_taskset_config(base, taskset_id)
        )
        if not show_help:
            sys.argv = [sys.argv[0], *argv]
        return cli(config_type)
