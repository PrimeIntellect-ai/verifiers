"""Inspect Dockerfile stages and image settings without executing build steps."""

import json
import posixpath
import re
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from itertools import chain
from typing import NamedTuple

from verifiers.v1.utils.env import expand


class Directive(NamedTuple):
    line: int
    keyword: str
    argument: str
    heredocs: tuple[str, ...] = ()


@dataclass(slots=True)
class Stage:
    line: int
    image: str
    name: str | None
    platform: str | None
    directives: list[Directive] = field(default_factory=list)


class Copy(NamedTuple):
    line: int
    keyword: str
    sources: list[str]
    destination: str
    flags: dict[str, str]


@dataclass(slots=True)
class Dockerfile:
    """All stages plus the settings contributed by the selected stage and its bases."""

    stages: list[Stage]
    chain: list[Stage]
    base_image: str
    global_args: dict[str, str]
    env: dict[str, str] = field(default_factory=dict)
    workdir: str | None = None
    user: str | None = None
    shell: list[str] = field(default_factory=lambda: ["/bin/sh", "-c"])
    entrypoint: list[str] | None = None
    cmd: list[str] | None = None
    labels: dict[str, str] = field(default_factory=dict)
    expose: list[str] = field(default_factory=list)
    volumes: list[str] = field(default_factory=list)
    healthcheck: dict | None = None
    stop_signal: str | None = None
    copies: list[Copy] = field(default_factory=list)


_HEADER = re.compile(r"#\s*(syntax|check|escape)\s*=\s*(\S+)\s*", re.IGNORECASE)
_HEREDOC = re.compile(r"\d*<<(-?)(?!<)(.*)")
# Keep quoting until after splitting so an expanded value never creates extra words.
_WORD = re.compile(r"""(?:'[^']*'|"(?:[^"\\]++|\\.)*"|\\.|[^\s'"\\]++)+""")
_QUOTED = re.compile(r"""'([^']*)'|"((?:[^"\\]++|\\.)*)"|\\(.)|[^'"\\]+""")


def _instruction(line: int, text: str, bodies: tuple[str, ...] = ()) -> Directive:
    words = text.split(None, 1)
    if len(words) != 2:
        raise ValueError(f"Line {line}: missing instruction argument")
    return Directive(line, words[0].upper(), words[1], bodies)


def directives(text: str) -> Iterator[Directive]:
    """Stream logical instructions with 1-based source lines and inline file bodies."""
    lines = enumerate(text.removeprefix("\ufeff").splitlines(), 1)
    escape, header = "\\", True
    for start, line in lines:
        line = line.strip()
        if header and (option := _HEADER.fullmatch(line)):
            if option[1].lower() == "escape":
                if option[2] not in ("\\", "`"):
                    raise ValueError(f"Line {start}: invalid escape character")
                escape = option[2]
            continue
        header = False
        if not line or line.startswith("#"):
            continue
        parts = []
        while (len(line) - len(line.rstrip(escape))) % 2:
            parts.append(line[:-1])
            for _, line in lines:
                if line.strip() and not line.lstrip().startswith("#"):
                    line = line.rstrip()
                    break
            else:
                raise ValueError(f"Line {start}: unfinished continuation")
        parts.append(line)
        item = _instruction(start, "".join(parts))
        if "<<" in item.argument:
            item = item._replace(heredocs=tuple(_heredocs(item, lines)))
        yield item


def _heredocs(item: Directive, lines: Iterator[tuple[int, str]]) -> Iterator[str]:
    if item.keyword == "ONBUILD":
        item = _instruction(item.line, item.argument)
    if item.keyword not in {"RUN", "COPY", "ADD"}:
        return
    words = iter(_WORD.findall(item.argument))
    for word in words:
        if not (match := _HEREDOC.fullmatch(word)):
            continue
        delimiter = (match[2] or next(words, "")).strip("\"'")
        body = []
        for _, content in lines:
            if match[1]:
                content = content.lstrip("\t")
            if content == delimiter:
                break
            body.append(content)
        else:
            raise ValueError(
                f"Line {item.line}: missing heredoc terminator {delimiter!r}"
            )
        yield "\n".join(body)


def _value(raw: str, env: Mapping[str, str]) -> str:
    """Unquote a Docker word, expanding only unquoted and double-quoted references."""

    if not ("'" in raw or '"' in raw or "\\" in raw):
        return expand(raw, env, keep_unset=True)

    def unescape(part: re.Match) -> str:
        return part[1] or expand(part[0], env, keep_unset=True)

    def replace(m: re.Match) -> str:
        if m[1] is not None:
            return m[1]
        if m[2] is not None:
            return re.sub(r'\\(["$\\])|[^\\]+|\\', unescape, m[2])
        return m[3] or expand(m[0], env, keep_unset=True)

    return _QUOTED.sub(replace, raw)


def _flags(argument: str) -> tuple[dict[str, str], str]:
    flags = {}
    if not argument.startswith("--"):
        return flags, argument
    for word in _WORD.finditer(argument):
        if not word[0].startswith("--"):
            return flags, argument[word.start() :]
        if word[0] == "--":
            return flags, argument[word.end() :].lstrip()
        key, _, value = word[0][2:].partition("=")
        flags[key] = value
    return flags, ""


def _json(argument: str) -> list[str] | None:
    if argument.startswith("["):
        try:
            value = json.loads(argument)
        except ValueError:
            return None
        if isinstance(value, list) and all(isinstance(arg, str) for arg in value):
            return value
    return None


def _paths(raw: str, values: dict[str, str]) -> list[str]:
    if (paths := _json(raw)) is not None:
        return [expand(path, values, keep_unset=True) for path in paths]
    return [_value(word, values) for word in _WORD.findall(raw)]


def _assignments(line: int, raw: str, values: dict[str, str]) -> dict[str, str]:
    # All assignments in one ENV see the same snapshot, including the legacy KEY value form.
    words = _WORD.findall(raw)
    if words and "=" not in words[0]:
        words = ["=".join(raw.split(None, 1))]
    updates = {}
    for word in words:
        name, sep, value = word.partition("=")
        if not name or not sep:
            raise ValueError(f"Line {line}: invalid assignment")
        updates[name] = _value(value, values)
    return updates


def _stage(item: Directive, defaults: dict[str, str]) -> Stage:
    flags, raw = _flags(item.argument)
    match raw.split():
        case [image]:
            name = None
        case [image, alias, name] if alias.lower() == "as":
            name = name.lower()
        case _:
            raise ValueError(f"Line {item.line}: invalid FROM")
    platform = _value(flags["platform"], defaults) if flags.get("platform") else None
    return Stage(item.line, _value(image, defaults), name, platform)


def _healthcheck(line: int, raw: str) -> dict:
    if raw.upper() == "NONE":
        return {"test": ["NONE"]}
    flags, command = _flags(raw)
    cmd = _instruction(line, command)
    if cmd.keyword != "CMD":
        raise ValueError(f"Line {line}: invalid HEALTHCHECK")
    argv = _json(cmd.argument)
    test = ["CMD", *argv] if argv is not None else ["CMD-SHELL", cmd.argument]
    return {**flags, "test": test}


def _arg(
    raw: str,
    values: dict[str, str],
    overrides: Mapping[str, str],
    defaults: Mapping[str, str] | None = None,
) -> None:
    name, sep, default = raw.partition("=")
    if name in overrides:
        values[name] = overrides[name]
    elif sep:
        values[name] = _value(default, values)
    elif defaults and name in defaults:
        values[name] = defaults[name]


def parse_dockerfile(
    text: str,
    *,
    build_args: Mapping[str, str] | None = None,
    target: str | None = None,
    base_env: Mapping[str, str] | None = None,
    base_workdir: str | None = None,
) -> Dockerfile:
    """Parse once, following FROM inheritance (never COPY --from) for the selected target."""
    overrides = build_args or {}
    defaults: dict[str, str] = {}
    stages: list[Stage] = []
    named: dict[str, Stage] = {}

    for item in directives(text):
        if item.keyword == "FROM":
            stage = _stage(item, defaults)
            if stage.name is not None:
                if stage.name in named:
                    raise ValueError(
                        f"Line {item.line}: duplicate stage {stage.name!r}"
                    )
                named[stage.name] = stage
            stages.append(stage)
        elif stages:
            stages[-1].directives.append(item)
        elif item.keyword == "ARG":
            _arg(item.argument, defaults, overrides)
        else:
            raise ValueError(f"Line {item.line}: expected ARG or FROM")
    if not stages:
        raise ValueError("Dockerfile has no FROM")
    stage = named.get(target.lower()) if target else stages[-1]
    if stage is None:
        raise ValueError(f"Unknown Dockerfile target {target!r}")
    lineage = [stage]
    while (parent := named.get(stage.image.lower())) and parent.line < stage.line:
        lineage.append(parent)
        stage = parent

    result = Dockerfile(
        stages,
        lineage[::-1],
        stage.image,
        defaults,
        env=dict(base_env or {}),
        workdir=base_workdir,
    )
    _apply(result, overrides)
    return result


def _apply(result: Dockerfile, overrides: Mapping[str, str]) -> None:
    """Replay only inherited instructions. An ONBUILD fires on the immediate child."""
    values = result.env.copy()
    triggers = []
    for stage in result.chain:
        current, triggers = triggers, []
        has_cmd = False
        for line, key, raw, bodies in chain(current, stage.directives):
            match key:
                case "ONBUILD":
                    triggers.append(_instruction(line, raw, bodies))
                case "ARG":
                    if raw.partition("=")[0] not in result.env:
                        _arg(raw, values, overrides, result.global_args)
                case "ENV":
                    updates = _assignments(line, raw, values)
                    result.env.update(updates)
                    values.update(updates)
                case "LABEL":
                    result.labels.update(_assignments(line, raw, values))
                case "STOPSIGNAL":
                    result.stop_signal = _value(raw, values)
                case "EXPOSE":
                    result.expose.extend(_value(raw, values).split())
                case "VOLUME":
                    result.volumes.extend(_paths(raw, values))
                case "HEALTHCHECK":
                    result.healthcheck = _healthcheck(line, raw)
                case "WORKDIR":
                    path = _value(raw, values)
                    if path.startswith("/") or result.workdir:
                        path = posixpath.join(result.workdir or "/", path)
                        result.workdir = posixpath.normpath(path)
                case "USER":
                    result.user = _value(raw, values)
                case "SHELL":
                    if not (shell := _json(raw)):
                        raise ValueError(f"Line {line}: SHELL requires a JSON array")
                    result.shell = shell
                case "ENTRYPOINT" | "CMD":
                    argv = _json(raw)
                    if argv is None:
                        argv = [*result.shell, raw]
                    if key == "CMD":
                        result.cmd, has_cmd = argv, True
                    else:
                        result.entrypoint = argv
                        if not has_cmd:
                            result.cmd = None
                case "COPY" | "ADD":
                    flags, raw = _flags(raw)
                    flags = {k: _value(v, values) for k, v in flags.items()}
                    paths = _paths(raw, values)
                    if len(paths) < 2:
                        raise ValueError(
                            f"Line {line}: missing {key} source or destination"
                        )
                    result.copies.append(Copy(line, key, paths[:-1], paths[-1], flags))
