"""Inspect Dockerfile stages and image settings without executing build steps."""

import json
import posixpath
import re
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from itertools import chain
from typing import NamedTuple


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
    flags: dict[str, str | list[str]]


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
_PARAMETER = r"[a-zA-Z_]\w*|\d+|[*@#?$!-]"
_REFERENCE = re.compile(
    rf"\$(?:({_PARAMETER})|\{{({_PARAMETER})(:?[-+?]|\}})|\{{)", re.ASCII
)


# Keep quoting until after splitting so an expanded value never creates extra words.
class _Words:
    def __init__(self, escape: str):
        self.escape = escape
        esc = re.escape(escape)
        self.word = re.compile(
            rf"""(?:'[^']*'|"(?:[^"{esc}]++|{esc}.)*"|{esc}.|[^\s'"{esc}]++)+"""
        )

    def value(self, raw: str, env: Mapping[str, str] | None = None) -> str:
        """Read a Docker word. Heredoc delimiters receive no expansion."""
        if not ("'" in raw or '"' in raw or self.escape in raw or "$" in raw):
            return raw

        def read(pos: int, end: str = "") -> tuple[str, int]:
            parts = []
            while pos < len(raw):
                char = raw[pos]
                pos += 1
                if char == end:
                    return "".join(parts), pos
                if char == self.escape and pos < len(raw):
                    if end != '"' or raw[pos] in ('"', "$", self.escape):
                        char = raw[pos]
                        pos += 1
                elif char == "'" and end != '"':
                    stop = raw.index("'", pos)
                    char, pos = raw[pos:stop], stop + 1
                elif char == '"':
                    char, pos = read(pos, '"')
                elif (
                    char == "$"
                    and env is not None
                    and (ref := _REFERENCE.match(raw, pos - 1))
                ):
                    pos = ref.end()
                    plain, braced, op = ref.groups()
                    name = plain or braced
                    if name is None:
                        raise ValueError("Invalid variable reference")
                    value = env.get(name)
                    if op and op != "}":
                        # BuildKit expands the operand even when its value is discarded.
                        word, pos = read(pos, "}")
                        missing = value is None or (op.startswith(":") and not value)
                        if op.endswith("+"):
                            value = "" if missing else word
                        elif missing:
                            if op.endswith("?"):
                                raise ValueError(
                                    f"{name}: {word or 'required variable is missing'}"
                                )
                            value = word
                    char = value or ""
                parts.append(char)
            if end:
                raise ValueError(f"Unclosed Dockerfile expression, expected {end!r}")
            return "".join(parts), pos

        return read(0)[0]

    def flags(
        self, argument: str, env: Mapping[str, str] | None = None
    ) -> tuple[dict, str]:
        flags: dict = {}
        if not argument.startswith("--"):
            return flags, argument
        for word in self.word.finditer(argument):
            if not word[0].startswith("--"):
                return flags, argument[word.start() :]
            if word[0] == "--":
                return flags, argument[word.end() :].lstrip()
            key, _, value = word[0][2:].partition("=")
            value = self.value(value, env)
            if key == "exclude":
                flags.setdefault(key, []).append(value)
            else:
                flags[key] = value
        return flags, ""

    def paths(self, raw: str, values: dict[str, str]) -> list[str]:
        paths = _json(raw)
        if paths is None:
            paths = self.word.findall(raw)
        return [self.value(path, values) for path in paths]

    def assignments(
        self, line: int, raw: str, values: dict[str, str]
    ) -> dict[str, str]:
        # All assignments in one ENV see the same snapshot, including the legacy KEY value form.
        words = self.word.findall(raw)
        if words and "=" not in words[0]:
            words = ["=".join(raw.split(None, 1))]
        updates = {}
        for word in words:
            name, sep, value = word.partition("=")
            name = self.value(name, values)
            if not name or not sep:
                raise ValueError(f"Line {line}: invalid assignment")
            updates[name] = self.value(value, values)
        return updates

    def args(
        self,
        raw: str,
        values: dict[str, str],
        overrides: Mapping[str, str],
        defaults: Mapping[str, str] | None = None,
        env: Mapping[str, str] | None = None,
    ) -> None:
        for declaration in self.word.findall(raw):
            name, sep, default = declaration.partition("=")
            if env and name in env:
                continue
            if name in overrides:
                values[name] = overrides[name]
            elif sep:
                values[name] = self.value(default, values)
            elif defaults and name in defaults:
                values[name] = defaults[name]


_SYNTAX = {char: _Words(char) for char in ("\\", "`")}


def _instruction(line: int, text: str, bodies: tuple[str, ...] = ()) -> Directive:
    words = text.split(None, 1)
    if len(words) != 2:
        raise ValueError(f"Line {line}: missing instruction argument")
    return Directive(line, words[0].upper(), words[1], bodies)


def directives(text: str) -> Iterator[Directive]:
    """Stream logical instructions with 1-based source lines and inline file bodies."""
    return _read(text)[1]


def _read(text: str) -> tuple[_Words, Iterator[Directive]]:
    lines = enumerate(text.removeprefix("\ufeff").splitlines(), 1)
    words = _SYNTAX["\\"]
    for start, line in lines:
        if not (option := _HEADER.fullmatch(line.strip())):
            return words, _directives(chain([(start, line)], lines), words)
        if option[1].lower() == "escape":
            if option[2] not in _SYNTAX:
                raise ValueError(f"Line {start}: invalid escape character")
            words = _SYNTAX[option[2]]
    return words, iter(())


def _directives(lines: Iterator[tuple[int, str]], words: _Words) -> Iterator[Directive]:
    for start, line in lines:
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = []
        while (len(line) - len(line.rstrip(words.escape))) % 2:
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
            item = item._replace(heredocs=tuple(_heredocs(item, lines, words)))
        yield item


def _heredocs(
    item: Directive, lines: Iterator[tuple[int, str]], syntax: _Words
) -> Iterator[str]:
    if item.keyword == "ONBUILD":
        item = _instruction(item.line, item.argument)
    if item.keyword not in {"RUN", "COPY", "ADD"}:
        return
    words = syntax.word.findall(item.argument)
    for word in words:
        # Like BuildKit, a bare "<<" (such as a shift in $((1 << 2))) is not a heredoc.
        if not (match := _HEREDOC.fullmatch(word)) or not match[2]:
            continue
        delimiter = syntax.value(match[2])
        body = []
        for _, content in lines:
            if match[1]:
                content = content.lstrip("\t")
            if content == delimiter:
                break
            body.append(content + "\n")
        else:
            raise ValueError(
                f"Line {item.line}: missing heredoc terminator {delimiter!r}"
            )
        yield "".join(body)


def _json(argument: str) -> list[str] | None:
    if argument.startswith("["):
        try:
            value = json.loads(argument)
        except ValueError:
            return None
        if isinstance(value, list) and all(isinstance(arg, str) for arg in value):
            return value
    return None


def _stage(item: Directive, defaults: dict[str, str], words: _Words) -> Stage:
    flags, raw = words.flags(item.argument, defaults)
    match raw.split():
        case [image]:
            name = None
        case [image, alias, name] if alias.lower() == "as":
            name = name.lower()
        case _:
            raise ValueError(f"Line {item.line}: invalid FROM")
    return Stage(item.line, words.value(image, defaults), name, flags.get("platform"))


def _healthcheck(line: int, raw: str, words: _Words) -> dict:
    if raw.upper() == "NONE":
        return {"test": ["NONE"]}
    flags, command = words.flags(raw)
    cmd = _instruction(line, command)
    if cmd.keyword != "CMD":
        raise ValueError(f"Line {line}: invalid HEALTHCHECK")
    argv = _json(cmd.argument)
    test = ["CMD", *argv] if argv is not None else ["CMD-SHELL", cmd.argument]
    return {**flags, "test": test}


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

    words, instructions = _read(text)
    for item in instructions:
        if item.keyword == "FROM":
            stage = _stage(item, defaults, words)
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
            words.args(item.argument, defaults, overrides)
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
    _apply(result, overrides, words)
    return result


def _apply(result: Dockerfile, overrides: Mapping[str, str], words: _Words) -> None:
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
                    words.args(raw, values, overrides, result.global_args, result.env)
                case "ENV":
                    updates = words.assignments(line, raw, values)
                    result.env.update(updates)
                    values.update(updates)
                case "LABEL":
                    result.labels.update(words.assignments(line, raw, values))
                case "STOPSIGNAL":
                    result.stop_signal = words.value(raw, values)
                case "EXPOSE":
                    result.expose.extend(words.value(raw, values).split())
                case "VOLUME":
                    result.volumes.extend(words.paths(raw, values))
                case "HEALTHCHECK":
                    result.healthcheck = _healthcheck(line, raw, words)
                case "WORKDIR":
                    path = words.value(raw, values)
                    result.workdir = posixpath.normpath(
                        posixpath.join(result.workdir or "/", path)
                    )
                case "USER":
                    result.user = words.value(raw, values)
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
                    flags, raw = words.flags(raw, values)
                    paths = words.paths(raw, values)
                    if len(paths) < 2:
                        raise ValueError(
                            f"Line {line}: missing {key} source or destination"
                        )
                    result.copies.append(Copy(line, key, paths[:-1], paths[-1], flags))
