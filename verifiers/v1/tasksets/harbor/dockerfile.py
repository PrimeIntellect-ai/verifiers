# ruff: noqa: UP035, UP006, UP045  -- this module also runs on Python 3.8
"""Read Dockerfile directives and final image settings without invoking Docker.

Keep this file standalone and compatible with Python 3.8 for use inside images.
"""

from __future__ import annotations

import json
import posixpath
import re
from typing import Iterator, List, Mapping, NamedTuple, Optional, Tuple

HEREDOC = re.compile(r"\d*<<(-?)(?!<)(.*)")
VARIABLE = re.compile(r"\$(?:\{(\w+)(?:(:?[-+])([^{}]*))?\}|(\w+))")
ESCAPE = re.compile(r"#\s*escape\s*=\s*([\\\x60])\s*", re.IGNORECASE)


class Directive(NamedTuple):
    line: int
    """The line the instruction starts on, from 1."""
    keyword: str
    """Upper-cased."""
    argument: str
    """The rest of the instruction, its continuation lines joined, stripped."""
    heredocs: Tuple[str, ...] = ()
    """The bodies of its here-documents, in order, without their delimiter lines (`<<-` strips leading tabs)."""


class Stage(NamedTuple):
    line: int
    """The line of its `FROM`."""
    image: str
    """What it builds on, as written: an image, or an earlier stage's name."""
    name: Optional[str]
    """Its `AS` name, lower-cased (stage names are case-insensitive), None when unnamed."""
    platform: Optional[str]
    """Its `--platform=` value, None when it names none."""
    directives: Tuple[Directive, ...]
    """Its instructions after the `FROM`, up to the next."""


def _instruction(line: str) -> Tuple[str, str]:
    words = line.split(None, 1)
    return words[0].upper(), words[1] if len(words) > 1 else ""


def _heredocs(keyword: str, argument: str) -> Iterator[Tuple[str, bool]]:
    """Only a whole redirect word opens a body, including on deferred instructions."""
    if keyword == "ONBUILD" and argument:
        keyword, argument = _instruction(argument)
    if keyword not in ("RUN", "COPY", "ADD"):
        return
    words = iter(_words(argument))
    for word in words:
        if match := HEREDOC.fullmatch(word):
            delimiter = match[2] or next(words, "")
            if delimiter:
                yield _word(delimiter, None).text, bool(match[1])


def directives(text: str) -> Iterator[Directive]:
    """The Dockerfile's instructions, in order."""
    lines = text.splitlines()
    escape = "\\"
    header = True
    index = 0
    while index < len(lines):
        line = lines[index].strip()
        index += 1
        start = index
        if header and (parser := ESCAPE.fullmatch(line)):
            escape = parser[1]
        elif not re.match(r"#\s*(?:syntax|check)\s*=", line, re.IGNORECASE):
            header = False
        if not line or line.startswith("#"):
            continue
        while (len(line) - len(line.rstrip(escape))) % 2 and index < len(lines):
            nxt = lines[index]
            index += 1
            if not nxt.strip() or nxt.lstrip().startswith("#"):
                continue
            # Docker removes the escape and the newline and nothing else: `WORKDIR /wor\` + `kspace` is `/workspace`.
            line = line[:-1] + nxt.rstrip()
        if not line.strip():
            continue
        keyword, argument = _instruction(line)
        bodies: List[str] = []
        for delimiter, strip_tabs in _heredocs(keyword, argument):
            body: List[str] = []
            while index < len(lines):
                content = lines[index].lstrip("\t") if strip_tabs else lines[index]
                index += 1
                if content == delimiter:
                    break
                body.append(content)
            bodies.append("\n".join(body))
        yield Directive(start, keyword, argument.strip(), tuple(bodies))


def stages(text: str) -> List[Stage]:
    """The Dockerfile's build stages, in order; what comes before the first `FROM` (global `ARG`s) belongs to none."""
    found: List[Stage] = []
    for directive in directives(text):
        if directive.keyword == "FROM":
            words = directive.argument.split()
            flags = dict(
                word[2:].partition("=")[::2] for word in words if word.startswith("--")
            )
            given = [word for word in words if not word.startswith("--")]
            name = (
                given[2].lower()
                if len(given) >= 3 and given[1].lower() == "as"
                else None
            )
            found.append(
                Stage(
                    directive.line,
                    given[0] if given else "",
                    name,
                    flags.get("platform"),
                    (),
                )
            )
        elif found:
            found[-1] = found[-1]._replace(
                directives=found[-1].directives + (directive,)
            )
    return found


def _global_args(text: str) -> Mapping[str, _Value]:
    """Build defaults visible to FROM. A stage must redeclare an ARG to use it."""
    values = {}
    for directive in directives(text):
        if directive.keyword == "FROM":
            break
        if directive.keyword == "ARG":
            name, given, default = directive.argument.partition("=")
            if given:
                values[name] = _word(default, values)
    return values


def final_stages(text: str) -> List[Stage]:
    """Follow named FROM references from the final stage and return the chain base first."""
    return _chain(stages(text), _global_args(text))


def _chain(built: List[Stage], defaults: Mapping[str, _Value]) -> List[Stage]:
    chain: List[Stage] = []
    index: Optional[int] = len(built) - 1 if built else None
    while index is not None:
        stage = built[index]
        chain.append(stage)
        image = _word(stage.image, defaults).text.lower()
        index = next(
            (i for i in range(index - 1, -1, -1) if built[i].name == image),
            None,
        )
    return chain[::-1]


def _final(
    text: str, defaults: Optional[Mapping[str, _Value]] = None
) -> Iterator[Directive]:
    triggers: List[Directive] = []
    for stage in _chain(
        stages(text), _global_args(text) if defaults is None else defaults
    ):
        yield from triggers
        triggers.clear()
        for directive in stage.directives:
            if directive.keyword != "ONBUILD":
                yield directive
            elif directive.argument:
                keyword, argument = _instruction(directive.argument)
                triggers.append(directive._replace(keyword=keyword, argument=argument))


def _words(text: str) -> List[str]:
    """`text` split at whitespace outside quotes and escapes, each word as written."""
    words: List[str] = []
    current: List[str] = []
    quote: Optional[str] = None
    i = 0
    while i < len(text):
        ch = text[i]
        if quote is None and ch.isspace():
            if current:
                words.append("".join(current))
                current = []
            i += 1
            continue
        if ch == "\\" and quote != "'" and i + 1 < len(text):
            current.append(text[i : i + 2])
            i += 2
            continue
        if ch in "'\"":
            quote = ch if quote is None else None if quote == ch else quote
        current.append(ch)
        i += 1
    if current:
        words.append("".join(current))
    return words


class _Value(NamedTuple):
    text: str
    resolved: bool = True


def _word(text: str, env: Optional[Mapping[str, _Value]]) -> _Value:
    """Remove shell quoting, tracking unknown substitutions separately from literal dollars."""
    resolved = True
    out: List[str] = []
    quote: Optional[str] = None
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if quote == "'":
            if ch == "'":
                quote = None
            else:
                out.append(ch)
            i += 1
        elif ch == "\\" and i + 1 < n and (quote is None or text[i + 1] in '"$\\'):
            out.append(text[i + 1])
            i += 2
        elif ch == "'" and quote is None:
            quote = "'"
            i += 1
        elif ch == '"':
            quote = None if quote == '"' else '"'
            i += 1
        elif (
            ch == "$"
            and env is not None
            and text.startswith("${", i)
            and not VARIABLE.match(text, i)
        ):
            resolved = False
            out.append(ch)
            i += 1
        elif ch == "$" and env is not None and (match := VARIABLE.match(text, i)):
            value = env.get(match[1] or match[4])
            operator = match[2]
            if operator and (value is None or value.resolved):
                present = value is not None and (
                    not operator.startswith(":") or bool(value.text)
                )
                if operator.endswith("+"):
                    value = _word(match[3], env) if present else _Value("")
                elif not present:
                    value = _word(match[3], env)
            if value is None or not value.resolved:
                resolved = False
            out.append(value.text if value is not None else match[0])
            i = match.end()
        else:
            out.append(ch)
            i += 1
    return _Value("".join(out), resolved)


def _assignments(argument: str, env: Mapping[str, _Value]) -> List[Tuple[str, _Value]]:
    """What one `ENV` sets, each value expanded from the environment before it (as Docker expands them): `ENV A=1
    B="x y"` sets two, the legacy `ENV A 1 2` sets one."""
    words = _words(argument)
    if not words:
        return []
    if "=" not in words[0]:
        rest = argument.split(None, 1)
        return [(words[0], _word(rest[1] if len(rest) > 1 else "", env))]
    found = []
    for raw in words:
        name, equals, value = raw.partition("=")
        if equals and name:
            found.append((name, _word(value, env)))
    return found


def _settings(
    text: str, base: Optional[Mapping[str, str]] = None
) -> Iterator[Tuple[Directive, str, _Value]]:
    """ARG defaults participate in expansion but are never exported as image settings."""
    known = {name: _Value(value) for name, value in (base or {}).items()}
    exported = set(known)
    defaults = _global_args(text)
    for directive in _final(text, defaults):
        if directive.keyword == "ARG":
            name, given, default = directive.argument.partition("=")
            if given and name not in exported:
                known[name] = _word(default, known)
            elif name not in exported and name in defaults:
                known[name] = defaults[name]
        elif directive.keyword == "ENV":
            assigned = _assignments(directive.argument, known)
            known.update(assigned)
            for name, value in assigned:
                exported.add(name)
                yield directive, name, value
        elif directive.keyword == "WORKDIR":
            yield directive, "", _word(directive.argument, known)


def env(
    text: str, base: Optional[Mapping[str, str]] = None
) -> List[Tuple[int, str, str]]:
    """Final-stage ENV assignments in order, using declared defaults for build arguments."""
    return [
        (d.line, name, value.text)
        for d, name, value in _settings(text, base)
        if d.keyword == "ENV"
    ]


def workdir(text: str, base: Optional[str] = None) -> Optional[str]:
    """An unknown variable or base leaves the directory unknown until the next absolute path."""
    cwd = base
    for directive, _, value in _settings(text):
        if directive.keyword != "WORKDIR":
            continue
        path = value.text
        if not value.resolved:
            cwd = None
        elif path.startswith("/"):
            cwd = posixpath.normpath(path)
        elif path and cwd is not None:
            cwd = posixpath.normpath(posixpath.join(cwd, path))
    return cwd


def user(text: str) -> Optional[str]:
    """The `USER` the final stages end as (`name[:group]`, as written), None when they set none (the base image's)."""
    found = None
    for directive in _final(text):
        if directive.keyword == "USER" and directive.argument:
            found = directive.argument.split()[0]
    return found


def entrypoint(text: str) -> Optional[List[str]]:
    """The `ENTRYPOINT` the final stages end with, as Docker stores it: the exec form's list (`[]` clears it), the
    shell form using the active SHELL; None when they declare none (the base image's)."""
    found: Optional[List[str]] = None
    shell = ["/bin/sh", "-c"]
    for directive in _final(text):
        if directive.keyword == "SHELL":
            shell = _exec_form(directive.argument) or shell
        elif directive.keyword == "ENTRYPOINT" and directive.argument:
            found = _exec_form(directive.argument)
            if found is None:
                found = [*shell, directive.argument]
    return found


def _exec_form(argument: str) -> Optional[List[str]]:
    """The exec form's list when `argument` is a JSON array of strings, else None (Docker then reads the shell form)."""
    try:
        parsed = json.loads(argument)
    except ValueError:
        return None
    if isinstance(parsed, list) and all(isinstance(arg, str) for arg in parsed):
        return parsed
    return None


__all__ = [
    "Directive",
    "Stage",
    "directives",
    "entrypoint",
    "env",
    "final_stages",
    "stages",
    "user",
    "workdir",
]
