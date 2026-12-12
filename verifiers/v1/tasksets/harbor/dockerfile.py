# ruff: noqa: UP035, UP006, UP045  -- this module also runs on Python 3.8
"""Read Dockerfile directives and final image settings without invoking Docker.

Keep this file standalone and compatible with Python 3.8 for use inside images.
"""

from __future__ import annotations

import json
import posixpath
import re
from typing import Dict, Iterator, List, Mapping, NamedTuple, Optional, Tuple

HEREDOC = re.compile(
    r"<<(-?)\s*(?:\\([A-Za-z_][A-Za-z0-9_-]*)|(['\"]?)([A-Za-z_][A-Za-z0-9_-]*)\3)"
)
VARIABLE = re.compile(r"\$(?:\{([A-Za-z_][A-Za-z0-9_]*)\}|([A-Za-z_][A-Za-z0-9_]*))")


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


def _heredocs(argument: str) -> List[Tuple[str, bool]]:
    """The here-documents an instruction's argument opens, outside quotes and comments, as `(delimiter, strip_tabs)`."""
    found: List[Tuple[str, bool]] = []
    quote: Optional[str] = None
    i = 0
    n = len(argument)
    while i < n:
        ch = argument[i]
        if quote == "'":
            if ch == "'":
                quote = None
            i += 1
        elif quote == '"':
            if ch == "\\" and i + 1 < n:
                i += 2
            elif ch == '"':
                quote = None
                i += 1
            else:
                i += 1
        elif ch == "\\" and i + 1 < n:
            i += 2
        elif ch in ("'", '"'):
            quote = ch
            i += 1
        elif ch == "#" and (i == 0 or argument[i - 1].isspace()):
            break
        elif argument.startswith("<<", i):
            if i + 2 < n and argument[i + 2] == "<":
                while i < n and argument[i] == "<":
                    i += 1
                continue
            match = HEREDOC.match(argument, i)
            if match:
                found.append((match.group(2) or match.group(4), bool(match.group(1))))
                i = match.end()
            else:
                i += 2
        else:
            i += 1
    return found


def directives(text: str) -> Iterator[Directive]:
    """The Dockerfile's instructions, in order."""
    lines = text.splitlines()
    index = 0
    while index < len(lines):
        line = lines[index].strip()
        index += 1
        start = index
        if not line or line.startswith("#"):
            continue
        while line.endswith("\\") and index < len(lines):
            nxt = lines[index]
            index += 1
            if not nxt.strip() or nxt.lstrip().startswith("#"):
                continue
            # Docker removes the backslash and the newline and nothing else: `WORKDIR /wor\` + `kspace` is `/workspace`.
            line = line[:-1] + nxt.rstrip()
        keyword, *rest = line.split(None, 1)
        keyword = keyword.upper()
        argument = rest[0] if rest else ""
        bodies: List[str] = []
        if keyword in ("RUN", "COPY", "ADD"):
            for delimiter, strip_tabs in _heredocs(argument):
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


def final_stages(text: str) -> List[Stage]:
    """The stages the image is built from, base first: the last stage, the earlier stage it builds `FROM` by name, and
    so on; the first one's `image` is the image the build starts from. Empty when the Dockerfile has no `FROM`."""
    built = stages(text)
    chain: List[Stage] = []
    index: Optional[int] = len(built) - 1 if built else None
    while index is not None:
        stage = built[index]
        chain.append(stage)
        index = next(
            (
                i
                for i in range(index - 1, -1, -1)
                if built[i].name == stage.image.lower()
            ),
            None,
        )
    return chain[::-1]


def _final(text: str) -> Iterator[Directive]:
    for stage in final_stages(text):
        yield from stage.directives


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


def _word(text: str, env: Mapping[str, str]) -> str:
    """`text` as Docker's shell lexer reads an instruction's word: quotes removed, a backslash escaping the next
    character (inside double quotes only `"`, `$` and `\\`), and `$NAME` or `${NAME}` outside single quotes expanded
    from `env`. A variable `env` does not set is left as written: the base image may set it."""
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
        elif ch == "$" and (match := VARIABLE.match(text, i)):
            out.append(env.get(match.group(1) or match.group(2), match.group(0)))
            i = match.end()
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def _assignments(argument: str, env: Mapping[str, str]) -> List[Tuple[str, str]]:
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


def env(
    text: str, base: Optional[Mapping[str, str]] = None
) -> List[Tuple[int, str, str]]:
    """`(line, name, value)` for each variable an `ENV` of the final stages sets, in order, its value expanded from the
    variables set before it, starting from `base` (the base image's, as far as the caller knows it)."""
    known = dict(base or {})
    found: List[Tuple[int, str, str]] = []
    for directive in _final(text):
        if directive.keyword == "ENV":
            assigned = _assignments(directive.argument, known)
            known.update(assigned)
            found += [(directive.line, name, value) for name, value in assigned]
    return found


def workdir(text: str, base: Optional[str] = None) -> Optional[str]:
    """The directory the image is left in: each `WORKDIR` of the final stages resolved as Docker resolves it (quotes
    removed, `$VAR` expanded from the stages' `ENV`, a relative one joined to the one before), from `base`, the base
    image's own (None: not known). None when it is not known: no `WORKDIR` and no `base`, a relative one with no known
    directory before it, or a variable no `ENV` sets, until a later absolute one."""
    known: Dict[str, str] = {}
    cwd = base
    for directive in _final(text):
        if directive.keyword == "ENV":
            known.update(_assignments(directive.argument, known))
        elif directive.keyword == "WORKDIR":
            path = _word(directive.argument, known)
            if not path:
                continue
            if "$" in path:
                cwd = None
            elif path.startswith("/"):
                cwd = posixpath.normpath(path)
            elif cwd is not None:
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
    shell form as `["/bin/sh", "-c", text]`; None when they declare none (the base image's)."""
    found: Optional[List[str]] = None
    for directive in _final(text):
        if directive.keyword == "ENTRYPOINT" and directive.argument:
            found = _exec_form(directive.argument)
            if found is None:
                found = ["/bin/sh", "-c", directive.argument]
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
