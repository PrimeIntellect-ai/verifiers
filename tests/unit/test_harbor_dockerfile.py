"""The one Dockerfile parser: instructions with their lines, here-documents (RUN, COPY and ADD; `<<-`, quoted and
escaped delimiters) kept apart from the instructions, Docker's continuation joins, build stages with `--platform` and
names, and what the final stages leave in the image (ENV with `$VAR` expansion, WORKDIR, USER, ENTRYPOINT). It runs
as a single standard-library file on Python 3.8 (builder boxes copy it)."""

import ast
import sys
from pathlib import Path

from verifiers.v1.tasksets.harbor import dockerfile
from verifiers.v1.tasksets.harbor.dockerfile import Directive

TRICKY = """\
# syntax=docker/dockerfile:1
ARG BASE=ubuntu:22.04
FROM --platform=$BUILDPLATFORM golang:1.22 AS Build
WORKDIR /src
RUN <<EOF
FROM pathlib import x
USER nobody
EOF
COPY <<'CONF' /etc/app.conf
WORKDIR /fake
CONF
ADD <<-\\TABS /etc/tabs
\tENTRYPOINT ["/fake"]
\tTABS
RUN echo "not <<EOF a heredoc" && echo 'nor <<EOF' && cat <<<here-string
RUN apt-get install -y \\
# a comment inside the continuation

    curl
FROM debian:12 AS other
USER other
FROM build
ENV APP=/srv/app NAME="my app"
WORKDIR $APP/
WORKDIR sub
USER app:app
ENTRYPOINT ["/start.sh", "--now"]
"""


def test_directives_keep_lines_and_heredocs_apart():
    found = list(dockerfile.directives(TRICKY))
    assert [(d.line, d.keyword) for d in found] == [
        (2, "ARG"),
        (3, "FROM"),
        (4, "WORKDIR"),
        (5, "RUN"),
        (9, "COPY"),
        (12, "ADD"),
        (15, "RUN"),
        (16, "RUN"),
        (20, "FROM"),
        (21, "USER"),
        (22, "FROM"),
        (23, "ENV"),
        (24, "WORKDIR"),
        (25, "WORKDIR"),
        (26, "USER"),
        (27, "ENTRYPOINT"),
    ]
    assert found[3].heredocs == ("FROM pathlib import x\nUSER nobody",)
    assert found[4] == Directive(
        9, "COPY", "<<'CONF' /etc/app.conf", ("WORKDIR /fake",)
    )
    assert found[5].heredocs == ('ENTRYPOINT ["/fake"]',)
    assert found[6].heredocs == ()
    # Docker joins a continuation without adding a space, skipping comment and blank lines inside it.
    assert found[7].argument == "apt-get install -y     curl"


def test_several_heredocs_in_one_instruction():
    text = 'FROM x\nRUN <<A cat - <<"B"\none\nA\ntwo\nB\nUSER u\n'
    run, user = list(dockerfile.directives(text))[1:]
    assert run.heredocs == ("one", "two") and user == Directive(7, "USER", "u")


def test_stages_name_platform_and_the_final_chain():
    stages = dockerfile.stages(TRICKY)
    assert [(s.line, s.image, s.name, s.platform) for s in stages] == [
        (3, "golang:1.22", "build", "$BUILDPLATFORM"),
        (20, "debian:12", "other", None),
        (22, "build", None, None),
    ]
    assert [s.line for s in dockerfile.final_stages(TRICKY)] == [3, 22]
    assert dockerfile.final_stages("RUN x\n") == []
    assert [s.image for s in dockerfile.final_stages("FROM a AS b\nFROM c\n")] == ["c"]


def test_what_the_final_stages_leave():
    assert dockerfile.env(TRICKY) == [(23, "APP", "/srv/app"), (23, "NAME", "my app")]
    assert dockerfile.workdir(TRICKY) == "/srv/app/sub"
    assert dockerfile.user(TRICKY) == "app:app"
    assert dockerfile.entrypoint(TRICKY) == ["/start.sh", "--now"]


def test_env_values_expand_as_docker_expands_them():
    text = (
        "FROM x\n"
        "ENV A=1\n"
        "ENV A=2 B=$A C=${A}x D='$A' E=\"$A y\" F=\\$A G=$UNSET\n"
        "ENV LEGACY  two  words\n"
        "ENV PATH=/opt/bin:$PATH\n"
    )
    assert dockerfile.env(text, {"PATH": "/usr/bin"}) == [
        (2, "A", "1"),
        (3, "A", "2"),
        (3, "B", "1"),  # one ENV's values expand from the environment before it
        (3, "C", "1x"),
        (3, "D", "$A"),
        (3, "E", "1 y"),
        (3, "F", "$A"),
        (3, "G", "$UNSET"),  # not known here: left as written
        (4, "LEGACY", "two  words"),
        (5, "PATH", "/opt/bin:/usr/bin"),
    ]


def test_workdir_resolution():
    cases = {
        "FROM x\nWORKDIR app\n": None,
        "FROM x\nWORKDIR '/my dir'\n": "/my dir",
        "FROM x\nENV ROOT=/srv\nWORKDIR ${ROOT}/a/../b\n": "/srv/b",
        "FROM x\nWORKDIR /a\nWORKDIR $UNSET\n": None,
        "FROM x\nWORKDIR $UNSET\nWORKDIR /abs\n": "/abs",
    }
    for text, expected in cases.items():
        assert dockerfile.workdir(text) == expected, text
    assert dockerfile.workdir("FROM x\nWORKDIR app\n", "/home") == "/home/app"
    assert dockerfile.workdir("FROM x\n", "/home") == "/home"


def test_entrypoint_forms():
    cases = {
        "FROM x\n": None,
        "FROM x\nENTRYPOINT []\n": [],
        "FROM x\nENTRYPOINT exec ./run --flag\n": [
            "/bin/sh",
            "-c",
            "exec ./run --flag",
        ],
        'FROM x\nENTRYPOINT ["a", 1]\n': ["/bin/sh", "-c", '["a", 1]'],
        'FROM x AS a\nENTRYPOINT ["/a"]\nFROM y\n': None,
    }
    for text, expected in cases.items():
        assert dockerfile.entrypoint(text) == expected, text
    assert dockerfile.user("FROM x\nUSER a\nFROM x\n") is None


def test_the_module_is_one_standard_library_file_for_python_38():
    source = Path(dockerfile.__file__).read_text()
    tree = ast.parse(source, feature_version=(3, 8))
    imported = {
        alias.name.split(".")[0]
        for node in ast.walk(tree)
        if isinstance(node, ast.Import)
        for alias in node.names
    } | {
        node.module.split(".")[0]
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) and node.level == 0
    }
    assert imported <= sys.stdlib_module_names | {"__future__"}
    assert not any(
        isinstance(node, ast.ImportFrom) and node.level for node in ast.walk(tree)
    )
