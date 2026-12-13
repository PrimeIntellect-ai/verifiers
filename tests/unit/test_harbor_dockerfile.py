"""Dockerfile inspection without building an image."""

import pytest

from verifiers.v1.tasksets.harbor import dockerfile
from verifiers.v1.tasksets.harbor.dockerfile import Directive

DOCKERFILE = """\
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


def test_directives_keep_lines_and_heredocs_apart() -> None:
    found = list(dockerfile.directives(DOCKERFILE))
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


def test_several_heredocs_in_one_instruction() -> None:
    text = 'FROM x\nRUN <<A cat - <<"B"\none\nA\ntwo\nB\nUSER u\n'
    run, user = list(dockerfile.directives(text))[1:]
    assert run.heredocs == ("one", "two")
    assert user == Directive(7, "USER", "u")


def test_stages_name_platform_and_the_final_chain() -> None:
    stages = dockerfile.stages(DOCKERFILE)
    assert [(s.line, s.image, s.name, s.platform) for s in stages] == [
        (3, "golang:1.22", "build", "$BUILDPLATFORM"),
        (20, "debian:12", "other", None),
        (22, "build", None, None),
    ]
    assert [s.line for s in dockerfile.final_stages(DOCKERFILE)] == [3, 22]
    assert dockerfile.final_stages("RUN x\n") == []
    assert [s.image for s in dockerfile.final_stages("FROM a AS b\nFROM c\n")] == ["c"]


def test_final_image_settings() -> None:
    assert dockerfile.env(DOCKERFILE) == [
        (23, "APP", "/srv/app"),
        (23, "NAME", "my app"),
    ]
    assert dockerfile.workdir(DOCKERFILE) == "/srv/app/sub"
    assert dockerfile.user(DOCKERFILE) == "app:app"
    assert dockerfile.user("FROM x\nUSER a\nFROM x\n") is None
    assert dockerfile.entrypoint(DOCKERFILE) == ["/start.sh", "--now"]


def test_env_values_expand_as_docker_expands_them() -> None:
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


@pytest.mark.parametrize(
    "instructions,base,expected",
    [
        ("WORKDIR app", None, None),
        ("WORKDIR '/my dir'", None, "/my dir"),
        ("ENV ROOT=/srv\nWORKDIR ${ROOT}/a/../b", None, "/srv/b"),
        ("WORKDIR /a\nWORKDIR $UNSET", None, None),
        ("WORKDIR $UNSET\nWORKDIR /abs", None, "/abs"),
        ("WORKDIR app", "/home", "/home/app"),
        ("", "/home", "/home"),
    ],
)
def test_workdir_resolution(instructions, base, expected) -> None:
    assert dockerfile.workdir(f"FROM x\n{instructions}\n", base) == expected


@pytest.mark.parametrize(
    "instructions,expected",
    [
        ("", None),
        ("ENTRYPOINT []", []),
        ("ENTRYPOINT exec ./run --flag", ["/bin/sh", "-c", "exec ./run --flag"]),
        ('ENTRYPOINT ["a", 1]', ["/bin/sh", "-c", '["a", 1]']),
        ('ENTRYPOINT ["/a"]\nFROM y', None),
    ],
)
def test_entrypoint_forms(instructions, expected) -> None:
    assert dockerfile.entrypoint(f"FROM x\n{instructions}\n") == expected
