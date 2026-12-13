"""Inspect Dockerfile instructions and the final image without building it."""

from verifiers.v1.tasksets.harbor import dockerfile


def test_heredocs_and_continuations_preserve_instruction_boundaries() -> None:
    text = """\
RUN <<A cat - <<"B"
FROM fake
A
USER nobody
B
COPY <<-'CONF' /app/config
\tWORKDIR /fake
\tCONF
RUN echo "not <<EOF" && cat <<<input
RUN echo hel\\
# comment
lo
"""
    run, copy, quoted, last = dockerfile.directives(text)
    assert run.heredocs == ("FROM fake", "USER nobody")
    assert copy.heredocs == ("WORKDIR /fake",)
    assert quoted.heredocs == ()
    assert last == dockerfile.Directive(10, "RUN", "echo hello")


def test_final_image_inherits_only_its_base_stages() -> None:
    text = """\
FROM --platform=$BUILDPLATFORM alpine AS Base
ENV ROOT=/srv
USER app
FROM debian AS unused
USER nobody
FROM base
ENV ROOT=/other APP=${ROOT}/app
WORKDIR $APP
WORKDIR sub
ENTRYPOINT ["/start", "--now"]
"""
    base, final = dockerfile.final_stages(text)
    assert (base.name, base.platform, final.image) == ("base", "$BUILDPLATFORM", "base")
    assert dockerfile.env(text)[-1] == (7, "APP", "/srv/app")
    assert dockerfile.workdir(text) == "/srv/app/sub"
    assert dockerfile.user(text) == "app"
    assert dockerfile.entrypoint(text) == ["/start", "--now"]


def test_entrypoint_forms() -> None:
    assert dockerfile.entrypoint("FROM x") is None
    assert dockerfile.entrypoint("FROM x\nENTRYPOINT []") == []
    assert dockerfile.entrypoint("FROM x\nENTRYPOINT run") == ["/bin/sh", "-c", "run"]


def test_heredoc_words_are_consumed_before_interpreting_stages() -> None:
    text = r"""FROM alpine AS base
ENV SLASH=\\
WORKDIR /app
RUN echo $((1<<BITS))
ONBUILD COPY <<file.txt /tmp/file
FROM decoy
file.txt
RUN echo # << "two words"
USER nobody
two words
FROM base
"""
    assert [stage.image for stage in dockerfile.stages(text)] == ["alpine", "base"]
    assert dockerfile.user(text) is None
    assert dockerfile.workdir(text) == "/app"
    assert dockerfile.env(text) == [(2, "SLASH", "\\")]


def test_final_image_applies_triggers_once_and_inherits_shell() -> None:
    text = """FROM alpine AS base
ARG ROOT=/srv
SHELL ["/bin/bash", "-c"]
ONBUILD ENV APP=$ROOT/app
ONBUILD WORKDIR $APP
ONBUILD USER app
"""
    assert dockerfile.workdir(text) is None
    child = text + "FROM base AS build\nWORKDIR sub\nFROM build\nENTRYPOINT run"
    assert dockerfile.env(child) == [(4, "APP", "/srv/app")]
    assert dockerfile.user(child) == "app"
    assert dockerfile.workdir(child) == "/srv/app/sub"
    assert dockerfile.entrypoint(child) == ["/bin/bash", "-c", "run"]


def test_workdir_expansion_distinguishes_literals_and_unknowns() -> None:
    assert dockerfile.workdir("FROM x\nWORKDIR /data/\\$cache") == "/data/$cache"
    assert dockerfile.workdir("FROM x\nENV D=$UNKNOWN\nWORKDIR /data/$D") is None
    assert dockerfile.workdir("FROM x\nENV D=/srv\nWORKDIR ${D:-/tmp}") == "/srv"
    assert dockerfile.workdir("FROM x\nENV D=\nWORKDIR ${D:-/tmp}") == "/tmp"
    assert dockerfile.workdir("# escape=\x60\nFROM x\nWORKDIR /a\x60\npp") == "/app"


def test_global_arg_selects_a_stage_but_needs_redeclaration_for_env() -> None:
    text = """ARG SOURCE=base
ARG ROOT=/srv
FROM alpine AS base
USER app
FROM $SOURCE
WORKDIR $ROOT
"""
    assert dockerfile.user(text) == "app"
    assert dockerfile.workdir(text) is None
    child = text + "ARG ROOT\nENV APP=$ROOT/app\nWORKDIR $APP"
    assert dockerfile.workdir(child) == "/srv/app"
    assert dockerfile.env(child) == [(8, "APP", "/srv/app")]

    # Child stages inherit the parent's value until a bare ARG reimports the global.
    stages = "ARG D=/global\nFROM x AS base\nARG D=/stage\nFROM base\n"
    assert dockerfile.workdir(stages + "WORKDIR $D") == "/stage"
    assert dockerfile.workdir(stages + "ARG D\nWORKDIR $D") == "/global"
