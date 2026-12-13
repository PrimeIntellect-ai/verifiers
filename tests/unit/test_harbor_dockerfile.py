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
