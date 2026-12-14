"""Docker-free regression tests for Harbor task images and Compose files."""

import pytest

from verifiers.v1.tasksets.harbor import read_environment
from verifiers.v1.utils.compose import load_compose, parse_compose
from verifiers.v1.utils.dockerfile import directives, parse_dockerfile

CALENDAR = "shivakrishnareddyma225/enterpriseops-gym-mcp-calendar@sha256:994c5421a6dd065861bc7f813a177f6d408875e9df60fe8d012959bc4510da02"


def test_coworker_bench(tmp_path, monkeypatch):
    monkeypatch.setenv("CB_WORLD_GOLD", "host-secret")
    (tmp_path / "docker-compose.yaml").write_text("""\
services:
  world:
    build: {context: ., dockerfile: world.Dockerfile}
    expose: ["8080"]
    volumes: [world_logs:/app/world-logs]
    environment:
      CB_WORLD_GOLD: "${CB_WORLD_GOLD:-}"
      CB_VCA_REASONING_EFFORT: "${CB_VCA_REASONING_EFFORT:-none}"
    healthcheck:
      test: [CMD, sh, -c, "test -f /app/world-logs/.ready && curl -sf http://127.0.0.1:8080/health"]
      interval: 10s
      timeout: 15s
      retries: 60
      start_period: 1800s
  main:
    depends_on: {world: {condition: service_healthy}}
    volumes: [world_logs:/logs/world:ro]
volumes:
  world_logs:
""")
    (tmp_path / "Dockerfile").write_text("FROM agent")
    (tmp_path / "world.Dockerfile").write_text("""\
FROM world
COPY ["world/seed/files/", "/app/world/seed_filesystem/"]
RUN chmod -R go-rwx /app/world
ENTRYPOINT ["bash", "/opt/coworker-bench/world_entrypoint.sh"]
""")
    config, images = read_environment(tmp_path)
    main, world = (config["services"][name] for name in ("main", "world"))
    assert main["depends_on"]["world"]["condition"] == "service_healthy"
    assert main["volumes"][0]["source"] == world["volumes"][0]["source"] == "world_logs"
    assert main["volumes"][0]["read_only"] and not world["volumes"][0]["read_only"]
    assert world["environment"] == {
        "CB_WORLD_GOLD": "",
        "CB_VCA_REASONING_EFFORT": "none",
    }
    assert world["healthcheck"]["start_period"] == "1800s"
    assert world["healthcheck"]["test"][:3] == ["CMD", "sh", "-c"]
    assert images["main"].base_image == "agent"
    assert images["world"].entrypoint == [
        "bash",
        "/opt/coworker-bench/world_entrypoint.sh",
    ]
    assert images["world"].copies[0].sources == ["world/seed/files/"]
    assert (
        images["world"].chain[0].directives[1].argument == "chmod -R go-rwx /app/world"
    )

    tests = tmp_path / "tests"
    tests.mkdir()
    (tests / "Dockerfile").write_text(
        "FROM grader\nCOPY . /tests/\nCOPY --chmod=0700 judge_instructions.md /app/judge.md"
    )
    _, verifier = read_environment(tests)
    assert verifier["main"].copies[1].flags == {"chmod": "0700"}


def test_enterprise_ops_services():
    config = parse_compose(f"""\
x-common: &gym
  image: {CALENDAR}
  working_dir: /app
  environment: [EOG_APP=main, API_PORT=8000]
  command: python -m uvicorn main:app --port 8000
  networks: [eog-back]
services:
  main:
    image: python:3.11-slim
    networks: [eog-front]
  tools:
    image: python:3.11-slim
    networks: [eog-front, eog-back]
    depends_on: [gym-calendar]
  gym-calendar:
    <<: *gym
    healthcheck: {{test: curl -f http://localhost:8000/openapi.json}}
networks:
  eog-front: {{}}
  eog-back: {{internal: true}}
""")
    services = config["services"]
    gym = services["gym-calendar"]
    assert gym["image"] == parse_dockerfile(f"FROM {CALENDAR}").base_image == CALENDAR
    assert gym["environment"]["API_PORT"] == "8000"
    assert gym["command"][-2:] == ["--port", "8000"]
    assert gym["healthcheck"]["test"][0] == "CMD-SHELL"
    assert (
        services["tools"]["depends_on"]["gym-calendar"]["condition"]
        == "service_started"
    )
    assert set(services["main"]["networks"]).isdisjoint(gym["networks"])
    assert config["networks"]["eog-back"]["internal"] is True


def test_compose_expansion_is_explicit_and_once_only():
    text = """\
services:
  on:
    build: .
    environment: &env
      NO: off
      MODE: ${EMPTY:-${MODE?missing}}
      SET: ${EMPTY+yes}${EMPTY:+no}
      EMPTY: ${EMPTY-fallback}
      LITERAL: $$MODE
      BOOL: true
      PASS:
    ports: [1:30]
  second:
    image: test
    environment: *env
    entrypoint: []
    command: 'echo "a b"'
"""
    assert load_compose(text)["services"]["on"]["environment"]["MODE"].startswith("$")
    with pytest.raises(ValueError, match="MODE"):
        parse_compose(text)
    services = parse_compose(text, env={"EMPTY": "", "MODE": "$other", "PASS": "x=y"})[
        "services"
    ]
    assert (
        services["on"]["environment"]
        == services["second"]["environment"]
        == {
            "NO": "off",
            "MODE": "$other",
            "SET": "yes",
            "EMPTY": "",
            "LITERAL": "$MODE",
            "BOOL": "true",
            "PASS": "x=y",
        }
    )
    assert services["on"]["ports"] == ["1:30"]
    assert services["on"]["build"]["dockerfile"] == "Dockerfile"
    assert services["second"]["command"] == ["echo", "a b"]
    services["on"]["ports"].append("99")
    again = parse_compose(text, env={"MODE": "new"})["services"]["on"]
    assert again["ports"] == ["1:30"]
    assert again["environment"]["MODE"] == "new"
    assert services["second"]["entrypoint"] == []


def test_build_target_and_args(tmp_path):
    (tmp_path / "compose.yml").write_text("""\
services:
  main:
    build:
      args: [BASE, FOLDER=site]
      target: app
      dockerfile_inline: |
        ARG BASE=default
        FROM $$BASE AS app
        ARG FOLDER
        WORKDIR /srv/$$FOLDER
        FROM other
  api:
    build: ./api
""")
    (tmp_path / "api").mkdir()
    (tmp_path / "api/Dockerfile").write_text("FROM alpine")
    _, builds = read_environment(tmp_path, env={"BASE": "python:slim"})
    assert builds["main"].workdir == "/srv/site"
    assert builds["main"].base_image == "python:slim"
    assert builds["api"].base_image == "alpine"


def test_reject_nonlocal_build(tmp_path):
    (tmp_path / "Dockerfile").write_text("FROM outside")
    root = tmp_path / "environment"
    root.mkdir()
    (root / "compose.yaml").write_text("services: {main: {build: ../}}")
    with pytest.raises(ValueError, match="local file"):
        read_environment(root)
    (root / "compose.yaml").write_text("services: {main: {build: .}}")
    (root / "Dockerfile").symlink_to(tmp_path / "Dockerfile")
    with pytest.raises(ValueError, match="local file"):
        read_environment(root)


def test_stage_scope_and_process_settings():
    text = r"""ARG SOURCE=base
ARG ROOT=/srv
FROM --platform=$BUILDPLATFORM alpine AS Base
ARG ROOT
ENV HOME=$ROOT APP="a b" LITERAL='$ROOT' ESCAPED=\$ROOT
SHELL ["/bin/bash", "-c"]
CMD ["inherited"]
ONBUILD WORKDIR $HOME
ONBUILD USER app
FROM debian AS unused
USER root
FROM $SOURCE as build
ENV HOME=/other BIN=$HOME/bin
WORKDIR child
COPY --from=unused "/path with spaces" $BIN/
FROM build
WORKDIR sub
ENTRYPOINT exec "$BIN"
"""
    image = parse_dockerfile(text, build_args={"ROOT": "/opt"})
    assert [stage.name for stage in image.chain] == ["base", "build", None]
    assert image.base_image == "alpine"
    assert image.env == {
        "HOME": "/other",
        "APP": "a b",
        "LITERAL": "$ROOT",
        "ESCAPED": "$ROOT",
        "BIN": "/opt/bin",
    }
    assert image.workdir == "/opt/child/sub"
    assert image.user == "app"
    assert image.copies[0].sources == ["/path with spaces"]
    assert image.copies[0].destination == "/opt/bin/"
    assert image.entrypoint == ["/bin/bash", "-c", 'exec "$BIN"']
    assert image.cmd is None
    base = parse_dockerfile(text, target="BASE")
    assert base.user is base.workdir is None
    assert base.cmd == ["inherited"]


def test_logical_lines_and_heredocs():
    text = """# escape=`
RUN <<A cat - <<"B"
FROM decoy
A
USER nobody
B
ONBUILD COPY <<-'END' /conf
\tWORKDIR /other
\tEND
RUN echo "not <<EOF" && cat <<<input
WORKDIR /wor`
# still a continuation
kspace
"""
    run, copy, plain, workdir = directives(text)
    assert run.heredocs == ("FROM decoy", "USER nobody")
    assert copy.heredocs == ("WORKDIR /other",)
    assert not plain.heredocs
    assert (workdir.line, workdir.argument) == (11, "/workspace")


def test_image_metadata():
    image = parse_dockerfile("""FROM scratch
ENV NAME web server
LABEL name="$NAME"
VOLUME ["/my data"]
EXPOSE 8000 9999/udp
STOPSIGNAL SIGINT
HEALTHCHECK --timeout=10s CMD ["curl", "localhost"]
ENTRYPOINT []
CMD echo $NAME
""")
    assert image.labels == {"name": "web server"}
    assert image.expose == ["8000", "9999/udp"]
    assert image.volumes == ["/my data"]
    assert image.stop_signal == "SIGINT"
    assert image.healthcheck == {"timeout": "10s", "test": ["CMD", "curl", "localhost"]}
    assert image.entrypoint == [] and image.cmd == ["/bin/sh", "-c", "echo $NAME"]


@pytest.mark.parametrize(
    "text", ["FROM x AS", "FROM x\nCOPY a", "FROM x\nRUN <<EOF\nFROM y"]
)
def test_source_errors_have_lines(text):
    with pytest.raises(ValueError, match="Line [12]"):
        parse_dockerfile(text)


def test_compose_duplicate_keys_and_anchor_override():
    with pytest.raises(ValueError, match="duplicate"):
        load_compose("services:\n  app: {}\n  app: {}")
    doc = parse_compose("""
x-defaults: &base {image: default}
services:
  app:
    <<: *base
    image: override
    volumes: ["./source:/srv:ro,z,rshared"]
""")
    app = doc["services"]["app"]
    assert app["image"] == "override"
    assert app["volumes"] == [
        {
            "type": "bind",
            "source": "./source",
            "target": "/srv",
            "read_only": True,
            "bind": {"selinux": "z", "propagation": "rshared"},
        }
    ]


def test_unresolved_templates_and_unsafe_yaml():
    with pytest.raises(ValueError, match="variable"):
        parse_compose('services: {app: {image: "${MISSING"}}')
    with pytest.raises(ValueError, match="YAML"):
        load_compose("services: !!python/tuple []")


def test_global_args_are_scoped_and_can_be_redeclared():
    text = "ARG D=/global\nFROM x AS base\nARG D=/stage\nFROM base\n"
    assert parse_dockerfile(text + "WORKDIR $D").workdir == "/stage"
    assert parse_dockerfile(text + "ARG D\nWORKDIR $D").workdir == "/global"
    assert parse_dockerfile("FROM x\nWORKDIR a", base_workdir="/b").workdir == "/b/a"
    assert parse_dockerfile("FROM x\nWORKDIR \\$escaped").workdir is None
