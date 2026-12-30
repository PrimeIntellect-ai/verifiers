from verifiers.v1.utils.dockerfile import parse_dockerfile


def test_shift_operator_is_not_a_heredoc() -> None:
    dockerfile = parse_dockerfile("FROM alpine\nRUN echo $((1 << 2))\nCMD true\n")

    assert dockerfile.cmd == ["/bin/sh", "-c", "true"]
