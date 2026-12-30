import pytest

from verifiers.v1.utils.compose import parse_compose


@pytest.mark.parametrize("volumes", ["/cache", "{/cache: ./data}"])
def test_service_volumes_must_be_a_list(volumes: str) -> None:
    with pytest.raises(TypeError, match="volumes.*list"):
        parse_compose(f"services:\n  main:\n    image: alpine\n    volumes: {volumes}")


def test_service_volume_list_accepts_short_and_long_syntax() -> None:
    doc = parse_compose("""
services:
  main:
    image: alpine
    volumes:
      - /cache
      - {type: volume, source: data, target: /data}
volumes:
  data: {}
""")
    assert doc["services"]["main"]["volumes"] == [
        {"type": "volume", "target": "/cache"},
        {"type": "volume", "source": "data", "target": "/data"},
    ]
    assert doc["volumes"] == {"data": {}}
