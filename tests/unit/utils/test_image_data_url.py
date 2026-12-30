import base64
from io import BytesIO

import pytest
from PIL import Image

from verifiers.v1.utils.image import image_data_url


def test_image_data_url_converts_cmyk_to_rgb_without_changing_source() -> None:
    image = Image.new("CMYK", (2, 1), (255, 0, 0, 0))
    image.putpixel((1, 0), (0, 0, 0, 255))
    image.info["icc_profile"] = b"CMYK profile"

    prefix, data = image_data_url(image).split(",", 1)

    assert prefix == "data:image/png;base64"
    with Image.open(BytesIO(base64.b64decode(data, validate=True))) as png:
        assert png.format == "PNG"
        assert png.mode == "RGB"
        assert png.getpixel((0, 0)) == (0, 255, 255)
        assert png.getpixel((1, 0)) == (0, 0, 0)
        assert "icc_profile" not in png.info
    assert image.mode == "CMYK"
    assert image.info["icc_profile"] == b"CMYK profile"


@pytest.mark.parametrize("mode", ["1", "L", "LA", "I;16", "P", "RGB", "RGBA"])
def test_image_data_url_preserves_native_png_modes(mode: str) -> None:
    image = Image.new(mode, (1, 1), 1024 if mode == "I;16" else 0)
    if mode == "P":
        image.putpalette([20, 40, 60])
        image.info["transparency"] = 0
    expected = BytesIO()
    image.save(expected, format="PNG")

    data = image_data_url(image).split(",", 1)[1]
    assert base64.b64decode(data, validate=True) == expected.getvalue()
