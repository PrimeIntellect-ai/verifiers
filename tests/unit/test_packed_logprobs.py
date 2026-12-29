import base64

import numpy as np
import pytest

from verifiers.v1.clients.generate import (
    MalformedGenerateResponseError,
    _parse_completion_logprobs,
)


def _pack(values: np.ndarray) -> dict:
    return {
        "data": base64.b64encode(values.tobytes()).decode(),
        "shape": list(values.shape),
        "dtype": values.dtype.name,
    }


_PACKED = _pack(np.array([-0.25, 0.0], dtype=np.float32))


@pytest.mark.parametrize(
    "packed",
    [
        _pack(np.array([-1, 0], dtype=np.int32)),
        _pack(np.array([[-0.25, 0.0]], dtype=np.float32)),
        {**_PACKED, "shape": [1]},
        {**_PACKED, "shape": [2.0]},
        {**_PACKED, "data": "!" + _PACKED["data"]},
        {**_PACKED, "data": "AA=="},
        {"dtype": "float32", "shape": [2]},
        [],
    ],
)
def test_malformed_packed_completion_logprobs(packed):
    with pytest.raises(MalformedGenerateResponseError, match="completion_logprobs"):
        _parse_completion_logprobs({"completion_logprobs": packed}, [7, 8])


def test_empty_packed_completion_logprobs():
    packed = _pack(np.array([], dtype=np.float32))
    values = _parse_completion_logprobs({"completion_logprobs": packed}, [])
    assert values.shape == (0,) and values.dtype == np.float32
