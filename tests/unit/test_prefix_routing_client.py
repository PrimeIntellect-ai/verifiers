import base64
from types import SimpleNamespace

import numpy as np

from verifiers.v1.clients.train import _common_prefix_len, _slice_prefix_routes


def test_common_prefix_len_tracks_branching():
    prev = ((0, 1), (1500, 1500), 2999)
    # Normal extension
    assert _common_prefix_len(prev, (0, 1, 2), (1500, 1500, 400), 3399) == 2999
    # Diverging branch back to node 0
    assert _common_prefix_len(prev, (0, 3), (1500, 600), 2099) == 1500
    # Cold session
    assert _common_prefix_len(None, (0,), (1500,), 1499) == 0


def test_slice_prefix_routes_verifies_tokens_and_slices_delta():
    n0 = SimpleNamespace(
        token_ids=np.arange(1500, dtype=np.int64),
        routed_experts=np.full((1500, 4, 2), 1, dtype=np.uint8),
    )
    n1 = SimpleNamespace(
        token_ids=np.arange(1500, 2200, dtype=np.int64),
        routed_experts=np.full((700, 4, 2), 2, dtype=np.uint8),
    )
    turn = SimpleNamespace(
        trace=SimpleNamespace(nodes={0: n0, 1: n1}),
        prefix_node_ids=[0, 1],
        path_len=2200,
    )
    prompt_ids = np.arange(2205, dtype=np.int64).tolist()

    sliced = _slice_prefix_routes(turn, prompt_ids, start=1088, n_valid=2199)
    assert sliced is not None
    b64, n_delta, dtype = sliced
    assert n_delta == 2199 - 1088 and dtype == "uint8"
    arr = np.frombuffer(base64.b64decode(b64), dtype=np.uint8).reshape(n_delta, 4, 2)
    assert (arr[: 1500 - 1088] == 1).all()
    assert (arr[1500 - 1088 :] == 2).all()

    # Misaligned prompt_ids returns None safely
    bad_prompt = [999] + prompt_ids[1:]
    assert _slice_prefix_routes(turn, bad_prompt, start=1088, n_valid=2199) is None
