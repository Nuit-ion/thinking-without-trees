import chess
import keras
import numpy as np

from chessr import encoding as enc
from chessr.model import build_baseline


def _inputs(boards):
    tokens = np.stack([enc.encode_board(b) for b in boards]).astype(np.int32)
    legal = np.zeros((len(boards), enc.N_MOVES), np.float32)
    for i, b in enumerate(boards):
        legal[i, enc.legal_move_indices(b)] = 1
    return {"tokens": tokens, "legal": legal}


def test_forward_masks_illegal_and_roundtrips(tmp_path):
    model = build_baseline({"d_model": 32, "n_layers": 1, "n_heads": 2, "d_policy": 16, "value_bins": 16})
    boards = [chess.Board(), chess.Board("8/P6k/8/8/8/8/7K/8 w - - 0 1")]
    x = _inputs(boards)
    out = model.predict_on_batch(x)
    assert out["policy"].shape == (2, enc.N_MOVES) and out["value"].shape == (2, 16)
    best = out["policy"].argmax(-1)
    for b, i in zip(boards, best):
        assert enc.index_to_move(int(i), b.turn) in b.legal_moves
    path = tmp_path / "m.keras"
    model.save(path)
    again = keras.saving.load_model(path, compile=False)
    np.testing.assert_allclose(again.predict_on_batch(x)["policy"], out["policy"], rtol=1e-4, atol=1e-4)


def test_baseline_size():
    import json
    from pathlib import Path
    cfg = json.loads((Path(__file__).parent.parent / "configs" / "baseline_10m.json").read_text())["model"]
    n = build_baseline(cfg).count_params()
    assert 8e6 < n < 25e6, n


def test_padding_and_tanh_gelu_variant(tmp_path):
    cfg = {"d_model": 32, "n_layers": 1, "n_heads": 2, "d_policy": 16, "value_bins": 16,
           "pad_tokens": 4, "gelu_approximate": True}
    model = build_baseline(cfg)
    x = _inputs([chess.Board()])
    out = model.predict_on_batch(x)
    assert enc.index_to_move(int(out["policy"].argmax(-1)[0]), chess.WHITE) in chess.Board().legal_moves
    path = tmp_path / "v.keras"
    model.save(path)
    again = keras.saving.load_model(path, compile=False)
    np.testing.assert_allclose(again.predict_on_batch(x)["policy"], out["policy"], rtol=1e-4, atol=1e-4)
