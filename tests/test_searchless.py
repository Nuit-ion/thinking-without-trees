import os

import chess
import numpy as np
import pytest

from chessr import encoding as enc
from chessr import searchless as sl

NPZ = os.environ.get("DM9M_NPZ", "D:/chess_research_data/external/dm9m_bc/raw_params.npz")


def test_tokenizer_layout():
    t = sl.tokenize(chess.STARTING_FEN)
    assert len(t) == 77
    assert "".join(sl.CHARS[i] for i in t[1:9]) == "rnbqkbnr"
    assert sl.CHARS[t[0]] == "w"
    assert "".join(sl.CHARS[i] for i in t[65:69]) == "KQkq"
    assert "".join(sl.CHARS[i] for i in t[71:]) == "0..1.."


def test_move_list_and_conversion_from_our_vocab():
    assert sl.N_DM_MOVES == 1968 and len(set(sl.DM_MOVES)) == 1968
    for fen in (chess.STARTING_FEN, "8/1P4k1/8/8/8/8/5Kp1/8 b - - 0 1",
                "r3k2r/pppq1ppp/2npbn2/2b1p3/2B1P3/2NPBN2/PPPQ1PPP/R3K2R w KQkq - 4 9"):
        b = chess.Board(fen)
        for m in b.legal_moves:
            assert sl.DM_MOVES[sl.our_to_dm(enc.move_to_index(m, b.turn), b.turn)] == m.uci()


@pytest.mark.skipif(not os.path.exists(NPZ), reason="DeepMind 9M weights not exported")
def test_loaded_model_plays_legal_sensible_moves():
    m = sl.build_dm9m()
    sl.load_dm9m_weights(m, NPZ)
    fens = [chess.STARTING_FEN, "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1",
            "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3"]
    x = {"tokens": np.stack([sl.tokenize(f) for f in fens]),
         "legal": np.ones((len(fens), sl.N_DM_MOVES), np.float32)}      # unmasked: is its top move legal?
    top = np.asarray(m.predict_on_batch(x)["policy"]).argmax(-1)
    for f, t in zip(fens, top):
        assert chess.Move.from_uci(sl.DM_MOVES[t]) in chess.Board(f).legal_moves, (f, sl.DM_MOVES[t])
    assert sl.DM_MOVES[top[0]] in ("e2e4", "d2d4", "g1f3", "c2c4")
