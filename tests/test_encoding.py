import random

import chess
import numpy as np
import pytest

from chessr import encoding as enc
from chessr import labels


def test_vocab_shape():
    assert enc.N_MOVES == 1880
    assert len(set(enc.MOVES)) == enc.N_MOVES
    assert enc.VOCAB_SIZE == 64 * 13 + 16 + 9 + 101 + 2
    assert enc.MOVE_PROMO_SLOT.max() == 256


def _random_positions(n=300, seed=0):
    rng = random.Random(seed)
    out = []
    while len(out) < n:
        b = chess.Board()
        for _ in range(rng.randint(0, 120)):
            moves = list(b.legal_moves)
            if not moves:
                break
            b.push(rng.choice(moves))
            out.append(b.copy(stack=False))
    return out[:n]


def test_every_legal_move_round_trips():
    for b in _random_positions():
        for m in b.legal_moves:
            idx = enc.move_to_index(m, b.turn)
            assert enc.index_to_move(idx, b.turn) == m


def test_promotions_both_colours():
    b = chess.Board("8/P6k/8/8/8/8/p6K/8 w - - 0 1")
    assert enc.index_to_move(enc.move_to_index(chess.Move.from_uci("a7a8n"), chess.WHITE), chess.WHITE).uci() == "a7a8n"
    b.turn = chess.BLACK
    m = chess.Move.from_uci("a2a1r")
    assert enc.index_to_move(enc.move_to_index(m, chess.BLACK), chess.BLACK) == m
    # mirrored frame: black's a2a1r is the same vocab entry as white's a7a8r
    assert enc.move_to_index(m, chess.BLACK) == enc.move_to_index(chess.Move.from_uci("a7a8r"), chess.WHITE)


def test_tokens_mirror_symmetry():
    # Same position with colours flipped must encode identically except the side-to-move slot.
    for b in _random_positions(100, seed=1):
        t1, t2 = enc.encode_board(b), enc.encode_board(b.mirror())
        assert np.array_equal(t1[:67], t2[:67])
        assert t1[67] != t2[67]


def test_token_ranges():
    sizes = [13] * 64 + [16, 9, 101, 2]
    for b in _random_positions(100, seed=2):
        t = enc.encode_board(b)
        assert all(int(v) < s for v, s in zip(t, sizes))


def test_start_position_tokens():
    t = enc.encode_board(chess.Board())
    assert t[chess.E1] == chess.KING and t[chess.E8] == chess.KING + 6
    assert t[64] == 15 and t[65] == 0 and t[67] == 0


def test_en_passant_only_when_legal():
    b = chess.Board()
    b.push_uci("e2e4")  # FEN has e3, but no black pawn can capture
    assert enc.encode_board(b)[65] == 0
    b = chess.Board("4k3/8/8/8/3p4/8/4P3/4K3 w - - 0 1")
    b.push_uci("e2e4")
    assert enc.encode_board(b)[65] == chess.FILE_NAMES.index("e") + 1


def test_labels_perspective():
    rec = {"fen": "4k3/8/8/8/8/8/4P3/4K3 b - -",
           "evals": [{"pvs": [{"cp": 300, "line": "e8d7 e2e4"}], "knodes": 10, "depth": 10},
                     {"pvs": [{"cp": 500, "line": "e8e7 e2e4"}, {"cp": 600, "line": "e8d8"}], "knodes": 99, "depth": 30}]}
    ex = labels.example_from_record(rec)
    assert ex.depths == [10, 30]
    assert ex.wp == pytest.approx(1 - labels.cp_to_winprob(500))  # black to move: flipped
    assert enc.index_to_move(ex.best, chess.BLACK).uci() == "e8e7"
    assert len(ex.mpv_moves) == 2 and ex.mpv_wp[0] > ex.mpv_wp[1]


def test_mate_scores():
    rec = {"fen": "6k1/5ppp/8/8/8/8/8/R5K1 w - -",
           "evals": [{"pvs": [{"mate": 1, "line": "a1a8"}], "knodes": 1, "depth": 99}]}
    ex = labels.example_from_record(rec)
    assert ex.wp == 1.0


def test_castling_king_takes_rook_notation():
    # Lichess PVs sometimes write castling as e1h1; it must map to the legal e1g1 entry.
    rec = {"fen": "r3k2r/8/8/8/8/8/8/R3K2R w KQkq -",
           "evals": [{"pvs": [{"cp": 10, "line": "e1h1 e8a8"}, {"cp": 5, "line": "e1c1"}], "knodes": 1, "depth": 20}]}
    ex = labels.example_from_record(rec)
    assert enc.index_to_move(ex.best, chess.WHITE).uci() == "e1g1"
    assert ex.best in ex.legal.tolist()
