import chess
import numpy as np

from chessr import encoding as enc
from chessr.imagine import MIRROR, build_read, build_step, split
from chessr.imagine_data import N_BITS, legal_bits, play

CFG = dict(d_model=32, n_heads=4, d_policy=16, value_bins=16, n_prelude=2, n_core=1, n_coda=1, n_notes=3,
           full_steps=True, max_loops=2, rep=True)


def test_lines_are_true_and_seen_from_the_side_to_move():
    rng, kinds = np.random.default_rng(0), set()
    for fen in [chess.STARTING_FEN, "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
                "8/2P5/8/8/8/2k5/3p4/K7 b - - 0 1", "rnbqkb1r/pp1p1ppp/4pn2/2pP4/2P5/8/PP2PPPP/RNBQKBNR w KQkq c6 0 4"] * 25:
        r = play(fen, 4, rng)
        if r is None:
            continue
        boards, moves, legal = r
        assert boards.shape == (5, 68) and legal.shape == (5, N_BITS)
        for p in range(4):
            turn = bool(boards[p, 67] == 0)
            bits = np.unpackbits(legal[p])[:enc.N_MOVES]
            assert bits[moves[p]] == 1                                      # the move played was legal
            m = enc.MOVES[moves[p]]
            assert boards[p + 1, 67] == 1 - boards[p, 67]
            to = MIRROR[m[1]]                                                # the mover's piece is now the opponent's
            want = m[2] + 6 if m[2] else boards[p, m[0]] + 6
            assert boards[p + 1, to] == want and boards[p + 1, MIRROR[m[0]]] == 0
            kinds.add("promo" if m[2] else "castle" if boards[p, m[0]] == 6 and abs(m[0] - m[1]) == 2 else
                      "capture" if boards[p, m[1]] else "plain")
            assert turn == (boards[p, 67] == 0)
    assert kinds == {"promo", "castle", "capture", "plain"}


def test_the_two_halves_play_like_the_whole_model():
    import keras
    from chessr.retrofit import build_retrofit
    keras.utils.set_random_seed(0)
    m = build_retrofit(CFG)
    b = chess.Board("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1")
    t = enc.encode_board(b)[None].astype("int32")
    legal = np.unpackbits(legal_bits(b))[None, :enc.N_MOVES].astype("float32")
    want = m.predict_on_batch({"tokens": t, "legal": legal, "k": np.ones((1, 1), "int32")})
    for cut in (0, 1, 2, 3):
        encode, judge = split(m, cut)
        got = judge.predict_on_batch([encode.predict_on_batch(t), legal])
        np.testing.assert_allclose(got["policy"], want["policy"], atol=1e-4)
        np.testing.assert_allclose(got["value"], want["value"], atol=1e-4)


def test_shapes_and_the_move_matters():
    step, read = build_step(32, 4, 1), build_read(32, 16)
    z = np.random.default_rng(0).normal(size=(2, 68, 32)).astype("float32")
    a, b = (step.predict_on_batch([z, np.array(m, "int32")]) for m in ([5, 9], [6, 9]))
    assert a.shape == z.shape and np.abs(a[0] - b[0]).max() > 1e-3
    np.testing.assert_allclose(a[1], b[1], atol=1e-5)
    out = read.predict_on_batch(z)
    assert out["board"].shape == (2, 64, 13) and out["legal"].shape == (2, enc.N_MOVES) and out["clock"].shape == (2, 101)
