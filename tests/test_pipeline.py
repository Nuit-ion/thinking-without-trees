import random

import chess
import numpy as np
import tensorflow as tf

from chessr import encoding as enc
from chessr import tfrecords
from chessr.labels import Example


def _examples(n=64, seed=0):
    rng = random.Random(seed)
    out = []
    b = chess.Board()
    while len(out) < n:
        moves = list(b.legal_moves)
        if not moves or b.is_game_over():
            b = chess.Board()
            continue
        mv = rng.choice(moves)
        out.append(Example(tokens=enc.encode_board(b), legal=enc.legal_move_indices(b),
                           best=enc.move_to_index(mv, b.turn), wp=rng.random()))
        b.push(mv)
    # a position with many legal moves, to exercise long legal lists
    b = chess.Board("R6R/3Q4/1Q4Q1/4Q3/2Q4Q/Q4Q2/pp1Q4/kBNN1KB1 w - - 0 1")
    out.append(Example(tokens=enc.encode_board(b), legal=enc.legal_move_indices(b), best=0, wp=0.5))
    return out


def test_batched_parse_matches_single_example_parse():
    ser = [tfrecords.serialize(e) for e in _examples()]
    single = [tfrecords.parse_fn(32)(tf.constant(s)) for s in ser]
    batched_in, batched_t = tfrecords.parse_batch_fn(32)(tf.constant(ser))
    assert len(enc.legal_move_indices(chess.Board("R6R/3Q4/1Q4Q1/4Q3/2Q4Q/Q4Q2/pp1Q4/kBNN1KB1 w - - 0 1"))) == 218
    for i, (x, t) in enumerate(single):
        np.testing.assert_array_equal(batched_in["tokens"][i], x["tokens"])
        np.testing.assert_array_equal(batched_in["legal"][i], x["legal"])
        assert int(batched_t["policy"][i]) == int(t["policy"])
        np.testing.assert_allclose(batched_t["value"][i], t["value"], atol=1e-6)
