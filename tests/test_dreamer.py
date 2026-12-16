"""The look-ahead on pictures must do exactly what the look-ahead with rules does when the pictures are perfect."""
import chess
import numpy as np

from chessr import encoding as enc
from chessr.dreamer import dream, remembered
from chessr.lookahead import imagine

PIECE = {1: 1, 2: 3, 3: 3, 4: 5, 5: 9, 6: 0}


def evaluate(boards):
    """Some fixed opinion about any position: material, and a random but repeatable taste in moves."""
    logits, wp = np.zeros((len(boards), enc.N_MOVES), np.float32), []
    for i, b in enumerate(boards):
        rng = np.random.default_rng(int(enc.encode_board(b)[:64].astype(np.int64) @ np.arange(1, 65) ** 2))
        logits[i] = rng.normal(size=enc.N_MOVES)
        d = sum(PIECE[p.piece_type] * (1 if p.color == b.turn else -1) for p in b.piece_map().values())
        wp.append(1 / (1 + np.exp(-d / 3)))
    return logits, np.array(wp)


class Perfect:
    """Pictures made with the rules; a state is just a board."""

    def look(self, boards):
        z = np.empty(len(boards), object)
        z[:] = [b.copy() for b in boards]
        return (z, *evaluate(boards))

    def picture(self, z, moves):
        out = np.empty(len(z), object)
        for i, (b, k) in enumerate(zip(z, moves)):
            out[i] = b.copy()
            out[i].push(enc.index_to_move(int(k), b.turn))
        logits, wp = evaluate(out)
        legal = np.zeros((len(z), enc.N_MOVES), bool)
        for i, b in enumerate(out):
            legal[i, enc.legal_move_indices(b)] = True
            if not legal[i].any():
                wp[i] = 0.0 if b.is_check() else 0.5
        return out, logits, wp, legal, np.stack([enc.encode_board(b)[[*range(66), 67]] for b in out])


def boards():
    rng, out = np.random.default_rng(3), []
    while len(out) < 60:
        b = chess.Board()
        for _ in range(int(rng.integers(0, 70))):
            if b.is_game_over():
                break
            b.push(rng.choice(list(b.legal_moves)))
        if not b.is_game_over() and len(b.piece_map()) > 6:
            out.append(b)
    out += [chess.Board("6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1"), chess.Board("7k/8/5K2/8/8/8/8/6R1 b - - 0 1"),
            chess.Board("7k/5Q2/8/8/8/8/8/K7 b - - 0 1"), chess.Board("k7/8/8/1Q6/8/8/8/K7 w - - 0 1")]   # one legal move; stalemate near
    b = chess.Board()
    for u in "g1f3 g8f6 f3g1 f6g8 g1f3 g8f6 f3g1".split():      # f6g8 would repeat the start a third time
        b.push_uci(u)
    return [b for b in out if any(b.legal_moves)] + [b]


def test_same_as_with_rules_when_pictures_are_perfect():
    bs = boards()
    for setting in ((3, 1, 2), (4, 2, 3), (30, 3, 2)):
        a, b = imagine(evaluate, bs, *setting), dream(Perfect(), bs, *setting)
        np.testing.assert_array_equal(a["moves"], b["moves"])
        np.testing.assert_allclose(a["value"], b["value"])


def test_remembers_the_boards_of_this_game():
    b = boards()[-1]
    c = chess.Board()
    assert remembered(b)[enc.encode_board(c)[[*range(66), 67]].tobytes()] == 2
    b.push_uci("e7e5")
    assert sum(remembered(b).values()) == 1                     # a pawn move: nothing before can come back
