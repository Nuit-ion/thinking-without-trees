import chess
import numpy as np
import pytest

from chessr import encoding as enc
from chessr.lookahead import choose, ended, imagine

PIECE = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9, chess.KING: 0}


def material(b):
    d = sum(PIECE[p.piece_type] * (1 if p.color == b.turn else -1) for p in b.piece_map().values())
    return 1 / (1 + np.exp(-d / 3))


def greedy(prefer=None):
    """Judges by material; likes captures, or exactly the moves in `prefer`."""
    def evaluate(boards):
        logits = np.zeros((len(boards), enc.N_MOVES), np.float32)
        for i, b in enumerate(boards):
            for m in b.legal_moves:
                k = enc.move_to_index(m, b.turn)
                logits[i, k] = 2.0 * b.is_capture(m) + (5.0 if prefer and m.uci() in prefer else 0.0)
        return logits, np.array([material(b) for b in boards])
    return evaluate


def test_sees_that_a_capture_loses_the_queen():
    b = chess.Board("3r2k1/3p1ppp/8/8/8/8/3Q1PPP/6K1 w - - 0 1")           # Qxd7 Rxd7
    cap = enc.move_to_index(chess.Move.from_uci("d2d7"), b.turn)
    d = imagine(greedy(), [b], lines=3, replies=2, plies=3)
    assert d["moves"][0, 0] == cap                                        # first look: take
    assert choose(d, 3, 1, 1, 0.0)[0] == cap                              # one half-move: a pawn up
    assert choose(d, 3, 1, 2, 0.0)[0] != cap                              # two: the queen is gone
    assert choose(d, 3, 1, 2, 10.0)[0] == cap                             # full trust in the first look


@pytest.mark.parametrize("turn", ["w", "b"])
def test_values_are_for_the_side_to_move_at_the_root(turn):
    b = chess.Board(f"6k1/5ppp/8/8/8/8/5PPP/3R2K1 {turn} - - 0 1")          # White is a rook up
    d = imagine(greedy(), [b], lines=2, replies=1, plies=4)
    v = d["value"][0]
    assert ((v > 0.5) if turn == "w" else (v < 0.5)).all()


def test_a_finished_line_keeps_its_result_and_missing_lines_are_marked():
    mate = chess.Board("6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1")
    lone = chess.Board("7k/8/5K2/8/8/8/8/6R1 b - - 0 1")                    # one legal move
    assert lone.legal_moves.count() == 1
    d = imagine(greedy({"d1d8"}), [mate, lone], lines=3, replies=2, plies=4)
    np.testing.assert_array_equal(d["value"][0, 0], 1.0)
    assert d["moves"][1, 1] == -1 and np.isnan(d["value"][1, 1:]).all() and not np.isnan(d["value"][1, 0]).any()
    assert choose(d, 3, 2, 4, 0.0)[1] == d["moves"][1, 0]
    b = chess.Board("6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1")
    b.push_uci("d1d8")
    assert ended(b) == 0.0


def test_smaller_settings_are_read_from_a_bigger_run():
    boards = [chess.Board(), chess.Board("r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5Q2/PPPP1PPP/RNB1K1NR w KQkq - 0 1")]
    big, small = imagine(greedy(), boards, 4, 3, 4), imagine(greedy(), boards, 2, 1, 3)
    np.testing.assert_allclose(big["value"][:, :2, :1, :3], small["value"])
    np.testing.assert_array_equal(choose(big, 2, 1, 3, 0.1), choose(small, 2, 1, 3, 0.1))
