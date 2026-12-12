import math

import chess
import numpy as np
import pytest

from chessr.search import PUCT, SearchConfig, model_evaluator, terminal_value

VALUES = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9}


def material_evaluator(calls=None):
    """Uniform priors, value = tanh(material balance / 10) for the side to move."""
    def evaluate(boards):
        if calls is not None:
            calls.append(len(boards))
        out = []
        for b in boards:
            moves = list(b.legal_moves)
            bal = sum(VALUES.get(p.piece_type, 0) * (1 if p.color == b.turn else -1) for p in b.piece_map().values())
            out.append((moves, np.full(len(moves), 1 / max(len(moves), 1)), math.tanh(bal / 10)))
        return out
    return evaluate


@pytest.mark.parametrize("batch", [1, 16])
def test_finds_mate_in_one(batch):
    board = chess.Board("6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1")   # Ra8#
    res = PUCT(material_evaluator(), SearchConfig(batch_size=batch)).run(board, nodes=300)
    assert res.move == chess.Move.from_uci("a1a8")
    assert res.value > 0.9


def test_prefers_mate_over_stalemate():
    board = chess.Board("7k/8/6K1/8/8/8/8/5Q2 w - - 0 1")      # Qf7 stalemates, Qf8 mates
    res = PUCT(material_evaluator()).run(board, nodes=400)
    board.push(res.move)
    assert board.is_checkmate()


def test_budget_is_exact_and_batched():
    calls = []
    board = chess.Board()
    res = PUCT(material_evaluator(calls), SearchConfig(batch_size=8)).run(board, nodes=200)
    assert res.nodes == 200 == sum(res.visits.values())
    assert res.evals == sum(calls) <= 201
    assert max(calls) == 8                       # positions really are evaluated in batches
    assert res.move in board.legal_moves and res.pv[0] == res.move


def test_terminal_values():
    assert terminal_value(chess.Board("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1")) == 0.0   # stalemate
    assert terminal_value(chess.Board("5Q1k/8/6K1/8/8/8/8/8 b - - 0 1")) == -1.0  # mated
    assert terminal_value(chess.Board()) is None


def test_with_a_real_model(tmp_path):
    from chessr.inference import ModelPlayer
    from chessr.model import build_baseline
    build_baseline(dict(d_model=32, n_layers=1, n_heads=4, d_policy=16, value_bins=16)).save(tmp_path / "m.keras")
    player = ModelPlayer(tmp_path / "m.keras")
    board = chess.Board("r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3")
    res = PUCT(model_evaluator(player), SearchConfig(batch_size=8)).run(board, nodes=48)
    assert res.move in board.legal_moves and res.nodes == 48 and -1 <= res.value <= 1
