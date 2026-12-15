import random

import chess
import numpy as np
import pytest

from chessr import encoding as enc, paths
from chessr.arena import Game, play_match


def _python_chess_result(start, moves, color):
    """The same ending rules, from python-chess with its full history."""
    b = chess.Board(start)
    for i, u in enumerate(moves):
        b.push(chess.Move.from_uci(u))
        o = b.outcome(claim_draw=False)
        if o and o.termination == chess.Termination.CHECKMATE:
            end = (1.0 if o.winner == color else 0.0, "checkmate")
        elif o and o.termination == chess.Termination.STALEMATE:
            end = (0.5, "stalemate")
        elif b.is_repetition(3):
            end = (0.5, "repetition")
        elif b.halfmove_clock >= 100:
            end = (0.5, "fifty moves")
        elif b.is_insufficient_material():
            end = (0.5, "insufficient material")
        else:
            continue
        return i + 1, end
    return None


def test_game_endings_match_python_chess():
    rng, reasons = random.Random(0), set()
    starts = [chess.STARTING_FEN, "8/8/4k3/8/8/3QK3/8/8 w - - 0 1", "8/8/4k3/8/8/3NK3/7p/8 b - - 0 1",
              "7k/5K2/8/6Q1/8/8/8/8 w - - 0 1", "4k3/8/8/8/8/8/8/R3K2R w KQ - 90 1"]
    for n in range(150):
        g = Game({"fen": starts[n % len(starts)], "white": n % 2 == 0, "nodes": 1}, max_plies=2000)
        while g.over is None:
            g.push(rng.choice(list(g.board.legal_moves)))
        assert _python_chess_result(g.start, g.moves, g.color) == (len(g.moves), g.over)
        reasons.add(g.over[1])
    assert {"checkmate", "stalemate", "repetition", "fifty moves", "insufficient material"} <= reasons


def test_a_match_plays_every_game_legally_and_once():
    try:
        sf = str(paths.stockfish_path())
    except FileNotFoundError:
        pytest.skip("no Stockfish here")
    fens = ["rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq -", "rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq -",
            "6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - -"]
    specs = [{"opening": i, "fen": f, "white": w, "nodes": 20} for i, f in enumerate(fens) for w in (True, False)] * 2
    rng = np.random.default_rng(0)

    def pick(tokens, legal):           # a random legal mover
        return np.array([rng.choice(row[row >= 0]) if (row >= 0).any() else 0 for row in legal], np.int16)
    games = []
    st = play_match(pick, specs, sf, workers=2, group=3, max_groups=4, sink=games.append)
    assert st["games"] == len(specs) == len(games)
    key = lambda g: (g["opening"], g["white"])  # noqa: E731
    assert sorted(map(key, games)) == sorted(map(key, specs))
    for g in games:
        b = enc.board_from_fen(g["fen"])
        for u in g["moves"].split():
            m = chess.Move.from_uci(u)
            assert m in b.legal_moves
            b.push(m)
        assert g["plies"] == len(b.move_stack)
        if g["reason"] == "checkmate":
            assert b.is_checkmate() and g["score"] == float((not b.turn) == (chess.WHITE if g["white"] else chess.BLACK))
