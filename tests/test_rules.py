import random

import chess
import numpy as np

from chessr import encoding as enc
from chessr.rules import apply_line

SPECIAL = [
    "r3k2r/pppq1ppp/2npbn2/2b1p3/2B1P3/2NPBN2/PPPQ1PPP/R3K2R w KQkq - 4 9",      # castling both sides
    "rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3",              # en passant
    "8/1P4k1/8/8/8/8/5Kp1/8 w - - 0 1",                                            # promotions both sides
    "r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1",                                        # black castles
    "rnbqkb1r/pppppppp/5n2/8/8/5N2/PPPPPPPP/RNBQKB1R w KQkq - 2 2",
]


def _in_frame(board: chess.Board, color: chess.Color) -> np.ndarray:
    """The 64 square tokens of `board` seen from `color` (as encode_board does for the mover)."""
    t = np.zeros(64, np.int64)
    for sq, piece in board.piece_map().items():
        rel = sq if color == chess.WHITE else sq ^ 56
        t[rel] = piece.piece_type + (0 if piece.color == color else 6)
    return t


def _random_lines(fens, plies, seed):
    rng = random.Random(seed)
    toks, moves, expect = [], [], []
    for fen in fens:
        b = chess.Board(fen)
        root = b.turn
        toks.append(enc.encode_board(b))
        mv, ex = [], [_in_frame(b, root)]
        for _ in range(plies):
            legal = list(b.legal_moves)
            special = [m for m in legal if b.is_castling(m) or b.is_en_passant(m) or m.promotion]
            m = rng.choice(special if special and rng.random() < 0.7 else legal)
            mv.append(enc.move_to_index(m, b.turn))
            b.push(m)
            ex.append(_in_frame(b, root))
        moves.append(mv)
        expect.append(ex)
    return np.array(toks), np.array(moves), np.array(expect)


def _fens(n, seed):
    rng = random.Random(seed)
    out = list(SPECIAL)
    while len(out) < n:
        b = chess.Board()
        for _ in range(rng.randrange(4, 60)):
            legal = list(b.legal_moves)
            if not legal:
                break
            b.push(rng.choice(legal))
        if not b.is_game_over():
            out.append(b.fen())
    return out


def test_legal_lines_match_python_chess():
    """Random legal lines (biased toward castling, en passant and promotions): every board
    matches python-chess and every move counts as plausible."""
    fens = _fens(200, 0)
    plies = 8
    toks, moves, expect = _random_lines(fens, plies, 1)
    # lines can end early (mate): only compare complete ones
    boards, ok = apply_line(toks, moves)
    boards, ok = np.asarray(boards), np.asarray(ok)
    assert ok.all(), np.argwhere(~ok)[:5]
    np.testing.assert_array_equal(boards, expect)


def test_plausibility_matches_pseudo_legal_moves():
    """Every vocab move from many positions: plausible exactly when python-chess calls it
    pseudo-legal (castling aside, where python-chess also tests for attacks)."""
    fens = _fens(60, 2)
    bad = []
    for fen in fens:
        b = chess.Board(fen)
        toks = np.repeat(enc.encode_board(b)[None], enc.N_MOVES, 0)
        _, ok = apply_line(toks, np.arange(enc.N_MOVES)[:, None])
        ok = np.asarray(ok)[:, 0]
        for i in range(enc.N_MOVES):
            m = enc.index_to_move(i, b.turn)
            if b.is_castling(m) or (b.piece_type_at(m.from_square) == chess.KING
                                    and abs(chess.square_file(m.from_square) - chess.square_file(m.to_square)) == 2):
                continue
            want = b.is_pseudo_legal(m) and b.piece_type_at(m.to_square) != chess.KING
            if bool(ok[i]) != want:
                bad.append((fen, m.uci(), bool(ok[i]), want))
    assert not bad, bad[:10]


def test_castling_needs_rights_and_an_empty_path():
    b = chess.Board("r3k2r/8/8/8/8/8/8/R3K2R w Qkq - 0 1")     # white lost kingside rights
    toks = enc.encode_board(b)[None]
    ids = [enc.move_to_index(chess.Move.from_uci(u), chess.WHITE) for u in ("e1g1", "e1c1")]
    _, ok = apply_line(np.repeat(toks, 2, 0), np.array(ids)[:, None])
    assert list(np.asarray(ok)[:, 0]) == [False, True]
    b = chess.Board("r3k2r/8/8/8/8/8/8/RN2K2R w KQkq - 0 1")   # b1 blocks queenside
    ids = [enc.move_to_index(chess.Move.from_uci(u), chess.WHITE) for u in ("e1g1", "e1c1")]
    _, ok = apply_line(np.repeat(enc.encode_board(b)[None], 2, 0), np.array(ids)[:, None])
    assert list(np.asarray(ok)[:, 0]) == [True, False]


def test_a_bad_move_stops_the_line():
    b = chess.Board()
    e4 = enc.move_to_index(chess.Move.from_uci("e2e4"), chess.WHITE)
    e5 = enc.move_to_index(chess.Move.from_uci("e7e5"), chess.BLACK)
    nonsense = enc.move_to_index(chess.Move.from_uci("a3a4"), chess.WHITE)   # no piece on a3
    _, ok = apply_line(enc.encode_board(b)[None], np.array([[e4, e5, nonsense, e4]]))
    assert list(np.asarray(ok)[0]) == [True, True, False, False]
