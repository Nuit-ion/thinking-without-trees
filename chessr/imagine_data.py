"""Lines of play for learning to picture the board: real positions, then random legal moves.

Half of the moves are any legal move; the other half are drawn from the rarer kinds that change more than
two squares or the piece itself (captures, promotions, castling, en passant, double pawn pushes) when
there are any. Each sample: boards (P+1, 68) raw tokens, moves (P,), legal (P+1, 235) legal moves as bits.
Lines that end early are skipped; a line may end on its last move.
"""
from __future__ import annotations

import multiprocessing as mp

import chess
import numpy as np

from . import encoding as enc

N_BITS = (enc.N_MOVES + 7) // 8
_FENS: list[str] = []


def _special(b: chess.Board, m: chess.Move) -> int:
    if m.promotion:
        return 4
    if b.is_en_passant(m) or b.is_castling(m):
        return 6
    if b.is_capture(m):
        return 2
    return 1 if b.piece_type_at(m.from_square) == chess.PAWN and abs(m.from_square - m.to_square) == 16 else 0


def legal_bits(b: chess.Board) -> np.ndarray:
    x = np.zeros(enc.N_MOVES, np.uint8)
    x[enc.legal_move_indices(b)] = 1
    return np.packbits(x)


def play(fen: str, plies: int, rng: np.random.Generator, choose=None):
    """One line as (boards, moves, legal), or None if it ends too early. choose(board, legal moves) -> move
    replaces the random choice (used for tests and for lines of the model's own moves)."""
    b = enc.board_from_fen(fen)
    boards, moves, legal = np.zeros((plies + 1, 68), np.uint8), np.zeros(plies, np.int16), np.zeros((plies + 1, N_BITS), np.uint8)
    b.halfmove_clock = int(rng.integers(0, 60)) if rng.random() < 0.5 else b.halfmove_clock
    for p in range(plies + 1):
        boards[p], legal[p] = enc.encode_board(b), legal_bits(b)
        if p == plies:
            return boards, moves, legal
        ms = list(b.legal_moves)
        if not ms:
            return None
        if choose:
            m = choose(b, ms)
        else:
            w = np.array([_special(b, x) for x in ms], float)
            m = ms[rng.choice(len(ms), p=w / w.sum())] if w.any() and rng.random() < 0.5 else ms[rng.integers(len(ms))]
        moves[p] = enc.move_to_index(m, b.turn)
        b.push(m)


def _init(path):
    global _FENS
    _FENS = open(path).read().splitlines()


def _chunk(args):
    seed, n, plies = args
    rng, out = np.random.default_rng(seed), []
    while len(out) < n:
        r = play(_FENS[rng.integers(len(_FENS))], plies, rng)
        if r is not None:
            out.append(r)
    return tuple(np.stack(x) for x in zip(*out))


class Lines:
    """Batches without end, made by `workers` processes: {"boards", "moves", "legal"}."""

    def __init__(self, fens: str, batch: int, plies: int, workers: int, seed: int = 0, chunk: int = 256):
        chunk = min(chunk, batch)
        assert batch % chunk == 0
        self.batch, self.per = batch, batch // chunk
        self.pool = mp.get_context("spawn").Pool(workers, _init, (fens,))

        def jobs():
            i = 0
            while True:
                yield (seed, i), chunk, plies
                i += 1
        self.jobs, self.ahead, self.waiting = jobs(), 3 * workers, []

    def __next__(self):
        while len(self.waiting) < self.ahead + self.per:
            self.waiting.append(self.pool.apply_async(_chunk, (next(self.jobs),)))
        parts = [self.waiting.pop(0).get() for _ in range(self.per)]
        boards, moves, legal = (np.concatenate(x) for x in zip(*parts))
        return {"boards": boards, "moves": moves, "legal": legal}

    def __iter__(self):
        return self

    def close(self):
        self.pool.terminate()
        self.pool.join()
