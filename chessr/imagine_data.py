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


def rule_line(fen: str, plies: int, rng: np.random.Generator, checks: float = 0.4):
    """A line for learning what is allowed on a pictured board: many checks, and mates where there are any. -> start (68,),
    moves (P,), and after every move the legal moves as bits (P, 235), in check (P,), there (P,): not after the end."""
    b = enc.board_from_fen(fen)
    start, moves = enc.encode_board(b), np.zeros(plies, np.int16)
    legal, check, there = np.zeros((plies, N_BITS), np.uint8), np.zeros(plies, bool), np.zeros(plies, bool)
    for p in range(plies):
        ms = list(b.legal_moves)
        if not ms:
            break
        m, give = None, [x for x in ms if b.gives_check(x)] if rng.random() < checks else []
        if give:
            mates = []
            for x in give:
                b.push(x)
                if not any(b.legal_moves):
                    mates.append(x)
                b.pop()
            give = mates if mates and rng.random() < 0.7 else give
            m = give[rng.integers(len(give))]
        if m is None:
            w = np.array([_special(b, x) for x in ms], float)
            m = ms[rng.choice(len(ms), p=w / w.sum())] if w.any() and rng.random() < 0.5 else ms[rng.integers(len(ms))]
        moves[p] = enc.move_to_index(m, b.turn)
        b.push(m)
        legal[p], check[p], there[p] = legal_bits(b), b.is_check(), True
    return start, moves, legal, check, there


def _rule_chunk(args):
    seed, n, plies = args
    rng = np.random.default_rng(seed)
    return tuple(np.stack(x) for x in zip(*(rule_line(_FENS[rng.integers(len(_FENS))], plies, rng) for _ in range(n))))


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
    """Batches without end, made by `workers` processes: {"boards", "moves", "legal"}; rules: {"start", "moves", "legal",
    "check", "there"} as rule_line makes them."""

    def __init__(self, fens: str, batch: int, plies: int, workers: int, seed: int = 0, chunk: int = 256, rules: bool = False):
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
        self.make, self.names = (_rule_chunk, ("start", "moves", "legal", "check", "there")) if rules else (_chunk, ("boards", "moves", "legal"))

    def __next__(self):
        while len(self.waiting) < self.ahead + self.per:
            self.waiting.append(self.pool.apply_async(self.make, (next(self.jobs),)))
        parts = [self.waiting.pop(0).get() for _ in range(self.per)]
        return {k: np.concatenate(x) for k, x in zip(self.names, zip(*parts))}

    def __iter__(self):
        return self

    def close(self):
        self.pool.terminate()
        self.pool.join()
