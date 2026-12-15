"""Perfect imagination: what would the model gain if it could picture the board after its moves?

The model picks a few candidate moves, the true rules show the board after each, and the same model,
unchanged, supplies the replies and the judgement. This is an upper bound for a learned imagination
module with the same shape (a few lines, a few moves deep), not a way of playing we are proposing.

    root -> its `lines` most likely moves -> the opponent's `replies` most likely answers -> one
    line each from there, both sides playing the model's best move, up to `plies` half-moves

`imagine` returns the judgement after every half-move, so one run answers for every smaller depth,
number of lines and number of replies. `choose` turns that into moves:

    score(move) = worst over replies of (win probability after `plies` half-moves) + trust * log policy(move)
"""
from __future__ import annotations

import chess
import numpy as np

from . import encoding as enc


def ended(b: chess.Board) -> float | None:
    """Win probability of the side to move if the game is over, else None."""
    if not any(b.generate_legal_moves()):
        return 0.0 if b.is_check() else 0.5
    if b.is_insufficient_material() or b.halfmove_clock >= 100 or b.is_repetition(3):
        return 0.5
    return None


def _log_policy(logits: np.ndarray, b: chess.Board):
    ids = np.asarray(enc.legal_move_indices(b))
    z = logits[ids].astype(np.float64)
    z -= z.max()
    z -= np.log(np.exp(z).sum())
    order = np.argsort(-z, kind="stable")
    return ids[order], z[order]


def _judge(evaluate, boards, batch):
    logits, wp = [], []
    for i in range(0, len(boards), batch):
        a, b = evaluate(boards[i:i + batch])
        logits.append(a)
        wp.append(b)
    return (np.concatenate(logits), np.concatenate(wp)) if boards else (np.zeros((0, 1)), np.zeros(0))


def imagine(evaluate, boards: list[chess.Board], lines: int = 3, replies: int = 1, plies: int = 4,
            batch: int = 512) -> dict:
    """evaluate(boards) -> (policy logits, side-to-move win probability), as ModelPlayer.evaluate.
    Returns moves (n, lines) vocabulary ids, -1 where there are fewer legal moves; logp (n, lines);
    value (n, lines, replies, plies): win probability for the side to move at the root after each
    half-move, nan where there is no such line. The first half-move has no reply yet: its value is
    the same for every reply. A line that ends keeps its result."""
    n = len(boards)
    moves, logp = np.full((n, lines), -1, np.int32), np.full((n, lines), -np.inf)
    value = np.full((n, lines, replies, plies), np.nan)
    logits, _ = _judge(evaluate, boards, batch)
    live = []                                                     # (board, root, line, reply or None)
    for i, b in enumerate(boards):
        ids, z = _log_policy(logits[i], b)
        for j in range(min(lines, len(ids))):
            moves[i, j], logp[i, j] = ids[j], z[j]
            c = b.copy()
            c.push(enc.index_to_move(int(ids[j]), b.turn))
            live.append((c, i, j, None))
    for p in range(plies):
        open_, results = [], [ended(x[0]) for x in live]
        for x, r in zip(live, results):
            if r is None:
                open_.append(x)
            else:
                mine = r if p % 2 else 1 - r                      # after an odd number of half-moves the opponent moves
                value[x[1], x[2], slice(None) if x[3] is None else x[3], p:] = mine
        logits, wp = _judge(evaluate, [x[0] for x in open_], batch)
        live = []
        for (b, i, j, r), lg, v in zip(open_, logits, wp):
            value[i, j, slice(None) if r is None else r, p] = v if p % 2 else 1 - v
            if p == plies - 1:
                continue
            ids, _ = _log_policy(lg, b)
            for q in range(min(replies, len(ids))) if r is None else [0]:
                c = b.copy()
                c.push(enc.index_to_move(int(ids[q]), b.turn))
                live.append((c, i, j, q if r is None else r))
    return {"moves": moves, "logp": logp, "value": value}


def choose(d: dict, lines: int, replies: int, plies: int, trust: float) -> np.ndarray:
    """Vocabulary id of the chosen move for every root."""
    v = d["value"][:, :lines, :replies, plies - 1]
    worst = np.where(np.isnan(v), np.inf, v).min(-1)
    there = d["moves"][:, :lines] >= 0
    score = np.where(there, worst + trust * np.where(there, d["logp"][:, :lines], 0.0), -np.inf)
    return d["moves"][np.arange(len(v)), score.argmax(1)]
