"""Turn Lichess eval-database records into training targets.

Lichess eval lines look like
    {"fen": "<4-field fen>", "evals": [{"pvs": [{"cp": 31, "line": "e2e4 e7e5 ..."}, ...],
                                        "knodes": 1234, "depth": 36}, ...]}
`cp` and `mate` are from White's point of view. All targets here are converted to the
side-to-move point of view, matching the board encoder.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import chess
import numpy as np

from . import encoding as enc

# Lichess' own centipawn -> win-probability curve.
_LICHESS_K = 0.00368208
MAX_PVS = 5
PV_PLIES = 8   # plies of the deepest eval's best line kept as the line-of-play target


def cp_to_winprob(cp: float) -> float:
    return 1.0 / (1.0 + math.exp(-_LICHESS_K * cp))


def winprob_to_cp(wp: float, cap: int = 2000) -> int:
    wp = min(max(wp, 1e-6), 1 - 1e-6)
    return int(max(-cap, min(cap, math.log(wp / (1 - wp)) / _LICHESS_K)))


def pv_winprob_white(pv: dict) -> float:
    if "mate" in pv and pv["mate"] is not None:
        return 1.0 if pv["mate"] > 0 else 0.0
    return cp_to_winprob(pv["cp"])


@dataclass
class Example:
    tokens: np.ndarray            # uint8[68]
    legal: np.ndarray             # int16[n_legal] vocab indices
    best: int                     # vocab index of the deepest eval's first PV move
    wp: float                     # side-to-move win prob of the deepest eval
    mpv_moves: list[int] = field(default_factory=list)   # multi-PV first moves (deepest eval)
    mpv_wp: list[float] = field(default_factory=list)    # their side-to-move win probs
    depths: list[int] = field(default_factory=list)      # every stored eval depth, ascending
    depth_wp: list[float] = field(default_factory=list)  # best-line win prob at each depth
    knodes: int = 0
    fen: str = ""
    pv: list[int] = field(default_factory=list)          # best line, vocab ids in each mover's frame


def example_from_record(rec: dict) -> Example | None:
    """Returns None for records that cannot be used (no evals, illegal PV, terminal position)."""
    evals = rec.get("evals") or []
    if not evals:
        return None
    board = enc.board_from_fen(rec["fen"])
    if board.is_game_over(claim_draw=False):
        return None
    white_to_move = board.turn == chess.WHITE

    def stm(wp_white: float) -> float:
        return wp_white if white_to_move else 1.0 - wp_white

    ordered = sorted(evals, key=lambda e: (e.get("depth", 0), e.get("knodes", 0)))
    deepest = ordered[-1]
    if not deepest.get("pvs"):
        return None

    mpv_moves, mpv_wp = [], []
    for pv in deepest["pvs"][:MAX_PVS]:
        line = pv.get("line", "").split()
        if not line:
            continue
        try:
            # parse_uci validates legality and normalises king-takes-rook castling (e1h1 -> e1g1)
            mv = board.parse_uci(line[0])
        except ValueError:
            continue
        mpv_moves.append(enc.move_to_index(mv, board.turn))
        mpv_wp.append(stm(pv_winprob_white(pv)))
    if not mpv_moves:
        return None

    depths, depth_wp = [], []
    for e in ordered:
        if e.get("pvs"):
            depths.append(int(e.get("depth", 0)))
            depth_wp.append(stm(pv_winprob_white(e["pvs"][0])))

    pv, b = [], board.copy(stack=False)
    for u in deepest["pvs"][0].get("line", "").split()[:PV_PLIES]:
        try:
            mv = b.parse_uci(u)
        except ValueError:
            break
        pv.append(enc.move_to_index(mv, b.turn))
        b.push(mv)
    if not pv or pv[0] != mpv_moves[0]:
        pv = [mpv_moves[0]]

    legal = enc.legal_move_indices(board)
    assert set(mpv_moves) <= set(legal.tolist()), rec["fen"]
    return Example(
        tokens=enc.encode_board(board),
        legal=legal,
        best=mpv_moves[0],
        wp=mpv_wp[0],
        mpv_moves=mpv_moves,
        mpv_wp=mpv_wp,
        depths=depths,
        depth_wp=depth_wp,
        knodes=int(deepest.get("knodes", 0)),
        fen=enc.fen_key(board),
        pv=pv,
    )
