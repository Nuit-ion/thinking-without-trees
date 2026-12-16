"""Look-ahead inside the model's own pictures (docs/IMAGINATION.md, step 2).

The same small look-ahead as chessr/lookahead.py, but after the first candidate moves no chess rules are used:
the trained module pictures each next board, the model's own readout says which replies are possible there and
whether the game is over, and the frozen judge evaluates the picture. Known from outside: the real board on the
table with its legal moves (as for one look), and the boards already seen in this game.
"""
from __future__ import annotations

import json
from pathlib import Path

import chess
import numpy as np

from . import encoding as enc
from .lookahead import _log_policy

BUCKETS = (1, 16, 64, 256, 512)


def build_check(d: int = 256):
    """State -> logit that the side to move is in check. Tells checkmate from stalemate when nothing can move."""
    import keras
    from keras import layers
    z = keras.Input((68, d), name="z")
    h = layers.Dense(128, activation="gelu", name="hidden")(layers.LayerNormalization(epsilon=1e-5, name="ln")(z))
    return keras.Model(z, layers.GlobalMaxPooling1D(name="any")(layers.Dense(1, name="out")(h)), name="check")


class Dreamer:
    def __init__(self, base, run, check: bool = True):
        from .imagine import build_read, build_step, split
        from .rl import load_for_rl
        run = Path(run)
        cfg = json.loads((run / "config.json").read_text())
        self.encode, self.judge = split(load_for_rl(base), cfg["cut"])
        d = self.encode.output.shape[-1]
        self.step, self.read = build_step(d, 8, cfg["blocks"]), build_read(d)
        self.step.load_weights(run / "step.weights.h5")
        self.read.load_weights(run / "read.weights.h5")
        self.check = None
        if check:
            self.check = build_check(d)
            self.check.load_weights(run / "check.weights.h5")

    def _run(self, net, *xs):
        """Any number of rows, in a few fixed batch sizes."""
        import jax
        out, n, i = [], len(xs[0]), 0
        while i < n:
            part = [np.asarray(x[i:i + BUCKETS[-1]]) for x in xs]
            m = len(part[0])
            size = next(b for b in BUCKETS if b >= m)
            part = [np.concatenate([p, np.repeat(p[-1:], size - m, 0)]) if size > m else p for p in part]
            r = net.predict_on_batch(part if len(part) > 1 else part[0])
            out.append(jax.tree.map(lambda x: np.asarray(x)[:m], r))
            i += m
        return jax.tree.map(lambda *x: np.concatenate(x), *out)

    def _wp(self, value):
        v = value.astype(np.float64)
        v = np.exp(v - v.max(-1, keepdims=True))
        n = v.shape[-1]
        return (v / v.sum(-1, keepdims=True)) @ ((np.arange(n) + 0.5) / n)

    def look(self, boards):
        """The real board: inner state, policy logits, win probability."""
        z = self._run(self.encode, np.stack([enc.encode_board(b, b.is_repetition(2)) for b in boards]).astype(np.int32))
        legal = np.zeros((len(boards), enc.N_MOVES), np.float32)
        for i, b in enumerate(boards):
            legal[i, enc.legal_move_indices(b)] = 1.0
        r = self._run(self.judge, z, legal)
        return z, r["policy"], self._wp(r["value"])

    def picture(self, z, moves):
        """Picture the boards after the moves: state, policy logits and win probability as the model judges them,
        possible replies (bool) and the pictured board (n, 67: squares, castling, en passant, side)."""
        z = self._run(self.step, z, np.asarray(moves, np.int32))
        s = self._run(self.read, z)
        legal = s["legal"] > 0
        r = self._run(self.judge, z, legal.astype(np.float32))
        wp, stuck = self._wp(r["value"]), ~legal.any(-1)
        if stuck.any() and self.check is not None:          # nobody can move: lost if in check, else a draw
            wp[stuck] = np.where(self._run(self.check, z[stuck])[:, 0] > 0, 0.0, 0.5)
        seen = np.concatenate([s["board"].argmax(-1)] + [s[k].argmax(-1)[:, None] for k in ("castling", "ep", "side")], 1)
        return z, r["policy"], wp, legal, seen.astype(np.uint8)


def remembered(b: chess.Board) -> dict[bytes, int]:
    """How often each board that could still come back was on the table in this game."""
    c, out = b.copy(), {}
    while True:
        t = enc.encode_board(c)
        k = t[[*range(66), 67]].tobytes()
        out[k] = out.get(k, 0) + 1
        if not c.move_stack or c.halfmove_clock == 0:
            return out
        c.pop()


def dream(m: Dreamer, boards: list[chess.Board], lines: int = 3, replies: int = 1, plies: int = 2) -> dict:
    """As lookahead.imagine, from the model's own pictures."""
    n = len(boards)
    moves, logp = np.full((n, lines), -1, np.int32), np.full((n, lines), -np.inf)
    value = np.full((n, lines, replies, plies), np.nan)
    z, logits, _ = m.look(boards)
    memory = [remembered(b) for b in boards]
    live, parent, mv = [], [], []                              # (root, line, reply or None), row of z, move
    for i, b in enumerate(boards):
        ids, lp = _log_policy(logits[i], b)
        for j in range(min(lines, len(ids))):
            moves[i, j], logp[i, j] = ids[j], lp[j]
            live.append((i, j, None))
            parent.append(i)
            mv.append(ids[j])
    for p in range(plies):
        if not live:
            break
        z, logits, wp, legal, seen = m.picture(z[parent], mv)
        nxt, parent, mv = [], [], []
        for row, (i, j, r) in enumerate(live):
            over = not legal[row].any()
            v = wp[row]
            if memory[i].get(seen[row].tobytes(), 0) >= 2:     # here for the third time: a draw
                over, v = True, 0.5
            mine = v if p % 2 else 1 - v
            value[i, j, slice(None) if r is None else r, slice(p, None) if over else p] = mine
            if over or p == plies - 1:
                continue
            lg = np.where(legal[row], logits[row], -np.inf)
            for q, k in enumerate(np.argsort(-lg, kind="stable")[:min(replies, int(legal[row].sum())) if r is None else 1]):
                nxt.append((i, j, q if r is None else r))
                parent.append(row)
                mv.append(k)
        live = nxt
    return {"moves": moves, "logp": logp, "value": value}
