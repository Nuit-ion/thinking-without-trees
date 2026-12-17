"""A planner that reads its dreams (docs/IMAGINATION.md, step 3b).

The dream (DreamLearner.tree) shows 1 + L + 2 L R boards as the judge sees them. Plan summarises each board in a few
tokens, adds what is known about it (whose candidate, which reply, how deep, the win chance there) and lets a small
transformer correct the rule's score of every candidate:

    score = a * log policy + b * worst outcome / trust + correction          a = b = 1 and correction = 0 at the start

With `notes` > 0 it also has a scratchpad: tokens it reads and writes along with everything else. The caller either
starts each move with blank ones or hands back those of the previous move.
"""
from __future__ import annotations

import keras
import numpy as np
from keras import layers, ops

from .model import TransformerBlock


@keras.saving.register_keras_serializable("chessr")
class Plan(layers.Layer):
    def __init__(self, notes: int = 0, lines: int = 4, replies: int = 2, d_model: int = 256, n_heads: int = 8, n_blocks: int = 4,
                 n_read: int = 4, trust: float = 0.02, **kw):
        super().__init__(**kw)
        self.notes, self.lines, self.replies, self.d_model, self.n_read, self.trust = notes, lines, replies, d_model, n_read, trust
        self.n_heads, self.n_blocks = n_heads, n_blocks
        L, R = lines, replies
        c = np.repeat(np.arange(L), R)
        self.where = np.stack([np.r_[0, np.full(L, 1), np.full(L * R, 2), np.full(L * R, 3)],           # how deep
                               np.r_[L, np.arange(L), c, c],                                            # whose candidate
                               np.r_[R, np.full(L, R), np.tile(np.arange(R), 2 * L)]])                  # which reply
        self.ln_board = layers.LayerNormalization(epsilon=1e-5, name="ln_board")
        self.look = layers.Dense(n_read, use_bias=False, name="look")                                    # attention over 68 slots
        self.tell = layers.Dense(d_model, name="tell")
        self.facts, self.cand = layers.Dense(d_model, name="facts"), layers.Dense(d_model, name="cand")
        self.blocks = [TransformerBlock(d_model, n_heads, name=f"b{i}") for i in range(n_blocks)]
        self.ln_out = layers.LayerNormalization(epsilon=1e-5, name="ln_out")
        self.out = layers.Dense(1, kernel_initializer="zeros", dtype="float32", name="out")
        if notes:
            self.write, self.gate = layers.Dense(d_model, name="write"), layers.Dense(d_model, bias_initializer="ones", name="gate")

    def build(self, _=None):
        d, init = self.d_model, keras.initializers.RandomNormal(stddev=0.02)
        self.ln_board.build((None, None, 68, d))
        self.look.build((None, None, 68, d))
        self.tell.build((None, None, self.n_read, d))
        self.facts.build((None, None, 4))
        self.cand.build((None, None, 3))
        for b in self.blocks:
            b.build((None, None, d))
        self.ln_out.build((None, None, d))
        self.out.build((None, None, d))
        self.e_slot = self.add_weight(shape=(68, self.n_read), initializer="zeros", name="e_slot")
        self.e_read = self.add_weight(shape=(self.n_read, d), initializer=init, name="e_read")
        self.e_where = [self.add_weight(shape=(n, d), initializer=init, name=f"e_where{i}")
                        for i, n in enumerate((4, self.lines + 1, self.replies + 1))]
        self.e_cand = self.add_weight(shape=(self.lines, d), initializer=init, name="e_cand")
        self.scale = self.add_weight(shape=(2,), initializer="zeros", name="scale")
        if self.notes:
            self.blank = self.add_weight(shape=(self.notes, d), initializer=init, name="blank")
            for l in (self.write, self.gate):
                l.build((None, None, 2 * d))

    READING = ("ln_board", "look", "tell", "e_slot", "e_read")                                           # used by read only

    def read(self, feat):
        """Boards as the judge sees them (n, B, 68, d) -> a few tokens each (n, B, n_read, d)."""
        t = self.compute_dtype
        f = self.ln_board(ops.cast(feat, t))
        w = ops.softmax(ops.cast(self.look(f), "float32") + ops.cast(self.e_slot, "float32"), axis=2)
        return self.tell(ops.einsum("nbsr,nbsd->nbrd", ops.cast(w, t), f)) + ops.cast(self.e_read, t)

    def call(self, x, notes=None, whole=False):
        """x: feat (n, B, 68, d) or, already read, seen (n, B, n_read, d); value (n, B) win chance for the player, there
        (n, B) 0 where the dream has no such board, over (n, B), logp, q, ok (n, L). notes (n, N, d), or None for blank
        ones. -> scores (n, L), notes; whole=True adds the mean of its last state (n, d), for a critic."""
        t = self.compute_dtype
        n, B, d = ops.shape(x["value"])[0], self.where.shape[1], self.d_model
        s = ops.cast(x["seen"], t) if "seen" in x else self.read(x["feat"])
        there = ops.cast(x["there"], "float32")
        facts = ops.stack([x["value"] * there, (x["value"] - x["value"][:, :1]) * there, ops.cast(x["over"], "float32") * there, 1 - there], -1)
        e = sum(ops.take(ops.cast(w, t), ops.convert_to_tensor(i, "int32"), axis=0) for w, i in zip(self.e_where, self.where))
        s = s * ops.cast(there, t)[..., None, None] + (self.facts(ops.cast(facts, t)) + e)[:, :, None]
        ok = ops.cast(x["ok"], "float32")
        lp, q = ops.where(x["ok"], x["logp"], 0.0), ops.where(x["ok"], x["q"], 0.0)
        c = self.cand(ops.cast(ops.stack([lp / 3, q, 1 - ok], -1), t)) + ops.cast(self.e_cand, t)
        seq = [c, ops.reshape(s, (n, B * self.n_read, d))]
        if self.notes:
            if notes is None:
                notes = ops.broadcast_to(self.blank[None], (n, self.notes, d))
            seq.append(ops.cast(notes, t))
        h = ops.concatenate(seq, 1)
        for b in self.blocks:
            h = b(h)
        h = self.ln_out(h)
        extra = 5.0 * self.out(h[:, :self.lines])[..., 0]
        a = ops.exp(20.0 * ops.cast(self.scale, "float32"))                    # moves fast enough to matter
        score = ops.where(x["ok"], a[0] * lp + a[1] * q / self.trust + extra, -1e9)
        if self.notes:
            both = ops.concatenate([h[:, -self.notes:], ops.cast(notes, t)], -1)
            g = ops.cast(ops.sigmoid(self.gate(both)), "float32")
            notes = g * ops.cast(notes, "float32") + (1 - g) * ops.cast(ops.tanh(self.write(both)), "float32")
        return (score, notes, ops.cast(ops.mean(h, axis=1), "float32")) if whole else (score, notes)

    def get_config(self):
        return {**super().get_config(), "notes": self.notes, "lines": self.lines, "replies": self.replies, "d_model": self.d_model,
                "n_heads": self.n_heads, "n_blocks": self.n_blocks, "n_read": self.n_read, "trust": self.trust}
