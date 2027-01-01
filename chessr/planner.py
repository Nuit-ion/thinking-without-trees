"""A planner that reads its dreams (docs/IMAGINATION.md, step 3b).

The dream (DreamLearner.tree) shows 1 + L + 2 L R boards as the judge sees them. Plan summarises each board in a few
tokens, adds what is known about it (whose candidate, which reply, how deep, the win chance there) and lets a small
transformer correct the rule's score of every candidate:

    score = a * log policy + b * worst outcome / trust + correction          a = b = 1 and correction = 0 at the start

With `notes` > 0 it also has a scratchpad: tokens it reads and writes along with everything else. The caller either
starts each move with blank ones or hands back those of the previous move.

Step 6: a dream with several answers of ours to every reply (`answers` > 1) has 1 + L + L R + L R A boards. The planner
then also sees which answer a board shows, how likely the dream found the move that led there, how far the board is
from deciding its candidate's outcome and how much the two judges disagree about it. `widen` hands a trained planner's
weights to one that reads such a dream.

A dream that thinks on by chessr/wider.py may know more candidates than it has lines. The planner reads the same boards as ever, and
corrects the score of a further candidate by what it gives the others on average.
"""
from __future__ import annotations

import keras
import numpy as np
from keras import layers, ops

from .model import TransformerBlock


@keras.saving.register_keras_serializable("chessr")
class Plan(layers.Layer):
    def __init__(self, notes: int = 0, lines: int = 4, replies: int = 2, d_model: int = 256, n_heads: int = 8, n_blocks: int = 4,
                 n_read: int = 4, trust: float = 0.02, answers: int = 1, **kw):
        super().__init__(**kw)
        self.notes, self.lines, self.replies, self.d_model, self.n_read, self.trust = notes, lines, replies, d_model, n_read, trust
        self.n_heads, self.n_blocks, self.answers = n_heads, n_blocks, answers
        L, R, A = lines, replies, answers
        c, r = np.repeat(np.arange(L), R), np.tile(np.arange(R), L)
        self.where = np.stack([np.r_[0, np.full(L, 1), np.full(L * R, 2), np.full(L * R * A, 3)],       # how deep
                               np.r_[L, np.arange(L), c, np.repeat(c, A)],                              # whose candidate
                               np.r_[R, np.full(L, R), r, np.repeat(r, A)],                             # which reply
                               np.r_[np.full(1 + L + L * R, A), np.tile(np.arange(A), L * R)]][:3 + (A > 1)])   # which answer of ours
        self.ln_board = layers.LayerNormalization(epsilon=1e-5, name="ln_board")
        self.look = layers.Dense(n_read, use_bias=False, name="look")                                    # attention over 68 slots
        self.tell = layers.Dense(d_model, name="tell")
        self.facts, self.cand = layers.Dense(d_model, name="facts"), layers.Dense(d_model, name="cand")
        self.blocks = [TransformerBlock(d_model, n_heads, name=f"b{i}") for i in range(n_blocks)]
        self.ln_out = layers.LayerNormalization(epsilon=1e-5, name="ln_out")
        self.out = layers.Dense(1, kernel_initializer="zeros", dtype="float32", name="out")
        if A > 1:
            self.more = layers.Dense(d_model, use_bias=False, kernel_initializer="zeros", name="more")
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
        if self.answers > 1:
            self.e_where.append(self.add_weight(shape=(self.answers + 1, d), initializer="zeros", name="e_where3"))
            self.more.build((None, None, 3))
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
        (n, B) 0 where the dream has no such board, over (n, B), logp, q, ok (n, L), with several answers also line
        (n, B, 3). notes (n, N, d), or None for blank ones. -> scores (n, L), notes; whole=True adds the mean of its last
        state (n, d), for a critic. logp, q and ok may be about more candidates than L; then so are the scores."""
        t = self.compute_dtype
        n, B, d = ops.shape(x["value"])[0], self.where.shape[1], self.d_model
        s = ops.cast(x["seen"], t) if "seen" in x else self.read(x["feat"])
        there = ops.cast(x["there"], "float32")
        facts = ops.stack([x["value"] * there, (x["value"] - x["value"][:, :1]) * there, ops.cast(x["over"], "float32") * there, 1 - there], -1)
        e = sum(ops.take(ops.cast(w, t), ops.convert_to_tensor(i, "int32"), axis=0) for w, i in zip(self.e_where, self.where))
        if self.answers > 1:
            e = e + self.more(ops.cast(x["line"], t))
        s = s * ops.cast(there, t)[..., None, None] + (self.facts(ops.cast(facts, t)) + e)[:, :, None]
        L, K = self.lines, ops.shape(x["logp"])[1]
        ok = ops.cast(x["ok"][:, :L], "float32")
        lp, q = ops.where(x["ok"], x["logp"], 0.0), ops.where(x["ok"], x["q"], 0.0)
        c = self.cand(ops.cast(ops.stack([lp[:, :L] / 3, q[:, :L], 1 - ok], -1), t)) + ops.cast(self.e_cand, t)
        seq = [c, ops.reshape(s, (n, B * self.n_read, d))]
        if self.notes:
            if notes is None:
                notes = ops.broadcast_to(self.blank[None], (n, self.notes, d))
            seq.append(ops.cast(notes, t))
        h = ops.concatenate(seq, 1)
        for b in self.blocks:
            h = b(h)
        h = self.ln_out(h)
        extra = 5.0 * self.out(h[:, :L])[..., 0]
        if K > L:
            usual = ops.sum(extra * ok, 1, keepdims=True) / ops.maximum(ops.sum(ok, 1, keepdims=True), 1.0)
            extra = ops.concatenate([extra, ops.repeat(usual, K - L, 1)], 1)
        a = ops.exp(20.0 * ops.cast(self.scale, "float32"))                    # moves fast enough to matter
        score = ops.where(x["ok"], a[0] * lp + a[1] * q / self.trust + extra, -1e9)
        if self.notes:
            both = ops.concatenate([h[:, -self.notes:], ops.cast(notes, t)], -1)
            g = ops.cast(ops.sigmoid(self.gate(both)), "float32")
            notes = g * ops.cast(notes, "float32") + (1 - g) * ops.cast(ops.tanh(self.write(both)), "float32")
        return (score, notes, ops.cast(ops.mean(h, axis=1), "float32")) if whole else (score, notes)

    def get_config(self):
        return {**super().get_config(), "notes": self.notes, "lines": self.lines, "replies": self.replies, "d_model": self.d_model,
                "n_heads": self.n_heads, "n_blocks": self.n_blocks, "n_read": self.n_read, "trust": self.trust, "answers": self.answers}


def plain(net: Plan, trust: float) -> list:
    """Weights for a freshly built planner that corrects nothing: it takes the move whose worst outcome + trust * log policy is highest, as the dream's own rule does."""
    assert not np.any(net.out.kernel) and not np.any(net.out.bias) and trust > 0
    return [np.float32([np.log(trust / net.trust) / 20, 0]) if v is net.scale else np.asarray(v) for v in net.trainable_variables]


def widen(weights: list, old: Plan, new: Plan) -> list:
    """weights: a trained planner's, in the order of old.trainable_variables (`old` and `new` are built, same notes). The
    same for `new`, which reads a wider dream: a further reply is introduced as the last one the old planner knew, and
    what only the new one has keeps its start (zeros: at first it makes no difference)."""
    was = {id(v): np.asarray(w) for v, w in zip(old.trainable_variables, weights)}
    assert len(was) == len(weights) == len(old.trainable_variables) and old.lines == new.lines and old.notes == new.notes
    now = {id(v): np.asarray(v.value) for v in new.trainable_variables}
    pairs = [(old.e_slot, new.e_slot), (old.e_read, new.e_read), (old.e_cand, new.e_cand), (old.scale, new.scale), *zip(old.e_where[:2], new.e_where[:2])]
    for name in ("ln_board", "look", "tell", "facts", "cand", "blocks", "ln_out", "out") + (("write", "gate") if old.notes else ()):
        a, b = getattr(old, name), getattr(new, name)
        for x, y in zip(a, b) if name == "blocks" else [(a, b)]:
            assert len(x.trainable_variables) == len(y.trainable_variables)
            pairs += list(zip(x.trainable_variables, y.trainable_variables))
    if old.notes:
        pairs.append((old.blank, new.blank))
    for a, b in pairs:
        assert a.shape == b.shape
        now[id(b)] = was.pop(id(a))
    reply = was.pop(id(old.e_where[2]))                                    # one row per reply, then "no reply"
    now[id(new.e_where[2])] = np.concatenate([reply[:-1], np.repeat(reply[-2:-1], new.replies - old.replies, 0), reply[-1:]])
    assert not was
    return [now[id(v)] for v in new.trainable_variables]
