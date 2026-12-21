"""Dream loops (docs/IMAGINATION.md, step 5): the planner chooses where to dream next.

Loop 0 is the usual dream (DreamLearner.tree: 21 boards, L R = 8 line endings). Each further loop continues one line
ending, chosen by the planner, with DreamLearner.extend: 2 replies and our best move after each, 4 new boards and 2 new
endings. A line's outcome is the worst of its replies' outcomes (the opponent chooses), so continuing an ending can change
the outcome, `q`, of the candidate it belongs to. Planner A (chessr/planner.py) scores the candidates with these outcomes;
`Loop`, a small transformer over every board so far, adds corrections to the scores and to the choice of where to look.

Everything here has fixed shapes for K loops at most; a loop that was not run is masked. The same functions serve playing
(chessr/looplearn.py, act) and learning (its loss), so both compute the same numbers.

Board slots: 0 .. 20 the dream (root, L candidates, L R replies, L R best moves), then 4 per loop: 2 after a reply, 2 after
our best move. Ending slots: 0 .. 7 the dream's (boards 13 .. 20), then 2 per loop (that loop's boards after our move).
"""
from __future__ import annotations

import keras
import numpy as np
from keras import layers, ops

L, R, B0 = 4, 2, 21            # candidates, replies, boards of loop 0
E0 = L * R                     # line endings of loop 0


def layout(K: int):
    """Static facts about the board and ending slots for K loops."""
    nb, ne = B0 + 2 * R * K, E0 + R * K
    depth = np.r_[0, np.full(L, 1), np.full(L * R, 2), np.full(L * R, 3), np.tile(np.r_[np.full(R, 4), np.full(R, 5)], K)]
    loop = np.r_[np.zeros(B0, int), np.repeat(np.arange(1, K + 1), 2 * R)]          # in which loop a board appeared
    board_of = np.r_[B0 - E0 + np.arange(E0), [B0 + 2 * R * i + R + r for i in range(K) for r in range(R)]]   # ending -> board
    cand0 = np.r_[L, np.arange(L), np.repeat(np.arange(L), R), np.repeat(np.arange(L), R)]
    return {"nb": nb, "ne": ne, "depth": depth, "loop": loop, "board_of": board_of, "cand0": cand0,
            "end_loop": np.r_[np.zeros(E0, int), np.repeat(np.arange(1, K + 1), R)]}


@keras.saving.register_keras_serializable("chessr")
class Loop(layers.Layer):
    """Reads the candidates and every board so far; returns a correction to each candidate's score and to each board's
    claim to be continued next. Both start at zero."""

    def __init__(self, max_loops: int = 8, d_model: int = 256, n_heads: int = 8, n_blocks: int = 2, **kw):
        super().__init__(**kw)
        self.max_loops, self.d_model, self.n_heads, self.n_blocks = max_loops, d_model, n_heads, n_blocks
        d = d_model
        self.board = layers.Dense(d, name="board")
        self.facts = layers.Dense(d, name="facts")
        self.cand = layers.Dense(d, name="cand")
        self.ln1 = [layers.LayerNormalization(epsilon=1e-5, name=f"ln1_{i}") for i in range(n_blocks)]
        self.attn = [layers.MultiHeadAttention(n_heads, d // n_heads, name=f"attn_{i}") for i in range(n_blocks)]
        self.ln2 = [layers.LayerNormalization(epsilon=1e-5, name=f"ln2_{i}") for i in range(n_blocks)]
        self.ff1 = [layers.Dense(4 * d, activation="gelu", name=f"ff1_{i}") for i in range(n_blocks)]
        self.ff2 = [layers.Dense(d, name=f"ff2_{i}") for i in range(n_blocks)]
        self.ln_out = layers.LayerNormalization(epsilon=1e-5, name="ln_out")
        self.out_cand = layers.Dense(1, kernel_initializer="zeros", dtype="float32", name="out_cand")
        self.out_look = layers.Dense(1, kernel_initializer="zeros", dtype="float32", name="out_look")

    def build(self, _=None):
        d, init = self.d_model, keras.initializers.RandomNormal(stddev=0.02)
        self.board.build((None, None, d))
        self.facts.build((None, None, 7))
        self.cand.build((None, None, 4))
        for i in range(self.n_blocks):
            self.ln1[i].build((None, None, d))
            self.attn[i].build((None, None, d), (None, None, d))
            self.ln2[i].build((None, None, d))
            self.ff1[i].build((None, None, d))
            self.ff2[i].build((None, None, 4 * d))
        self.ln_out.build((None, None, d))
        self.out_cand.build((None, None, d))
        self.out_look.build((None, None, d))
        self.e_depth = self.add_weight(shape=(6, d), initializer=init, name="e_depth")
        self.e_cand = self.add_weight(shape=(L + 1, d), initializer=init, name="e_cand")
        self.e_loop = self.add_weight(shape=(self.max_loops + 1, d), initializer=init, name="e_loop")
        self.e_who = self.add_weight(shape=(L, d), initializer=init, name="e_who")
        self.prior = self.add_weight(shape=(), initializer="ones", name="prior")

    def call(self, pooled, facts, depth, cand, loop, exists, cands):
        """pooled (n, nb, d) each board as planner A reads it, averaged; facts (n, nb, 7); depth, loop (nb,) static;
        cand (n, nb) whose candidate (L: the root); exists (n, nb) bool; cands (n, L, 4).
        -> score corrections (n, L), claims (n, nb)."""
        t = self.compute_dtype
        e = (ops.take(ops.cast(self.e_depth, t), ops.convert_to_tensor(depth, "int32"), axis=0)
             + ops.take(ops.cast(self.e_loop, t), ops.convert_to_tensor(loop, "int32"), axis=0))[None]
        b = (self.board(ops.cast(pooled, t)) + self.facts(ops.cast(facts, t)) + e
             + ops.take(ops.cast(self.e_cand, t), ops.cast(cand, "int32"), axis=0))
        c = self.cand(ops.cast(cands, t)) + ops.cast(self.e_who, t)[None]
        h = ops.concatenate([c, b], 1)
        n = ops.shape(h)[0]
        keep = ops.concatenate([ops.ones((n, L), "bool"), exists], 1)
        mask = ops.logical_and(keep[:, None, :], ops.ones_like(keep)[:, :, None])
        for i in range(self.n_blocks):
            y = self.ln1[i](h)
            h = h + self.attn[i](y, y, attention_mask=mask)
            h = h + self.ff2[i](self.ff1[i](self.ln2[i](h)))
        h = self.ln_out(h)
        return 5.0 * self.out_cand(h[:, :L])[..., 0], self.out_look(h[:, L:])[..., 0]

    def get_config(self):
        return {**super().get_config(), "max_loops": self.max_loops, "d_model": self.d_model, "n_heads": self.n_heads,
                "n_blocks": self.n_blocks}


def make(jnp, K: int, rule: str = "min"):
    """Pure functions over the loop state for K loops at most. jnp: jax.numpy. rule: how a continued ending is worth its
    replies: "min" the worst of them (the opponent picks it), "likely" their mean weighted by the dream's chance of each."""
    S = layout(K)
    board_of = jnp.asarray(S["board_of"])

    def backup(out, parent, done, p=None):
        """Outcome of each ending, backed up: an ending that was continued is worth the worst of its replies.
        out (n, ne) its own outcome (inf: no such reply), parent (n, K) the ending each loop continued, done (n, K)."""
        row = jnp.arange(out.shape[0])
        b = out
        for i in reversed(range(K)):             # children always come after their parent
            c0, c1 = b[:, E0 + R * i], b[:, E0 + R * i + 1]
            kids = jnp.minimum(c0, c1)
            if rule == "likely" and p is not None:
                p0, p1 = p[:, E0 + R * i], p[:, E0 + R * i + 1]
                both = jnp.isfinite(c0) & jnp.isfinite(c1)
                mean = (p0 * jnp.where(both, c0, 0.0) + p1 * jnp.where(both, c1, 0.0)) / jnp.maximum(p0 + p1, 1e-9)
                kids = jnp.where(both, mean, kids)
            b = b.at[row, parent[:, i]].set(jnp.where(done[:, i], kids, b[row, parent[:, i]]))
        return b

    def q_of(b, x):
        """Each candidate's outcome from the backed-up endings; x: the dream's value, over, q, ok (loop 0)."""
        n = b.shape[0]
        end = b[:, :E0].reshape(n, L, R).min(-1)
        over1, after1 = x["over"][:, 1:1 + L], x["value"][:, 1:1 + L]
        return jnp.where(x["ok"], jnp.where(over1, after1, end), 0.0)

    def state(x, new, ends, parent, done, i):
        """Everything as it stands before loop i (0 .. K): boards that exist, ending outcomes backed up, which endings may
        be continued. x: the dream (loop 0); new: per loop board (n, 4K) value, there, over, cand and pooled (n, 4K, d);
        ends: out, alive (n, ne), cand (n, ne)."""
        n = x["value"].shape[0]
        run = done & (jnp.arange(K)[None] < i)                                       # loops already run
        ran_board = jnp.concatenate([jnp.ones((n, B0), bool), jnp.repeat(run, 2 * R, 1)], 1)
        ran_end = jnp.concatenate([jnp.ones((n, E0), bool), jnp.repeat(run, R, 1)], 1)
        b = backup(jnp.where(ran_end, ends["out"], jnp.inf), parent, run, ends.get("p"))
        used = jnp.zeros((n, S["ne"]), bool)
        for j in range(K):
            used = used | ((jnp.arange(S["ne"])[None] == parent[:, j:j + 1]) & run[:, j:j + 1])
        value = jnp.concatenate([x["value"], new["value"]], 1).astype(jnp.float32)
        there = (jnp.concatenate([x["there"], new["there"]], 1) & ran_board).astype(jnp.float32)
        over = jnp.concatenate([x["over"], new["over"]], 1).astype(jnp.float32)
        is_end = jnp.zeros((n, S["nb"])).at[:, board_of].set(1.0)
        end_b = jnp.zeros((n, S["nb"])).at[:, board_of].set(jnp.where(jnp.isfinite(b), b, 0.0))
        open_ = ends["alive"] & ran_end & ~used
        open_b = jnp.zeros((n, S["nb"])).at[:, board_of].set(open_.astype(jnp.float32))
        facts = jnp.stack([value * there, (value - value[:, :1]) * there, over * there, 1.0 - there, end_b * is_end,
                           open_b, is_end * (1.0 - open_b)], -1)
        return {"q": q_of(b, x), "b": b, "open": open_, "ends": ran_end & ~used, "exists": ran_board, "facts": facts,
                "cand": jnp.concatenate([jnp.broadcast_to(jnp.asarray(S["cand0"]), (n, B0)), new["cand"]], 1)}

    def claims(st, p_cand, look, ends, prior_w):
        """Logits over the endings for the next loop: the habit (continue the ending that decides the score of the
        candidate it likes, weighted by how much it likes it) plus the learned claim. -inf where an ending cannot be continued."""
        c = ends["cand"]
        mine = jnp.where(st["ends"], st["b"], jnp.inf)                                   # endings not continued (yet)
        worst = jnp.stack([jnp.where(c == k, mine, jnp.inf).min(-1) for k in range(L)], 1)   # (n, L)
        decides = st["open"] & (st["b"] <= jnp.take_along_axis(worst, c, 1))
        habit = 4.0 * jnp.take_along_axis(p_cand, c, 1) * decides
        return jnp.where(st["open"], prior_w * habit + look[:, board_of], -jnp.inf)

    return S, backup, q_of, state, claims


def cand_facts(jnp, x, q, base_score):
    """What the loop module knows about each candidate: log policy, outcome now, outcome in loop 0, planner A's score."""
    lp = jnp.where(x["ok"], x["logp"], 0.0)
    return jnp.stack([lp / 3, q, jnp.where(x["ok"], x["q"], 0.0), jnp.where(x["ok"], base_score, 0.0) / 10], -1)
