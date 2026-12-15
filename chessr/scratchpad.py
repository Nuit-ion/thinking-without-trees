"""Probe 4: a Thinker that writes its line into a scratchpad and reads it back.

    tokens -> BoardEmbedding -> prelude -> e                     (68 board tokens)
    pad    = P slots, slot p = slot_emb[p] (+ the move written at ply p)
    s_i    = s_{i-1} + delta(core([LN(s_{i-1}); e ++ LN(pad)]))  (residual core, 68 + P tokens)
    every loops_per_ply loops, ply p = i / loops_per_ply - 1 is read from the board tokens
    (PlyHead) and written into pad slot p as softmax(logits) @ move_table
    heads(s_k[:, :68]) -> policy, value

Each written move is input to every later loop, so a later loop sees a new note the earlier
ones did not have, and freezing the state no longer leaves the notes unchanged. Training grades
ply p against move p of Stockfish's line ("pv" output, weight pv_weight; 0 gives the control,
whose scratchpad is written but unsupervised), and the policy at each readout against the
database's best move, as in probe 3's control. Writes are soft (a probability-weighted move
embedding), so the final loss also reaches the ply heads; they are never fed the true line.

Odd plies are the opponent's moves, in the opponent's frame, so their head mirrors the squares
(as LineHead does). Only ply 0 is masked to legal moves: later positions are imagined.

Board tracking (probe 5, model config "board_track"): the loops between writes are graded on
the imagined position. With loops_per_ply = 2, loop 1 should hold the real board, loop 3 the
board after the model's own ply 0, loop 5 after its ply 1, and so on: one loop to apply the
move just written, one to choose the next. A per-square readout (BoardHead, 13 classes) reads
the 64 square tokens at those loops. Its targets come from chessr.rules, which plays the
model's own written moves (argmax, no gradient) from the real position; a board is graded
only while every move before it is plausible. The per-example loss is the model's "board"
output; "board_acc" gives, per graded board, 1 if all 64 squares are right, else 0 (-1: not
graded).
"""
from __future__ import annotations

import math

import keras
from keras import layers, ops

from . import encoding as enc
from .model import BoardEmbedding, PolicyHead, TransformerBlock, ValueHead
from .rules import apply_line
from .thinker import THINKER_CFG, RecurrentCore

_PKG = "chessr"


@keras.saving.register_keras_serializable(_PKG)
class PlyHead(layers.Layer):
    """Move logits for ply p (a python int or a traced scalar) from the 64 square tokens."""

    def __init__(self, d_policy: int, n_plies: int, **kw):
        super().__init__(**kw)
        self.d_policy, self.n_plies = d_policy, n_plies
        self.ln = layers.LayerNormalization(epsilon=1e-5)
        self.q = layers.Dense(d_policy)
        self.k = layers.Dense(d_policy)
        self.promo = layers.Dense(4)
        self.ft_index = ops.convert_to_tensor(enc.MOVE_FROM * 64 + enc.MOVE_TO, dtype="int32")
        self.promo_index = ops.convert_to_tensor(enc.MOVE_PROMO_SLOT, dtype="int32")
        self.mirror = ops.convert_to_tensor([sq ^ 56 for sq in range(64)], dtype="int32")

    def build(self, squares_shape, legal_shape=None):
        d = squares_shape[-1]
        self.ply_emb = self.add_weight(shape=(self.n_plies, d), initializer="random_normal", name="ply_emb")
        for layer in (self.ln, self.q, self.k, self.promo):
            layer.build(squares_shape)

    def call(self, squares, legal, p=0):
        x = self.ln(squares)
        odd = ops.cast(ops.mod(p, 2), x.dtype)
        x = x * (1 - odd) + ops.take(x, self.mirror, axis=1) * odd
        x = x + ops.cast(ops.take(self.ply_emb, p, axis=0), x.dtype)
        q, k = self.q(x), self.k(x)
        ft = ops.einsum("bfd,btd->bft", q, k) / math.sqrt(self.d_policy)
        ft = ops.reshape(ops.cast(ft, "float32"), (-1, 64 * 64))
        logits = ops.take(ft, self.ft_index, axis=1)
        promo = ops.reshape(ops.cast(self.promo(x), "float32"), (-1, 64 * 4))
        promo = ops.concatenate([promo, ops.zeros_like(promo[:, :1])], axis=1)
        logits = logits + ops.take(promo, self.promo_index, axis=1)
        # ply 0 is the real position: illegal moves are known and masked
        masked = ops.logical_and(ops.equal(p, 0), legal <= 0)
        return ops.where(masked, ops.full_like(logits, -1e9), logits)

    def get_config(self):
        return {**super().get_config(), "d_policy": self.d_policy, "n_plies": self.n_plies}


@keras.saving.register_keras_serializable(_PKG)
class ScratchCore(RecurrentCore):
    """Residual recurrent core over the board tokens plus a P-slot scratchpad.

    call(e, legal)      -> states (B, R, 68, d) at each readout, line logits (B, P, N_MOVES)
                           (training pass: a static unroll to max(readouts), all loops with gradient)
    call(e, legal, k)   -> state (B, 68, d) after k loops, line logits (B, P, N_MOVES)
                           (plies not yet written after k loops have zero logits)
    """

    def __init__(self, d_model: int, n_heads: int, n_core: int = 1, ffn_mult: int = 4, dropout: float = 0.0,
                 init_noise: float = 1.0, readouts: list[int] | None = None, n_plies: int = 8,
                 loops_per_ply: int = 2, d_policy: int = 128, board_track: bool = False, **kw):
        for key in ("max_backprop", "distill", "residual"):
            kw.pop(key, None)
        super().__init__(d_model, n_heads, n_core, ffn_mult, dropout, max_backprop=0, init_noise=init_noise,
                         distill=False, residual=True, readouts=readouts, **kw)
        self.n_plies, self.loops_per_ply, self.d_policy = n_plies, loops_per_ply, d_policy
        self.board_track = board_track
        self.ply_head = PlyHead(d_policy, n_plies, name="ply_head")
        self.pad_ln = layers.LayerNormalization(epsilon=1e-5, name="pad_ln")

    def build(self, e_shape, legal_shape=None, k_shape=None):
        d = self.d_model
        full = (e_shape[0], None, d)
        self.adapter.build(full[:-1] + (2 * d,))
        for b in self.blocks:
            b.build(full)
        self.state_ln.build(full)
        self.delta.build(full)
        self.pad_ln.build(full)
        self.ply_head.build((e_shape[0], 64, d))
        self.slot_emb = self.add_weight(shape=(self.n_plies, d), initializer="random_normal", name="slot_emb")
        self.move_table = self.add_weight(shape=(enc.N_MOVES, d), initializer="random_normal", name="move_table")

    # ------------------------------------------------------------------ pieces
    def start(self, e, training):
        b = ops.shape(e)[0]
        pad = ops.broadcast_to(ops.cast(self.slot_emb, e.dtype)[None], (b, self.n_plies, self.d_model))
        full = ops.concatenate([e, pad], axis=1)
        return self.start_state(full, training), pad

    def loop(self, s, e, pad, training):
        """One core step with the current notes as part of the input."""
        e_full = ops.concatenate([e, ops.cast(self.pad_ln(pad), e.dtype)], axis=1)
        return self.step(s, e_full, training=training)

    def write(self, s, p, legal):
        """Ply p's logits from the board part of the state, and the note to add to slot p."""
        logits = self.ply_head(s[:, :64], legal, p=p)
        note = ops.matmul(ops.softmax(logits, axis=-1), ops.cast(self.move_table, "float32"))
        return logits, note

    def board_loops(self) -> list[int]:
        """Loops whose square tokens are graded on a board: loop 1 (the real position), then
        the loop after each write (the position after that ply), up to the last loop."""
        return board_loops(self.readouts[-1], self.loops_per_ply, self.n_plies) if self.board_track else []

    # ------------------------------------------------------------------ passes
    def run_readouts(self, e, legal, training=None):
        L, P = self.loops_per_ply, self.n_plies
        s, pad = self.start(e, training)
        states, line, boards = [], [None] * P, []
        board_at = set(self.board_loops())
        for i in range(1, self.readouts[-1] + 1):
            s = self.loop(s, e, pad, training)
            p = i // L - 1
            if i % L == 0 and p < P:
                logits, note = self.write(s, p, legal)
                line[p] = logits
                pad = pad + ops.cast(ops.one_hot(p, P), pad.dtype)[None, :, None] * ops.cast(note, pad.dtype)[:, None, :]
            if i in self.readouts:
                states.append(s[:, :enc.N_TOKENS])
            if i in board_at:
                boards.append(s[:, :64])
        zeros = ops.zeros((ops.shape(e)[0], enc.N_MOVES), "float32")
        line = [zeros if x is None else x for x in line]   # plies past the last loop are never written
        out = (ops.stack(states, axis=1), ops.stack(line, axis=1))
        return out + (ops.stack(boards, axis=1),) if boards else out

    def run_k(self, e, legal, k, training=None):
        L, P = self.loops_per_ply, self.n_plies
        s, pad = self.start(e, training)
        line = ops.zeros((ops.shape(e)[0], P, enc.N_MOVES), "float32")

        def body(i, carry):
            s, pad, line = carry
            n = i + 1                                           # 1-based loop number
            s = ops.cast(self.loop(s, e, pad, training), s.dtype)
            p = n // L - 1
            on = ops.cast(ops.logical_and(ops.equal(n % L, 0), ops.logical_and(p >= 0, p < P)), "float32")
            pc = ops.clip(p, 0, P - 1)
            logits, note = self.write(s, pc, legal)
            slot = ops.one_hot(pc, P) * on                      # (P,), all zero when not writing
            pad = pad + ops.cast(slot[None, :, None] * note[:, None, :], pad.dtype)
            line = line + slot[None, :, None] * logits[:, None, :]
            return s, pad, line

        s, pad, line = ops.fori_loop(0, k, body, (s, pad, line))
        return s[:, :enc.N_TOKENS], line

    def call(self, e, legal, k=None, training=None):
        if k is None:
            return self.run_readouts(e, legal, training)
        k = ops.cast(ops.reshape(k, (-1,))[0], "int32")
        return self.run_k(e, legal, k, training)

    def compute_output_spec(self, e, legal, k=None, training=None):
        b, d = e.shape[0], e.shape[-1]
        line = keras.KerasTensor((b, self.n_plies, enc.N_MOVES), dtype="float32")
        if k is None:
            states = keras.KerasTensor((b, len(self.readouts), enc.N_TOKENS, d), dtype=e.dtype)
            if self.board_track:
                return states, line, keras.KerasTensor((b, len(self.board_loops()), 64, d), dtype=e.dtype)
            return states, line
        return keras.KerasTensor((b, enc.N_TOKENS, d), dtype=e.dtype), line

    def get_config(self):
        cfg = super().get_config()
        return {**cfg, "n_plies": self.n_plies, "loops_per_ply": self.loops_per_ply, "d_policy": self.d_policy,
                "board_track": self.board_track}


def board_loops(n_loops: int, loops_per_ply: int, n_plies: int) -> list[int]:
    n = 1 + min(n_plies, (n_loops - 1) // loops_per_ply)
    return [1 + loops_per_ply * j for j in range(n)]


@keras.saving.register_keras_serializable(_PKG)
class BoardHead(layers.Layer):
    """Square tokens (B, J, 64, d) -> logits (B, J, 64, 13) over empty / own / opponent pieces."""

    def __init__(self, **kw):
        super().__init__(**kw)
        self.ln = layers.LayerNormalization(epsilon=1e-5)
        self.out = layers.Dense(13, dtype="float32")

    def build(self, x_shape):
        self.ln.build(x_shape)
        self.out.build(tuple(x_shape[:-1]) + (x_shape[-1],))

    def call(self, x):
        return self.out(self.ln(x))


@keras.saving.register_keras_serializable(_PKG)
class BoardTrack(layers.Layer):
    """Grades the imagined boards against the model's own line played by chessr.rules.
    Returns the per-example loss (B,) and board_acc (B, J): 1 / 0 for a graded board whose
    64 squares are all right / not, -1 for a board not graded (the line went wrong before it)."""

    def call(self, tokens, line, board_logits):
        j = board_logits.shape[1]
        moves = ops.argmax(ops.stop_gradient(line[:, : j - 1]), axis=-1)
        boards, ok = apply_line(ops.stop_gradient(tokens), moves)
        target = ops.stop_gradient(boards[:, :j])                                  # (B, J, 64)
        graded = ops.concatenate([ops.ones_like(ok[:, :1]), ok[:, : j - 1]], axis=1)
        graded = ops.cast(graded, "float32")
        logp = ops.log_softmax(ops.cast(board_logits, "float32"), axis=-1)
        ce = -ops.mean(ops.take_along_axis(logp, target[..., None], axis=-1)[..., 0], axis=-1)   # (B, J)
        loss = ops.sum(ce * graded, axis=1) / ops.maximum(ops.sum(graded, axis=1), 1.0)
        exact = ops.cast(ops.all(ops.equal(ops.cast(ops.argmax(logp, axis=-1), "int32"), target), axis=-1),
                         "float32")
        return loss, ops.where(graded > 0, exact, -ops.ones_like(exact))

    def compute_output_spec(self, tokens, line, board_logits):
        b, j = board_logits.shape[0], board_logits.shape[1]
        return keras.KerasTensor((b,), dtype="float32"), keras.KerasTensor((b, j), dtype="float32")


@keras.saving.register_keras_serializable(_PKG)
class BoardMetric(keras.metrics.Metric):
    """From the board_acc output: kind "exact", the share of graded boards j that are all
    right; kind "graded", the share of examples whose line was still plausible at board j."""

    def __init__(self, board: int, kind: str = "exact", name=None, dtype=None):
        super().__init__(name=name or f"{kind}{board}", dtype=dtype)
        self.board, self.kind = board, kind
        self.num = self.add_variable(shape=(), initializer="zeros", name="num")
        self.den = self.add_variable(shape=(), initializer="zeros", name="den")

    def update_state(self, y_true, y_pred, sample_weight=None):
        v = ops.cast(y_pred[:, self.board], "float32")
        graded = ops.cast(v >= 0, "float32")
        if self.kind == "exact":
            self.num.assign_add(ops.sum(ops.maximum(v, 0.0)))
            self.den.assign_add(ops.sum(graded))
        else:
            self.num.assign_add(ops.sum(graded))
            self.den.assign_add(ops.cast(ops.shape(v)[0], "float32"))

    def result(self):
        return self.num / ops.maximum(self.den, 1.0)

    def reset_state(self):
        self.num.assign(0.0)
        self.den.assign(0.0)

    def get_config(self):
        return {"board": self.board, "kind": self.kind, "name": self.name, "dtype": self.dtype}


SCRATCH_CFG = {**THINKER_CFG, "n_core": 1, "init_noise": 1.0, "distill": False, "residual": True,
               "readouts": [2, 4, 8, 16], "pad_plies": 8, "loops_per_ply": 2, "board_track": False}


def _trunk(cfg):
    d = cfg["d_model"]
    tokens = keras.Input((enc.N_TOKENS,), dtype="int32", name="tokens")
    legal = keras.Input((enc.N_MOVES,), dtype="float32", name="legal")
    e = BoardEmbedding(d, name="embed")(tokens)
    for i in range(cfg["n_prelude"]):
        e = TransformerBlock(d, cfg["n_heads"], cfg["ffn_mult"], cfg["dropout"], name=f"prelude_{i}")(e)
    return tokens, legal, e


def build_scratch_thinker(cfg: dict) -> keras.Model:
    """Training model: inputs tokens + legal; outputs policy (B, R, N_MOVES), value (B, R, bins)
    at each readout, and pv (B, P, N_MOVES), the line written into the scratchpad."""
    cfg = {**SCRATCH_CFG, **cfg}
    if cfg["readouts"][-1] < cfg["pad_plies"] * cfg["loops_per_ply"]:
        raise ValueError("the last readout must come after the last ply is written")
    tokens, legal, e = _trunk(cfg)
    core_out = ScratchCore(cfg["d_model"], cfg["n_heads"], cfg["n_core"], cfg["ffn_mult"], cfg["dropout"],
                           cfg["init_noise"], cfg["readouts"], cfg["pad_plies"], cfg["loops_per_ply"],
                           cfg["d_policy"], cfg["board_track"], name="core")(e, legal)
    states, line = core_out[0], core_out[1]
    final_ln = layers.LayerNormalization(epsilon=1e-5, name="final_ln")
    policy_head = PolicyHead(cfg["d_policy"], name="policy_head")
    value_head = ValueHead(cfg["d_model"], cfg["value_bins"], name="value_head")
    ps, vs = [], []
    for r in range(len(cfg["readouts"])):
        x = final_ln(states[:, r])
        ps.append(policy_head(x[:, :64, :], legal))
        vs.append(value_head(x))
    outputs = {"policy": layers.Identity(name="policy", dtype="float32")(ops.stack(ps, axis=1)),
               "value": layers.Identity(name="value", dtype="float32")(ops.stack(vs, axis=1)),
               "pv": layers.Identity(name="pv", dtype="float32")(line)}
    if cfg["board_track"]:
        board_logits = BoardHead(name="board_head")(core_out[2])
        loss, acc = BoardTrack(name="board_track", dtype="float32")(tokens, line, board_logits)
        outputs["board"] = layers.Identity(name="board", dtype="float32")(loss)
        outputs["board_acc"] = layers.Identity(name="board_acc", dtype="float32")(acc)
    return keras.Model({"tokens": tokens, "legal": legal}, outputs, name="scratch_thinker")


def scratch_play_model(m: keras.Model) -> keras.Model:
    """k-input model from a scratch model's layers: policy, value and the line written so far."""
    g = m.get_layer
    tokens = keras.Input((enc.N_TOKENS,), dtype="int32", name="tokens")
    legal = keras.Input((enc.N_MOVES,), dtype="float32", name="legal")
    k = keras.Input((1,), dtype="int32", name="k")
    e = g("embed")(tokens)
    i = 0
    while any(l.name == f"prelude_{i}" for l in m.layers):
        e = g(f"prelude_{i}")(e)
        i += 1
    s, line = g("core")(e, legal, k)
    x = g("final_ln")(s)
    outputs = {"policy": layers.Identity(name="policy", dtype="float32")(g("policy_head")(x[:, :64, :], legal)),
               "value": layers.Identity(name="value", dtype="float32")(g("value_head")(x)),
               "pv": layers.Identity(name="pv", dtype="float32")(line)}
    return keras.Model({"tokens": tokens, "legal": legal, "k": k}, outputs, name="scratch_play")


@keras.saving.register_keras_serializable(_PKG)
class PlyAccuracy(keras.metrics.Metric):
    """Accuracy of ply p of the written line against Stockfish's line, skipping plies the
    line does not have (-1)."""

    def __init__(self, ply: int, name=None, dtype=None):
        super().__init__(name=name or f"ply{ply}", dtype=dtype)
        self.ply = ply
        self.hits = self.add_variable(shape=(), initializer="zeros", name="hits")
        self.count = self.add_variable(shape=(), initializer="zeros", name="count")

    def update_state(self, y_true, y_pred, sample_weight=None):
        y = ops.cast(y_true[:, self.ply], "int32")
        valid = ops.cast(y >= 0, "float32")
        hit = ops.cast(ops.equal(ops.cast(ops.argmax(y_pred[:, self.ply], axis=-1), "int32"), y), "float32")
        self.hits.assign_add(ops.sum(hit * valid))
        self.count.assign_add(ops.sum(valid))

    def result(self):
        return self.hits / ops.maximum(self.count, 1.0)

    def reset_state(self):
        self.hits.assign(0.0)
        self.count.assign(0.0)

    def get_config(self):
        return {"ply": self.ply, "name": self.name, "dtype": self.dtype}
