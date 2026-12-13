"""Phase 1: the recurrent-depth Thinker (after Geiping et al., 2025), in keras.ops only.

    tokens -> BoardEmbedding -> prelude (2 blocks) -> e
    s_0 = 0, or Gaussian noise if init_noise > 0 (training: fresh; inference: a fixed draw)
    s_i = LN(core(adapter([s_{i-1}; e])))      core = 4 shared blocks, applied k times
    heads(s_k) -> policy, value                (the baseline's heads)

The loop count k is a model input, one value per batch, so test-time compute is a dial.
Training (see train_baseline.py with "arch": "thinker"):
  * k is sampled per batch (mostly 4-16, a tail to 64) by the input pipeline;
  * truncated backprop: only the last `max_backprop` loops get gradients. The earlier
    loops run inside a dynamic loop under stop_gradient, so memory stays flat in k;
  * self-distillation across depth (Idea 3): the state is run k more loops without
    gradients, and the heads at k are trained toward the heads at 2k. The per-example
    KL is the model's third output, "distill".
  * optional line-of-play head (pv_plies > 0): from s_k, predicts Stockfish's best line
    ply by ply. The input pipeline hides plies beyond ceil(k / pv_loops_per_ply), so
    more loops are asked to see further ahead (pilot 1 showed loops freezing by k = 4
    when every k is graded alike).
"""
from __future__ import annotations

import math

import keras
from keras import layers, ops

from . import encoding as enc
from .model import BoardEmbedding, PolicyHead, TransformerBlock, ValueHead

_PKG = "chessr"


@keras.saving.register_keras_serializable(_PKG)
class RecurrentCore(layers.Layer):
    """Adapter + n shared blocks + state norm; `call(e, k)` runs the loop."""

    def __init__(self, d_model: int, n_heads: int, n_core: int = 4, ffn_mult: int = 4, dropout: float = 0.0,
                 max_backprop: int = 8, init_noise: float = 0.0, distill: bool = True, **kw):
        super().__init__(**kw)
        self.d_model, self.n_heads, self.n_core, self.ffn_mult = d_model, n_heads, n_core, ffn_mult
        self.dropout, self.max_backprop, self.init_noise, self.distill = dropout, max_backprop, init_noise, distill
        self.adapter = layers.Dense(d_model, name="adapter")
        self.blocks = [TransformerBlock(d_model, n_heads, ffn_mult, dropout, name=f"core_{i}") for i in range(n_core)]
        self.state_ln = layers.LayerNormalization(epsilon=1e-5, name="state_ln")
        self.seed = keras.random.SeedGenerator(0)

    def build(self, e_shape, k_shape=None):
        self.adapter.build(tuple(e_shape[:-1]) + (2 * self.d_model,))
        for b in self.blocks:
            b.build(e_shape)
        self.state_ln.build(e_shape)

    def step(self, s, e, training=None):
        h = self.adapter(ops.concatenate([s, e], axis=-1))
        for b in self.blocks:
            h = b(h, training=training)
        return self.state_ln(h)

    def run_free(self, s, e, n):
        """n loops (n a traced scalar) with no gradient to anything."""
        e = ops.stop_gradient(e)
        s = ops.fori_loop(0, n, lambda i, st: ops.stop_gradient(self.step(st, e)), ops.stop_gradient(s))
        return ops.stop_gradient(s)

    def call(self, e, k, training=None):
        k = ops.cast(ops.reshape(k, (-1,))[0], "int32")        # one loop count per batch
        s = ops.zeros_like(e)
        if self.init_noise:
            if training:   # a fresh draw per example and step
                noise = keras.random.normal(ops.shape(e), stddev=self.init_noise, seed=self.seed)
            else:          # one fixed draw shared by every board, so a move never depends on the batch
                noise = keras.random.normal((1,) + tuple(e.shape[1:]), stddev=self.init_noise, seed=1234)
            s = s + ops.cast(noise, e.dtype)
        if not training:
            # inference: all k loops in one dynamic loop, no gradient bookkeeping
            s_k = ops.fori_loop(0, k, lambda i, st: self.step(st, e), s)
            return s_k, s_k
        b = self.max_backprop
        s = self.run_free(s, e, ops.maximum(k - b, 0))           # warm-up loops, no gradient
        n_grad = ops.minimum(k, b)
        for j in range(b):                                       # last <= b loops, with gradient
            active = ops.greater_equal(j, b - n_grad)
            # cond, not where: a skipped loop (k < b) costs nothing instead of a full step
            s = ops.cond(active, lambda s=s: self.step(s, e, training=training), lambda s=s: s)
        teacher = self.run_free(s, e, k) if self.distill else ops.stop_gradient(s)
        return s, teacher

    def compute_output_spec(self, e, k, training=None):
        # two distinct tensors: returning one object twice makes the functional graph treat
        # student and teacher as the same output (the student would then read the teacher)
        return keras.KerasTensor(e.shape, dtype=e.dtype), keras.KerasTensor(e.shape, dtype=e.dtype)

    def get_config(self):
        return {**super().get_config(), "d_model": self.d_model, "n_heads": self.n_heads, "n_core": self.n_core,
                "ffn_mult": self.ffn_mult, "dropout": self.dropout, "max_backprop": self.max_backprop,
                "init_noise": self.init_noise, "distill": self.distill}


@keras.saving.register_keras_serializable(_PKG)
class DistillLoss(layers.Layer):
    """Per-example KL(teacher || student) over legal moves plus over value bins."""

    def call(self, p_student, p_teacher, v_student, v_teacher):
        def kl(student_logits, teacher_logits):
            # masked (illegal) moves have probability 0 under both, so they add 0 * finite = 0
            t_logp = ops.stop_gradient(ops.log_softmax(teacher_logits, axis=-1))
            return ops.sum(ops.exp(t_logp) * (t_logp - ops.log_softmax(student_logits, axis=-1)), axis=-1)
        return kl(p_student, p_teacher) + kl(v_student, v_teacher)


@keras.saving.register_keras_serializable(_PKG)
class LineHead(layers.Layer):
    """Predicts the best line ply by ply, with the policy head's from-to scoring. Ply p's move
    is in its mover's frame, so for odd plies (the opponent) the squares are mirrored (sq ^ 56)
    before scoring. No legality mask: only the first ply's legal moves are known."""

    def __init__(self, d_policy: int, n_plies: int, **kw):
        super().__init__(**kw)
        self.d_policy, self.n_plies = d_policy, n_plies
        self.q = layers.Dense(d_policy)
        self.k = layers.Dense(d_policy)
        self.promo = layers.Dense(4)
        self.ft_index = ops.convert_to_tensor(enc.MOVE_FROM * 64 + enc.MOVE_TO, dtype="int32")
        self.promo_index = ops.convert_to_tensor(enc.MOVE_PROMO_SLOT, dtype="int32")
        self.mirror = ops.convert_to_tensor([sq ^ 56 for sq in range(64)], dtype="int32")

    def build(self, squares_shape):
        d = squares_shape[-1]
        self.ply_emb = self.add_weight(shape=(self.n_plies, d), initializer="random_normal", name="ply_emb")
        for layer in (self.q, self.k, self.promo):
            layer.build(squares_shape)

    def call(self, squares):
        out = []
        for p in range(self.n_plies):
            x = squares if p % 2 == 0 else ops.take(squares, self.mirror, axis=1)
            x = x + ops.cast(self.ply_emb[p], x.dtype)
            q, k = self.q(x), self.k(x)
            ft = ops.einsum("bfd,btd->bft", q, k) / math.sqrt(self.d_policy)
            ft = ops.reshape(ops.cast(ft, "float32"), (-1, 64 * 64))
            logits = ops.take(ft, self.ft_index, axis=1)
            promo = ops.reshape(ops.cast(self.promo(x), "float32"), (-1, 64 * 4))
            promo = ops.concatenate([promo, ops.zeros_like(promo[:, :1])], axis=1)
            out.append(logits + ops.take(promo, self.promo_index, axis=1))
        return ops.stack(out, axis=1)                                   # (B, plies, 1880)

    def get_config(self):
        return {**super().get_config(), "d_policy": self.d_policy, "n_plies": self.n_plies}


THINKER_CFG = dict(d_model=256, n_prelude=2, n_core=4, n_heads=8, ffn_mult=4, dropout=0.0, d_policy=128,
                   value_bins=64, max_backprop=8, init_noise=0.0, distill=True, pv_plies=0)


def build_thinker(cfg: dict) -> keras.Model:
    cfg = {**THINKER_CFG, **cfg}
    d = cfg["d_model"]
    tokens = keras.Input((enc.N_TOKENS,), dtype="int32", name="tokens")
    legal = keras.Input((enc.N_MOVES,), dtype="float32", name="legal")
    k = keras.Input((1,), dtype="int32", name="k")
    e = BoardEmbedding(d, name="embed")(tokens)
    for i in range(cfg["n_prelude"]):
        e = TransformerBlock(d, cfg["n_heads"], cfg["ffn_mult"], cfg["dropout"], name=f"prelude_{i}")(e)
    s, teacher = RecurrentCore(d, cfg["n_heads"], cfg["n_core"], cfg["ffn_mult"], cfg["dropout"],
                               cfg["max_backprop"], cfg["init_noise"], cfg["distill"], name="core")(e, k)
    final_ln = layers.LayerNormalization(epsilon=1e-5, name="final_ln")
    policy_head = PolicyHead(cfg["d_policy"], name="policy_head")
    value_head = ValueHead(d, cfg["value_bins"], name="value_head")

    def heads(x):
        x = final_ln(x)
        return policy_head(x[:, :64, :], legal), value_head(x)

    p_s, v_s = heads(s)
    p_t, v_t = heads(teacher)
    distill = DistillLoss(name="distill_kl", dtype="float32")(p_s, p_t, v_s, v_t)
    outputs = {"policy": layers.Identity(name="policy", dtype="float32")(p_s),
               "value": layers.Identity(name="value", dtype="float32")(v_s),
               "distill": layers.Identity(name="distill", dtype="float32")(distill)}
    if cfg["pv_plies"]:
        line = LineHead(cfg["d_policy"], cfg["pv_plies"], name="line_head")(final_ln(s)[:, :64, :])
        outputs["pv"] = layers.Identity(name="pv", dtype="float32")(line)
    return keras.Model({"tokens": tokens, "legal": legal, "k": k}, outputs, name="thinker")


@keras.saving.register_keras_serializable(_PKG)
def mean_of_pred(y_true, y_pred):
    """Loss for the "distill" output: the model already computed the per-example KL."""
    return y_pred
