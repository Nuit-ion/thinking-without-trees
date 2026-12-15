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

Depth-matched variant (probe 3, model config "readouts", e.g. [1, 2, 4, 8, 16, 32]):
  * residual core (model config "residual"): s_i = s_{i-1} + delta(adapter([LN(s_{i-1}); e])),
    so a loop that has nothing to add can leave the state alone instead of re-deriving it;
  * one training pass runs max(readouts) loops and reads the heads out at every readout,
    each graded against its own target (Stockfish at a matching depth: see
    tfrecords.readout_targets). build_thinker_readouts gives that training model;
    play_model() rebuilds the ordinary k-input model from the same layers for evaluation.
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
                 max_backprop: int = 8, init_noise: float = 0.0, distill: bool = True, residual: bool = False,
                 readouts: list[int] | None = None, **kw):
        super().__init__(**kw)
        self.d_model, self.n_heads, self.n_core, self.ffn_mult = d_model, n_heads, n_core, ffn_mult
        self.dropout, self.max_backprop, self.init_noise, self.distill = dropout, max_backprop, init_noise, distill
        self.residual = residual
        self.readouts = sorted(int(r) for r in readouts) if readouts else None
        self.adapter = layers.Dense(d_model, name="adapter")
        self.blocks = [TransformerBlock(d_model, n_heads, ffn_mult, dropout, name=f"core_{i}") for i in range(n_core)]
        self.state_ln = layers.LayerNormalization(epsilon=1e-5, name="state_ln")
        # residual: the blocks' output becomes an update to the state, from a small start
        self.delta = (layers.Dense(d_model, kernel_initializer=keras.initializers.RandomNormal(stddev=0.02),
                                   name="delta") if residual else None)
        self.seed = keras.random.SeedGenerator(0)

    def build(self, e_shape, k_shape=None):
        self.adapter.build(tuple(e_shape[:-1]) + (2 * self.d_model,))
        for b in self.blocks:
            b.build(e_shape)
        self.state_ln.build(e_shape)
        if self.delta is not None:
            self.delta.build(e_shape)

    def step(self, s, e, training=None):
        if self.residual:   # the norm moves to the input; the state accumulates updates
            h = self.adapter(ops.concatenate([self.state_ln(s), e], axis=-1))
            for b in self.blocks:
                h = b(h, training=training)
            return s + self.delta(h)
        h = self.adapter(ops.concatenate([s, e], axis=-1))
        for b in self.blocks:
            h = b(h, training=training)
        return self.state_ln(h)

    def start_state(self, e, training=None):
        s = ops.zeros_like(e)
        if self.init_noise:
            if training:   # a fresh draw per example and step
                noise = keras.random.normal(ops.shape(e), stddev=self.init_noise, seed=self.seed)
            else:          # one fixed draw shared by every board, so a move never depends on the batch
                noise = keras.random.normal((1,) + tuple(e.shape[1:]), stddev=self.init_noise, seed=1234)
            s = s + ops.cast(noise, e.dtype)
        return s

    def grad_loops(self) -> set[int]:
        """Loops (1-based) that get gradients in a readout pass: the last max_backprop loops
        before each readout. Every other loop runs, but its output enters the graph under
        stop_gradient, so its activations are not kept."""
        return {i for r in self.readouts for i in range(max(1, r - self.max_backprop + 1), r + 1)}

    def run_readouts(self, e, training=None):
        """Static unroll to max(readouts); returns the states at each readout, (B, R, T, d)."""
        g = self.grad_loops()
        s, out = self.start_state(e, training), []
        for i in range(1, self.readouts[-1] + 1):
            if i not in g:
                s = ops.stop_gradient(s)
                s = ops.stop_gradient(self.step(s, ops.stop_gradient(e), training=training))
            else:
                s = self.step(s, e, training=training)
            if i in self.readouts:
                out.append(s)
        return ops.stack(out, axis=1)

    def run_free(self, s, e, n):
        """n loops (n a traced scalar) with no gradient to anything."""
        e = ops.stop_gradient(e)
        s = ops.fori_loop(0, n, lambda i, st: ops.stop_gradient(self.step(st, e)), ops.stop_gradient(s))
        return ops.stop_gradient(s)

    def call(self, e, k=None, training=None):
        if k is None:     # readout pass (training model of the depth-matched variant)
            return self.run_readouts(e, training)
        k = ops.cast(ops.reshape(k, (-1,))[0], "int32")        # one loop count per batch
        s = self.start_state(e, training)
        if not training:
            # inference: all k loops in one dynamic loop, no gradient bookkeeping
            s_k = ops.fori_loop(0, k, lambda i, st: ops.cast(self.step(st, e), st.dtype), s)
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

    def compute_output_spec(self, e, k=None, training=None):
        if k is None:
            return keras.KerasTensor((e.shape[0], len(self.readouts)) + tuple(e.shape[1:]), dtype=e.dtype)
        # two distinct tensors: returning one object twice makes the functional graph treat
        # student and teacher as the same output (the student would then read the teacher)
        return keras.KerasTensor(e.shape, dtype=e.dtype), keras.KerasTensor(e.shape, dtype=e.dtype)

    def get_config(self):
        return {**super().get_config(), "d_model": self.d_model, "n_heads": self.n_heads, "n_core": self.n_core,
                "ffn_mult": self.ffn_mult, "dropout": self.dropout, "max_backprop": self.max_backprop,
                "init_noise": self.init_noise, "distill": self.distill, "residual": self.residual,
                "readouts": self.readouts}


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
                   value_bins=64, max_backprop=8, init_noise=0.0, distill=True, pv_plies=0,
                   residual=False, readouts=None)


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
                               cfg["max_backprop"], cfg["init_noise"], cfg["distill"], cfg["residual"],
                               name="core")(e, k)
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


# --------------------------------------------------------------------------- depth-matched readouts
def build_thinker_readouts(cfg: dict) -> keras.Model:
    """Training model of the depth-matched variant: inputs tokens + legal, outputs
    policy (B, R, N_MOVES) and value (B, R, bins), one row per readout in cfg["readouts"]."""
    cfg = {**THINKER_CFG, **cfg}
    if not cfg["readouts"]:
        raise ValueError("model config needs readouts, e.g. [1, 2, 4, 8, 16, 32]")
    d = cfg["d_model"]
    tokens = keras.Input((enc.N_TOKENS,), dtype="int32", name="tokens")
    legal = keras.Input((enc.N_MOVES,), dtype="float32", name="legal")
    e = BoardEmbedding(d, name="embed")(tokens)
    for i in range(cfg["n_prelude"]):
        e = TransformerBlock(d, cfg["n_heads"], cfg["ffn_mult"], cfg["dropout"], name=f"prelude_{i}")(e)
    states = RecurrentCore(d, cfg["n_heads"], cfg["n_core"], cfg["ffn_mult"], cfg["dropout"],
                           cfg["max_backprop"], cfg["init_noise"], False, cfg["residual"], cfg["readouts"],
                           name="core")(e)
    final_ln = layers.LayerNormalization(epsilon=1e-5, name="final_ln")
    policy_head = PolicyHead(cfg["d_policy"], name="policy_head")
    value_head = ValueHead(d, cfg["value_bins"], name="value_head")
    ps, vs = [], []
    for r in range(len(cfg["readouts"])):          # the same heads read every readout
        x = final_ln(states[:, r])
        ps.append(policy_head(x[:, :64, :], legal))
        vs.append(value_head(x))
    outputs = {"policy": layers.Identity(name="policy", dtype="float32")(ops.stack(ps, axis=1)),
               "value": layers.Identity(name="value", dtype="float32")(ops.stack(vs, axis=1))}
    return keras.Model({"tokens": tokens, "legal": legal}, outputs, name="thinker_readouts")


def play_model(readout_model: keras.Model) -> keras.Model:
    """The ordinary k-input Thinker (policy (B, N_MOVES), value (B, bins)) built from a readout
    model's own layers, so it shares their weights: any k, including past the last readout."""
    g = readout_model.get_layer
    if hasattr(g("core"), "n_notes"):                  # baseline with loops added (retrofit)
        from .retrofit import retrofit_play_model
        return retrofit_play_model(readout_model)
    if hasattr(g("core"), "n_plies"):                  # scratchpad Thinker (probe 4)
        from .scratchpad import scratch_play_model
        return scratch_play_model(readout_model)
    tokens = keras.Input((enc.N_TOKENS,), dtype="int32", name="tokens")
    legal = keras.Input((enc.N_MOVES,), dtype="float32", name="legal")
    k = keras.Input((1,), dtype="int32", name="k")
    e = g("embed")(tokens)
    i = 0
    while any(l.name == f"prelude_{i}" for l in readout_model.layers):
        e = g(f"prelude_{i}")(e)
        i += 1
    s, _ = g("core")(e, k)
    x = g("final_ln")(s)
    outputs = {"policy": layers.Identity(name="policy", dtype="float32")(g("policy_head")(x[:, :64, :], legal)),
               "value": layers.Identity(name="value", dtype="float32")(g("value_head")(x))}
    return keras.Model({"tokens": tokens, "legal": legal, "k": k}, outputs, name="thinker_play")


@keras.saving.register_keras_serializable(_PKG)
class ReadoutPolicyLoss(keras.losses.Loss):
    """Mean cross-entropy over readouts. y_true (B, R + 1) move ids: one target per readout,
    then the database's best move (the last column is for metrics only)."""

    def call(self, y_true, y_pred):
        r = ops.shape(y_pred)[1]
        y = ops.cast(y_true[:, :r], "int32")
        logp = ops.log_softmax(ops.cast(y_pred, "float32"), axis=-1)
        picked = ops.take_along_axis(logp, y[..., None], axis=-1)[..., 0]
        return -ops.mean(picked, axis=-1)


@keras.saving.register_keras_serializable(_PKG)
class ReadoutAccuracy(keras.metrics.MeanMetricWrapper):
    """Move accuracy of readout `index` against column `target` of y_true (-1: the database's
    best move, i.e. the last column)."""

    def __init__(self, index: int, target: int = -1, name=None, dtype=None):
        self.index, self.target = index, target

        def fn(y_true, y_pred):
            y = ops.cast(y_true[:, target], "int32")
            return ops.cast(ops.equal(ops.argmax(y_pred[:, index], axis=-1), y), "float32")
        super().__init__(fn, name=name or f"acc_r{index}", dtype=dtype)

    def get_config(self):
        return {"index": self.index, "target": self.target, "name": self.name, "dtype": self.dtype}
