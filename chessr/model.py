"""Keras 3 models. Written with keras.ops only, so the same code runs on the TensorFlow
backend (Kaggle/Colab GPU), JAX (TPU Research Cloud) and PyTorch.

Phase 0 ships the plain, non-looped baseline. The embedding, block and heads are the
pieces the Phase 1 recurrent Thinker will reuse (prelude -> looped core -> coda).
"""
from __future__ import annotations

import math

import keras
import numpy as np
from keras import layers, ops

from . import encoding as enc

_PKG = "chessr"


@keras.saving.register_keras_serializable(_PKG)
class BoardEmbedding(layers.Layer):
    """Raw token values -> shared vocab ids -> embeddings + learned slot embeddings.
    rep: two more values for the side-to-move slot (value + 2: this position has occurred before
    in the game), see encoding.encode_board."""

    def __init__(self, d_model: int, pad_tokens: int = 0, rep: bool = False, **kw):
        super().__init__(**kw)
        self.d_model, self.pad_tokens, self.rep = d_model, pad_tokens, rep
        self.tok = layers.Embedding(enc.VOCAB_SIZE + 2 * rep, d_model, name="tok")
        self.pos = layers.Embedding(enc.N_TOKENS, d_model, name="pos")
        self.offsets = ops.convert_to_tensor(enc.TOKEN_OFFSETS[None, :], dtype="int32")
        self.slots = ops.convert_to_tensor(np.arange(enc.N_TOKENS)[None, :], dtype="int32")

    def build(self, tokens_shape):
        self.tok.build(tokens_shape)
        self.pos.build((None, enc.N_TOKENS))
        if self.pad_tokens:
            # learned filler tokens: pad the sequence to a multiple of 8 for tensor-core-friendly shapes
            self.pad = self.add_weight(shape=(1, self.pad_tokens, self.d_model), initializer="zeros", name="pad")

    def call(self, tokens):
        tokens = ops.cast(tokens, "int32") + self.offsets
        x = self.tok(tokens) + self.pos(self.slots)
        if self.pad_tokens:
            pad = ops.broadcast_to(ops.cast(self.pad, x.dtype), (ops.shape(x)[0], self.pad_tokens, self.d_model))
            x = ops.concatenate([x, pad], axis=1)
        return x

    def get_config(self):
        return {**super().get_config(), "d_model": self.d_model, "pad_tokens": self.pad_tokens, "rep": self.rep}


@keras.saving.register_keras_serializable(_PKG)
class TransformerBlock(layers.Layer):
    """Pre-LayerNorm encoder block (full attention over the 68 board tokens)."""

    def __init__(self, d_model: int, n_heads: int, ffn_mult: int = 4, dropout: float = 0.0,
                 gelu_approximate: bool = False, **kw):
        super().__init__(**kw)
        self.d_model, self.n_heads, self.ffn_mult, self.dropout = d_model, n_heads, ffn_mult, dropout
        self.gelu_approximate = gelu_approximate
        self.ln1 = self.norm()
        self.attn = layers.MultiHeadAttention(n_heads, d_model // n_heads, dropout=dropout)
        self.ln2 = self.norm()
        act = (lambda t: keras.activations.gelu(t, approximate=True)) if gelu_approximate else "gelu"
        self.ff1 = layers.Dense(ffn_mult * d_model, activation=act)
        self.ff2 = layers.Dense(d_model)
        self.drop = layers.Dropout(dropout)

    def norm(self):
        return layers.LayerNormalization(epsilon=1e-5)

    def build(self, x_shape):
        self.ln1.build(x_shape)
        self.attn.build(x_shape, x_shape)
        self.ln2.build(x_shape)
        self.ff1.build(x_shape)
        self.ff2.build(tuple(x_shape[:-1]) + (self.ffn_mult * self.d_model,))

    def call(self, x, training=None):
        h = self.ln1(x)
        x = x + self.drop(self.attn(h, h, training=training), training=training)
        h = self.ln2(x)
        return x + self.drop(self.ff2(self.ff1(h)), training=training)

    def get_config(self):
        return {**super().get_config(), "d_model": self.d_model, "n_heads": self.n_heads,
                "ffn_mult": self.ffn_mult, "dropout": self.dropout, "gelu_approximate": self.gelu_approximate}


def relations_of_tokens() -> np.ndarray:
    """(68, 68): what token j is to token i. For two squares: how many ranks and files further j stands (15 x 15 ways); if one of the two
    is not a square, which of the four others it is."""
    i, j = np.meshgrid(np.arange(enc.N_TOKENS), np.arange(enc.N_TOKENS), indexing="ij")
    far = (j // 8 - i // 8 + 7) * 15 + j % 8 - i % 8 + 7
    far = np.where(j >= 64, 225 + j - 64, far)
    far = np.where(i >= 64, 229 + i - 64, far)
    return np.where((i >= 64) & (j >= 64), 233 + 4 * (i - 64) + j - 64, far).astype(np.int32)


N_RELATIONS = 249


@keras.saving.register_keras_serializable(_PKG)
class RelatedBlock(TransformerBlock):
    """A TransformerBlock whose attention also knows how two tokens lie to each other: the same diagonal, a knight's jump away
    (docs/IMAGINATION.md, step 8). Every relation has, for every head, a vector that is added to the query, one for the key and one for
    the value (Shaw et al. 2018, on the chess board as in Chessformer, Monroe et al. 2024). They start at zero: then it is the plain block."""

    def build(self, x_shape):
        super().build(x_shape)
        self.relations = self.add_weight(shape=(3, N_RELATIONS, self.n_heads, self.d_model // self.n_heads), initializer="zeros", name="relations")

    def call(self, x, training=None):
        h = self.ln1(x)
        q, k, v = self.attn._query_dense(h), self.attn._key_dense(h), self.attn._value_dense(h)                      # (B, 68, heads, d)
        near = ops.take(ops.cast(self.relations, q.dtype), relations_of_tokens(), axis=1)                           # (3, 68, 68, heads, d)
        rq, rk, rv = near[0], near[1], near[2]
        a = ops.einsum("bihd,bjhd->bhij", q, k) + ops.einsum("bihd,ijhd->bhij", q, rk) + ops.einsum("ijhd,bjhd->bhij", rq, k)
        a = ops.cast(a + ops.einsum("ijhd,ijhd->hij", rq, rk), "float32") / math.sqrt(self.d_model // self.n_heads)
        a = ops.cast(ops.softmax(a, axis=-1), q.dtype)
        x = x + self.attn._output_dense(ops.einsum("bhij,bjhd->bihd", a, v) + ops.einsum("bhij,ijhd->bihd", a, rv))
        return x + self.ff2(self.ff1(self.ln2(x)))


@keras.saving.register_keras_serializable(_PKG)
class HalvesNorm(layers.Layer):
    """LayerNormalization of the first half and of the second half, each on its own: whatever one half holds, the other is read as if it were alone."""

    def __init__(self, epsilon: float = 1e-5, **kw):
        super().__init__(**kw)
        self.epsilon = epsilon

    def build(self, x_shape):
        self.gamma = self.add_weight(shape=(x_shape[-1],), initializer="ones", name="gamma", autocast=False)
        self.beta = self.add_weight(shape=(x_shape[-1],), initializer="zeros", name="beta", autocast=False)

    def call(self, x):
        d = x.shape[-1] // 2
        halves = [ops.layer_normalization(x[..., i:i + d], self.gamma[i:i + d], self.beta[i:i + d], -1, self.epsilon) for i in (0, d)]
        return ops.cast(ops.concatenate(halves, axis=-1), self.compute_dtype)

    def get_config(self):
        return {**super().get_config(), "epsilon": self.epsilon}


@keras.saving.register_keras_serializable(_PKG)
class WideBlock(RelatedBlock):
    """A RelatedBlock whose two halves are normalised each on its own (docs/IMAGINATION.md, step 9). With a narrower block's weights in one corner and zeros
    where the new half would write into the old one, the old half computes what the narrower block does (imagine.widened)."""

    def norm(self):
        return HalvesNorm()


@keras.saving.register_keras_serializable(_PKG)
class PolicyHead(layers.Layer):
    """Attention-style policy: logit(from, to) = <q_from, k_to>, plus a per-destination
    offset for each promotion piece. Gathered into the 1880-move vocab, illegal moves masked.
    by: the logits are divided by its root (None: d_policy), so that a head can grow without saying anything else."""

    def __init__(self, d_policy: int, by: int | None = None, **kw):
        super().__init__(**kw)
        self.d_policy, self.by = d_policy, by
        self.q = layers.Dense(d_policy)
        self.k = layers.Dense(d_policy)
        self.promo = layers.Dense(4)
        self.ft_index = ops.convert_to_tensor(enc.MOVE_FROM * 64 + enc.MOVE_TO, dtype="int32")
        self.promo_index = ops.convert_to_tensor(enc.MOVE_PROMO_SLOT, dtype="int32")

    def build(self, squares_shape, legal_shape=None):
        for layer in (self.q, self.k, self.promo):
            layer.build(squares_shape)

    def call(self, squares, legal):
        q, k = self.q(squares), self.k(squares)                      # (B, 64, dp)
        ft = ops.einsum("bfd,btd->bft", q, k) / math.sqrt(self.by or self.d_policy)
        ft = ops.reshape(ops.cast(ft, "float32"), (-1, 64 * 64))
        logits = ops.take(ft, self.ft_index, axis=1)                 # (B, 1880)
        promo = ops.reshape(ops.cast(self.promo(squares), "float32"), (-1, 64 * 4))
        promo = ops.concatenate([promo, ops.zeros_like(promo[:, :1])], axis=1)
        logits = logits + ops.take(promo, self.promo_index, axis=1)
        return ops.where(legal > 0, logits, ops.full_like(logits, -1e9))

    def get_config(self):
        return {**super().get_config(), "d_policy": self.d_policy, **({"by": self.by} if self.by else {})}


@keras.saving.register_keras_serializable(_PKG)
class ValueHead(layers.Layer):
    """Mean-pooled board state -> logits over n_bins win-probability bins on [0, 1]."""

    def __init__(self, d_hidden: int, n_bins: int, **kw):
        super().__init__(**kw)
        self.d_hidden, self.n_bins = d_hidden, n_bins
        self.h = layers.Dense(d_hidden, activation="gelu")
        self.out = layers.Dense(n_bins, dtype="float32")

    def build(self, x_shape):
        self.h.build((x_shape[0], x_shape[-1]))
        self.out.build((x_shape[0], self.d_hidden))

    def call(self, x):
        return self.out(self.h(ops.mean(x, axis=1)))

    def get_config(self):
        return {**super().get_config(), "d_hidden": self.d_hidden, "n_bins": self.n_bins}


def bin_centers(n_bins: int) -> np.ndarray:
    return ((np.arange(n_bins) + 0.5) / n_bins).astype(np.float32)


DEFAULT_CFG = dict(d_model=256, n_layers=12, n_heads=8, ffn_mult=4, dropout=0.0, d_policy=128, value_bins=64,
                   pad_tokens=0, gelu_approximate=False)


def build_baseline(cfg: dict) -> keras.Model:
    cfg = {**DEFAULT_CFG, **cfg}
    tokens = keras.Input((enc.N_TOKENS,), dtype="int32", name="tokens")
    legal = keras.Input((enc.N_MOVES,), dtype="float32", name="legal")
    x = BoardEmbedding(cfg["d_model"], cfg["pad_tokens"], name="embed")(tokens)
    for i in range(cfg["n_layers"]):
        x = TransformerBlock(cfg["d_model"], cfg["n_heads"], cfg["ffn_mult"], cfg["dropout"],
                             cfg["gelu_approximate"], name=f"block_{i}")(x)
    x = layers.LayerNormalization(epsilon=1e-5, name="final_ln")(x)
    policy = PolicyHead(cfg["d_policy"], name="policy_head")(x[:, :64, :], legal)
    value = ValueHead(cfg["d_model"], cfg["value_bins"], name="value_head")(x)
    # Identity layers give the outputs stable names for losses / metrics.
    policy = layers.Identity(name="policy", dtype="float32")(policy)
    value = layers.Identity(name="value", dtype="float32")(value)
    return keras.Model({"tokens": tokens, "legal": legal}, {"policy": policy, "value": value}, name="baseline")


@keras.saving.register_keras_serializable(_PKG)
def expected_wp_error(y_true, y_pred):
    """|E[wp]_target - E[wp]_pred| where both are distributions over the value bins."""
    n = ops.shape(y_true)[-1]
    centers = (ops.cast(ops.arange(n), "float32") + 0.5) / ops.cast(n, "float32")
    t = ops.sum(y_true * centers, axis=-1)
    p = ops.sum(ops.softmax(y_pred, axis=-1) * centers, axis=-1)
    return ops.abs(t - p)
