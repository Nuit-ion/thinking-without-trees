"""DeepMind's 9M searchless chess model (behavioural cloning), rebuilt in Keras.

Source: google-deepmind/searchless_chess ("Amortized Planning with Large-Scale Transformers:
A Case Study on Chess", Ruoss et al., NeurIPS 2024). Weights: checkpoint
9M_behavioral_cloning.zip, licensed CC-BY 4.0 (credit DeepMind when publishing results).
The code here is our own; it follows their published transformer.py.

The released checkpoint is a Flax version of the model, not the Haiku code in the repository.
Tokens are in the repository's order, but the input is the 77 FEN tokens alone: no right shift
and no placeholder for the move. The move is read at token 76, the last one. (The checkpoint
has 78 learned positions; the 78th still has its initial size, so it was never trained.)
Checked on DeepMind's behavioural-cloning test set: 99% of the probability is on legal moves
and 48% of the moves match (the paper's ablation table gives 56.7% for this kind of model).

    input    77 FEN characters: side ('w'/'b'), 64 squares (rank 8 to 1, '.' for empty),
             castling (4, '.'-padded), en passant (2), halfmove clock (3), fullmove (3)
    embed    31-character vocab x sqrt(256) + learned positions
    blocks   8 x pre-LayerNorm (eps 1e-6): 8-head attention, no bias, no mask;
             gated MLP silu(x W1) * (x W2) W3, width 1024, no bias
    head     LayerNorm, Dense(1968) with bias, read at the last position

Moves use DeepMind's list of 1968 UCI strings (absolute colours, not mirrored);
dm_index / our_index convert to and from chessr.encoding's side-to-move vocabulary.
"""
from __future__ import annotations

import math
from pathlib import Path

import chess
import keras
import numpy as np
from keras import layers, ops

from . import encoding as enc

_PKG = "chessr"
CHARS = list("0123456789abcdefghpnrkqPBNRQKw.")
CHAR_INDEX = {c: i for i, c in enumerate(CHARS)}
SEQ_LEN = 77
DM_CFG = dict(d_model=256, n_layers=8, n_heads=8, ffn=1024, eps=1e-6)


# --------------------------------------------------------------------------- tokens and moves
def tokenize(fen: str) -> np.ndarray:
    """FEN -> 77 token ids."""
    parts = fen.split()
    if len(parts) == 4:
        parts += ["0", "1"]
    board, side, castling, ep, half, full = parts
    out = [CHAR_INDEX[side]]
    for c in board.replace("/", ""):
        out += [CHAR_INDEX["."]] * int(c) if c in "12345678" else [CHAR_INDEX[c]]
    out += [CHAR_INDEX[c] for c in castling] + [CHAR_INDEX["."]] * (4 - len(castling)) if castling != "-" \
        else [CHAR_INDEX["."]] * 4
    out += [CHAR_INDEX["."]] * 2 if ep == "-" else [CHAR_INDEX[c] for c in ep]
    out += [CHAR_INDEX[c] for c in half[:3].ljust(3, ".")] + [CHAR_INDEX[c] for c in full[:3].ljust(3, ".")]
    assert len(out) == SEQ_LEN, fen
    return np.asarray(out, np.int32)


def _dm_moves() -> list[str]:
    moves = []
    board = chess.BaseBoard.empty()
    for sq in range(64):
        nxt = []
        board.set_piece_at(sq, chess.Piece.from_symbol("Q"))
        nxt += board.attacks(sq)
        board.set_piece_at(sq, chess.Piece.from_symbol("N"))
        nxt += board.attacks(sq)
        board.remove_piece_at(sq)
        moves += [chess.square_name(sq) + chess.square_name(n) for n in nxt]
    files = "abcdefgh"
    for rank, nxt_rank in (("2", "1"), ("7", "8")):
        for i, f in enumerate(files):
            moves += [f"{f}{rank}{f}{nxt_rank}{p}" for p in "qrbn"]
            if f > "a":
                moves += [f"{f}{rank}{files[i - 1]}{nxt_rank}{p}" for p in "qrbn"]
            if f < "h":
                moves += [f"{f}{rank}{files[i + 1]}{nxt_rank}{p}" for p in "qrbn"]
    return moves


DM_MOVES = _dm_moves()
N_DM_MOVES = len(DM_MOVES)                       # 1968
DM_INDEX = {m: i for i, m in enumerate(DM_MOVES)}


def dm_index(move: chess.Move) -> int:
    return DM_INDEX[move.uci()]


def our_to_dm(our_idx: int, turn: chess.Color) -> int:
    """chessr.encoding vocab id (side-to-move frame) -> DeepMind move id."""
    return DM_INDEX[enc.index_to_move(our_idx, turn).uci()]


def legal_mask(board: chess.Board) -> np.ndarray:
    m = np.zeros(N_DM_MOVES, np.float32)
    m[[DM_INDEX[mv.uci()] for mv in board.legal_moves]] = 1.0
    return m


# --------------------------------------------------------------------------- layers
@keras.saving.register_keras_serializable(_PKG)
class DMEmbedding(layers.Layer):
    """Token embedding x sqrt(d) plus learned positions, for the 77 FEN tokens."""

    def __init__(self, d_model: int = 256, **kw):
        super().__init__(**kw)
        self.d_model = d_model

    def build(self, tokens_shape):
        self.tok = self.add_weight(shape=(len(CHARS), self.d_model), initializer="random_normal", name="tok")
        self.pos = self.add_weight(shape=(SEQ_LEN, self.d_model), initializer="random_normal", name="pos")

    def call(self, tokens):
        x = ops.take(self.tok, ops.cast(tokens, "int32"), axis=0) * math.sqrt(self.d_model)
        return x + self.pos[None]

    def get_config(self):
        return {**super().get_config(), "d_model": self.d_model}


@keras.saving.register_keras_serializable(_PKG)
class DMBlock(layers.Layer):
    """Pre-LayerNorm block: attention (no bias, no mask) and a SiLU-gated MLP (no bias)."""

    def __init__(self, d_model: int = 256, n_heads: int = 8, ffn: int = 1024, eps: float = 1e-6, **kw):
        super().__init__(**kw)
        self.d_model, self.n_heads, self.ffn, self.eps = d_model, n_heads, ffn, eps
        self.ln1 = layers.LayerNormalization(epsilon=eps)
        self.ln2 = layers.LayerNormalization(epsilon=eps)

    def build(self, x_shape):
        d, h = self.d_model, self.n_heads
        hd = d // h
        self.ln1.build(x_shape)
        self.ln2.build(x_shape)
        w = lambda shape, name: self.add_weight(shape=shape, initializer="glorot_uniform", name=name)  # noqa: E731
        self.wq, self.wk, self.wv = w((d, h, hd), "query"), w((d, h, hd), "key"), w((d, h, hd), "value")
        self.wo = w((h, hd, d), "out")
        self.w1, self.w2, self.w3 = w((d, self.ffn), "gate"), w((d, self.ffn), "up"), w((self.ffn, d), "down")

    def call(self, x):
        a = self.ln1(x)
        q = ops.einsum("btd,dhk->bthk", a, ops.cast(self.wq, a.dtype))
        k = ops.einsum("btd,dhk->bthk", a, ops.cast(self.wk, a.dtype))
        v = ops.einsum("btd,dhk->bthk", a, ops.cast(self.wv, a.dtype))
        logits = ops.einsum("bthk,bThk->bhtT", q, k) / math.sqrt(self.d_model // self.n_heads)
        att = ops.cast(ops.softmax(ops.cast(logits, "float32"), axis=-1), v.dtype)
        x = x + ops.einsum("bthk,hkd->btd", ops.einsum("bhtT,bThk->bthk", att, v), ops.cast(self.wo, v.dtype))
        m = self.ln2(x)
        g = ops.matmul(m, ops.cast(self.w1, m.dtype))
        u = ops.matmul(m, ops.cast(self.w2, m.dtype))
        return x + ops.matmul(ops.silu(g) * u, ops.cast(self.w3, m.dtype))

    def get_config(self):
        return {**super().get_config(), "d_model": self.d_model, "n_heads": self.n_heads, "ffn": self.ffn,
                "eps": self.eps}


@keras.saving.register_keras_serializable(_PKG)
class MaskIllegal(layers.Layer):
    def call(self, logits, legal):
        return ops.where(legal > 0, logits, ops.full_like(logits, -1e9))


def build_dm9m(cfg: dict | None = None) -> keras.Model:
    """The plain (non-looped) model: tokens (B, 77) + legal (B, 1968) -> policy logits, with
    illegal moves masked to -1e9."""
    cfg = {**DM_CFG, **(cfg or {})}
    tokens = keras.Input((SEQ_LEN,), dtype="int32", name="tokens")
    legal = keras.Input((N_DM_MOVES,), dtype="float32", name="legal")
    x = DMEmbedding(cfg["d_model"], name="embed")(tokens)
    for i in range(cfg["n_layers"]):
        x = DMBlock(cfg["d_model"], cfg["n_heads"], cfg["ffn"], cfg["eps"], name=f"block_{i}")(x)
    x = layers.LayerNormalization(epsilon=cfg["eps"], name="final_ln")(x)
    logits = layers.Dense(N_DM_MOVES, dtype="float32", name="head")(x[:, -1])
    policy = MaskIllegal(name="policy", dtype="float32")(logits, legal)
    return keras.Model({"tokens": tokens, "legal": legal}, {"policy": policy}, name="dm9m")


def load_dm9m_weights(model: keras.Model, npz_path: str | Path) -> None:
    """Copy the checkpoint (exported to .npz by scripts/import_searchless.py) into the model."""
    raw = {k.replace("|", "/"): v for k, v in np.load(npz_path).items()}
    p = lambda k: raw["params/" + k]  # noqa: E731
    model.get_layer("embed").set_weights([p("Embed_0/embedding/value"), p("Embed_1/embedding/value")[:SEQ_LEN]])
    for i in range(len([l for l in model.layers if l.name.startswith("block_")])):
        b = model.get_layer(f"block_{i}")
        A = f"MultiHeadDotProductAttention_{i}/"
        b.ln1.set_weights([p(f"LayerNorm_{2 * i}/scale"), p(f"LayerNorm_{2 * i}/bias")])
        b.ln2.set_weights([p(f"LayerNorm_{2 * i + 1}/scale"), p(f"LayerNorm_{2 * i + 1}/bias")])
        b.wq.assign(p(A + "query/kernel"))
        b.wk.assign(p(A + "key/kernel"))
        b.wv.assign(p(A + "value/kernel"))
        b.wo.assign(p(A + "out/kernel"))
        b.w1.assign(p(f"Dense_{3 * i}/kernel/value"))
        b.w2.assign(p(f"Dense_{3 * i + 1}/kernel/value"))
        b.w3.assign(p(f"Dense_{3 * i + 2}/kernel/value"))
    n = len([l for l in model.layers if l.name.startswith("block_")])
    model.get_layer("final_ln").set_weights([p(f"LayerNorm_{2 * n}/scale"), p(f"LayerNorm_{2 * n}/bias")])
    model.get_layer("head").set_weights([p("Dense_24/kernel/value"), p("Dense_24/bias")])
