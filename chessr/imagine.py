"""A learned imagination: picture the board after a move, inside the model's own inner state.

A trained model (a retrofit checkpoint at one look, i.e. 12 blocks in a row) is cut after `cut` blocks
and frozen:   encode(tokens) -> z (B, 68, d)      judge(z) -> final features, win probability, policy

Trained here:  step(z, move) -> z' , the state encode would give for the board after the move, seen from
the side to move there; and read(z) -> the board, the other slots and the legal moves, as a check on what a
state pictures. step is applied to its own output to imagine further ahead.

Nothing knows the rules of chess. What is built in: the board is seen from the mover's side, so after a
move the squares are mirrored (sq ^ 56); and the move is shown to the module as marks on its two squares.
"""
from __future__ import annotations

import keras
import numpy as np
from keras import layers, ops

from . import encoding as enc
from .model import PolicyHead, RelatedBlock, TransformerBlock

_PKG = "chessr"
MIRROR = np.array([s ^ 56 for s in range(64)] + [64, 65, 66, 67], np.int32)
SLOTS = {"castling": (64, 16), "ep": (65, 9), "clock": (66, 101), "side": (67, 2)}


@keras.saving.register_keras_serializable(_PKG)
class Step(layers.Layer):
    """(z (B, 68, d), move (B,) vocabulary id in the mover's frame) -> z after the move."""

    def __init__(self, d_model: int = 256, n_heads: int = 8, n_blocks: int = 4, ffn_mult: int = 4, **kw):
        super().__init__(**kw)
        self.d_model, self.n_heads, self.n_blocks, self.ffn_mult = d_model, n_heads, n_blocks, ffn_mult
        self.inp = layers.Dense(d_model, name="inp")
        self.ln_in = layers.LayerNormalization(epsilon=1e-5, name="ln_in")
        self.blocks = [TransformerBlock(d_model, n_heads, ffn_mult, name=f"b{i}") for i in range(n_blocks)]
        self.ln_out = layers.LayerNormalization(epsilon=1e-5, name="ln_out")
        self.out = layers.Dense(d_model, name="out")
        promo = np.where(enc.MOVE_PROMO_SLOT == 256, 4, enc.MOVE_PROMO_SLOT % 4)
        self.frm, self.to, self.promo = (ops.convert_to_tensor(x, "int32") for x in (enc.MOVE_FROM, enc.MOVE_TO, promo))

    def build(self, z_shape, move_shape=None):
        d = self.d_model
        for l in (self.ln_in, self.inp, *self.blocks, self.ln_out, self.out):
            l.build(z_shape)
        self.slot = self.add_weight(shape=(68, d), initializer=keras.initializers.RandomNormal(stddev=0.02), name="slot")
        self.mark = self.add_weight(shape=(2 + 5, d), initializer=keras.initializers.RandomNormal(stddev=0.5), name="mark")

    def call(self, z, move):
        move = ops.cast(ops.reshape(move, (-1,)), "int32")
        pos = ops.arange(68)[None, :]
        frm, to, promo = (ops.take(t, move, axis=0)[:, None] for t in (self.frm, self.to, self.promo))
        mark = ops.cast(self.mark, z.dtype)
        here = ops.cast(ops.equal(pos, frm), z.dtype)[..., None]
        there = ops.cast(ops.equal(pos, to), z.dtype)[..., None]
        h = self.inp(self.ln_in(z)) + here * mark[0] + there * (mark[1] + ops.take(mark[2:], promo, axis=0))
        h = ops.take(h, ops.convert_to_tensor(MIRROR), axis=1) + ops.cast(self.slot, z.dtype)
        for b in self.blocks:
            h = b(h)
        return self.out(self.ln_out(h))

    def compute_output_spec(self, z, move):
        return keras.KerasTensor(z.shape, dtype=self.compute_dtype)

    def get_config(self):
        return {**super().get_config(), "d_model": self.d_model, "n_heads": self.n_heads, "n_blocks": self.n_blocks,
                "ffn_mult": self.ffn_mult}


def build_step(d: int = 256, n_heads: int = 8, n_blocks: int = 4) -> keras.Model:
    z, move = keras.Input((68, d), name="z"), keras.Input((), dtype="int32", name="move")
    return keras.Model([z, move], Step(d, n_heads, n_blocks, name="step")(z, move), name="imagination")


def build_read(d: int = 256, d_policy: int = 128) -> keras.Model:
    """State -> logits: board (B, 64, 13), castling, ep, clock, side, and legal (B, N_MOVES)."""
    z = keras.Input((68, d), name="z")
    h = layers.LayerNormalization(epsilon=1e-5, name="ln")(z)
    h = layers.Dense(2 * d, activation="gelu", name="hidden")(h)

    def f32(x, name):
        return layers.Identity(name=name, dtype="float32")(x)
    out = {"board": f32(layers.Dense(13, name="board_d")(h[:, :64]), "board")}
    for name, (slot, n) in SLOTS.items():
        out[name] = f32(layers.Dense(n, name=name + "_d")(h[:, slot]), name)
    every = layers.Lambda(lambda t: ops.ones((ops.shape(t)[0], enc.N_MOVES), "float32"), output_shape=(enc.N_MOVES,), name="every")(z)
    out["legal"] = f32(PolicyHead(d_policy, name="legal_d")(h[:, :64], every), "legal")
    return keras.Model(z, out, name="read")


def build_rules(d: int = 256, n_blocks: int = 2, d_policy: int = 128, by_pawn: bool = True) -> keras.Model:
    """A closer look at a pictured board (step 6b): corrections, 0 at the start, to what `read` says about the legal moves
    (B, N_MOVES) and to what dreamer.build_check says about a check (B,). by_pawn: every promotion gets a correction of its own,
    from the square the pawn stands on. The move head adds up from-square x to-square and to-square x new piece, so it cannot
    say that the pawn may promote here while the king next to it may only step here."""
    z = keras.Input((68, d), name="z")
    h = layers.Dense(d, name="inp")(layers.LayerNormalization(epsilon=1e-5, name="ln_in")(z))
    for i in range(n_blocks):
        h = TransformerBlock(d, 8, name=f"b{i}")(h)
    h = layers.LayerNormalization(epsilon=1e-5, name="ln_out")(h)
    every = layers.Lambda(lambda t: ops.ones((ops.shape(t)[0], enc.N_MOVES), "float32"), output_shape=(enc.N_MOVES,), name="every")(z)
    head = PolicyHead(d_policy, name="legal_d")
    legal = head(h[:, :64], every)
    for l in (head.q, head.promo):
        l.kernel.assign(np.zeros(l.kernel.shape, "float32"))
    if by_pawn:
        at = np.array([12 * f + 4 * (t % 8 - f + 1) + enc.PROMO_PIECES.index(p) for f, t, p in ((m[0] % 8, m[1], m[2]) for m in enc.MOVES) if p])
        first = enc.N_MOVES - len(at)                                    # promotions stand at the end of the list of moves
        assert all(m[2] for m in enc.MOVES[first:]) and len(set(at)) == len(at)

        def add(t):
            own = ops.cast(ops.take(ops.reshape(t[1], (-1, 96)), at, axis=1), t[0].dtype)
            return ops.concatenate([t[0][:, :first], t[0][:, first:] + own], 1)
        own = layers.Dense(12, kernel_initializer="zeros", name="promote_d")(h[:, 48:56])       # 3 directions x 4 pieces
        legal = layers.Lambda(add, output_shape=(enc.N_MOVES,), name="promote")([legal, own])
    check = layers.Dense(1, kernel_initializer="zeros", name="check_d")(layers.GlobalAveragePooling1D(name="mean")(h[:, :64]))
    return keras.Model(z, {"legal": layers.Identity(name="legal", dtype="float32")(legal),
                           "check": layers.Identity(name="check", dtype="float32")(check[:, 0])}, name="rules")


def load_rules(path, d: int = 256) -> keras.Model:
    """As scripts/train_rules.py saved it: blocks, a0, a1, ... and by_pawn if the promotions have corrections of their own."""
    z = np.load(path)
    net, w = build_rules(d, int(z["blocks"]), by_pawn="by_pawn" in z.files), [z[f"a{i}"] for i in range(sum(k[0] == "a" for k in z.files))]
    assert [x.shape for x in w] == [tuple(v.shape) for v in net.variables]
    for v, x in zip(net.variables, w):
        v.assign(x)
    return net


def judge_arrays(net: keras.Model, path) -> list[np.ndarray]:
    """The weights of a judge from its file, in the order of net.variables. a0, a1, ...: what every judge has; r0, r1, ...: the relations between
    squares, a block each (step 8). A judge without them, in a net that has them, gets zeros: it stays the judge it is."""
    with np.load(path) as z:
        a, r = ([z[f"{c}{i}"] for i in range(sum(k[0] == c for k in z.files))] for c in "ar")
    mine = [v.name == "relations" for v in net.variables]
    if r and sum(mine) != len(r) or len(a) != len(mine) - sum(mine):
        raise ValueError(f"{path}: {len(a)} arrays and {len(r)} of relations, the net has {len(mine) - sum(mine)} and {sum(mine)}")
    a, r = iter(a), iter(r or [np.zeros(v.shape, np.float32) for v, x in zip(net.variables, mine) if x])
    out = [next(r if x else a) for x in mine]
    assert [x.shape for x in out] == [tuple(v.shape) for v in net.variables], path
    return out


def save_judge(net: keras.Model, arrays, path):
    """The file judge_arrays reads."""
    mine = [v.name == "relations" for v in net.variables]
    assert len(mine) == len(arrays)
    a, r = ([np.asarray(x, np.float32) for x, m in zip(arrays, mine) if m == want] for want in (False, True))
    np.savez(path, **{f"a{i}": x for i, x in enumerate(a)}, **{f"r{i}": x for i, x in enumerate(r)})


def has_relations(path) -> bool:
    with np.load(path) as z:
        return "r0" in z.files


def split(model: keras.Model, cut: int, related: bool = False):
    """The frozen halves of a k-input retrofit model at one look: encode, judge. related: the judge's blocks get relations between squares, all zero
    (its layers are its own then, not the model's)."""
    names = [l.name for l in model.layers]

    def part(p):
        return [model.get_layer(n) for n in sorted((n for n in names if n.startswith(p)), key=lambda n: int(n.split("_")[1]))]
    blocks = part("prelude_") + list(model.get_layer("core").blocks) + part("coda_")
    d = blocks[0].d_model
    tokens = keras.Input((68,), dtype="int32", name="tokens")
    x = model.get_layer("embed")(tokens)
    for b in blocks[:cut]:
        x = b(x)
    encode = keras.Model(tokens, x, name="encode")
    z, legal = keras.Input((68, d), name="z"), keras.Input((enc.N_MOVES,), name="legal")
    x, plain = z, blocks[cut:]
    if related:
        blocks = blocks[:cut] + [RelatedBlock(**{**b.get_config(), "name": b.name}) for b in plain]
    for b in blocks[cut:]:
        x = b(x)
    for b, old in zip(blocks[cut:], plain if related else []):
        for v, w in zip([v for v in b.variables if v.name != "relations"], old.variables):
            assert v.shape == w.shape
            v.assign(w)
    x = model.get_layer("final_ln")(x)
    judge = keras.Model([z, legal], {"feat": x, "value": layers.Identity(name="value", dtype="float32")(model.get_layer("value_head")(x)),
                                     "policy": layers.Identity(name="policy", dtype="float32")(model.get_layer("policy_head")(x[:, :64], legal))},
                        name="judge")
    encode.trainable = judge.trainable = False
    return encode, judge
