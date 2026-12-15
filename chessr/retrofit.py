"""Add thinking loops and a free scratchpad to the trained baseline (after McLeish, Geiping
et al., 2025, "retrofitted recurrence", arXiv 2511.07384).

The baseline's 12 blocks are cut in three, keeping every trained weight:

    tokens -> embed -> blocks 0-3 (prelude) -> e
    loop 1:      s_1 = core(e)                                    core = blocks 4-7
    loop i > 1:  h   = s + inject(LN(e)) + read(s, notes)
                 s  <- s + step_size * (core(h) - h)
    after each loop:  notes <- notes + write(notes, s)
    blocks 8-11 (coda) -> final norm -> heads(policy, value)

Nothing is lost at the start: inject's and read's output layers start at zero, and loop 1 is
the baseline's own pass, so k = 1 plays exactly like the baseline before any training. Later
loops start as small steps (step_size 0.1 per channel, learned), which the untrained baseline
already tolerates (docs/PHASE1C_RETROFIT_PLAN.md has the measurements).

The scratchpad is `n_notes` private vectors. The model reads them with cross-attention before
each loop and writes to them after it. Nothing grades or constrains what it writes; the only
losses are on the move and the value. `wipe_notes` (evaluation only) blanks the notes before
every read, to measure whether the model uses them.

Full-strength variant (probe 7, model config "full_steps"): every loop is a whole pass,
s <- core(h), with no step size to shrink. The training model then takes the loop count k as an
input (one per batch, up to "max_loops", all loops with gradient) and is graded on the last loop
only; the input pipeline draws k and never below 2 (train_baseline.with_loop_curriculum).
"""
from __future__ import annotations

import keras
import numpy as np
from keras import layers, ops

from . import encoding as enc
from .model import BoardEmbedding, PolicyHead, TransformerBlock, ValueHead

_PKG = "chessr"


@keras.saving.register_keras_serializable(_PKG)
class LoopCore(layers.Layer):
    """call(e) -> states (B, R, 68, d) at each readout (training: static unroll, full gradient);
    call(e, k) -> state (B, 68, d) after k loops (k >= 1, one value per batch). With max_loops, the
    training pass can be differentiated: loops past k are skipped, so k must not exceed max_loops."""

    def __init__(self, d_model: int, n_heads: int, n_core: int = 4, ffn_mult: int = 4, dropout: float = 0.0,
                 readouts: list[int] | None = None, n_notes: int = 16, step_init: float = 0.1,
                 wipe_notes: bool = False, full_steps: bool = False, max_loops: int | None = None, **kw):
        super().__init__(**kw)
        self.full_steps, self.max_loops = full_steps, max_loops
        self.d_model, self.n_heads, self.n_core, self.ffn_mult = d_model, n_heads, n_core, ffn_mult
        self.dropout, self.n_notes, self.step_init, self.wipe_notes = dropout, n_notes, step_init, wipe_notes
        self.readouts = sorted(int(r) for r in (readouts or [1, 2, 4, 8]))
        self.blocks = [TransformerBlock(d_model, n_heads, ffn_mult, dropout, name=f"core_{i}") for i in range(n_core)]

        def ln(name):
            return layers.LayerNormalization(epsilon=1e-5, name=name)
        self.inject_ln, self.state_ln = ln("inject_ln"), ln("state_ln")
        self.notes_ln, self.write_ln = ln("notes_ln"), ln("write_ln")
        self.inject = layers.Dense(d_model, kernel_initializer="zeros", name="inject")
        self.read = layers.MultiHeadAttention(n_heads, d_model // n_heads, name="read")
        self.read_out = layers.Dense(d_model, kernel_initializer="zeros", name="read_out")
        self.write = layers.MultiHeadAttention(n_heads, d_model // n_heads, name="write")

    def build(self, e_shape, k_shape=None):
        b, d = e_shape[0], self.d_model
        notes = (b, self.n_notes, d)
        for layer in (*self.blocks, self.inject_ln, self.state_ln, self.write_ln, self.inject, self.read_out):
            layer.build(e_shape)
        self.notes_ln.build(notes)
        self.read.build(e_shape, notes)
        self.write.build(notes, e_shape)
        self.note_emb = self.add_weight(shape=(self.n_notes, d), initializer="random_normal", name="note_emb")
        if not self.full_steps:
            self.step_size = self.add_weight(shape=(d,), name="step_size",
                                             initializer=keras.initializers.Constant(self.step_init))

    # ------------------------------------------------------------------ pieces
    def core(self, h, training):
        for b in self.blocks:
            h = b(h, training=training)
        return h

    def blank(self, e):
        return ops.broadcast_to(ops.cast(self.note_emb, e.dtype)[None], (ops.shape(e)[0], self.n_notes, self.d_model))

    def take_notes(self, notes, s, training):
        s = self.write_ln(s)
        return notes + self.write(self.notes_ln(notes), s, training=training)

    def think(self, s, e, notes, training):
        """One loop after the first."""
        h = s + self.inject(self.inject_ln(e))
        seen = self.notes_ln(self.blank(e) if self.wipe_notes else notes)
        h = h + self.read_out(self.read(self.state_ln(s), seen, training=training))
        if self.full_steps:
            return self.core(h, training)
        return s + ops.cast(self.step_size, s.dtype) * (self.core(h, training) - h)

    # ------------------------------------------------------------------ passes
    def call(self, e, k=None, training=None):
        s = self.core(e, training)
        notes = self.take_notes(self.blank(e), s, training)
        if k is None:
            out = [s] if 1 in self.readouts else []
            for i in range(2, self.readouts[-1] + 1):
                s = self.think(s, e, notes, training)
                if i < self.readouts[-1]:
                    notes = self.take_notes(notes, s, training)
                if i in self.readouts:
                    out.append(s)
            return ops.stack(out, axis=1)
        k = ops.cast(ops.reshape(k, (-1,))[0], "int32")

        def body(i, carry):
            s, notes = carry
            s = ops.cast(self.think(s, e, notes, training), s.dtype)
            return s, ops.cast(self.take_notes(notes, s, training), notes.dtype)
        if training and self.max_loops:     # a while loop has no reverse gradient: unroll and skip
            for i in range(1, self.max_loops):
                s, notes = ops.cond(i < k, lambda s=s, n=notes: body(i, (s, n)), lambda s=s, n=notes: (s, n))
            return s
        return ops.fori_loop(1, k, body, (s, notes))[0]

    def compute_output_spec(self, e, k=None, training=None):
        shape = tuple(e.shape)
        if k is None:
            shape = (shape[0], len(self.readouts)) + shape[1:]
        return keras.KerasTensor(shape, dtype=self.compute_dtype)

    def get_config(self):
        return {**super().get_config(), "d_model": self.d_model, "n_heads": self.n_heads, "n_core": self.n_core,
                "ffn_mult": self.ffn_mult, "dropout": self.dropout, "readouts": self.readouts,
                "n_notes": self.n_notes, "step_init": self.step_init, "wipe_notes": self.wipe_notes,
                "full_steps": self.full_steps, "max_loops": self.max_loops}


RETROFIT_CFG = dict(d_model=256, n_prelude=4, n_core=4, n_coda=4, n_heads=8, ffn_mult=4, dropout=0.0,
                    d_policy=128, value_bins=64, readouts=[1, 2, 4, 8], n_notes=16, step_init=0.1,
                    full_steps=False, max_loops=None, rep=False)


def _inputs():
    return (keras.Input((enc.N_TOKENS,), dtype="int32", name="tokens"),
            keras.Input((enc.N_MOVES,), dtype="float32", name="legal"))


def _coda(m: keras.Model):
    out = []
    while any(l.name == f"coda_{len(out)}" for l in m.layers):
        out.append(m.get_layer(f"coda_{len(out)}"))
    return out


def build_retrofit(cfg: dict) -> keras.Model:
    """Training model: policy (B, R, N_MOVES) and value (B, R, bins), one row per readout. With
    "max_loops" instead: an ordinary k-input model, policy (B, N_MOVES) and value (B, bins)."""
    cfg = {**RETROFIT_CFG, **cfg}
    d, args = cfg["d_model"], (cfg["d_model"], cfg["n_heads"], cfg["ffn_mult"], cfg["dropout"])
    tokens, legal = _inputs()
    e = BoardEmbedding(d, rep=cfg["rep"], name="embed")(tokens)
    for i in range(cfg["n_prelude"]):
        e = TransformerBlock(*args, name=f"prelude_{i}")(e)
    core = LoopCore(d, cfg["n_heads"], cfg["n_core"], cfg["ffn_mult"], cfg["dropout"], cfg["readouts"],
                    cfg["n_notes"], cfg["step_init"], full_steps=cfg["full_steps"], max_loops=cfg["max_loops"],
                    name="core")
    coda = [TransformerBlock(*args, name=f"coda_{i}") for i in range(cfg["n_coda"])]
    final_ln = layers.LayerNormalization(epsilon=1e-5, name="final_ln")
    policy_head = PolicyHead(cfg["d_policy"], name="policy_head")
    value_head = ValueHead(d, cfg["value_bins"], name="value_head")
    if cfg["max_loops"]:
        k = keras.Input((1,), dtype="int32", name="k")
        x = core(e, k)
        for block in coda:
            x = block(x)
        x = final_ln(x)
        outputs = {"policy": layers.Identity(name="policy", dtype="float32")(policy_head(x[:, :64, :], legal)),
                   "value": layers.Identity(name="value", dtype="float32")(value_head(x))}
        return keras.Model({"tokens": tokens, "legal": legal, "k": k}, outputs, name="retrofit_k")
    states = core(e)
    ps, vs = [], []
    for r in range(len(cfg["readouts"])):
        x = states[:, r]
        for block in coda:
            x = block(x)
        x = final_ln(x)
        ps.append(policy_head(x[:, :64, :], legal))
        vs.append(value_head(x))
    outputs = {"policy": layers.Identity(name="policy", dtype="float32")(ops.stack(ps, axis=1)),
               "value": layers.Identity(name="value", dtype="float32")(ops.stack(vs, axis=1))}
    return keras.Model({"tokens": tokens, "legal": legal}, outputs, name="retrofit")


def load_baseline_weights(model: keras.Model, baseline: keras.Model) -> None:
    """Copy every weight of a baseline (model.build_baseline) into a retrofit model. From another
    retrofit model, copy what its first loop uses: the loop connections and notes start fresh."""
    if any(l.name == "core" for l in baseline.layers):
        for b, src in zip(model.get_layer("core").blocks, baseline.get_layer("core").blocks, strict=True):
            b.set_weights(src.get_weights())
        for l in model.layers:
            if l.name.startswith(("prelude_", "coda_")) or l.name in ("final_ln", "policy_head", "value_head"):
                l.set_weights(baseline.get_layer(l.name).get_weights())
        _copy_embedding(model.get_layer("embed"), baseline.get_layer("embed"))
        return
    n_pre = sum(l.name.startswith("prelude_") for l in model.layers)
    core, coda = model.get_layer("core").blocks, _coda(model)
    targets = [model.get_layer(f"prelude_{i}") for i in range(n_pre)] + list(core) + coda
    n_base = sum(l.name.startswith("block_") for l in baseline.layers)
    if n_base != len(targets):
        raise ValueError(f"the baseline has {n_base} blocks, the retrofit {len(targets)}")
    for i, t in enumerate(targets):
        t.set_weights(baseline.get_layer(f"block_{i}").get_weights())
    for name in ("embed", "final_ln", "policy_head", "value_head"):
        model.get_layer(name).set_weights(baseline.get_layer(name).get_weights())


def _copy_embedding(dst, src) -> None:
    """Into an embedding with repetition input, the "seen before" values start equal to the plain
    side-to-move values, so the model plays the same until it learns a use for them."""
    w = src.get_weights()
    if dst.rep and not src.rep:
        w = [np.concatenate([x, x[-2:]]) if x.shape[0] == enc.VOCAB_SIZE else x for x in w]
    dst.set_weights(w)


def add_repetition_input(model: keras.Model) -> keras.Model:
    """The same k-input model (config "max_loops") with repetition input and every weight kept."""
    if model.get_layer("embed").rep:
        return model
    cfg = model.get_config()
    for l in cfg["layers"]:
        if l["name"] == "embed":
            l["config"]["rep"] = True
    new = keras.Model.from_config(cfg)
    for l in new.layers:
        if l.name == "embed":
            _copy_embedding(l, model.get_layer("embed"))
        else:
            l.set_weights(model.get_layer(l.name).get_weights())
    return new


def retrofit_play_model(m: keras.Model) -> keras.Model:
    """k-input model sharing a retrofit model's layers."""
    g = m.get_layer
    tokens, legal = _inputs()
    k = keras.Input((1,), dtype="int32", name="k")
    x = g("embed")(tokens)
    for i in range(sum(l.name.startswith("prelude_") for l in m.layers)):
        x = g(f"prelude_{i}")(x)
    x = g("core")(x, k)
    for block in _coda(m):
        x = block(x)
    x = g("final_ln")(x)
    outputs = {"policy": layers.Identity(name="policy", dtype="float32")(g("policy_head")(x[:, :64, :], legal)),
               "value": layers.Identity(name="value", dtype="float32")(g("value_head")(x))}
    return keras.Model({"tokens": tokens, "legal": legal, "k": k}, outputs, name="retrofit_play")
