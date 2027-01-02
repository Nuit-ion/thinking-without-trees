"""The judge that is twice as wide, as one function of its weights, written for a TPU (docs/IMAGINATION.md, step 9).

It says what the Keras net of `imagine.build_wide` says, and has the same gradients; tests/test_fastwide.py holds the two against each other. A TPU multiplies
large matrices very fast. In a net of this size most of the time goes into everything else: fetching numbers from the slow memory, putting them back, looking
things up. So here

    the relations between squares are looked up once a step, by a multiplication, and not again for every portion of the boards (`opened`)
    queries, keys and values come out of one multiplication
    the slope of the activation function is worked out along with the function, and the attention keeps one array for the way back instead of three

and chessr/schoollearn.py hands the boards over in portions small enough for the chip's fast memory.

A wide judge that is short and remembers the boards before (chessr/recall.py) is made of the same parts behind another way in, and is written here, too.
"""
from __future__ import annotations

import math

import numpy as np

from . import encoding as enc
from .model import N_RELATIONS, relations_of_tokens

PER_BLOCK, ENDS = 17, 12                                           # arrays of a WideBlock in the order Keras lists them: relations, then its layers' as they were made; of what comes after the blocks


def wide_functions(shapes, by: int, dtype):
    """shapes: of the net's weights in the order of net.variables. by: the policy is divided by its root (PolicyHead.by). dtype: what it calculates in.
    -> opened(p): the weights as `say` wants them, to be made once a step; say(w, z, legal, n): the value's logits of all boards, the policy's of the first n; with state=True also the last state of all.
    For a short judge that remembers (its four matrices of chessr/recall.py, Recall, come first) z is three things: the pictures, what is remembered, the last two moves."""
    import jax
    import jax.numpy as jnp

    from .recall import PROMO
    n_blocks, first = divmod(len(shapes) - ENDS, PER_BLOCK)
    assert first in (2, 4) and tuple(shapes[first])[:2] == (3, N_RELATIONS)
    heads, per = shapes[first][2:]
    wide, f32 = heads * per, jnp.float32
    which = np.zeros((enc.N_TOKENS ** 2, N_RELATIONS), np.float32)
    which[np.arange(enc.N_TOKENS ** 2), relations_of_tokens().reshape(-1)] = 1
    path, slot = np.asarray(enc.MOVE_FROM * 64 + enc.MOVE_TO), np.asarray(enc.MOVE_PROMO_SLOT)

    @jax.custom_vjp
    def gelu(x):
        return slopes(x)[0]

    def slopes(x):
        """x * P(x) and its derivative P(x) + x * p(x), of the normal distribution."""
        y = x.astype(f32)
        p = 0.5 + 0.5 * jax.lax.erf(y * np.float32(math.sqrt(0.5)))
        return (y * p).astype(x.dtype), (p + y * jnp.exp(-0.5 * y * y) * np.float32(1 / math.sqrt(2 * math.pi))).astype(x.dtype)
    gelu.defvjp(slopes, lambda d, g: (g * d,))

    @jax.custom_vjp
    def soft(s):
        """Softmax over the last axis, in `dtype`."""
        s = s - jax.lax.stop_gradient(s.max(-1, keepdims=True))
        e = jnp.exp(s)
        return (e / e.sum(-1, keepdims=True)).astype(dtype)

    def soft_back(a, g):
        a, g = a.astype(f32), g.astype(f32)
        ag = a * g
        return (ag - a * ag.sum(-1, keepdims=True),)
    soft.defvjp(lambda s: (soft(s),) * 2, soft_back)

    def norm(x, gamma, beta):
        """model.HalvesNorm"""
        y = x.astype(f32).reshape(*x.shape[:-1], 2, -1)
        y = y - y.mean(-1, keepdims=True)
        y = y * jax.lax.rsqrt((y * y).mean(-1, keepdims=True) + 1e-5)
        return (y.reshape(x.shape) * gamma + beta).astype(dtype)

    def opened(p):
        def cast(x):
            return x.astype(dtype)
        blocks = []
        for i in range(n_blocks):
            r, g1, b1, qk, qb, kk, kb, vk, vb, ok, ob, g2, b2, f1, c1, f2, c2 = p[first + PER_BLOCK * i:first + PER_BLOCK * (i + 1)]
            near = (jnp.asarray(which, dtype) @ cast(r).transpose(1, 0, 2, 3).reshape(N_RELATIONS, -1)).reshape(enc.N_TOKENS, enc.N_TOKENS, 3, heads, per)
            rq, rk, rv = near[:, :, 0], near[:, :, 1], near[:, :, 2]
            blocks.append({"rq": rq, "rk": rk, "rv": rv, "rr": jnp.einsum("ijhd,ijhd->hij", rq.astype(f32), rk.astype(f32)),
                           "qkv": cast(jnp.concatenate([x.reshape(wide, wide) for x in (qk, kk, vk)], 1)), "qkv_b": cast(jnp.concatenate([x.reshape(-1) for x in (qb, kb, vb)])),
                           "out": cast(ok.reshape(wide, wide)), "out_b": cast(ob), "g1": g1, "b1": b1, "g2": g2, "b2": b2,
                           "f1": cast(f1), "c1": cast(c1), "f2": cast(f2), "c2": cast(c2)})
        g, b, pq, pqb, pk, pkb, pp, ppb, vh, vhb, vo, vob = p[first + PER_BLOCK * n_blocks:]
        return {"first": [cast(x) for x in p[:first]], "blocks": blocks, "g": g, "b": b, "vo": vo, "vob": vob,
                **{k: cast(x) for k, x in (("pq", pq), ("pqb", pqb), ("pk", pk), ("pkb", pkb), ("pp", pp), ("ppb", ppb), ("vh", vh), ("vhb", vhb))}}

    def block(w, x):
        n = x.shape[0]
        y = (norm(x, w["g1"], w["b1"]) @ w["qkv"] + w["qkv_b"]).reshape(n, enc.N_TOKENS, 3, heads, per)
        q, k, v = y[:, :, 0], y[:, :, 1], y[:, :, 2]
        s = (jnp.einsum("bihd,bjhd->bhij", q, k).astype(f32) + jnp.einsum("bihd,ijhd->bhij", q, w["rk"]).astype(f32) +
             jnp.einsum("ijhd,bjhd->bhij", w["rq"], k).astype(f32) + w["rr"])
        a = soft(s * np.float32(1 / math.sqrt(per)))
        o = jnp.einsum("bhij,bjhd->bihd", a, v) + jnp.einsum("bhij,ijhd->bihd", a, w["rv"])
        x = x + (o.reshape(n, enc.N_TOKENS, wide) @ w["out"] + w["out_b"])
        return x + (gelu(norm(x, w["g2"], w["b2"]) @ w["f1"] + w["c1"]) @ w["f2"] + w["c2"])

    def mirrored(x):
        """Every square's state where the other side sees it: the ranks the other way round."""
        return jnp.concatenate([x[:, :64].reshape(-1, 8, 8, x.shape[-1])[:, ::-1].reshape(-1, 64, x.shape[-1]), x[:, 64:]], 1)

    def marks(moves):
        """Recall.marks"""
        out, here = [], np.arange(enc.N_TOKENS)
        for i, at in enumerate((np.where(here < 64, here ^ 56, here), here)):
            move = jnp.maximum(moves[:, i], 0)
            left, reached = ((moves[:, i] >= 0)[:, None] & (at == jnp.asarray(t)[move][:, None]) for t in (enc.MOVE_FROM, enc.MOVE_TO))
            became = jnp.arange(5) == jnp.asarray(PROMO)[move][:, None]
            out += [left[..., None], reached[..., None], reached[..., None] & became[:, None]]
        return jnp.concatenate(out, -1).astype(dtype)

    def way_in(w, z):
        if first == 2:
            z, (more, b) = z.astype(dtype), w["first"]
            return jnp.concatenate([z, z @ more + b], -1)
        (z, memory, moves), (board, before, mark, place) = z, w["first"]
        return z.astype(dtype) @ board + mirrored(memory.astype(dtype)) @ before + marks(moves) @ mark + place

    def say(w, z, legal, n=None, state=False):
        x = way_in(w, z)
        for b in w["blocks"]:
            x = block(b, x)
        x = norm(x, w["g"], w["b"])
        value = gelu(x.astype(f32).mean(1).astype(dtype) @ w["vh"] + w["vhb"]).astype(f32) @ w["vo"] + w["vob"]
        y = x[:n, :64]
        ft = jnp.einsum("bfd,btd->bft", y @ w["pq"] + w["pqb"], y @ w["pk"] + w["pkb"]).astype(f32) / math.sqrt(by)
        new = (y @ w["pp"] + w["ppb"]).astype(f32).reshape(len(y), -1)
        policy = ft.reshape(len(y), -1)[:, path] + jnp.concatenate([new, jnp.zeros_like(new[:, :1])], 1)[:, slot]
        policy = jnp.where(legal[:n] > 0, policy, -1e9)
        return (value, policy, x) if state else (value, policy)
    return opened, say
