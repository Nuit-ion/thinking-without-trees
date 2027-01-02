"""The wide judge written for the TPU (chessr/fastwide.py) says what the Keras net says, and its gradients are the same."""
import os

os.environ.setdefault("KERAS_BACKEND", "jax")

import numpy as np
import pytest

from chessr import encoding as enc


def little(policy="float32", seed=0):
    """A small net like the wide judge, with weights drawn by lot, also those that begin at zero."""
    import keras
    from chessr.imagine import build_wide
    before = keras.config.dtype_policy()
    keras.config.set_dtype_policy(policy)
    try:
        net = build_wide(d=16, n_heads=2, ffn_mult=4, n_blocks=3, d_value=12, n_bins=8, d_policy=10)
    finally:
        keras.config.set_dtype_policy(before)
    rng = np.random.default_rng(seed)
    for v in net.variables:
        size = 1.0 if v.name == "gamma" else max(v.shape[0], 4) ** -0.5
        v.assign(rng.normal(0 if v.name != "gamma" else 1, 0.2 if v.name == "gamma" else size, v.shape).astype(np.float32))
    return net


def boards(n, seed=1):
    rng = np.random.default_rng(seed)
    legal = (rng.random((n, enc.N_MOVES)) < 0.02).astype(np.float32)
    legal[:, 0] = 1
    return rng.normal(0, 1, (n, 68, 16)).astype(np.float32), legal


@pytest.mark.parametrize("precision", ["float32", "mixed_bfloat16"])
@pytest.mark.parametrize("short", [False, True])
def test_it_says_and_learns_the_same(precision, short):
    """short: a judge with two blocks that remembers the boards before."""
    import jax
    import jax.numpy as jnp
    from chessr.fastwide import wide_functions
    from chessr.recall import build_short
    net, (z, legal), exact, rng = little(precision), boards(7), precision == "float32", np.random.default_rng(2)
    if short:
        net, moves = build_short(net, 2), rng.integers(0, enc.N_MOVES, (7, 2)).astype(np.int32)
        for v in net.variables:
            v.assign(rng.normal(1 if v.name == "gamma" else 0, 0.2 if v.name == "gamma" else max(v.shape[0], 4) ** -0.5, v.shape).astype(np.float32))
        pawn = np.flatnonzero(enc.MOVE_PROMO_SLOT != 256)
        moves[:3, 1], moves[3:5, 0], moves[5, 1] = -1, pawn[[3, 40]], pawn[7]                      # at the beginning there is no move before the last one; and some pawns become something
        z = (z, rng.normal(0, 1, (7, 68, 64)).astype(np.float32), moves)
    p = [jnp.asarray(v.value) for v in net.variables]
    opened, say = wide_functions([v.shape for v in net.variables], 10, jnp.float32 if exact else jnp.bfloat16)
    a, b = rng.normal(0, 1, (7, 8)).astype(np.float32), np.where(legal[:4] > 0, rng.normal(0, 1, (4, enc.N_MOVES)), 0).astype(np.float32)
    c = rng.normal(0, 0.1, (7, 68, 32)).astype(np.float32)

    def asked(value, policy, state):
        state = state.astype(jnp.float32)
        return (value * a).sum() + (policy * b).sum() + (state * c).sum(), (value, policy, state)

    def slow(p):
        out = net.stateless_call(p, [], [*(z if short else [z]), legal])[0]
        return asked(out["value"], out["policy"][:4], out["feat"])
    (_, want), gw = jax.jit(jax.value_and_grad(slow, has_aux=True))(p)
    (_, got), gg = jax.jit(jax.value_and_grad(lambda p: asked(*say(opened(p), z, legal, 4, state=True)), has_aux=True))(p)
    for x, y in zip(say(opened(p), z, legal, 4), got):
        np.testing.assert_allclose(np.asarray(x), np.asarray(y), atol=1e-4 if exact else 0.1)
    assert np.array_equal(np.asarray(want[1]) < -1e8, np.asarray(got[1]) < -1e8)
    for w, g in zip(want, got):
        np.testing.assert_allclose(np.asarray(g), np.asarray(w), atol=2e-5 if exact else 0.1)
    for v, x, y in zip(net.variables, gw, gg):
        x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
        assert np.abs(x).max() > 0 and np.linalg.norm(x - y) < (2e-5 if exact else 0.06) * np.linalg.norm(x) + 1e-7, (v.path, np.linalg.norm(x - y) / np.linalg.norm(x))
