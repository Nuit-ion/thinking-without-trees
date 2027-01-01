"""The planner, on made-up dreams."""
import os

os.environ.setdefault("KERAS_BACKEND", "jax")

import numpy as np
import pytest

from chessr.planner import Plan, plain


@pytest.mark.parametrize("trust", [0.0042, 0.02, 0.1])
def test_without_a_correction_it_is_the_dreams_own_rule(trust):
    rng, net, n = np.random.default_rng(4), Plan(0, replies=3, answers=3), 40
    net.build()
    boards, ok = 1 + 4 + 12 + 36, rng.random((n, 4)) < 0.8
    ok[:, 0] = True
    logp, q = np.log(rng.dirichlet(np.ones(4), n)).astype(np.float32), rng.random((n, 4)).astype(np.float32) * 0.1 + 0.5
    x = {"seen": rng.normal(size=(n, boards, 4, 256)).astype(np.float32), "value": rng.random((n, boards)).astype(np.float32), "there": np.ones((n, boards), np.float32),
         "over": np.zeros((n, boards), np.float32), "line": rng.random((n, boards, 3)).astype(np.float32), "logp": np.where(ok, logp, -np.inf), "q": np.where(ok, q, np.nan), "ok": ok}
    weights = plain(net, trust)
    assert [w.shape for w in weights] == [tuple(v.shape) for v in net.trainable_variables]
    score = np.asarray(net.stateless_call(weights, [], x)[0][0])
    want = np.where(ok, q + trust * logp, -np.inf)
    np.testing.assert_array_equal(score.argmax(1), want.argmax(1))
    np.testing.assert_allclose(score[ok], want[ok] / 0.02, rtol=1e-4)
    assert len(set(score.argmax(1))) > 2


def test_further_candidates_get_the_usual_correction():
    """A dream that knows eight moves, but has lines for four: the scores of the four stay what they are, the others get the rule's score and what the planner gives the four on average."""
    rng, net, n, trust = np.random.default_rng(5), Plan(0, replies=3, answers=3), 30, 0.005
    net.build()
    boards, ok = 1 + 4 + 12 + 36, rng.random((n, 8)) < 0.7
    ok[:, 0] = True
    logp, q = np.sort(np.log(rng.dirichlet(np.ones(8), n)), 1)[:, ::-1].astype(np.float32), rng.random((n, 8)).astype(np.float32) * 0.1 + 0.5
    x = {"seen": rng.normal(size=(n, boards, 4, 256)).astype(np.float32), "value": rng.random((n, boards)).astype(np.float32), "there": np.ones((n, boards), np.float32),
         "over": np.zeros((n, boards), np.float32), "line": rng.random((n, boards, 3)).astype(np.float32), "logp": np.where(ok, logp, -np.inf), "q": np.where(ok, q, np.nan), "ok": ok}
    weights = [w if v.name != "kernel" or v.shape != (256, 1) else rng.normal(size=(256, 1)).astype(np.float32) for w, v in zip(plain(net, trust), net.trainable_variables)]
    four = np.asarray(net.stateless_call(weights, [], {k: v[:, :4] if k in ("logp", "q", "ok") else v for k, v in x.items()})[0][0])
    eight, _, state = (np.asarray(y) if y is not None else None for y in net.stateless_call(weights, [], x, whole=True)[0])
    np.testing.assert_allclose(eight[:, :4], four, rtol=1e-5)
    rule = (np.where(ok, q, 0) + trust * np.where(ok, logp, 0)) / 0.02
    extra = np.where(ok[:, :4], four - rule[:, :4], 0)
    assert np.abs(extra).max() > 1 and state.shape == (n, 256)
    usual = extra.sum(1) / ok[:, :4].sum(1)
    np.testing.assert_allclose(eight[:, 4:][ok[:, 4:]], (rule[:, 4:] + usual[:, None])[ok[:, 4:]], rtol=1e-3, atol=1e-3)
    assert (eight[~ok] < -1e8).all()
