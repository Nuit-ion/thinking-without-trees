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
