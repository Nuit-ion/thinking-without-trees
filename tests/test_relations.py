"""Step 8: attention that knows how two squares lie to each other. With all relations at zero it is the block it was made from."""
import os

os.environ.setdefault("KERAS_BACKEND", "jax")

import keras
import numpy as np
import pytest

from chessr import encoding as enc, paths
from chessr.imagine import has_relations, judge_arrays, save_judge, split
from chessr.model import N_RELATIONS, RelatedBlock, TransformerBlock, relations_of_tokens

BASE, JUDGE = paths.RUNS / "rl_long/last.keras", paths.RUNS / "practised/winner.npz"
needs_model = pytest.mark.skipif(not JUDGE.exists(), reason="needs the trained network")


def test_every_pair_of_tokens_has_its_relation():
    t = relations_of_tokens()
    assert t.shape == (68, 68) and set(t.ravel()) == set(range(N_RELATIONS))
    a1, b2, g7, h8, b1, c3, e2, f4 = 0, 9, 54, 63, 1, 18, 12, 29
    assert t[a1, b2] == t[g7, h8] != t[b2, a1]                                  # one step up the diagonal, wherever it is; not the same as down
    assert t[b1, c3] == t[e2, f4] and t[a1, b1] != t[b1, a1]
    assert len(set(t[:64, 64])) == 1 and len({t[5, 64], t[5, 65], t[64, 5], t[65, 5], t[64, 65], t[65, 64], t[64, 64]}) == 7


def test_the_block_computes_what_it_says():
    rng, d, heads = np.random.default_rng(0), 24, 3
    old, new = TransformerBlock(d, heads, 2), RelatedBlock(d, heads, 2)
    x = rng.normal(size=(2, enc.N_TOKENS, d)).astype(np.float32)
    old(x), new(x)
    for v, w in zip([v for v in new.variables if v.name != "relations"], old.variables):
        assert v.shape == w.shape
        v.assign(w)
    np.testing.assert_allclose(np.asarray(new(x)), np.asarray(old(x)), atol=2e-6)
    r = rng.normal(size=new.relations.shape).astype(np.float32) * 0.5
    new.relations.assign(r)
    t, h = relations_of_tokens(), np.asarray(old.ln1(x))
    q, k, v = (np.asarray(f(h)) for f in (old.attn._query_dense, old.attn._key_dense, old.attn._value_dense))
    got, out = np.asarray(new(x)), np.zeros_like(q)
    for i in (0, 9, 37, 63, 64, 67):                                            # one token, one head after the other
        for e in range(heads):
            a = np.stack([((q[:, i, e] + r[0, t[i, j], e]) * (k[:, j, e] + r[1, t[i, j], e])).sum(-1) for j in range(68)], 1) / np.sqrt(d // heads)
            a = np.exp(a - a.max(1, keepdims=True))
            a /= a.sum(1, keepdims=True)
            out[:, i, e] = sum(a[:, j, None] * (v[:, j, e] + r[2, t[i, j], e]) for j in range(68))
        y = x[:, i:i + 1] + np.asarray(old.attn._output_dense(out))[:, i:i + 1]
        y = y + np.asarray(old.ff2(old.ff1(old.ln2(y))))
        np.testing.assert_allclose(got[:, i:i + 1], y, atol=2e-5)


@needs_model
def test_todays_network_with_relations_is_still_todays_network(tmp_path):
    from chessr.rl import load_for_rl
    model = load_for_rl(BASE)
    encode, judge = split(model, 2)
    _, related = split(model, 2, related=True)
    for net in (judge, related):
        for v, x in zip(net.variables, judge_arrays(net, JUDGE)):
            v.assign(x)
    assert sum(v.name == "relations" for v in related.variables) == 10 and len(related.variables) == len(judge.variables) + 10
    rng = np.random.default_rng(1)
    z = np.asarray(encode(np.stack([np.r_[rng.integers(0, 13, 64), 5, 0, 7, 1] for _ in range(3)]).astype(np.int32)))
    legal = (rng.random((3, enc.N_MOVES)) < 0.02).astype(np.float32)
    a, b = judge([z, legal]), related([z, legal])
    for k in a:
        np.testing.assert_allclose(np.asarray(a[k]), np.asarray(b[k]), atol=2e-4, rtol=1e-5, err_msg=k)
    save_judge(judge, [v.value for v in judge.variables], tmp_path / "plain.npz")
    with np.load(tmp_path / "plain.npz") as x, np.load(JUDGE) as y:
        assert x.files == y.files and all(np.array_equal(x[k], y[k]) for k in x.files)
    rel = [v for v in related.variables if v.name == "relations"]
    rel[3].assign(rng.normal(size=rel[3].shape))
    save_judge(related, [v.value for v in related.variables], tmp_path / "related.npz")
    assert has_relations(tmp_path / "related.npz") and not has_relations(tmp_path / "plain.npz")
    again = judge_arrays(related, tmp_path / "related.npz")
    assert all(np.array_equal(x, np.asarray(v.value)) for x, v in zip(again, related.variables))
    with pytest.raises(ValueError):
        judge_arrays(judge, tmp_path / "related.npz")                           # it would silently lose what it knows
