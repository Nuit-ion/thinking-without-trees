"""The recorder with six moves of every board: every number in the record is what a plain, slow walk to that board finds there. The network is made up."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import record_wider as rw  # noqa: E402
from chessr import encoding as enc  # noqa: E402
from chessr.search import terminal_value  # noqa: E402
from chessr.wider import NINE  # noqa: E402
from test_record_thoughts import boards  # noqa: E402


def made_up(tokens, ids, whole=False):
    """A network that says something else about every board, and always the same about the same one."""
    out = []
    for t, i in zip(tokens, ids):
        rng = np.random.default_rng(np.frombuffer(t.tobytes(), np.uint8).astype(np.int64) + 1)
        g = rng.normal(size=len(i))
        g -= np.log(np.exp(g).sum())
        o = np.argsort(-g)[:6]
        out.append((rng.random(), 0.02 + 0.2 * rng.random(), np.pad(o, (0, 6 - len(o))), np.pad(g[o], (0, 6 - len(o)), constant_values=-np.inf), np.pad(g, (0, 218 - len(g)), constant_values=-np.inf)))
    return [np.array(x) for x in zip(*out)][:5 if whole else 4]


def says(b, ours):
    """win chance for us, doubt, the six likeliest moves, their log chances"""
    end, ms = terminal_value(b), list(b.legal_moves)
    if end is not None:
        return (1 + end if ours else 1 - end) / 2, 0.0, [], np.full(6, np.nan)
    w, e, which, best = (y[0] for y in made_up(enc.encode_board(b)[None], [enc.legal_move_indices(b)]))
    k = min(6, len(ms))
    return (w if ours else 1 - w), e, [ms[j] for j in which[:k]], np.where(np.arange(6) < k, best, np.nan)


def after(b, move):
    c = b.copy()
    c.push(move)
    return c


@pytest.mark.parametrize("candidates", [0, 8])
def test_everything_recorded_is_what_a_plain_walk_finds(candidates):
    bs = [b for b in boards(60, 1, (10, 110)) if len(list(b.legal_moves)) > 5][:7]
    n, rng = len(bs), np.random.default_rng(2)
    d = {"tokens": np.stack([enc.encode_board(b) for b in bs]), "group": np.arange(n), "moves": np.stack([rng.permutation(enc.legal_move_indices(b))[:4] for b in bs]), "sf": rng.random((n, 4))}
    d["moves"][2, 3], d["sf"][2, 3] = -1, np.nan
    x, said = rw.block(d, np.arange(n), made_up, candidates)
    assert said == sorted(said) and said[-1] > 20 and (np.bincount(x["way"][x["at"] >= 0]) > (0 if candidates else 3 * n)).all()
    C = candidates or 4
    if candidates:
        assert len(said) == 5 and (np.isin(x["at"], range(4, 8)) & (x["way"] == 0)).sum() > n               # somebody has thought about the fifth to eighth
        assert ((x["at"][:, :4] == np.arange(4)) & (x["way"][:, :4] == 0)).all()                             # the dream is about the first four
        for i, b in enumerate(bs):
            for m, y in zip(x["moves"][i], x["sf"][i]):
                k = np.flatnonzero(d["moves"][i] == m)
                assert np.isnan(y) if not len(k) or m < 0 else y == d["sf"][i, k[0]]
        assert (np.diff(x["logp"][:, :6]) <= 0).all()
    seen = 0

    def same(place, names, b, ours):
        nonlocal seen
        v, e, ms, p = says(b, ours)
        for name, y in zip(names, (v, e)):
            assert x[name][place] == pytest.approx(y, abs=1e-9), (name, place)
        np.testing.assert_allclose(x[names[2]][place], p, atol=1e-9)
        seen += 1
        return ms
    for i, t in enumerate(d["tokens"]):
        root, there = enc.decode_board(t), {}
        lp = dict(zip(enc.legal_move_indices(root).tolist(), made_up(t[None], [enc.legal_move_indices(root)], True)[4][0]))
        if candidates:
            assert {int(m) for m in x["moves"][i] if m >= 0} == set(sorted(lp, key=lambda m: -lp[m])[:8])
        for c, m in enumerate(x["moves"][i] if candidates else d["moves"][i]):
            if m < 0:
                assert np.isnan(x["v0"][i, c]) and x["logp"][i, c] == -np.inf
                continue
            assert x["logp"][i, c] == pytest.approx(lp[int(m)])
            there[c] = after(root, enc.index_to_move(int(m), root.turn))
            same((i, c), ("v0", "d0", "p0"), there[c], False)
        used = x["at"][i] >= 0
        starts = list(zip(x["at"][i][used].tolist(), x["way"][i][used].tolist()))
        assert len(set(starts)) == len(starts)
        for k, (start, way) in enumerate(starts):
            replies, count = says(there[start], False)[2][3 * (way == 1):][:3], 0
            for r, m1 in enumerate(replies):
                b1 = after(there[start], m1)
                for a, m2 in enumerate(same((i, k, r), ("w1", "e1", "q1"), b1, True)[3 * (way == 2):][:3]):
                    there[C + NINE * k + 3 * r + a] = after(b1, m2)
                    same((i, k, r, a), ("w2", "e2", "p2"), there[C + NINE * k + 3 * r + a], False)
                    count += 1
            assert np.isfinite(x["w1"][i, k]).sum() == len(replies) and np.isfinite(x["w2"][i, k]).sum() == count
    assert seen == sum(np.isfinite(x[k]).sum() for k in ("v0", "w1", "w2")) > (200 if candidates else 300) * n
