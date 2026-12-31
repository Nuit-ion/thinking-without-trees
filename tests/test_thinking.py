"""Thinking on from a dream's last boards: the arithmetic does what the plain, slow way does, board by board."""
import math
import os
import subprocess
import sys
from dataclasses import replace

import numpy as np
import pytest

from chessr.thinking import FIRST, MORE, Dream, Record, Rule, Thought, candidate_of, go_on, loops, packed, pick, score, settle, surprise, unpacked

N = 40
HARD, SOFT = Rule(own=0.3), Rule(own=0.3, soft=0.1, prior=0.7, by_doubt=True)
RULES = [Rule(), HARD, Rule(soft=0.05), Rule(own=0.5, by_doubt=True), SOFT, Rule(own=0.5, by_depth=True), Rule(own=0.4, by_depth=True, by_doubt=True, soft=0.05)]
SMALL = Rule(own=0.5, by_depth=True, soft=0.03, prior=0.5, look="doubt", each=3, least=0.02, enough=0.0, replies=2, answers=2)


class Board:
    """v: win chance for us, d: doubt, p: log chance of the move that led here, ours: we are to move."""

    def __init__(self, v, d, p, ours, kids=()):
        self.v, self.d, self.p, self.ours, self.kids = v, d, p, ours, list(kids)


def plain(b, rule):
    """(worth, doubt, over how many half-moves) of a board, one after the other."""
    if not b.kids:
        return b.v, b.d, 1
    said, sign = [plain(k, rule) for k in b.kids], 1 if b.ours else -1
    if rule.soft:
        q = [math.exp(rule.prior * k.p) for k in b.kids]
        parts = [y / sum(q) * math.exp(sign * w / rule.soft) for y, (w, _, _) in zip(q, said)]
        e, count = sign * rule.soft * math.log(sum(parts)), [y / sum(parts) for y in parts]
    else:
        best = max(range(len(said)), key=lambda i: sign * said[i][0])
        e, count = said[best][0], [float(i == best) for i in range(len(said))]
    de, far = (sum(c * x[k] for c, x in zip(count, said)) for k in (1, 2))
    mine, theirs = rule.own, 1 - rule.own
    if rule.by_doubt:
        mine, theirs = mine / b.d ** 2, theirs / de ** 2
    if rule.by_depth:
        theirs = theirs * far
    own = mine / (mine + theirs)
    return (1 - own) * e + own * b.v, (1 - own) * de + own * b.d, 1 + far


def test_every_depth_counts_the_same():
    """by_depth with own 0.5, a single line of moves: the average of all boards on it."""
    end = Board(0.2, 0.1, 0, True)
    for k, v in enumerate((0.7, 0.4, 0.9, 0.6)):
        end = Board(v, 0.1, 0, k % 2 == 1, [end])
    assert plain(end, Rule(own=0.5, by_depth=True))[0] == pytest.approx(np.mean([0.2, 0.7, 0.4, 0.9, 0.6]))


def made_up(rng, n_thoughts, doubt=0.1, shape=(3, 3)):
    """Dreams with holes, some thoughts (so many replies, so many answers) of which some are missing, and the same as plain trees: for each position 4 candidates, and the last boards by number."""
    def level(shape, parent):
        v = rng.random(shape)
        v[rng.random(shape) < 0.1] = np.nan
        v[np.isnan(parent)] = np.nan
        return v, np.where(np.isnan(v), np.nan, doubt * (0.1 + rng.random(shape))), np.where(np.isnan(v), np.nan, np.log(rng.random(shape)))
    v0, d0, _ = level((N, 4), np.zeros((N, 4)))
    v0[:, 0], d0[:, 0] = np.where(np.isnan(v0[:, 0]), 0.5, v0[:, 0]), np.where(np.isnan(d0[:, 0]), 0.05, d0[:, 0])
    v1, d1, p1 = level((N, 4, 3), np.repeat(v0[..., None], 3, 2))
    v2, d2, p2 = level((N, 4, 3, 3), np.repeat(v1[..., None], 3, 3))
    trees, last = [], []
    for i in range(N):
        trees.append([])
        last.append([])
        for c in range(4):
            trees[i].append(Board(v0[i, c], d0[i, c], 0, False, replies(v1[i, c], v2[i, c], d1[i, c], d2[i, c], p1[i, c], p2[i, c], last[i])))
    thoughts = []
    for _ in range(n_thoughts):
        at = np.full(N, -1)
        for i in range(N):
            free = [k for k, b in enumerate(last[i]) if not b.kids and not np.isnan(b.v)]
            if free and rng.random() < 0.9:
                at[i] = rng.choice(free)
        w1, e1, q1 = level((N, shape[0]), np.repeat(np.where(at >= 0, 0, np.nan)[:, None], shape[0], 1))
        w2, e2, q2 = level((N, *shape), np.repeat(w1[..., None], shape[1], 2))
        for i in range(N):
            rs = replies(w1[i], w2[i], e1[i], e2[i], q1[i], q2[i], last[i])
            if at[i] >= 0:
                last[i][at[i]].kids = rs
        thoughts.append(Thought(at, w1, w2, e1, e2, q1, q2))
    return Dream(v0, v1, v2, d0, d1, d2, p1, p2), thoughts, trees, last


def replies(v1, v2, d1, d2, p1, p2, last):
    """The replies with their answers as plain boards; the answers are the next last boards."""
    out = []
    for r in range(v2.shape[0]):
        ks = [Board(v2[r, k], d2[r, k], p2[r, k], False) for k in range(v2.shape[1])]
        last += ks
        out.append(Board(v1[r], d1[r], p1[r], True, [k for k in ks if not np.isnan(k.v)]))
    return [r for r in out if not np.isnan(r.v)]


@pytest.mark.parametrize("rule", RULES)
@pytest.mark.parametrize("n_thoughts, shape", [(0, (3, 3)), (1, (3, 3)), (5, (3, 3)), (5, (2, 2)), (4, (3, 1)), (4, (2, 3))])
def test_worth_is_what_the_plain_way_says(rule, n_thoughts, shape):
    d, thoughts, trees, last = made_up(np.random.default_rng(1), n_thoughts, shape=shape)
    s = settle(d, thoughts, rule)
    np.testing.assert_allclose(s.worth, [[plain(c, rule)[0] for c in cs] for cs in trees], atol=1e-9)
    np.testing.assert_allclose(s.last, [[plain(b, rule)[0] for b in ls] for ls in last], atol=1e-9)


@pytest.mark.parametrize("rule", [Rule(), HARD, Rule(own=0.3, soft=0.1, prior=0.7)])
@pytest.mark.parametrize("shape", [(3, 3), (2, 2)])
def test_weight_foretells_what_a_change_does(rule, shape):
    d, thoughts, trees, last = made_up(np.random.default_rng(2), 4, shape=shape)
    s, who, told = settle(d, thoughts, rule), candidate_of(thoughts, N), 0
    for i in range(N):
        for k, x in enumerate(last[i]):
            if np.isnan(x.v):
                assert s.weight[i, k] == 0
            elif not x.kids:
                was, x.v = x.v, x.v + 1e-6
                now = plain(trees[i][who[i, k]], rule)[0]
                x.v = was
                assert (now - s.worth[i, who[i, k]]) / 1e-6 == pytest.approx(s.weight[i, k], abs=1e-3)
                told += s.weight[i, k] > 1e-3
    assert told > N


def test_it_looks_where_a_surprise_would_change_its_mind():
    """One clear case: two candidates close to each other. The rival's line and the favourite's matter, the hopeless candidates and what counts for nothing do not."""
    v0 = np.array([[0.5, 0.49, 0.1, 0.1]])
    v1 = np.tile(v0[..., None], (1, 1, 3)) + np.array([0.0, 0.2, 0.3])
    v2 = np.tile(v1[..., None], (1, 1, 1, 3)) - np.array([0.0, 0.2, 0.3])
    d = Dream(v0, v1, v2, *(np.full(x.shape, 0.05) for x in (v0, v1, v2)), *(np.full(x.shape, -1.0) for x in (v1, v2)))
    logp, can = np.log(np.full((1, 4), 0.25)), np.ones((1, FIRST), bool)
    for soft in (0.0, 0.02):
        rule = Rule(look="doubt", each=2, soft=soft)
        s = settle(d, [], rule)
        g = surprise(d, [], s, logp, rule)[0]
        assert set(np.argsort(-g)[:2]) == {0, 9} and g[18:].max() < 1e-4 and g[0] == pytest.approx(g[9], rel=0.2)
        assert set(pick(d, [], s, logp, can, rule)[0]) == {0, 9} == set(pick(d, [], s, logp, can, Rule(look="line", each=2, soft=soft))[0])
        assert score(s, logp, rule).argmax() == 0
    # what it is worth to know the favourite better: found by trying
    x = 0.5 + 0.05 * np.random.default_rng(0).logistic(size=400000) * math.sqrt(3) / math.pi
    rule = Rule(look="doubt")
    assert surprise(d, [], settle(d, [], rule), logp, rule)[0, 0] == pytest.approx(np.maximum(x, 0.49).mean() - 0.5, rel=0.03)
    sure = d._replace(d2=np.zeros(v2.shape))
    assert (pick(sure, [], settle(sure, [], rule), logp, can, rule) == -1).all()


def test_with_jax_it_is_the_same():
    jnp = pytest.importorskip("jax.numpy")
    d, thoughts, _, _ = made_up(np.random.default_rng(4), 3)
    logp = np.log(np.random.default_rng(5).random((N, 4)))
    can = np.ones((N, FIRST + 3 * MORE), bool)
    for t in thoughts:
        can[np.arange(N)[t.at >= 0], t.at[t.at >= 0]] = False
    f, g = Dream(*map(jnp.asarray, d)), [Thought(*map(jnp.asarray, t)) for t in thoughts]
    for rule in (Rule(own=0.3, soft=0.05, prior=0.5, by_doubt=True, look="doubt", each=3), Rule(look="line", each=2)):
        a, b = settle(d, thoughts, rule), settle(f, g, rule, jnp)
        np.testing.assert_allclose(a.worth, b.worth, atol=1e-5)
        x = pick(d, thoughts, a, logp, can, rule)
        y = np.asarray(pick(f, g, b, jnp.asarray(logp), jnp.asarray(can), rule, jnp))
        assert (x == y).mean() > 0.97


@pytest.mark.parametrize("rule", [Rule(own=0.3, soft=0.05, look="doubt", each=3), Rule(look="line", each=2), Rule(own=0.2, look="doubt", each=2, doubt=2.0, least=0.05), SMALL])
def test_loops_on_a_record_are_what_the_plain_way_says(rule):
    """The record's thoughts are numbered otherwise than ours. After every round the worth is that of the plain tree in which only our thoughts were thought; what is not recorded is asked for once."""
    rng = np.random.default_rng(6)
    d, _, trees, last = made_up(rng, 0, 0.8)
    T = 60
    x = dict(zip(("v0", "v1", "v2", "d0", "d1", "d2", "p1", "p2"), d)) | {k: np.full((N, T, *[3] * int(k[1])), np.nan) for k in ("w1", "w2", "e1", "e2", "q1", "q2")}
    x |= {"at": np.full((N, T), -1), "logp": np.log(rng.random((N, 4))), "root_v": np.zeros(N), "root_d": np.zeros(N), "sf": rng.random((N, 4))}
    x["d2"][rng.random(d.v2.shape) < 0.1] = 0
    for ls, e in zip(last, x["d2"].reshape(N, -1)):
        for b, y in zip(ls, e):
            b.d = y
    asked = []

    def more(rows, slots, boards):
        for i, k, b in zip(rows, slots, boards):
            asked.append((i, b))
            assert x["at"][i, k] == b and (x["at"][i, :k] >= 0).all() and (x["at"][i, k + 9:] < 0).all() and np.isnan(x["w1"][i, k]).all()
            for name in ("w1", "w2", "e1", "e2", "q1", "q2"):
                y = rng.random([3] * int(name[1]))
                x[name][i, k] = {"w": y, "e": 0.8 * y, "q": np.log(y)}[name[0]]
            x["e2"][i, k][rng.random((3, 3)) < 0.1] = 0
    rec = Record(x, more)
    live = [(s.worth, boards) for s, boards in loops(rec, rule, 6)]
    assert len(asked) == len(set(asked)) > 3 * N and max(b for _, b in asked) >= FIRST + 9     # it also thought on from its own thoughts
    size = rule.replies * rule.answers
    for i in range(3):                                          # other rules afterwards: the record grows, and holds thoughts in an order of its own
        list(loops(rec, Rule(own=0.1 * i, look="line", each=1), 5))
    so_far = len(asked)
    again = Record(x)
    for (w, b), (s, boards) in zip(live, loops(again, rule, 6)):
        np.testing.assert_array_equal(w, s.worth)
        np.testing.assert_array_equal(b, boards)
    assert len(asked) == so_far and (boards - rec.boards).max() == (rule.replies + size) * 6 * rule.each
    small = unpacked(packed(x))
    for k in x:
        np.testing.assert_allclose(small[k], x[k], atol=1e-5, rtol=2e-3 if k[0] in "pq" else 0)
    # the plain way, for what was thought in the end: every board of our own numbering is found again by its name
    names, thoughts, fresh = np.tile(np.arange(FIRST), (N, 1)), [], np.ones((N, FIRST), bool)
    for _ in range(6):
        s = settle(again.dream, thoughts, rule)
        for at in pick(again.dream, thoughts, s, x["logp"], fresh & again.goes_on(names), rule).T:
            cut = [slice(rule.replies), slice(rule.answers)]
            thoughts.append(Thought(at, *(y[(slice(None), *cut[:y.ndim - 1])] for y in again.think(np.where(at >= 0, names[np.arange(N), np.maximum(at, 0)], -1))[1])))
            for i in range(N):
                k = again.starts[i, names[i, at[i]]] if at[i] >= 0 else None
                rs = replies(*((np.full([3] * int(c[1]), np.nan) if k is None else x[c][i, k])[tuple(cut[:int(c[1])])] for c in ("w1", "w2", "e1", "e2", "q1", "q2")), last[i])
                if k is not None:
                    fresh[i, at[i]], last[i][at[i]].kids = False, rs
            names = np.concatenate([names, np.array([[FIRST + MORE * again.starts[i, names[i, a]] + 3 * r + m if a >= 0 else -1 for r in range(rule.replies) for m in range(rule.answers)] for i, a in enumerate(at)])], 1)
            fresh = np.concatenate([fresh, np.ones((N, size), bool)], 1)
    np.testing.assert_allclose(live[-1][0], [[plain(c, rule)[0] for c in cs] for cs in trees], atol=1e-9)


def scrambled(jnp, z, moves):
    """A made-up game: a board is a number, a move leads to another number, which says all there is to know about that board."""
    z = (z * 1103515245 + moves.astype(jnp.uint32) * 40503 + 12345).astype(jnp.uint32)
    z = z ^ (z >> 13)

    def part(k):
        y = (z * jnp.uint32(2654435761 + 2 * k)).astype(jnp.uint32)
        return ((y ^ (y >> 15)) % 10007).astype(jnp.float32) / 10007
    v, e = part(1), jnp.where(part(2) < 0.08, 0.0, 0.01 + 0.3 * part(3))
    p = jnp.log(0.02 + jnp.stack([part(4), part(5), jnp.where(part(6) < 0.15, jnp.nan, part(7))], -1))
    return z, (jnp.stack([part(8), part(9), part(10)], -1) * 1000).astype(jnp.int32), jnp.where((e > 0)[..., None], p, jnp.nan), v, e


@pytest.mark.parametrize("rule", [Rule(own=0.3, soft=0.05, prior=0.5, look="doubt", each=3), Rule(look="line", each=2), Rule(own=0.4, by_doubt=True, by_depth=True, soft=0.02, look="doubt", each=1), replace(SMALL, enough=1e-7), replace(SMALL, enough=1e-7, replies=3, answers=1)])     # enough 0: a gain of 1e-50 is still one in numpy, but not in jax
def test_the_player_thinks_on_as_the_record_says(rule):
    """The compiled loop inside the player against the recorded way, in a made-up game."""
    jnp = pytest.importorskip("jax.numpy")
    n, rounds, rng = 32, 5, np.random.default_rng(8)
    T, logp = rounds * rule.each, np.log(rng.random((n, 4))).astype(np.float32)

    def level(z, moves, p, ours):
        z, m, q, v, e = scrambled(np, np.repeat(z[..., None], 3, -1), moves)
        there = np.isfinite(p)
        v, e = np.where(there, v if ours else 1 - v, np.nan), np.where(there, e, np.nan)
        return z, m, np.where((there & (e > 0))[..., None], q, np.nan), v, e
    z0, m0, p1, v0, e0 = scrambled(np, rng.integers(0, 2**32, (n, 4), np.uint32), np.zeros((n, 4), int))
    z1, m1, p2, v1, e1 = level(z0, m0, p1, True)
    z2, m2, p3, v2, e2 = level(z1, m1, p2, False)
    x = {"v0": v0, "v1": v1, "v2": v2, "d0": e0, "d1": e1, "d2": e2, "p1": p1, "p2": p2, "logp": logp, "at": np.full((n, T), -1)} | {k: np.full((n, T, *[3] * int(k[1])), np.nan) for k in ("w1", "w2", "e1", "e2", "q1", "q2")}
    there = {(i, b): (z2.reshape(n, -1)[i, b], m2.reshape(n, -1, 3)[i, b], p3.reshape(n, -1, 3)[i, b]) for i in range(n) for b in range(FIRST)}

    def more(rows, slots, boards):
        for i, k, b in zip(rows, slots, boards):
            z, m, p = there[i, b]
            z, m, q, x["w1"][i, k], x["e1"][i, k] = level(z, m, p, True)
            x["q1"][i, k], x["q2"][i, k] = p, q
            z, m, q, x["w2"][i, k], x["e2"][i, k] = level(z, m, q, False)
            for j in range(MORE):
                there[i, FIRST + MORE * k + j] = z.reshape(-1)[j], m.reshape(-1, 3)[j], q.reshape(-1, 3)[j]
    *_, (want, boards) = loops(Record(x, more), rule, rounds)
    d = Dream(*(jnp.asarray(x[k], jnp.float32) for k in ("v0", "v1", "v2", "d0", "d1", "d2", "p1", "p2")))
    last = {"z": jnp.asarray(z2.reshape(n, -1)), "moves": jnp.asarray(m2.reshape(n, -1, 3)), "p": jnp.asarray(p3.reshape(n, -1, 3))}
    got, t = go_on(d, jnp.asarray(logp), last, lambda z, moves, k: scrambled(jnp, z, moves), rule, rounds)
    same = (np.asarray(t["at"]) >= 0).sum(1) == (x["at"] >= 0).sum(1)
    close = np.isclose(got.worth, want.worth, atol=1e-4, equal_nan=True).all(1)
    assert same.mean() > 0.9 and close.mean() > 0.9 and (x["at"] >= FIRST).sum() > 5             # a tie may be broken the other way in half the digits
    assert np.isfinite(np.asarray(t["v2"])).sum() + np.isfinite(np.asarray(t["v1"])).sum() == pytest.approx((boards - Record(x).boards).sum(), rel=0.05)


TWO_CARDS = """
import sys
sys.path.insert(0, r"{tests}")
from types import SimpleNamespace
import numpy as np, jax, jax.numpy as jnp
from jax.sharding import Mesh
from chessr.dreamlearn import DreamLearner
from chessr.thinking import FIRST, Dream, Rule, go_on
import test_thinking as T
assert len(jax.devices()) == 2
n, rng = 16, np.random.default_rng(5)
see = lambda z, moves, k: T.scrambled(jnp, z, moves)


def level(z, moves, p):
    z, m, q, v, e = T.scrambled(np, np.repeat(z[..., None], 3, -1), moves)
    there = np.isfinite(p)
    return z, m, np.where((there & (e > 0))[..., None], q, np.nan), np.where(there, v, np.nan), np.where(there, e, np.nan)
z0, m0, p1, v0, e0 = T.scrambled(np, rng.integers(0, 2**32, (n, 4), np.uint32), np.zeros((n, 4), int))
z1, m1, p2, v1, e1 = level(z0, m0, p1)
z2, m2, p3, v2, e2 = level(z1, m1, p2)
rows = [x.astype(np.float32) for x in (v0, v1, v2, e0, e1, e2, p1, p2, np.log(rng.random((n, 4))), p3.reshape(n, -1, 3))] + [z2.reshape(n, -1), m2.reshape(n, -1, 3)]
for rule in (T.SMALL, Rule(look="line", each=2), Rule(own=0.3, by_doubt=True, soft=0.05, look="doubt", each=4)):
    def f(*x):
        s, t = go_on(Dream(*x[:8]), x[8], {{"z": x[10], "moves": x[11], "p": x[9]}}, see, rule, 3)
        return s.worth, t
    one, two = jax.jit(f)(*rows), jax.jit(DreamLearner.mapped(SimpleNamespace(mesh=Mesh(np.array(jax.devices()), ("b",))), f, 0, len(rows)))(*rows)
    assert (np.asarray(one[1]["at"]) >= 0).sum() > n
    for a, b in zip(jax.tree.leaves(one), jax.tree.leaves(two)):
        np.testing.assert_allclose(a, b, atol=1e-5)
"""


def test_two_cards_think_as_one():
    """On Kaggle's machine each of two graphics cards thinks about half of the positions."""
    pytest.importorskip("jax")
    here = os.path.dirname(os.path.abspath(__file__))
    env = {**os.environ, "XLA_FLAGS": "--xla_force_host_platform_device_count=2", "JAX_PLATFORMS": "cpu", "PYTHONPATH": os.path.dirname(here), "KERAS_BACKEND": "jax"}
    subprocess.run([sys.executable, "-c", TWO_CARDS.format(tests=here)], env=env, check=True, stdin=subprocess.DEVNULL, timeout=300)
