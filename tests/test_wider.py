"""Thinking on, and asking what else could be played: the arithmetic does what the plain, slow way does, board by board, in a made-up game."""
import math
import os
import subprocess
import sys
from dataclasses import replace

import numpy as np
import pytest

from chessr import thinking
from chessr.wider import DREAM, NINE, Glanced, Mind, Record, Rule, by_levels, choice, gains, go_on, in_the_end, loops, packed, pick, score, settle, share_out, unpacked, wishes
from chessr.wider import thinking as while_it_pays

N = 24
DEEP = Rule()
WIDE = Rule(theirs=1.5, ours=1.5, share=0.4, soft=0.06, prior=0.5)
LOOKS = replace(WIDE, glance=0.05)
RULES = [DEEP, WIDE, Rule(theirs=3, own=0.4, soft=0.1, prior=1.0, each=2), Rule(ours=3, share=1, soft=0.03, each=3), Rule(theirs=8, ours=8, soft=0.2, each=1)]


def scrambled(xp, z, moves):
    """A made-up game: a board is a number, a move leads to another number, which says all there is to know about that board: its six likeliest moves, their log chances, win chance of the side to move, doubt."""
    z = (z * 1103515245 + moves.astype(xp.uint32) * 40503 + 12345).astype(xp.uint32)
    z = z ^ (z >> 13)

    def part(k):
        y = (z * xp.uint32((2654435761 + 2 * k) % 2 ** 32)).astype(xp.uint32)
        return ((y ^ (y >> 15)) % 10007).astype(xp.float32) / 10007
    count = xp.where(part(20) < 0.08, 0, xp.where(part(21) < 0.3, xp.floor(1 + 5 * part(22)), 6))                   # some games are over, some boards have few moves
    p = xp.cumsum(xp.log(xp.stack([0.3 + 0.5 * part(4 + k) for k in range(6)], -1)), -1)
    p = xp.where(xp.arange(6) < count[..., None], p, xp.nan)
    return z, (xp.stack([part(10 + k) for k in range(6)], -1) * 1000).astype(xp.int32), p, part(1), xp.where(count > 0, 0.02 + 0.2 * part(3), 0.0)


class Game:
    """Live thinking in the made-up game, written down as scripts/record_wider.py does."""

    def __init__(self, n=N, K=4, room=80, seed=8, glance=0.0, aside=False):
        rng = np.random.default_rng(seed)
        self.glance, self.likeliest = glance, {}                                                       # likeliest: what stood at a board before the glance
        self.logp = np.sort(np.log(rng.random((n, K))), 1)[:, ::-1].astype(np.float32)
        z, moves, p, v, d = scrambled(np, rng.integers(0, 2 ** 32, (n, K), np.uint32), np.zeros((n, K), int))
        if n > 3:
            v[3, 1:], d[3, 1:], p[3, 1:], self.logp[3, 1:] = np.nan, np.nan, np.nan, -np.inf                              # only one move is allowed
        self.z, self.moves = z, moves
        self.there = {(i, c): (z[i, c], moves[i, c], p[i, c]) for i in range(n) for c in range(K)}
        self.x = {"v0": 1 - v, "d0": d, "p0": p, "logp": self.logp, "at": np.full((n, room), -1), "way": np.zeros((n, room), int)}
        self.x |= {k: np.full((n, room, *s), np.nan) for k, s in (("w1", (3,)), ("e1", (3,)), ("q1", (3, 6)), ("w2", (3, 3)), ("e2", (3, 3)), ("p2", (3, 3, 6)))}
        if aside:                                                                                      # what the glance said of the three replies put aside is kept, too
            self.x |= {k: np.full((n, room, 3), np.nan) for k in ("o1", "od")}
        self.asked, self.K = [], K

    def step(self, z, moves, p, ours):
        z, m, q, v, d = scrambled(np, np.repeat(z[..., None], moves.shape[-1], -1), moves)
        there = np.isfinite(p)
        return z, m, np.where((there & (d > 0))[..., None], q, np.nan), np.where(there, v if ours else 1 - v, np.nan), np.where(there, d, np.nan)

    def more(self, rows, slots, boards, ways):
        x = self.x
        for i, k, b, w in zip(rows, slots, boards, ways):
            self.asked.append((i, b, w))
            assert x["at"][i, k] == b and (x["at"][i, :k] >= 0).all() and np.isnan(x["w1"][i, k]).all()
            z, m, p = self.there[i, b]
            if self.glance and w == 0:                                                                     # best for them first: our win chance there is low, the move likely
                y = [v - self.glance * c if np.isfinite(c) else np.inf for v, c in zip(self.step(z, m, p, True)[3], p)]
                o = sorted(range(6), key=y.__getitem__)
                self.likeliest[i, b] = m.copy(), p.copy()
                self.there[i, b] = z, m, p = z, m[o], p[o]
                if b < self.K:
                    x["p0"][i, b] = p
                else:
                    x["p2"][i, (b - self.K) // NINE].reshape(-1, 6)[(b - self.K) % NINE] = p
                if "o1" in x:
                    _, _, _, x["o1"][i, k], x["od"][i, k] = self.step(z, m[3:], p[3:], True)
            r, a = slice(3 * (w == 1), 3 + 3 * (w == 1)), slice(3 * (w == 2), 3 + 3 * (w == 2))
            z, m, x["q1"][i, k], x["w1"][i, k], x["e1"][i, k] = self.step(z, m[r], p[r], True)
            z, m, x["p2"][i, k], x["w2"][i, k], x["e2"][i, k] = self.step(z, m[:, a], x["q1"][i, k][:, a], False)
            for j in range(NINE):
                self.there[i, self.K + NINE * k + j] = z.reshape(-1)[j], m.reshape(-1, 6)[j], x["p2"][i, k].reshape(-1, 6)[j]


class Board:
    """v: win chance for us, d: doubt, p: log chances of the six likeliest moves here, ours: we are to move. kids: place of the move among the six -> the board after it."""

    def __init__(self, v, d, p, ours):
        self.v, self.d, self.p, self.ours, self.kids, self.bump = v, d, p, ours, {}, 0.0


def plain(b, rule):
    """(worth, doubt) of a board, one after the other. bump: added to what the moves behind it say."""
    if not b.kids:
        return b.v, b.d
    said, sign = {k: plain(x, rule) for k, x in b.kids.items()}, 1 if b.ours else -1
    q = {k: math.exp(rule.prior * b.p[k]) for k in said}
    alike = sum(y * (1 if k < 3 else rule.share) for k, y in q.items())
    parts = {k: q[k] * math.exp(sign * w / rule.soft) for k, (w, _) in said.items()}
    e, count = sign * rule.soft * math.log(sum(parts.values()) / alike) + b.bump, {k: y / sum(parts.values()) for k, y in parts.items()}
    de = sum(count[k] * said[k][1] for k in said)
    mine, theirs = (rule.own / b.d ** 2, (1 - rule.own) / de ** 2) if de > 0 else (0, 1)
    own = mine / (mine + theirs)
    return (1 - own) * e + own * b.v, (1 - own) * de + own * b.d


def trees(m: Mind, counts=False):
    """All that was pictured as plain boards: for each position the opponent's boards by number, and our boards after the replies by (thought, reply). counts: also those that a glance has put aside."""
    n, T = m.at.shape
    K, out = m.v.shape[1] - NINE * T, []
    for i in range(n):
        last = [Board(m.v[i, b], m.d[i, b], m.p[i, b], False) for b in range(m.v.shape[1])]
        mine, first = {}, {}
        for j in range(T):
            if m.at[i, j] < 0:
                continue
            start, way = last[m.at[i, j]], m.way[i, j]
            if way == 0:
                first[m.at[i, j]] = j
                if counts:
                    start.kids |= {3 + r: Board(m.o[i, j, r], m.od[i, j, r], None, True) for r in range(3) if not np.isnan(m.o[i, j, r])}
            for r in range(3):
                if np.isnan(m.v1[i, j, r]):
                    continue
                if way < 2:
                    mine[j, r] = start.kids[r + 3 * (way == 1)] = Board(m.v1[i, j, r], m.d1[i, j, r], m.q[i, j, r], True)
                at = mine[first[m.at[i, j]], r] if way == 2 else mine[j, r]
                at.kids |= {a + 3 * (way == 2): last[K + NINE * j + 3 * r + a] for a in range(3) if not np.isnan(m.v[i, K + NINE * j + 3 * r + a])}
        out.append((last, mine))
    return out


def thought(rule, rounds=5, **k):
    g = Game(glance=rule.glance, aside=bool(rule.aside or rule.counts), **k)
    rec = Record(g.x, g.more)
    *_, (s, boards, m) = loops(rec, rule, rounds)
    return g, rec, s, boards, m


@pytest.mark.parametrize("rule", RULES)
@pytest.mark.parametrize("K", [4, 7])
def test_worth_is_what_the_plain_way_says(rule, K):
    g, rec, s, boards, m = thought(rule, K=K)
    all_of = trees(m)
    np.testing.assert_allclose(s.last, [[plain(b, rule)[0] for b in last] for last, _ in all_of], atol=1e-6)
    ways = np.bincount(m.way[m.at >= 0], minlength=3)
    assert ways[0] > DREAM * (N - 1) and (ways[1] > N / 2) == (rule.theirs > 0) and (ways[2] > N / 2) == (rule.ours > 0)
    assert len(set(g.asked)) == len(g.asked) and boards.max() <= 1 + K + 12 * (DREAM + 5 * rule.each)
    assert (np.isfinite(m.v).sum(1) + np.isfinite(m.v1).sum((1, 2)) + 1 == boards).all()
    for i, (last, _) in enumerate(all_of):                                                        # nowhere twice, and no second look where there was no first one
        seen = [(a, w) for a, w in zip(m.at[i], m.way[i]) if a >= 0]
        assert len(set(seen)) == len(seen) and all((a, 0) in seen[:k] for k, (a, w) in enumerate(seen) if w)
        assert all(b.d > 0 for b in last if b.kids)


@pytest.mark.parametrize("rule", RULES)
def test_weights_foretell_what_a_change_does(rule):
    *_, m = thought(rule, K=5)
    m, told = m._replace(d=np.where(np.isnan(m.d), np.nan, 0.05), d1=np.where(np.isnan(m.d1), np.nan, 0.05)), 0       # with the same doubt everywhere, a board's own word counts the same whatever the win chances
    s = settle(m, rule)
    for i, (last, mine) in enumerate(trees(m)):
        was = [plain(b, rule)[0] for b in last[:5]]

        def change(x, name, tell):
            nonlocal told
            old = getattr(x, name)
            setattr(x, name, old + 1e-5)
            c, now = s.who[i, tell[1]], [plain(b, rule)[0] for b in last[:5]]
            setattr(x, name, old)
            moved = (np.array(now) - was) / 1e-5
            assert np.nan_to_num(np.delete(moved, c)).max(initial=0) == 0 and np.nan_to_num(moved[c]) == pytest.approx(tell[0], abs=1e-3)
            told += tell[0] > 1e-3
        for k, b in enumerate(last):
            if not b.kids and not np.isnan(b.v):
                change(b, "v", (s.weight[i, k], k))
        for j in range(m.at.shape[1]):
            if m.at[i, j] >= 0 and m.way[i, j] == 0 and last[m.at[i, j]].kids:
                change(last[m.at[i, j]], "bump", (s.inner[i, j], m.at[i, j]))
                for r in range(3):
                    if (j, r) in mine and mine[j, r].kids:
                        change(mine[j, r], "bump", (s.answers[i, j, r], m.at[i, j]))
    assert told > 20 * N


def grown(rng, K, rounds, each, n=N) -> Mind:
    """Random numbers on random trees with long lines: a thought mostly goes on from one of the newest boards, now and then it comes back to a board where one has started, in either way, or there is none."""
    T = DREAM + rounds * each
    at, way = np.full((n, T), -1), np.zeros((n, T), int)
    for i in range(n):
        at[i, :min(K, DREAM)], free, leads, back = np.arange(min(K, DREAM)), [*range(K + NINE * DREAM)][min(K, DREAM):], [*range(min(K, DREAM))], set()
        for r in range(rounds):
            new = []
            for j in range(DREAM + r * each, DREAM + (r + 1) * each):
                if (x := rng.random()) < 0.1:
                    continue
                b, w = (free[-1 - min(int(rng.exponential(8)), len(free) - 1)], 0) if x < 0.7 else (leads[-1 - min(int(rng.exponential(6)), len(leads) - 1)], int(rng.integers(1, 3)))
                if (b, w) in back or b in [y for y, v in new if v == 0 == w]:
                    continue
                at[i, j], way[i, j] = b, w
                new.append((b, w))
                back.add((b, w))
            free = [b for b in free if (b, 0) not in back] + [K + NINE * j + k for j in range(DREAM + r * each, DREAM + (r + 1) * each) if at[i, j] >= 0 for k in range(NINE)]
            leads += [b for b, w in new if w == 0]
    B, there = K + NINE * T, np.repeat(at >= 0, NINE, 1)
    there = np.concatenate([np.ones((n, K), bool), there], 1) & (rng.random((n, B)) < 0.95) | np.stack([np.isin(np.arange(B), y[y >= 0]) for y in at])        # some boards are missing, but not where a thought starts

    def logs(*s):
        p = -np.sort(rng.exponential(2.0, (*s, 6)), -1)
        return np.where(np.arange(6) < rng.integers(1, 9, s)[..., None], p, np.nan)
    mine = (at >= 0)[..., None] & (rng.random((n, T, 3)) < 0.95)
    return Mind(np.where(there, rng.random((n, B)), np.nan), np.where(there, rng.uniform(0.02, 0.2, (n, B)), np.nan), np.where(there[..., None], logs(n, B), np.nan), at, way,
                np.where(mine, rng.random((n, T, 3)), np.nan), np.where(mine, rng.uniform(0.02, 0.2, (n, T, 3)), np.nan), np.where(mine[..., None], logs(n, T, 3), np.nan))


@pytest.mark.parametrize("rule", RULES)
@pytest.mark.parametrize("K, rounds", [(4, 0), (4, 5), (8, 12), (8, -24)])
def test_level_by_level_is_the_same(rule, K, rounds):
    """What the player does on a card, all thoughts of a level at once, says what one group of thoughts after the other says: every number, and where to think next. In the made-up game, and on random trees with long
    lines (rounds below 0)."""
    jnp = pytest.importorskip("jax.numpy")
    if rounds < 0:
        m, logp = grown(rng := np.random.default_rng(5), K, -rounds, rule.each), -np.sort(np.random.default_rng(6).exponential(2, (N, K)), 1).astype(np.float32)
        assert (m.way == 1).sum() > N and (m.way == 2).sum() > N
    else:
        g, _, _, _, m = thought(rule, rounds, K=K, room=80)
        logp = g.logp
    want, here = settle(m, rule), Mind(*(jnp.asarray(x, jnp.int32 if x.dtype == int else jnp.float32) for x in m))
    got, old = by_levels(here, rule), settle(here, rule, jnp)
    for name, a, b, c in zip(want._fields, want, got, old):
        if name == "who":                                                                             # of boards that are there
            a, b, c = (np.where(np.isfinite(m.v), x, -1) for x in (a, b, c))
        if a.dtype in (bool, int, np.int32):
            np.testing.assert_array_equal(a, b, name)
        else:
            far = [np.nanmax(np.abs(a - np.asarray(x)), initial=0) for x in (b, c)]
            np.testing.assert_array_equal(np.isnan(a), np.isnan(b), name)
            assert far[0] < max(2 * far[1], 2e-6), (name, far)                                        # no further from the truth than the long way in half the digits
    level = np.zeros(m.at.shape, int)
    for j in range(m.at.shape[1]):
        level[:, j] = np.where(m.at[:, j] >= K, 1 + level[np.arange(N), np.maximum(m.at[:, j] - K, 0) // NINE], 0)
    assert level.max() >= {0: 0, 5: 1, 12: 2, -24: 5 if rule.each == 1 else 10}[rounds]
    for a, b in zip(wishes(here, got, jnp.asarray(logp), rule, jnp), wishes(here, old, jnp.asarray(logp), rule, jnp)):
        np.testing.assert_allclose(a, b, atol=1e-6)


def test_without_second_thoughts_it_thinks_as_before():
    """chessr/thinking.py with the same rule, in the same game: the same thoughts, the same worth after every round."""
    old = thinking.Rule(own=0.2, by_doubt=True, soft=0.03, prior=0.3, look="doubt", each=4, doubt=1.4, least=0.03, trust=0.005)
    new = Rule(own=0.2, soft=0.03, prior=0.3, each=4, doubt=1.4, least=0.03, trust=0.005, share=0.7)
    g, rec, _, _, m = thought(new, 4)
    x, n = g.x, N
    y = {"v0": x["v0"], "d0": x["d0"], "p1": x["p0"][..., :3], "logp": x["logp"]} | {k: np.full((n, 76, *[3] * int(k[1])), np.nan) for k in ("w1", "w2", "e1", "e2", "q1", "q2")} | {"at": np.full((n, 76), -1)}
    y |= {k: np.full((n, 4, *[3] * int(k[1])), np.nan) for k in ("v1", "v2", "d1", "d2", "p2")}
    for i in range(n):
        for j in np.flatnonzero(x["at"][i] >= 0):
            if x["at"][i, j] < DREAM:
                for k, z in zip(("v1", "v2", "d1", "d2", "p2"), (x["w1"][i, j], x["w2"][i, j], x["e1"][i, j], x["e2"][i, j], x["q1"][i, j][:, :3])):
                    y[k][i, x["at"][i, j]] = z

    def more(rows, ks, boards):                                                                   # the old way asks for its thoughts itself
        for i, k, b in zip(rows, ks, boards):
            z, mv, p = there[i, b]
            y["q1"][i, k] = p[:3]
            z, mv, q, y["w1"][i, k], y["e1"][i, k] = g.step(z, mv[:3], p[:3], True)
            y["q2"][i, k] = q[:, :3]
            z, mv, p, y["w2"][i, k], y["e2"][i, k] = g.step(z, mv[:, :3], q[:, :3], False)
            for j in range(9):
                there[i, 36 + 9 * k + j] = z.reshape(-1)[j], mv.reshape(-1, 6)[j], p.reshape(-1, 6)[j]
    there = {}
    for i in range(n):
        for c in range(4):
            z, mv, p = g.there[i, c]
            z, mv, q, *_ = g.step(z, mv[:3], p[:3], True)
            z, mv, p, *_ = g.step(z, mv[:, :3], q[:, :3], False)
            for j in range(9):
                there[i, 9 * c + j] = z.reshape(-1)[j], mv.reshape(-1, 6)[j], p.reshape(-1, 6)[j]
    ran = 0
    for (a, boards_a), (b, boards_b, m) in zip(thinking.loops(thinking.Record(y, more), old, 4), loops(Record(g.x, g.more), new, 4)):
        np.testing.assert_allclose(a.worth, b.last[:, :4], atol=1e-6)
        np.testing.assert_array_equal(boards_a, boards_b)
        np.testing.assert_allclose(a.weight[:, :36], b.weight[:, 4:40], atol=1e-6)
        ran += 1
    assert ran == 5 and (m.at[:, 4:] >= 4).sum() > 5 * N


def test_a_second_look_is_worth_what_it_brings():
    """Their other replies matter for the favourite, our other answers for the others, by as much as trying says."""
    v = np.array([[0.50, 0.49, 0.30, 0.30]])
    nine = np.repeat(v, 9, 1)
    p = np.log(np.array([0.5, 0.2, 0.1, 0.08, 0.04, 0.03]))
    m = Mind(np.concatenate([v, nine], 1), np.full((1, 40), 0.05), np.tile(p, (1, 40, 1)), np.arange(4)[None], np.zeros((1, 4), int), np.repeat(v[..., None], 3, -1), np.full((1, 4, 3), 0.05), np.tile(p, (1, 4, 3, 1)))
    rule, logp = Rule(theirs=0.8, ours=0.6, own=0.0, trust=0.0), np.log(np.full((1, 4), 0.25))
    s = settle(m, rule)
    np.testing.assert_allclose(s.last[:, :4], v, atol=1e-9)
    np.testing.assert_allclose(s.inner, 1, atol=1e-9)
    on, theirs, ours = gains(m, s, logp, rule)
    rng, there = np.random.default_rng(0), 0.15
    change = 0.8 * 0.05 * rng.exponential(size=10 ** 6) * (rng.random(10 ** 6) < there)
    assert theirs[0, 0] == pytest.approx((np.maximum(0.5 - change, 0.49) - (0.5 - change)).mean(), rel=0.02) and (theirs[0, 1:] == 0).all()
    better = [0.6 * 0.05 * k * rng.exponential(size=10 ** 6) * (rng.random(10 ** 6) < there) for k in s.answers[0, 1]]             # after each of their three replies
    assert ours[0, 1] == pytest.approx(sum((np.maximum(0.49 + x, 0.5) - 0.5).mean() for x in better), rel=0.02) and ours[0, 0] == 0 and ours[0, 2] < 1e-3 * ours[0, 1]
    assert (on[0, :4] == 0).all() and (on[0, 4:22] > 0).all()
    assert (gains(m, s, logp, replace(rule, theirs=0.0))[1] == 0).all() and (gains(m, s, logp, replace(rule, ours=0.0))[2] == 0).all()
    none = [np.zeros((1, 40), bool), np.zeros((1, 4), bool), np.array([[False, True, False, False]])]
    at, way = pick(m, s, logp, rule, can=none)
    assert at.tolist() == [[1, -1, -1, -1]] and way.tolist() == [[2, 0, 0, 0]]


def test_a_second_look_by_what_the_glance_said():
    """A reply put aside is a board like any other: it spoils our favourite if it turns out to be so much better for them; how likely that is, trying says."""
    v = np.array([[0.50, 0.49, 0.30, 0.30]])
    nine, p = np.repeat(v, 9, 1), np.log(np.array([0.5, 0.2, 0.1, 0.08, 0.04, 0.03]))
    o, od = np.tile(np.array([0.52, 0.47, np.nan]), (1, 4, 1)), np.tile(np.array([0.05, 0.02, np.nan]), (1, 4, 1))
    m = Glanced(np.concatenate([v, nine], 1), np.full((1, 40), 0.05), np.tile(p, (1, 40, 1)), np.arange(4)[None], np.zeros((1, 4), int), np.repeat(v[..., None], 3, -1), np.full((1, 4, 3), 0.05), np.tile(p, (1, 4, 3, 1)), o, od)
    rule, logp = Rule(own=0.0, trust=0.0, aside=0.7, ours=0.6), np.log(np.full((1, 4), 0.25))
    s = settle(m, rule)
    np.testing.assert_allclose(s.last[:, :4], v, atol=1e-9)                                                # they do not count by themselves
    _, theirs, ours = gains(m, s, logp, rule)
    rng = np.random.default_rng(0)
    there = [x + 0.5513 * rule.doubt * y * rng.logistic(size=10 ** 6) for x, y in ((0.52, 0.05), (0.47, 0.02))]
    assert theirs[0, 0] == pytest.approx(0.7 * sum(np.maximum(0.49 - x, 0).mean() for x in there), rel=0.02) and (theirs[0, 1:] == 0).all() and ours[0, 1] > 0
    counted = settle(m, replace(rule, counts=1.0))
    assert (counted.last[:, :4] < v + 1e-9).any() and counted.last[0, 0] == pytest.approx(plain(trees(m, True)[0][0][0], rule)[0], abs=1e-9) != s.last[0, 0]


@pytest.mark.parametrize("rule", [replace(LOOKS, aside=1.0), replace(LOOKS, aside=0.5, counts=1.0, theirs=0), replace(LOOKS, counts=1.0, own=0.3)])
def test_replies_put_aside_in_a_record(rule):
    """The same as the plain way, also when they count; and read from a file, or while some have finished, it is the same once more."""
    g, rec, s, boards, m = thought(rule, K=7, room=90)
    np.testing.assert_allclose(s.last, [[plain(b, rule)[0] for b in last] for last, _ in trees(m, bool(rule.counts))], atol=1e-6)
    ways = np.bincount(m.way[m.at >= 0], minlength=3)
    assert isinstance(m, Glanced) and ways[1] > N / 2 and ways[2] > N / 2 and np.isfinite(m.o[m.way == 0]).sum() > 5 * N
    *_, (s2, boards2, _) = loops(Record(unpacked(packed(g.x | {k: np.zeros(1) for k in ("root_v", "root_d", "sf")}))), rule, 5)
    assert np.array_equal(boards, boards2)
    np.testing.assert_allclose(s2.last[:, :7], s.last[:, :7], atol=3e-3)
    some = replace(rule, enough=0.004)
    g, _, s, boards, m = thought(some, rounds=9, K=7, room=90)
    left, last = np.zeros(N, int), np.full((N, 7), np.nan)
    for rows, s1, b, _ in while_it_pays(Record(g.x), some, 9):
        left[rows], last[rows] = b, s1.last[:, :7]
    assert np.array_equal(left, boards) and len(set(boards)) > 5
    np.testing.assert_allclose(last, s.last[:, :7], atol=1e-9)
    with pytest.raises(AssertionError):                                                                    # the player itself does not know this yet
        go_on(m, None, None, None, None, rule, 3)


def test_only_what_was_thought_about_is_played():
    _, _, s, _, m = thought(WIDE, 1, K=6)
    lp = np.zeros((N, 6))
    lp[np.isnan(m.v[:, :6])] = -np.inf
    y, everything = choice(m, s, lp, WIDE), score(s, lp, WIDE)
    best, over = y.argmax(1), m.d[:, :6] == 0
    assert np.isfinite(y).any(1).all() and (np.isfinite(everything[:, 4:]) & ~s.begun[:, 4:6] & ~over[:, 4:]).sum() > N / 4
    np.testing.assert_array_equal(np.isfinite(y), np.isfinite(everything) & (s.begun[:, :6] | over))
    assert (s.begun[np.arange(N), best] | over[np.arange(N), best]).all()


@pytest.mark.parametrize("rule", RULES[:4])
def test_a_record_says_the_same_again(rule):
    """The record grows while other rules think; afterwards each rule finds its own thoughts in it, in whatever order they are, also in two bytes a number."""
    g = Game()
    rec = Record(g.x, g.more)
    live = [(s, b) for s, b, _ in loops(rec, rule, 5)]
    for other in RULES:
        list(loops(rec, other, 4))
    so_far, again = len(g.asked), Record({k: v.copy() for k, v in g.x.items()})
    again.missed = 0
    for (a, x), (b, y, _) in zip(live, loops(again, rule, 5)):
        np.testing.assert_allclose(a.last, b.last, atol=1e-9)
        np.testing.assert_array_equal(x, y)
    assert len(g.asked) == so_far and again.missed == 0
    small = unpacked(packed(g.x | {k: np.zeros(N) for k in ("root_v", "root_d", "sf")}))
    for k in g.x:
        np.testing.assert_allclose(small[k], g.x[k], atol=1e-5, rtol=2e-3 if k in ("p0", "q1", "p2") else 0)


@pytest.mark.parametrize("enough", [1e-7, 0.002, 0.01])
@pytest.mark.parametrize("rule", RULES[:4])
def test_who_has_nothing_to_gain_leaves_and_nothing_changes(rule, enough):
    """Positions that leave because no thought is worth it are as they would be had they stayed; the higher the price of a thought, the fewer there are."""
    g, rule = Game(), replace(rule, enough=enough)
    rec = Record(g.x, g.more)
    list(loops(rec, rule, 5))
    whole, some = Record(g.x), Record(g.x)
    whole.missed = some.missed = 0
    stayed, left = list(loops(whole, rule, 5)), list(while_it_pays(some, rule, 5))
    final = {}
    for (a, x, m), (rows, b, y, k) in zip(stayed, left):
        for u, v in ((a.last, b.last), (a.weight, b.weight), (m.v, k.v), (x, y)):
            np.testing.assert_array_equal(u[rows], v)
        final |= {i: (b.last[j, :4], y[j]) for j, i in enumerate(rows)}
    end, boards, _ = stayed[-1]
    for i in range(N):
        np.testing.assert_array_equal(final[i][0], end.last[i, :4])
        assert final[i][1] == boards[i]
    here = [len(rows) for rows, *_ in left]
    assert here[0] == N and here == sorted(here, reverse=True) and (enough < 0.01 or here[-1] < N / 2 or len(here) < 6) and whole.missed == some.missed == 0


@pytest.mark.parametrize("rule", [*RULES, LOOKS])
@pytest.mark.parametrize("K", [4, 6])
def test_the_player_thinks_as_the_record_says(rule, K):
    """The compiled loop inside the player against the recorded way."""
    jnp = pytest.importorskip("jax.numpy")
    g, _, want, boards, m = thought(rule, 5, K=K)
    first, z, moves = beginning(g, m, K)
    got, t = go_on(first, jnp.asarray(g.logp), jnp.asarray(z), jnp.asarray(moves), lambda z, mv, k: scrambled(jnp, z, mv), rule, 5)
    close = np.isclose(got.last[:, :K], want.last[:, :K], atol=1e-4, equal_nan=True).all(1)
    assert close.mean() > 0.9 and (np.asarray(t.way) == m.way).all(1).mean() > 0.85             # a tie may be broken the other way in half the digits
    assert np.isfinite(np.asarray(t.v)).sum() + np.isfinite(np.asarray(t.v1)).sum() + N + others(rule, t).sum() == pytest.approx(boards.sum(), rel=0.03)
    if rule.glance:
        same = (np.asarray(t.at) == m.at).all(1) & (np.asarray(t.way) == m.way).all(1)
        np.testing.assert_allclose(np.asarray(t.p)[same], m.p[same], atol=1e-4)                     # in the same order from then on
        assert sum(not np.array_equal(g.likeliest[i, b][0], g.there[i, b][1]) for i, b in g.likeliest) > 0.5 * len(g.likeliest) > 2 * N
    none, _ = go_on(first, jnp.asarray(g.logp), jnp.asarray(z), jnp.asarray(moves), None, rule, 0)
    np.testing.assert_allclose(none.last, settle(Mind(*map(np.asarray, first)), rule).last, atol=1e-5)


def others(rule, m):
    """The boards after the other three replies, where a thought has started after a glance at all six."""
    at, way, p = (np.asarray(x) for x in (m.at, m.way, m.p))
    return np.where((at >= 0) & (way == 0), np.isfinite(p[np.arange(len(at))[:, None], np.maximum(at, 0), 3:]).sum(-1), 0).sum(1) if rule.glance else np.zeros(len(at), int)


@pytest.mark.parametrize("width, K", [(4, 4), (12, 4), (96, 4), (12, 8)])
@pytest.mark.parametrize("rule", [replace(LOOKS, enough=0.002), replace(DEEP, enough=0.003), replace(WIDE, enough=0.002), replace(RULES[2], enough=0.01), replace(RULES[3], enough=0.004), replace(RULES[4], enough=0.02)])
def test_thoughts_are_shared_out_and_nobody_notices(rule, width, K):
    """Every position thinks as if it were alone, whatever the others do and however few thoughts are pictured at once; easy ones are done sooner. With eight candidates it also thinks about a fifth."""
    jnp = pytest.importorskip("jax.numpy")
    g, _, want, boards, m = thought(rule, 6, K=K)
    first, z, moves = beginning(g, m, K)
    assert K == 4 or (np.isin(m.at, range(4, K)) & (m.way == 0)).any(1).sum() > 5
    asked = []

    def see(z, mv, who):
        asked.append(len(mv))
        assert who.shape == mv.shape
        return scrambled(jnp, z, mv)
    got, t = share_out(first, jnp.asarray(g.logp), jnp.asarray(z), jnp.asarray(moves), see, rule, 6, width)
    assert set(asked) == {(6 if rule.glance else 3) * width, 9 * width}
    close = np.isclose(got.last[:, :K], want.last[:, :K], atol=1e-4, equal_nan=True).all(1)
    may = [np.isfinite(np.asarray(choice(x, y, g.logp, rule))) for x, y in ((t, got), (m, want))]
    assert (may[0] == may[1]).all(1)[close].all() and (may[0].sum(1) > 4).any() == (K > 4)          # only what was thought about may be played
    same = (np.asarray(t.at) == m.at).all(1) & (np.asarray(t.way) == m.way).all(1)
    assert close.mean() > 0.9 and same.mean() > 0.85
    cost = 1 + np.isfinite(np.asarray(t.v)).sum(1) + np.isfinite(np.asarray(t.v1)).sum((1, 2)) + others(rule, t)
    np.testing.assert_array_equal(cost[same], boards[same])
    thoughts = (m.at >= 0).sum(1) - (m.at[:, :DREAM] >= 0).sum(1)
    assert thoughts.min() < rule.each and thoughts.max() >= 2 * rule.each                           # some think much longer than others
    again, _ = go_on(first, jnp.asarray(g.logp), jnp.asarray(z), jnp.asarray(moves), see, rule, 6)
    np.testing.assert_allclose(again.last, got.last, atol=1e-6)


@pytest.mark.parametrize("rule, K", [(replace(LOOKS, enough=0.002), 4), (replace(WIDE, enough=0.002), 8)])
def test_one_store_for_the_pictures_of_all(rule, K):
    """Most positions think for a short time and a few for a long one, so a batch shares the room for its pictures. With room for what it thinks nothing changes; when it is used up, nobody thinks on."""
    jnp = pytest.importorskip("jax.numpy")
    g, _, _, _, m = thought(rule, 6, K=K)
    first, z, moves = beginning(g, m, K)

    def think(store):
        s, t = share_out(first, jnp.asarray(g.logp), jnp.asarray(z), jnp.asarray(moves), lambda z, mv, who: scrambled(jnp, z, mv), replace(rule, store=store), 6, 12)
        return s, t, (np.asarray(t.at)[:, DREAM:] >= 0).sum(1)
    (s, t, count), width = think(0), 12
    assert 2 * width < count.sum() < 0.8 * N * 6 * rule.each                                         # of the room that the longest thoughts would need
    s1, t1, count1 = think(count.sum() / N)
    for a, b in zip((s.last, *t), (s1.last, *t1)):
        np.testing.assert_array_equal(a, b)
    s2, t2, count2 = think(0.5 * count.sum() / N)
    assert 0.5 * count.sum() - 1 < count2.sum() <= 0.5 * count.sum() + width + 1 and (count2 <= count).all()
    few = count2 == count                                                                            # who was done by then has noticed nothing
    assert few.any() and not few.all() and np.isfinite(np.asarray(s2.last)[:, 0]).all()
    np.testing.assert_allclose(np.asarray(s2.last)[few], np.asarray(s.last)[few], atol=1e-6)


@pytest.mark.parametrize("enough", [1e-7, 0.002])
def test_the_last_word_is_weighed_anew(enough):
    """Where to think is decided as ever; only when the thinking is over, other numbers say what it has shown. Recorded or compiled, in both loops."""
    jnp = pytest.importorskip("jax.numpy")
    rule, end = replace(WIDE, enough=enough), dict(own=0.3, soft=0.01, prior=0.2, trust=0.05, share=0.9)
    both = replace(rule, end=list(end.values()))
    assert both.last_word() == replace(rule, **end) and rule.last_word() is rule and hash(both) != hash(rule)
    g, _, s, boards, m = thought(rule, 6, K=6)
    _, _, t, cost, k = thought(both, 6, K=6)
    np.testing.assert_array_equal(m.at, k.at)
    np.testing.assert_array_equal(s.last, t.last)                                                   # so far nothing else
    want = in_the_end(k, t, both)
    np.testing.assert_array_equal(want.last, settle(m, replace(rule, **end)).last)
    assert in_the_end(m, s, rule) is s and not np.allclose(want.last[:, :6], s.last[:, :6], atol=1e-3, equal_nan=True)
    there = np.isfinite(y := choice(k, want, g.logp, both))
    np.testing.assert_allclose(y[there], (want.last[:, :6] + 0.05 * np.where(np.isfinite(g.logp), g.logp, 0))[there])
    first, z, moves = beginning(g, m, 6)
    got, pictured = go_on(first, jnp.asarray(g.logp), jnp.asarray(z), jnp.asarray(moves), lambda z, mv, k: scrambled(jnp, z, mv), both, 6)
    assert np.isclose(got.last[:, :6], want.last[:, :6], atol=1e-4, equal_nan=True).all(1).mean() > 0.9 and (np.asarray(pictured.at) == m.at).all(1).mean() > 0.85
    none, _ = go_on(first, jnp.asarray(g.logp), jnp.asarray(z), jnp.asarray(moves), None, both, 0)
    np.testing.assert_allclose(none.last, settle(Mind(*map(np.asarray, first)), both.last_word()).last, atol=1e-5)


def beginning(g, m, K):
    """What the compiled loop begins with: the dream of these positions, what is needed to go on from its boards."""
    jnp = pytest.importorskip("jax.numpy")
    first = Mind(*(jnp.asarray(getattr(m, k)[:, :K + NINE * DREAM if k in "vdp" else DREAM], jnp.int32 if k in ("at", "way") else jnp.float32) for k in Mind._fields))
    z, moves = np.zeros((N, K + 36), np.uint32), np.zeros((N, K + 36, 6), np.int32)
    slot = {(i, b): k for i in range(N) for k, b in enumerate(g.x["at"][i]) if b >= 0 and g.x["way"][i, k] == 0}
    chances = np.array(first.p)

    def put(i, here, b):
        z[i, here], moves[i, here] = g.there[i, b][:2]
        if here >= K and (i, b) in g.likeliest:                                                       # the dream itself has not looked at the boards after the moves here
            moves[i, here], chances[i, here] = g.likeliest[i, b]
    for i in range(N):
        for b in range(K):
            put(i, b, b)
            if b >= DREAM and (i, b) in g.likeliest:
                moves[i, b], chances[i, b] = g.likeliest[i, b]
        for j in range(DREAM):
            if m.at[i, j] >= 0:
                for r in range(9):
                    put(i, K + 9 * j + r, K + 9 * slot[i, m.at[i, j]] + r)
    return first._replace(p=jnp.asarray(chances)), z, moves


TWO_CARDS = """
import sys
sys.path.insert(0, r"{tests}")
from types import SimpleNamespace
import numpy as np, jax, jax.numpy as jnp
from jax.sharding import Mesh
from chessr.dreamlearn import DreamLearner
from chessr.wider import Mind, go_on
import test_wider as T
assert len(jax.devices()) == 2
for rule in (T.WIDE, T.DEEP, T.replace(T.WIDE, enough=0.001), T.LOOKS, T.replace(T.LOOKS, enough=0.001), T.replace(T.LOOKS, enough=0.001, store=11)):
    g, _, _, _, m = T.thought(rule, 0)
    rng = np.random.default_rng(3)
    rows = [np.asarray(x, np.int32 if k in ("at", "way") else np.float32) for k, x in zip(Mind._fields, m)] + [g.logp, rng.integers(0, 2 ** 32, (T.N, 40), np.uint32), rng.integers(0, 1000, (T.N, 40, 6))]

    def f(*x):
        s, t = go_on(Mind(*x[:8]), *x[8:], lambda z, moves, k: T.scrambled(jnp, z, moves), rule, 3)
        return s.last, t
    one, two = jax.jit(f)(*rows), jax.jit(DreamLearner.mapped(SimpleNamespace(mesh=Mesh(np.array(jax.devices()), ("b",))), f, 0, len(rows)))(*rows)
    assert (np.asarray(one[1].at) >= 0).sum() > (8 if rule.enough < 1e-6 else 6) * T.N
    for a, b in zip(jax.tree.leaves(one), jax.tree.leaves(two)):
        np.testing.assert_allclose(a, b, atol=1e-5)
"""


def test_two_cards_think_as_one():
    """On Kaggle's machine each of two graphics cards thinks about half of the positions."""
    pytest.importorskip("jax")
    here = os.path.dirname(os.path.abspath(__file__))
    env = {**os.environ, "XLA_FLAGS": "--xla_force_host_platform_device_count=2", "JAX_PLATFORMS": "cpu", "PYTHONPATH": os.path.dirname(here), "KERAS_BACKEND": "jax"}
    subprocess.run([sys.executable, "-c", TWO_CARDS.format(tests=here)], env=env, check=True, stdin=subprocess.DEVNULL, timeout=300)


def test_a_file_says_which_way_to_think(tmp_path):
    f = tmp_path / "rule.json"
    f.write_text('{"rule": {"own": 0.2, "theirs": 0.7, "ours": 0.4, "share": 0.1}, "rounds": 6}')
    assert thinking.read_rule(f) == (Rule(own=0.2, theirs=0.7, ours=0.4, share=0.1), 6)
    f.write_text('{"rule": {"own": 0.2, "theirs": 0.7, "end": [0.1, 0.01, 0.2, 0.004, 0.5]}, "rounds": 60}')
    assert thinking.read_rule(f) == (Rule(own=0.2, theirs=0.7, end=(0.1, 0.01, 0.2, 0.004, 0.5)), 60) and thinking.read_rule(f)[0].last_word() == Rule(own=0.1, soft=0.01, prior=0.2, trust=0.004, share=0.5, theirs=0.7)
    f.write_text('{"rule": {"own": 0.2, "look": "doubt"}, "rounds": 4}')
    assert thinking.read_rule(f) == (thinking.Rule(own=0.2, look="doubt"), 4)
