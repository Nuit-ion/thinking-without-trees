"""Thinking on, and asking what else could be played (docs/IMAGINATION.md, "Second thoughts").

chessr/thinking.py goes deeper: a thought starts at one of the dream's last boards, always with the three likeliest moves. But most of what the player still gives away it loses to moves that were never
pictured. So a thought may also come back to a board where one has already started, and look at the next three moves there. Where to think stays one question: what could change our choice most?

    0  go on: their three likeliest replies, our three likeliest answers to each
    1  what else could they play? their next three replies, our three likeliest answers to each. Only our favourite can be spoiled by that
    2  what else could we play? their three likeliest replies again, our next three answers to each. Only a move that is not our favourite can become it by that

With `Rule.glance` the three replies of a thought are not simply the likeliest: the boards after all six get a glance, and the thought goes on with the three that look best for the opponent ("A glance at six").
From then on the six stand in this order, and the next three are the other three.

The opponent's boards have numbers: 0 to K - 1 after our candidates, then nine for every thought, K + 9 j + 3 r + a after its reply r and our answer a. The dream itself is the first four thoughts, one
at each of the first four candidates. Only arithmetic on win chances (all ours; NaN: no such board), the same for numpy and jax.numpy: nothing is changed in place.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np

DREAM, NINE = 4, 9                                                  # thoughts that are the dream itself; last boards of a thought
WIDTH = 0.5                                                         # thoughts pictured at once for every position of a batch, if positions think for different times


class Mind(NamedTuple):
    """All that n positions have pictured so far: B = K + 9 T boards of the opponent's, T thoughts.
    v, d (n, B), p (n, B, 6): win chance, doubt (0: the game is over), log chances of the six likeliest moves there (NaN: no such move).
    at, way (n, T): the board where a thought starts (-1: no such thought), and which moves it looks at.
    v1, d1 (n, T, 3), q (n, T, 3, 6): the same of the boards after its three replies, where we are to move."""
    v: Any
    d: Any
    p: Any
    at: Any
    way: Any
    v1: Any
    d1: Any
    q: Any


class Glanced(NamedTuple):
    """The same after glances at six replies. o, od (n, T, 3): our win chance after the three replies that a thought put aside, and the doubt about it (NaN: none, or this thought did not go on, but came back)."""
    v: Any
    d: Any
    p: Any
    at: Any
    way: Any
    v1: Any
    d1: Any
    q: Any
    o: Any
    od: Any


@dataclass(frozen=True)
class Rule:
    """own: how much a board's own win chance counts beside what the dream behind it says (more, if the boards behind it are the more doubtful ones). soft: moves of a side that are worse than its best one by
    so much still count, by their chance to the power `prior`. trust: how much a candidate's log chance counts beside its worth.
    each: so many thoughts at once. doubt, least: a board is worth thinking about for what it may be off by: the network's doubt times this, but at least so much.
    theirs, ours: if the best move at a board is one of the next three, it is better than those pictured by about the doubt about that board times this; 0: they are never looked at.
    share: 0, the next three moves only add to what the first three say; 1, all six are treated alike, so that three bad moves more make their side look worse.
    enough: too small a gain for a thought. Close to 0, every position gets as many thoughts as there may be; higher, the player thinks long where the choice is open and moves at once where it is clear.
    candidates: so many of the likeliest moves are looked at. The dream is about the first four; the others are boards that nobody has thought about yet, until a thought there is worth it.
    glance: 0, a thought goes on with their three likeliest replies. Otherwise the boards after their six likeliest get a glance first, and it goes on with the three that look best for them: win chance + this x log
    chance. That costs up to three boards more.
    aside: how much the glance at the three replies put aside says about a second look at them (so far only for records that have kept it, `Glanced`). Each of them is a board like any other that nobody has thought about
    yet: our favourite is spoiled if it turns out to be so much better for them. 1: as it stands; 0: `theirs` decides, which only knows how likely they are. counts: 1, they also count with what the glance said
    of them when a board is settled; 0, only once somebody has thought about them.
    store: room for the pictures of so many thoughts after the dream, on average over the positions of a batch, which share it (0: for as many as there may be). Most positions think for a short time and a few for a
    very long one, so a fifth of the room is enough; if it is ever used up, nobody thinks on.
    end: own, soft, prior, trust and share once more, for the last word, when the thinking is over; (): the same. The more was pictured, the more sharply it wants to be weighed, but where to think next is better
    decided by the softer numbers."""
    own: float = 0.124
    soft: float = 0.0175
    prior: float = 0.114
    trust: float = 0.0042
    each: int = 4
    doubt: float = 1.53
    least: float = 0.0264
    theirs: float = 0.0
    ours: float = 0.0
    share: float = 0.0
    enough: float = 1e-7
    candidates: int = 4
    end: tuple = ()
    glance: float = 0.0
    aside: float = 0.0
    counts: float = 0.0
    store: float = 0.0

    def __post_init__(self):
        object.__setattr__(self, "end", tuple(self.end))                            # a file says it as a list
        assert len(self.end) in (0, 5)

    def last_word(self) -> Rule:
        return replace(self, end=(), **dict(zip(("own", "soft", "prior", "trust", "share"), self.end))) if self.end else self


def read_rule(path) -> tuple:
    """A rule and how often it thinks on, from a file: {"rule": {...}, "rounds": 4}."""
    x = json.loads(Path(path).read_text())
    return Rule(**x["rule"]), int(x["rounds"])


def by_glance(v, p, glance, xp=np):
    """The order of their six moves after a glance at the boards behind them, best for them first (any, 6). v: our win chance there, p: the log chances of the moves (NaN: no such move; these come last)."""
    none = xp.isnan(p)
    return xp.argsort(xp.where(none, xp.inf, v - glance * xp.where(none, 0, p)), -1, stable=True)


def merge(x, dx, p, sign, rule, xp):
    """The moves of one side as one number, over the last axis: the three likeliest, then the next three. -> its worth, its doubt, how much each move counts. sign: 1 our moves, -1 theirs."""
    there = ~xp.isnan(x)
    q = xp.where(there, rule.prior * xp.maximum(p, -30), -xp.inf)
    top = q.max(-1, keepdims=True)
    q = xp.exp(q - xp.where(xp.isinf(top), 0, top))
    y = xp.where(there, sign * x / rule.soft, -xp.inf)
    best = y.max(-1, keepdims=True)
    e = q * xp.exp(y - xp.where(xp.isinf(best), 0, best))
    total, alike = e.sum(-1, keepdims=True), q[..., :3].sum(-1) + rule.share * q[..., 3:].sum(-1)
    k = e / xp.maximum(total, 1e-30)
    w = sign * rule.soft * (xp.where(xp.isinf(best), 0, best)[..., 0] + xp.log(xp.maximum(total[..., 0], 1e-30)) - xp.log(xp.maximum(alike, 1e-30)))
    return xp.where(there.any(-1), w, xp.nan), (k * xp.where(there, dx, 0)).sum(-1), k


def with_own(e, de, v, dv, rule, xp):
    """What the network says about the board itself counts too. Also: how much what is behind the board counts."""
    a, b, none = rule.own * de ** 2, (1 - rule.own) * dv ** 2, xp.isnan(e)
    own = a / xp.maximum(a + b, 1e-12)
    return xp.where(none, v, (1 - own) * e + own * v), xp.where(none, dv, (1 - own) * de + own * dv), xp.where(none, 0.0, 1 - own)


class Settled(NamedTuple):
    """last (n, B): every board of theirs with all that came of thinking about it; the first K are what the candidates are worth. weight (n, B): how much it counts for its candidate, who (n, B).
    Of the thoughts that go on (way 0), inner (n, T): how much what lies behind the board counts for the candidate; answers (n, T, 3): the same for our boards after its three replies.
    looked (n, T, 2): has a thought of way 1, of way 2 come back to it? begun (n, B): has a thought started at this board?"""
    last: Any
    weight: Any
    who: Any
    inner: Any
    answers: Any
    looked: Any
    begun: Any


def settle(m: Mind, rule: Rule, xp=np) -> Settled:
    (n, T), B = m.at.shape, m.v.shape[1]
    K, row, places = B - NINE * T, xp.arange(n)[:, None], xp.arange(B)
    groups = [slice(0, DREAM)] + [slice(s, s + rule.each) for s in range(DREAM, T, rule.each)]           # thoughts of a group do not start from each other's boards
    same = (m.at[:, :, None] == m.at[:, None, :]) & (m.at >= 0)[:, :, None]

    def of_way(k):
        """For each thought the one of this way that starts at the same board, -1: none (n, T)."""
        hit = same & (m.way[:, None, :] == k)
        return xp.where(hit.any(-1), hit.argmax(-1), -1)
    first, others, more = (of_way(k) for k in range(3))

    def only(j, x):
        """x (n, T, ...) of the thoughts j (n, G); NaN: no such thought."""
        return xp.where((j >= 0).reshape(*j.shape, *[1] * (x.ndim - 2)), x[row, xp.maximum(j, 0)], xp.nan)

    def boards(x, j):
        """x (n, B) at the nine last boards of the thoughts j (n, G) -> (n, G, 3, 3)"""
        i = K + NINE * xp.maximum(j, 0)[..., None] + xp.arange(NINE)
        return xp.where((j >= 0)[..., None], x[row[..., None], i], xp.nan).reshape(*j.shape, 3, 3)
    last, off, said = m.v, m.d, []
    for g in reversed(groups):                                       # a thought starts at a board that was there before it, so the later ones are settled first
        at, r, a = m.at[:, g], others[:, g], more[:, g]
        j = xp.broadcast_to(xp.arange(T)[g], at.shape)

        def six(x):
            """Of their six replies our six answers each."""
            other = boards(x, r)
            return xp.concatenate([xp.concatenate([boards(x, j), boards(x, a)], -1), xp.concatenate([other, xp.full(other.shape, xp.nan, other.dtype)], -1)], -2)
        e, de, k2 = merge(six(last), six(off), xp.concatenate([m.q[:, g], only(r, m.q)], -2), 1, rule, xp)
        v1, d1 = (xp.concatenate([x[:, g], only(r, x)], -1) for x in (m.v1, m.d1))
        if rule.counts:                                              # of the others at least what the glance said
            v1, d1 = (xp.concatenate([x[..., :3], xp.where((r >= 0)[..., None], x[..., 3:], y[:, g])], -1) for x, y in ((v1, m.o), (d1, m.od)))
        w, dw, more2 = with_own(e, de, v1, d1, rule, xp)
        e, de, k1 = merge(w, dw, m.p[row, xp.maximum(at, 0)], -1, rule, xp)
        w, dw, more1 = with_own(e, de, *(x[row, xp.maximum(at, 0)] for x in (m.v, m.d)), rule, xp)
        here = (places == at[..., None]) & ((at >= 0) & (m.way[:, g] == 0))[..., None]
        last, off = (xp.where(here.any(1), xp.where(here, y[..., None], 0).sum(1), x) for x, y in ((last, w), (off, dw)))
        said.append((more1, k1, more2, k2))
    weight, who = xp.ones((n, K), m.v.dtype), xp.broadcast_to(xp.arange(K)[None], (n, K))
    inner, ours, theirs = (xp.zeros((n, 0, *s), m.v.dtype) for s in ((), (6,), (6, 6)))
    for g, (more1, k1, more2, k2) in zip(groups, reversed(said)):
        at, way, f = xp.maximum(m.at[:, g], 0), m.way[:, g], first[:, g]
        i = xp.where((m.at[:, g] >= 0) & (way == 0), weight[row, at] * more1, 0)
        o = i[..., None] * k1 * more2
        inner, ours, theirs = (xp.concatenate([x, y], 1) for x, y in ((inner, i), (ours, o), (theirs, o[..., None] * k2)))
        b, way = theirs[row, xp.maximum(f, 0)], way[..., None, None]
        b = xp.where(way == 0, b[..., :3, :3], xp.where(way == 1, b[..., 3:, :3], b[..., :3, 3:]))
        weight = xp.concatenate([weight, xp.where((f >= 0)[..., None, None], b, 0).reshape(n, -1)], 1)
        who = xp.concatenate([who, xp.repeat(who[row, at], NINE, 1)], 1)
    begun = ((places == m.at[..., None]) & (m.way == 0)[..., None]).any(1)
    return Settled(last, xp.where(xp.isnan(m.v), 0, weight), who, inner, ours[..., :3], xp.stack([others >= 0, more >= 0], -1), begun)


def by_levels(m: Mind, rule: Rule) -> Settled:
    """`settle` inside the player: not one group of thoughts after the other, but all thoughts of a level at once, from the ends of the lines to where they begin. To a card, starting a small piece of work costs more
    than doing it, and a dream of 240 thoughts has 61 groups but hardly ever more than ten levels. The same numbers but for the last digits, and far less to compile."""
    import jax
    import jax.numpy as jnp
    assert not rule.counts
    (n, T), B = m.at.shape, m.v.shape[1]
    K, row = B - NINE * T, jnp.arange(n)[:, None]
    there, at, every = m.at >= 0, jnp.maximum(m.at, 0), jnp.broadcast_to(jnp.arange(T), (n, T))
    starts = jnp.full((n, B, 3), -1).at[row, jnp.where(there, m.at, B), m.way].set(every, mode="drop")                 # board, way -> the thought; B: no such board
    first, others, more = (jnp.where(there, starts[row, at, k], -1) for k in range(3))
    leads = there & (m.way == 0)

    def further(s):
        """How many thoughts came before each one on its line, twice as many steps at a time."""
        level, up = s
        k = jnp.maximum(up, 0)
        return level + jnp.where(up >= 0, level[row, k], 0), jnp.where(up >= 0, up[row, k], -1)
    before = jnp.where(there & (m.at >= K), (at - K) // NINE, -1)
    level, _ = jax.lax.while_loop(lambda s: (s[1] >= 0).any(), further, ((before >= 0).astype(before.dtype), before))

    def nine(j):
        """The last boards of the thoughts j (n, T), B: no such thought -> (n, T, 3, 3)"""
        return jnp.where((j >= 0)[..., None], K + NINE * j[..., None] + jnp.arange(NINE), B).reshape(n, T, 3, 3)
    a, b, c = nine(every), nine(others), nine(more)
    six = jnp.concatenate([jnp.concatenate([a, c], -1), jnp.concatenate([b, jnp.full_like(b, B)], -1)], -2)             # behind each thought that leads: of their six replies our six answers each

    def with_others(x):
        """Of their first three replies, and of the next three (NaN: nobody has asked for them)."""
        return jnp.concatenate([x, jnp.where((others >= 0).reshape(n, T, *[1] * (x.ndim - 2)), x[row, jnp.maximum(others, 0)], jnp.nan)], 2)
    q, v1, d1, p, v, d = (*map(with_others, (m.q, m.v1, m.d1)), *(x[row, at] for x in (m.p, m.v, m.d)))

    def think(last, off):
        w, dw = (x.at[row[..., None, None], six].get(mode="fill", fill_value=jnp.nan) for x in (last, off))
        e, de, k2 = merge(w, dw, q, 1, rule, jnp)
        w, dw, more2 = with_own(e, de, v1, d1, rule, jnp)
        e, de, k1 = merge(w, dw, p, -1, rule, jnp)
        return *with_own(e, de, v, d, rule, jnp), k1 * more2, k2

    def one_up(s):
        k, last, off = s
        w, dw, *_ = think(last, off)
        here = jnp.where(leads & (level == k), at, B)
        return k - 1, last.at[row, here].set(w.astype(last.dtype), mode="drop"), off.at[row, here].set(dw.astype(off.dtype), mode="drop")
    _, last, off = jax.lax.while_loop(lambda s: s[0] >= 0, one_up, (jnp.where(leads, level, -1).max(), m.v, m.d))
    _, _, more1, k1, k2 = think(last, off)                                                             # everything behind every board is settled now: what counts how much?
    share, way = (more1[..., None, None] * k1[..., None] * k2)[row, jnp.maximum(first, 0)], m.way[..., None, None]
    share = jnp.where(way == 0, share[..., :3, :3], jnp.where(way == 1, share[..., 3:, :3], share[..., :3, 3:]))        # a last board's part of the board where its thought starts
    weight = jnp.concatenate([jnp.ones((n, K), m.v.dtype), jnp.where((first >= 0)[..., None, None], share, 0).reshape(n, -1)], 1)
    who = jnp.concatenate([jnp.broadcast_to(jnp.arange(K), (n, K)), jnp.repeat(at, NINE, 1)], 1)
    weight, who = jax.lax.while_loop(lambda s: (s[1] >= K).any(), lambda s: (s[0] * s[0][row, s[1]], s[1][row, s[1]]), (weight, who))
    inner = jnp.where(leads, weight[row, at] * more1, 0)
    return Settled(last, jnp.where(jnp.isnan(m.v), 0, weight), who, inner, (inner[..., None] * k1)[..., :3], jnp.stack([others >= 0, more >= 0], -1), starts[..., 0] >= 0)


def in_the_end(m: Mind, s: Settled, rule: Rule, settled=settle) -> Settled:
    """How things stand when the thinking is over. s: how they stood while it went on."""
    return settled(m, rule.last_word()) if rule.end else s


def score(s: Settled, logp, rule: Rule, xp=np):
    """What we choose by (n, K); -inf: no such candidate."""
    worth, there = s.last[:, :logp.shape[1]], xp.isfinite(logp)
    return xp.where(xp.isnan(worth) | ~there, -xp.inf, worth + rule.trust * xp.where(there, logp, 0))


def choice(m: Mind, s: Settled, logp, rule: Rule, xp=np):
    """The same for the choice itself (s: `in_the_end`): only a candidate that was thought about, or after which the game is over, may be played."""
    K = logp.shape[1]
    return xp.where(s.begun[:, :K] | (m.d[:, :K] == 0), score(s, logp, rule.last_word(), xp), -xp.inf)


def gains(m: Mind, s: Settled, logp, rule: Rule, xp=np):
    """How much better our choice gets on average if we think ... (n, B) on from a board, (n, T) of their other replies where a thought has started, (n, T) of our other answers there."""
    (n, T), row, y = m.at.shape, xp.arange(len(logp))[:, None], score(s, logp, rule, xp)
    K = y.shape[1]
    rival = xp.stack([xp.concatenate([y[:, :c], y[:, c + 1:]], 1).max(-1) for c in range(K)], 1)         # the best of the others
    both = xp.isfinite(y) & xp.isfinite(rival)
    gap = xp.where(both, xp.abs(xp.where(both, y, 0) - xp.where(both, rival, 0)), xp.inf)
    wide = xp.maximum(0.5513 * s.weight * xp.maximum(rule.doubt * xp.where(xp.isnan(m.d), 0, m.d), rule.least), 1e-9)               # as for a logistic distribution
    on = wide * xp.log1p(xp.exp(-gap[row, s.who] / wide))
    at, leads = xp.maximum(m.at, 0), (m.at >= 0) & (m.way == 0)
    c = s.who[row, at]
    best, far = xp.argmax(y, 1)[:, None] == c, gap[row, c]

    def chance(p):
        """That the best move is one of the next three."""
        return xp.where(xp.isnan(p[..., 3:]), 0, xp.exp(xp.where(xp.isnan(p[..., 3:]), 0, p[..., 3:]))).sum(-1)

    def one_way(p, size, far):
        """The change goes one way only and is about `size` if there is one: an exponential distribution."""
        size = xp.maximum(size, 1e-9)
        return chance(p) * size * xp.exp(-far / size)
    d, d1 = (xp.where(xp.isnan(x), 0, x) for x in (m.d[row, at], m.d1))
    theirs = xp.where(leads & best & ~s.looked[..., 0], one_way(m.p[row, at], rule.theirs * s.inner * d, far), 0)
    if rule.aside:
        inner, none = s.inner[..., None], xp.isnan(m.o)
        size = xp.maximum(0.5513 * inner * xp.maximum(rule.doubt * xp.where(none, 0, m.od), rule.least), 1e-9)
        away = far[..., None] + inner * (xp.where(none, 0, m.o) - s.last[row, at][..., None])                                        # so much worse for us than the glance says it has to be
        said = xp.where(none, 0, size * xp.logaddexp(0.0, -away / size)).sum(-1)
        theirs = xp.where(leads & best & ~s.looked[..., 0], rule.aside * said, 0)
    ours = xp.where(leads & ~best & ~s.looked[..., 1], one_way(m.q, rule.ours * s.answers * d1, far[..., None]).sum(-1), 0)
    free = (m.d > 0) & xp.isfinite(m.p[..., 0]) & ~s.begun
    return xp.where(free, on, 0), theirs if rule.theirs or rule.aside else theirs * 0, ours if rule.ours else ours * 0


def pick(m: Mind, s: Settled, logp, rule: Rule, xp=np, can=None):
    """Where to think next: the boards (n, each), -1: nowhere, and in which way. can: the same three as `gains`, false: not possible (not recorded)."""
    return wishes(m, s, logp, rule, xp, can)[:2]


def wishes(m: Mind, s: Settled, logp, rule: Rule, xp=np, can=None):
    """As `pick`, and what the most valuable of these thoughts is worth (n,)."""
    g = gains(m, s, logp, rule, xp)
    if can is not None:
        g = [xp.where(c, x, 0) for c, x in zip(can, g)]
    g, (T, B) = xp.concatenate(g, 1), (m.at.shape[1], m.v.shape[1])
    if xp is np:
        order = xp.argsort(-g, 1)[:, :rule.each]
        best = xp.take_along_axis(g, order, 1)
    else:                                                                                              # sorting all of them takes a card many small steps
        import jax
        best, order = jax.lax.top_k(g, rule.each)
    some, row = best > rule.enough, xp.arange(len(g))[:, None]
    way = xp.where(order < B, 0, xp.where(order < B + T, 1, 2))
    at = xp.where(order < B, order, m.at[row, xp.maximum(order - B, 0) % T])
    return xp.where(some, at, -1), xp.where(some, way, 0), g.max(1)


# ------------------------------------------------------------------ inside the player
def go_on(dream: Mind, logp, z, moves, see, rule: Rule, rounds: int):
    """Think `rounds` times, each time `rule.each` thoughts at once; compiled once, as one loop. dream: the first four thoughts. z (n, K + 36, ...): what `see` needs to go on from their boards, moves (n, K + 36, 6): the
    six likeliest there. see(z, moves, k): the boards after these moves, k rows for each position, one position after the other: the same two things, the log chances of the six (NaN: no such move, or the
    game is over), win chance of the side to move there, doubt (0: the game is over). -> how things stand in the end (Settled), all that was pictured (Mind). If a thought has to be worth something
    (`rule.enough`), every position thinks only as long as one is, `rounds` times at most: see `share_out`."""
    import jax
    import jax.numpy as jnp
    assert not rule.aside and not rule.counts                                                                                       # only tried out on records so far
    if not rounds:
        return by_levels(dream, rule.last_word()), dream
    n, G = logp.shape[0], rule.each
    if rule.enough > 1e-6 or rule.store:
        return share_out(dream, logp, z, moves, see, rule, rounds, max(G, round(WIDTH * n)))
    row, T, K = jnp.arange(n)[:, None], DREAM + rounds * G, dream.v.shape[1] - NINE * DREAM

    start = _room(dream, z, moves, logp, T)

    def once(state, r):
        m, z, moves = state
        at, way = pick(m, by_levels(m, rule), logp, rule, jnp)
        here = jax.tree.map(lambda x: x[row, jnp.maximum(at, 0)].reshape(n * G, *x.shape[2:]), (z, moves, m.p))
        z2, m2, p2, v2, d2, q, v1, d1, *six = _think(*here[:2], jnp.where((at >= 0).reshape(-1, 1), here[2], jnp.nan), way.reshape(-1), see, (6 if rule.glance else 3) * G, 9 * G, glance=rule.glance)
        if rule.glance:
            m, moves = _in_order(m, moves, row, at, way, *(x.reshape(n, G, 6) for x in six))

        def put(x, y, wide):
            """y's rows, `wide` for every thought, at the places of this round's thoughts."""
            return jax.lax.dynamic_update_slice_in_dim(x, y.reshape(n, G * wide, *x.shape[2:]).astype(x.dtype), (K if wide > 1 else 0) + wide * (DREAM + G * r), 1)
        m = Mind(put(m.v, v2, NINE), put(m.d, d2, NINE), put(m.p, p2, NINE), put(m.at, at, 1), put(m.way, way, 1), put(m.v1, v1, 1), put(m.d1, d1, 1), put(m.q, q, 1))
        return (m, jax.tree.map(lambda x, y: put(x, y, NINE), z, z2), put(moves, m2, NINE)), None
    (m, _, _), _ = jax.lax.scan(once, start, jnp.arange(rounds))
    return by_levels(m, rule.last_word()), m


def _room(dream: Mind, z, moves, logp, T: int):
    """The same with room for T thoughts."""
    import jax
    import jax.numpy as jnp
    n, B = logp.shape[0], dream.v.shape[1] + NINE * (T - DREAM)

    def longer(x, to, fill):
        return jnp.concatenate([x, jnp.full((n, to - x.shape[1], *x.shape[2:]), fill, x.dtype)], 1)
    whole = Mind(*(longer(getattr(dream, k), B if k in "vdp" else T, {"at": -1, "way": 0}.get(k, jnp.nan)) for k in Mind._fields))
    return jax.tree.map(lambda x: jnp.where(jnp.isnan(logp[0, 0]), x, x), (whole, jax.tree.map(lambda x: longer(x, B, 0), z), longer(moves, B, 0)))     # x either way: see chessr/thinking.py, go_on


def _think(z, moves, p, way, see, *whose, glance=0.0):
    """N thoughts at once: z (N, ...), the six moves there and their log chances (N, 6; NaN: none), in which way (N,). whose: what `see` wants to know about whose boards these are, after their replies and after
    our answers. glance: as in the rule; then all six replies are pictured, 6 N boards, and a thought that goes on (way 0) puts them in order first. -> of the 9 N boards after our answers z, moves, log chances, our
    win chance, doubt; of the 3 N after their replies log chances, our win chance, doubt; the six moves where the thoughts start and their log chances, in the order in which they stand from now on."""
    import jax
    import jax.numpy as jnp

    def after(z, moves, p, which, ours, whose):
        """The boards after the moves `which` (N, k), (k N, ...)."""
        m, there = jnp.take_along_axis(moves, which, 1).reshape(-1), jnp.isfinite(jnp.take_along_axis(p, which, 1)).reshape(-1)
        z, moves, p, v, d = see(jax.tree.map(lambda x: jnp.repeat(x, which.shape[1], 0), z), m, whose)
        return z, moves, jnp.where((there & (d > 0))[:, None], p, jnp.nan), jnp.where(there, v if ours else 1 - v, jnp.nan), jnp.where(there, d, jnp.nan)

    def three(others):
        return jnp.where(others, 3, 0)[:, None] + jnp.arange(3)
    if glance:
        six = after(z, moves, p, jnp.broadcast_to(jnp.arange(6), p.shape), True, whose[0])
        order = jnp.where((way == 0)[:, None], by_glance(six[3].reshape(p.shape), p, glance, jnp), jnp.arange(6))
        which = (6 * jnp.arange(len(p))[:, None] + jnp.take_along_axis(order, three(way == 1), 1)).reshape(-1)
        z, mine, q, v1, d1 = jax.tree.map(lambda x: x[which], six)
        moves, p = (jnp.take_along_axis(x, order, 1) for x in (moves, p))
    else:
        z, mine, q, v1, d1 = after(z, moves, p, three(way == 1), True, whose[0])
    return *after(z, mine, q, three(jnp.repeat(way == 2, 3)), False, whose[1]), q, v1, d1, moves, p


def _in_order(m: Mind, moves, who, at, way, moves0, p0):
    """The six moves of the boards `at` of the positions `who`, where thoughts have just started (way 0), stand in their new order from now on."""
    import jax.numpy as jnp
    at = jnp.where((at >= 0) & (way == 0), at, m.v.shape[1])                                              # elsewhere: there is no such board, nothing is written
    return m._replace(p=m.p.at[who, at].set(p0.astype(m.p.dtype), mode="drop")), moves.at[who, at].set(moves0.astype(moves.dtype), mode="drop")


def share_out(dream: Mind, logp, z, moves, see, rule: Rule, rounds: int, width: int):
    """As `go_on`, but every position thinks only as long as a thought is worth `rule.enough`, `rounds` times at most. How it thinks does not depend on the other positions of the batch, only when: `width` thoughts
    are pictured at once, those of the positions first that have most to gain, until nobody wants to think any more. see: instead of how many rows there are for each position it gets each row's position.
    The pictures of all positions lie in one store, first those of the dreams, then nine for every thought, in the order in which the thoughts came."""
    import jax
    import jax.numpy as jnp
    n, G = logp.shape[0], rule.each
    T, F = DREAM + rounds * G, dream.v.shape[1]                                                       # thoughts of a position at most; boards of its dream
    K, most = F - NINE * DREAM, n * rounds * G
    places = (min(most, round(rule.store * n)) if rule.store else most) + width                       # a lap fills `width` of them, and the next one begins after those that were real
    assert width >= G

    def wish(m, turn, used):
        s = by_levels(m, rule)
        at, way, gain = wishes(m, s, logp, rule, jnp)
        return s, jnp.where((turn < rounds)[:, None] & (used + width <= places), at, -1), way, gain

    def lap(state):
        (m, z, moves, where, used), turn, (_, at, way, gain) = state
        wants = (at >= 0).sum(1)
        order = jnp.argsort(jnp.where(wants > 0, -gain, jnp.inf))
        now = jnp.zeros(n, bool).at[order].set(jnp.cumsum(wants[order]) <= width) & (wants > 0)          # all thoughts of a position's round, or none
        i = jnp.nonzero((now[:, None] & (at >= 0)).reshape(-1), size=width, fill_value=n * G)[0]
        real, who, j = i < n * G, jnp.minimum(i // G, n - 1), i % G
        a, w = jnp.where(real, at[who, j], -1), jnp.where(real, way[who, j], 0)
        m1, p1 = (x[who, jnp.maximum(a, 0)] for x in (moves, m.p))
        later = jnp.maximum(a - F, 0)
        from_ = jnp.where(a < F, who * F + jnp.maximum(a, 0), n * F + NINE * where[who, later // NINE] + later % NINE)
        z1 = jax.tree.map(lambda x: x[from_], z)
        z2, m2, p2, v2, d2, q, v1, d1, *six = _think(z1, m1, jnp.where(real[:, None], p1, jnp.nan), w, see, jnp.repeat(who, 6 if rule.glance else 3), jnp.repeat(who, 9), glance=rule.glance)
        if rule.glance:
            m, moves = _in_order(m, moves, who, a, w, *six)
        t = jnp.where(real, DREAM + G * turn[who] + j, T)                                                 # T: there is no such place, nothing is written

        def put(x, y, wide):
            """y's rows, `wide` for every thought, at the places of these thoughts."""
            return x.at[who[:, None], (K if wide > 1 else 0) + wide * t[:, None] + jnp.arange(wide)].set(y.reshape(width, wide, *x.shape[2:]).astype(x.dtype), mode="drop")
        m = Mind(put(m.v, v2, NINE), put(m.d, d2, NINE), put(m.p, p2, NINE), put(m.at, a, 1), put(m.way, w, 1), put(m.v1, v1, 1), put(m.d1, d1, 1), put(m.q, q, 1))
        z = jax.tree.map(lambda x, y: jax.lax.dynamic_update_slice_in_dim(x, y.astype(x.dtype), n * F + NINE * used, 0), z, z2)
        where = where.at[who, t - DREAM].set(used + jnp.arange(width), mode="drop")
        turn, used = turn + now, used + real.sum()
        return (m, z, put(moves, m2, NINE), where, used), turn, wish(m, turn, used)
    whole, _, moves = _room(dream, {}, moves, logp, T)
    nobody = jnp.where(jnp.isnan(logp[:, 0]), 0, 0)                                                      # has thought yet; as varied as the rest (see _room)
    z = jax.tree.map(lambda x: jnp.concatenate([x.reshape(n * F, *x.shape[2:]), jnp.zeros((NINE * places, *x.shape[2:]), x.dtype) + nobody[0].astype(x.dtype)]), z)
    where = jnp.zeros((n, rounds * G), jnp.int32) + nobody[:, None]
    start = (whole, z, moves, where, nobody[0]), nobody, wish(whole, nobody, nobody[0])
    (m, *_), _, (s, *_) = jax.lax.while_loop(lambda state: (state[2][1] >= 0).any(), lap, start)
    return in_the_end(m, s, rule, by_levels), m


# ------------------------------------------------------------------ trying rules on recorded dreams
class Record:
    """What n positions pictured when they thought almost everywhere (scripts/record_wider.py). x: v0 d0 (n, K), p0 (n, K, 6) of the candidates' boards; of the thoughts, in the order they were recorded,
    at way (n, T), w1 e1 (n, T, 3), q1 (n, T, 3, 6) after their replies, w2 e2 (n, T, 3, 3), p2 (n, T, 3, 3, 6) after our answers; numbered as above. The first four are the dream. more(rows, slots, boards,
    ways): thinks there and writes it down; None: only what is recorded can be thought."""

    def __init__(self, x: dict, more=None):
        (n, T), self.K = x["at"].shape, x["v0"].shape[1]
        self.x, self.more, self.n, self.missed = x, more, n, None
        self.starts = np.full((n, self.K + NINE * T, 3), -1, np.int32)                    # board, way -> the thought
        i, k = np.nonzero(x["at"] >= 0)
        self.starts[i, x["at"][i, k], x["way"][i, k]] = k

    def known(self, names, way):
        """The thoughts of this way at these boards (n, any), -1: not recorded."""
        return np.where(names >= 0, self.starts[np.arange(self.n)[:, None], np.maximum(names, 0), way], -1)

    def chances(self, rows, names):
        """The log chances of the six moves at these boards (any, 6)."""
        b = np.maximum(names - self.K, 0)
        return np.where((names < self.K)[:, None], self.x["p0"][rows, np.minimum(names, self.K - 1)], self.x["p2"][rows, b // NINE, b % NINE // 3, b % 3])

    def ready(self, names, way):
        """Think about these boards (n, any) where nobody did yet."""
        rows, j = np.nonzero((names >= 0) & (self.known(names, way) < 0))
        if len(rows):
            boards, ways, at = names[rows, j], np.broadcast_to(way, names.shape)[rows, j], self.x["at"]
            slots = (at >= 0).sum(1)[rows] + np.arange(len(rows)) - np.searchsorted(rows, rows)
            at[rows, slots], self.x["way"][rows, slots], self.starts[rows, boards, ways] = boards, ways, slots
            self.more(rows, slots, boards, ways)

    def only(self, rows):
        """The same for some of the positions; nothing new can be thought there."""
        assert not self.more
        new = object.__new__(Record)
        new.x, new.K, new.more, new.n, new.missed, new.starts = {k: self.x[k][rows] for k in ("logp", "w1", "e1", "q1", "w2", "e2", "p2", *ASIDE) if k in self.x}, self.K, None, len(rows), None, self.starts[rows]
        return new


def fewer(x: dict, k: int) -> dict:
    """The same record for somebody who only knows the first k candidates."""
    if k >= x["v0"].shape[1]:
        return x
    here = np.arange(x["v0"].shape[1]) < k
    return x | {"v0": np.where(here, x["v0"], np.nan), "d0": np.where(here, x["d0"], np.nan), "p0": np.where(here[:, None], x["p0"], np.nan), "logp": np.where(here, x["logp"], -np.inf)}


def loops(rec: Record, rule: Rule, rounds: int):
    """Think `rounds` times the way the rule says; each time, the dream itself first: how things stand (Settled), how many boards each position has cost, all that was pictured (Mind)."""
    for _, *there in thinking(rec, rule, rounds, False):
        yield *there,


def thinking(rec: Record, rule: Rule, rounds: int, leave: bool = True):
    """The same, each time with the numbers of the positions it is about. leave: a position goes when no thought is worth it there any more (or is recorded): nothing can change there from then on."""
    all_of_it, here = rec, np.arange(rec.n)
    n, K, x, row = rec.n, rec.K, rec.x, np.arange(rec.n)[:, None]
    names = np.tile(np.arange(K), (n, 1))                                                   # what the record calls our boards
    aside = [k for k in ASIDE if k in x]
    kind = Glanced if aside else Mind
    m = kind(x["v0"], x["d0"], x["p0"], np.zeros((n, 0), int), np.zeros((n, 0), int), *(np.zeros((n, 0, *s)) for s in ((3,), (3,), (3, 6), *[(3,)] * len(aside))))
    at, boards = np.where((x["d0"] > 0) & np.isfinite(x["p0"][..., 0]), np.arange(K), -1)[:, :DREAM], 1 + np.isfinite(x["v0"]).sum(1)
    way = np.zeros(at.shape, int)
    for r in range(rounds + 1):
        calls = np.where(at >= 0, names[row, np.maximum(at, 0)], -1)
        if rec.more:
            rec.ready(calls, way)
            if rule.glance:                                                                # the moves at these boards stand in another order now
                i, j = np.nonzero(at >= 0)
                p = m.p.copy()
                p[i, at[i, j]] = rec.chances(i, calls[i, j])
                m = m._replace(p=p)
        k = rec.known(calls, way)
        assert ((k >= 0) == (at >= 0)).all()

        def of(name):
            y = x[name][row, np.maximum(k, 0)]
            return np.where((k >= 0).reshape(*k.shape, *[1] * (y.ndim - 2)), y, np.nan)
        last = [np.concatenate([old, of(new).reshape(n, -1, *old.shape[2:])], 1) for old, new in ((m.v, "w2"), (m.d, "e2"), (m.p, "p2"))]
        m = kind(*last, *(np.concatenate([old, new], 1) for old, new in ((m.at, at), (m.way, way), (m.v1, of("w1")), (m.d1, of("e1")), (m.q, of("q1")), *zip(m[8:], map(of, aside)))))
        names = np.concatenate([names, np.where((k >= 0)[..., None], K + NINE * k[..., None] + np.arange(NINE), -1).reshape(n, -1)], 1)
        boards = boards + np.isfinite(of("w1")).sum((1, 2)) + np.isfinite(of("w2")).sum((1, 2, 3))
        if rule.glance:                                                                    # where a thought starts, the other three were looked at, too
            boards = boards + np.where((at >= 0) & (way == 0), np.isfinite(m.p[row, np.maximum(at, 0), 3:]).sum(-1), 0).sum(1)
        s = settle(m, rule)
        yield here, s, boards.copy(), m
        if r == rounds:
            return
        start = np.where(m.at >= 0, names[row, np.maximum(m.at, 0)], -1)
        can = None if rec.more else (rec.known(names, 0) >= 0, rec.known(start, 1) >= 0, rec.known(start, 2) >= 0)
        if all_of_it.missed is not None:                                                   # how often would it have liked to think where the record does not go on?
            a, w = pick(m, s, x["logp"], rule)
            all_of_it.missed += int(((a >= 0) & (rec.known(np.where(a >= 0, names[row, np.maximum(a, 0)], -1), w) < 0)).sum())
        at, way = pick(m, s, x["logp"], rule, can=can)
        if leave and not (on := (at >= 0).any(1)).all():
            if not on.any():
                return
            on = np.flatnonzero(on)
            rec, here, m = rec.only(on), here[on], kind(*(v[on] for v in m))
            at, way, names, boards, x, row = at[on], way[on], names[on], boards[on], rec.x, np.arange(len(on))[:, None]
            n = len(on)


CHANCES, LOGS, ASIDE = ("v0", "d0", "w1", "e1", "w2", "e2", "root_v", "root_d", "sf"), ("p0", "q1", "p2"), ("o1", "od")          # ASIDE: only where there was a glance, of the replies it put aside


def packed(x: dict) -> dict:
    """Two bytes for every number: chances in steps of 1/65534, 65535: nothing there."""
    out = dict(x)
    for k in (*CHANCES, *(k for k in ASIDE if k in x)):
        out[k] = np.where(np.isnan(x[k]), 65535, np.rint(np.nan_to_num(x[k]) * 65534)).astype(np.uint16)
    return out | {k: x[k].astype(np.float16) for k in LOGS} | {"at": x["at"].astype(np.int16), "way": x["way"].astype(np.int8)}


def unpacked(x: dict) -> dict:
    out = {k: np.asarray(v) for k, v in x.items()}
    for k in (*CHANCES, *(k for k in ASIDE if k in x)):
        out[k] = np.where(out[k] == 65535, np.nan, out[k] / np.float32(65534)).astype(np.float32)
    return out | {k: out[k].astype(np.float32) for k in LOGS} | {"at": out["at"].astype(np.int64), "way": out["way"].astype(np.int64)}
