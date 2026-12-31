"""Thinking on: from which of a dream's last boards is it worth dreaming further, and what is a candidate worth once parts of the dream reach further?
(docs/IMAGINATION.md, "Loops that doubt".)

Only arithmetic on win chances; the boards are pictured and judged elsewhere. With numpy it tries rules on recorded dreams (scripts/try_thinking.py), with
jax.numpy it can run inside the player: nothing is changed in place, and the number of thoughts is known beforehand.

A dream has 4 candidates, 3 replies to each and 3 answers of ours to each reply: 36 last boards, numbered 0 to 35. A thought starts at one of the last boards: 3 replies,
3 answers to each. These nine are last boards too and get the next nine numbers: 36 to 44 for the first thought, 45 to 53 for the second. A rule may want fewer moves: with
2 replies and 2 answers to each, the first thought's last boards are 36 to 39. All win chances are ours. NaN: there is no such board.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np

C, R, A = 4, 3, 3
FIRST, MORE = C * R * A, R * A


class Dream(NamedTuple):
    """Of the candidates (n, 4), the replies (n, 4, 3) and the answers (n, 4, 3, 3): win chances (v), doubts (d: how far off they may be) and the log chances of the moves (p)."""
    v0: Any
    v1: Any
    v2: Any
    d0: Any
    d1: Any
    d2: Any
    p1: Any
    p2: Any


class Thought(NamedTuple):
    """at: the last board it starts from (n,), -1: none. The same as in a dream of its replies (n, 3) and answers (n, 3, 3), or fewer; all thoughts of a dream have the same shape."""
    at: Any
    v1: Any
    v2: Any
    d1: Any
    d2: Any
    p1: Any
    p2: Any


@dataclass(frozen=True)
class Rule:
    """What a board is worth. own: how much its own win chance counts beside what the dream behind it says; by_doubt: more if the boards behind it are the more doubtful ones; by_depth: less, the more half-moves
    the dream goes on behind it (own 0.5: every depth counts the same). soft: 0, the best move of
    a side counts alone; more than 0, moves that are worse by so much still count, by their chance to the power `prior`.
    Where to think on. look: "line", at the board that weighs most for a candidate, for the best candidates; "doubt", where a surprise would do most to change our choice. each: so many thoughts at once.
    doubt: the network's own doubt times this, but at least `least`. enough: so little gained on average is not worth a thought. trust: how much the log chance of a candidate counts beside its worth.
    replies, answers: the likeliest ones that a thought looks at."""
    own: float = 0.0
    by_doubt: bool = False
    by_depth: bool = False
    soft: float = 0.0
    prior: float = 0.0
    look: str = "line"
    each: int = 2
    doubt: float = 1.0
    least: float = 0.0
    enough: float = 1e-7
    trust: float = 0.02
    replies: int = R
    answers: int = A


def read_rule(path) -> tuple:
    """A rule and how often it thinks on, from a file: {"rule": {...}, "rounds": 8}. A rule that says how much their other moves count (`theirs`) is one of chessr/wider.py."""
    x = json.loads(Path(path).read_text())
    if "theirs" in x["rule"]:
        from . import wider
        return wider.Rule(**x["rule"]), int(x["rounds"])
    return Rule(**x["rule"]), int(x["rounds"])


def merge(x, dx, nx, p, ours, rule, xp):
    """The moves of one side as one number: its worth, its doubt, over how many half-moves it was found, and how much each move counts for it. NaN: no such move."""
    there, sign = ~xp.isnan(x), 1 if ours else -1
    y = xp.where(there, sign * x, -xp.inf)
    if rule.soft:
        q = xp.where(there, rule.prior * xp.maximum(p, -30), -xp.inf)
        top = q.max(-1, keepdims=True)
        q = q - xp.where(xp.isinf(top), 0, top)
        q = q - xp.log(xp.maximum(xp.exp(q).sum(-1, keepdims=True), 1e-30))
        g = y / rule.soft + q
        top = g.max(-1, keepdims=True)
        e = xp.exp(g - xp.where(xp.isinf(top), 0, top))
        total = e.sum(-1, keepdims=True)
        k = e / xp.maximum(total, 1e-30)
        w = sign * rule.soft * (top + xp.log(xp.maximum(total, 1e-30)))[..., 0]
    else:
        k = (xp.arange(x.shape[-1]) == y.argmax(-1)[..., None]) & there
        w = sign * y.max(-1)
    return xp.where(there.any(-1), w, xp.nan), (k * xp.where(there, dx, 0)).sum(-1), (k * nx).sum(-1), k * 1.0


def with_own(e, de, ne, v, dv, rule, xp):
    """What the network says about the board itself counts too. Also: how much what is behind the board counts."""
    a, b = rule.own * (de ** 2 if rule.by_doubt else 1.0), (1 - rule.own) * (dv ** 2 if rule.by_doubt else 1.0) * (ne if rule.by_depth else 1.0)
    own, none = a / xp.maximum(a + b, 1e-12), xp.isnan(e)
    return xp.where(none, v, (1 - own) * e + own * v), xp.where(none, dv, (1 - own) * de + own * dv), xp.where(none, 1.0, 1.0 + ne), xp.where(none, 0.0, 1 - own)


def at_place(x, at, xp):
    """x (n, m) at one place per row; places below 0 count as 0."""
    return xp.take_along_axis(x, xp.maximum(at, 0)[:, None], 1)[:, 0]


class Settled(NamedTuple):
    """worth: of the candidates (n, 4). last: of all last boards, those that were thought on from with what came of it (n, m). weight: how much each of them counts for its candidate (n, m)."""
    worth: Any
    last: Any
    weight: Any


def settle(d: Dream, thoughts: list, rule: Rule, xp=np) -> Settled:
    n = d.v0.shape[0]
    last, off = (xp.concatenate([a.reshape(n, -1)] + [b.reshape(n, -1) for b in more], 1) for a, more in ((d.v2, [t.v2 for t in thoughts]), (d.d2, [t.d2 for t in thoughts])))
    said, unsure, places, counts, far = last, off, xp.arange(last.shape[1])[None], [None] * len(thoughts), xp.ones(last.shape, d.v0.dtype)

    def behind(s, shape, v1, d1, p1, p2):
        """From last boards to the board before the replies: its worth without its own win chance, its doubt, how far the dream went, how much every last board counts."""
        e, de, ne, k2 = merge(*(x[:, s:s + shape[0]].reshape(n, *shape[1:]) for x in (last, off, far)), p2, True, rule, xp)
        w, dw, nw, more = with_own(e, de, ne, v1, d1, rule, xp)
        e, de, ne, k1 = merge(w, dw, nw, p1, False, rule, xp)
        return e, de, ne, (k1 * more)[..., None] * k2
    for j in reversed(range(len(thoughts))):                    # a thought starts at a board that was there before it, so the later ones are settled first
        t = thoughts[j]
        shape = t.v2.shape[1:]
        m = shape[0] * shape[1]
        e, de, ne, k = behind(FIRST + m * j, (m, *shape), t.v1, t.d1, t.p1, t.p2)
        w, dw, nw, more = with_own(e, de, ne, at_place(said, t.at, xp), at_place(unsure, t.at, xp), rule, xp)
        here = (places == t.at[:, None]) & (t.at >= 0)[:, None]
        last, off, far = (xp.where(here, y[:, None], x) for x, y in ((last, w), (off, dw), (far, nw)))
        counts[j] = more[:, None] * k.reshape(n, m)
    e, de, ne, k = behind(0, (FIRST, C, R, A), d.v1, d.d1, d.p1, d.p2)
    worth, _, _, more = with_own(e, de, ne, d.v0, d.d0, rule, xp)
    weight = (more[..., None, None] * k).reshape(n, FIRST)
    for t, k in zip(thoughts, counts):
        weight = xp.concatenate([weight, xp.where(t.at >= 0, at_place(weight, t.at, xp), 0)[:, None] * k], 1)
    return Settled(worth, last, weight)


def candidate_of(thoughts: list, n: int, xp=np):
    """Which candidate each last board belongs to (n, m)."""
    who = xp.broadcast_to((xp.arange(FIRST) // MORE)[None], (n, FIRST))
    for t in thoughts:
        who = xp.concatenate([who, xp.repeat(at_place(who, t.at, xp)[:, None], t.v2.shape[1] * t.v2.shape[2], 1)], 1)
    return who


def score(s: Settled, logp, rule: Rule, xp=np):
    """What we choose by (n, 4); -inf: no such candidate."""
    return xp.where(xp.isnan(s.worth) | ~xp.isfinite(logp), -xp.inf, s.worth + rule.trust * xp.where(xp.isfinite(logp), logp, 0))


def surprise(d: Dream, thoughts: list, s: Settled, logp, rule: Rule, xp=np):
    """(n, m): how much better our choice gets on average if we learn what a last board is really worth, given how far off the network may be there. As for a logistic distribution."""
    y = score(s, logp, rule, xp)
    rival = xp.stack([xp.concatenate([y[:, :c], y[:, c + 1:]], 1).max(-1) for c in range(C)], 1)      # the best of the others
    gap = xp.take_along_axis(xp.where(xp.isfinite(y) & xp.isfinite(rival), xp.abs(xp.where(xp.isfinite(y), y, 0) - xp.where(xp.isfinite(rival), rival, 0)), xp.inf), candidate_of(thoughts, len(y), xp), 1)
    off = xp.concatenate([d.d2.reshape(len(y), -1)] + [t.d2.reshape(len(y), -1) for t in thoughts], 1)
    wide = xp.maximum(0.5513 * s.weight * xp.maximum(rule.doubt * xp.where(xp.isnan(off), 0, off), rule.least), 1e-9)
    return wide * xp.log1p(xp.exp(-gap / wide))


def pick(d: Dream, thoughts: list, s: Settled, logp, can, rule: Rule, xp=np):
    """Where to think on: (n, each) last boards, -1: nowhere. can (n, m): is it possible there (the game is not over, and it was not done yet)?"""
    if rule.look == "doubt":
        g = xp.where(can, surprise(d, thoughts, s, logp, rule, xp), 0)
        order = xp.argsort(-g, 1)[:, :rule.each]
        return xp.where(xp.take_along_axis(g, order, 1) > rule.enough, order, -1)
    if rule.look == "line":
        who, y = candidate_of(thoughts, len(can), xp), score(s, logp, rule, xp)
        done = sum([xp.arange(who.shape[1])[None] == t.at[:, None] for t in thoughts], xp.zeros(who.shape, bool))
        heavy = xp.stack([xp.where((who == c) & ~done, s.weight, -1).argmax(-1) for c in range(C)], 1)    # for every candidate the end that counts most
        y = xp.where(xp.take_along_axis(can, heavy, 1), y, -xp.inf)
        order = xp.argsort(-y, 1)[:, :rule.each]
        return xp.where(xp.isfinite(xp.take_along_axis(y, order, 1)), xp.take_along_axis(heavy, order, 1), -1)
    raise ValueError(rule.look)


# ------------------------------------------------------------------ inside the player
def go_on(d: Dream, logp, last: dict, see, rule: Rule, rounds: int):
    """Think on `rounds` times from the dream's last boards; everything is compiled once, as one loop. last: of the dream's 36 last boards what `see` needs to go on ("z", (n, 36, ...)), the three likeliest
    moves there ("moves") and their log chances ("p", NaN: no such move, or the game is over). see(z, moves, k): the boards after these moves, k rows for each position, one position after the other:
    the same three things, win chance of the side to move there, doubt (0: the game is over). -> how things stand in the end (Settled), the thoughts."""
    import jax
    import jax.numpy as jnp
    if not rounds:
        return settle(d, [], rule, jnp), {}
    n, K = logp.shape[0], rule.each
    T, row, wide = rounds * K, jnp.arange(n)[:, None], (rule.replies, rule.answers)
    more = rule.replies * rule.answers

    def longer(x):
        return jnp.concatenate([x, jnp.zeros((n, more * T, *x.shape[2:]), x.dtype)], 1)
    empty = {k: jnp.full((n, T, *wide[:int(k[1])]), jnp.nan, jnp.float32) for k in ("v1", "v2", "d1", "d2", "p1", "p2")} | {"at": jnp.full((n, T), -1, jnp.int32)}
    empty, done = jax.tree.map(lambda x: jnp.where(jnp.isnan(logp[0, 0]), x, x), (empty, jnp.zeros((n, FIRST + more * T), bool)))        # x either way, but no longer the same on every graphics card by nature:
    # each card thinks about its own positions, and jax wants to know from the start that what they write here differs
    start = {k: jax.tree.map(longer, last[k]) for k in ("z", "moves")} | {"p": longer(last["p"]).at[:, FIRST:].set(jnp.nan)}, empty, done

    def as_list(t):
        return [Thought(*(t[k][:, j] for k in Thought._fields)) for j in range(T)]

    def once(state, r):
        boards, t, done = state
        can = ~done & jnp.isfinite(boards["p"][..., 0])
        at = pick(d, as_list(t), settle(d, as_list(t), rule, jnp), logp, can, rule, jnp).astype(jnp.int32)            # (n, K)
        z, moves, p = (jax.tree.map(lambda x: x[row, jnp.maximum(at, 0)], boards[k]) for k in ("z", "moves", "p"))
        p1 = jnp.where((at >= 0)[..., None], p, jnp.nan)[..., :wide[0]]                                                  # (n, K, replies)

        def after(z, moves, p, ours):
            """z (n, B, ...), of the three likeliest moves there the first ones, p (n, B, so many) -> the boards after them, (n, so many x B, ...)"""
            z = jax.tree.map(lambda x: jnp.repeat(x.reshape(-1, *x.shape[2:]), p.shape[2], 0), z)
            k = p.shape[2] * p.shape[1]
            z, moves, q, v, e = see(z, moves[..., :p.shape[2]].reshape(-1), k)
            there = jnp.isfinite(p.reshape(n, k))
            v, e = jnp.where(there, (v if ours else 1 - v).reshape(n, k), jnp.nan), jnp.where(there, e.reshape(n, k), jnp.nan)
            q = jnp.where((there & (e > 0))[..., None], q.reshape(n, k, 3), jnp.nan)
            return jax.tree.map(lambda x: x.reshape(n, k, *x.shape[1:]), z), moves.reshape(n, k, 3), q, v, e
        z, moves, p2, v1, e1 = after(z, moves, p1, True)
        p2 = p2[..., :wide[1]]
        z, moves, p3, v2, e2 = after(z, moves, p2, False)
        got = {"at": at, "v1": v1, "d1": e1, "p1": p1, "v2": v2, "d2": e2, "p2": p2}
        t = {k: jax.lax.dynamic_update_slice_in_dim(x, got[k].reshape(n, K, *x.shape[2:]).astype(x.dtype), r * K, 1) for k, x in t.items()}
        boards = {k: jax.tree.map(lambda x, y: jax.lax.dynamic_update_slice_in_dim(x, y.astype(x.dtype), FIRST + more * K * r, 1), boards[k], y) for k, y in (("z", z), ("moves", moves), ("p", p3))}
        return (boards, t, done | (jnp.arange(done.shape[1]) == at[..., None]).any(1)), None
    (_, t, _), _ = jax.lax.scan(once, start, jnp.arange(rounds))
    return settle(d, as_list(t), rule, jnp), t


# ------------------------------------------------------------------ trying rules on recorded dreams
class Record:
    """Dreams of n positions that went on almost everywhere (scripts/record_thoughts.py). x holds win chances for us (v, w), doubts (d, e; 0: the game is over there) and the log chances of
    the moves that led there (p, q): v0 d0 (n, 4), v1 d1 p1 (n, 4, 3), v2 d2 p2 (n, 4, 3, 3) of the dream, w1 e1 q1 (n, T, 3), w2 e2 q2 (n, T, 3, 3) of the thoughts, `at` (n, T) where they start, -1: none.
    Boards are numbered as above, with the thoughts in the order they were recorded. more(rows, slots, boards): thinks on from these boards and writes w1 to q2 there; None: only what is recorded can be thought."""

    def __init__(self, x: dict, more=None):
        n, T = x["at"].shape
        self.x, self.more, self.n, self.missed = x, more, n, None
        self.starts = np.full((n, FIRST + MORE * T), -1, np.int32)                       # board -> the thought that starts there
        i, k = np.nonzero(x["at"] >= 0)
        self.starts[i, x["at"][i, k]] = k
        self.dream = Dream(*(x[k] for k in ("v0", "v1", "v2", "d0", "d1", "d2", "p1", "p2")))
        self.boards = 1 + sum(np.isfinite(x[k]).reshape(n, -1).sum(1) for k in ("v0", "v1", "v2"))

    def doubt(self, names):
        a, b = (self.x[k].reshape(self.n, -1) for k in ("d2", "e2"))
        return np.where(names < FIRST, np.take_along_axis(a, np.clip(names, 0, FIRST - 1), 1), np.take_along_axis(b, np.clip(names - FIRST, 0, b.shape[1] - 1), 1))

    def goes_on(self, names):
        """Can we think on from these boards?"""
        ok = (names >= 0) & (self.doubt(names) > 0)
        return ok if self.more else ok & (np.take_along_axis(self.starts, np.maximum(names, 0), 1) >= 0)

    def ready(self, names):
        """Think on from these boards (n, any number) where nobody did yet."""
        rows, j = np.nonzero((names >= 0) & (np.take_along_axis(self.starts, np.maximum(names, 0), 1) < 0))
        if len(rows):
            boards, at = names[rows, j], self.x["at"]
            slots = (at >= 0).sum(1)[rows] + np.arange(len(rows)) - np.searchsorted(rows, rows)
            at[rows, slots], self.starts[rows, boards] = boards, slots
            self.more(rows, slots, boards)

    def think(self, names):
        """The thoughts that start at these boards, one for each position (-1: none), and what the record calls them."""
        rows = np.arange(self.n)
        k = np.where(names >= 0, self.starts[rows, np.maximum(names, 0)], -1)
        assert ((k >= 0) == (names >= 0)).all()
        got = [np.where((k >= 0).reshape(-1, *[1] * (self.x[c].ndim - 2)), self.x[c][rows, np.maximum(k, 0)], np.nan) for c in ("w1", "w2", "e1", "e2", "q1", "q2")]
        return k, got


def loops(rec: Record, rule: Rule, rounds: int):
    """Think on `rounds` times the way the rule says; each time, the dream itself first: how things stand (Settled) and how many boards each position has cost."""
    n, thoughts, boards = rec.n, [], rec.boards.copy()
    some = (A * np.arange(rule.replies)[:, None] + np.arange(rule.answers)).ravel()          # our last boards among the nine that the record has of a thought
    names, fresh = np.tile(np.arange(FIRST), (n, 1)), np.ones((n, FIRST), bool)          # what the record calls our boards; nobody thought on from there yet
    for r in range(rounds + 1):
        s = settle(rec.dream, thoughts, rule)
        yield s, boards.copy()
        if r == rounds:
            return
        ats = pick(rec.dream, thoughts, s, rec.x["logp"], fresh & rec.goes_on(names), rule)
        if rec.missed is not None:                              # how often would it have liked to think where the record does not go on?
            at = pick(rec.dream, thoughts, s, rec.x["logp"], fresh & (names >= 0) & (rec.doubt(names) > 0), rule)
            rec.missed += int(((at >= 0) & (rec.starts[np.arange(n)[:, None], np.take_along_axis(names, np.maximum(at, 0), 1)] < 0)).sum())
        rec.ready(np.where(ats >= 0, np.take_along_axis(names, np.maximum(ats, 0), 1), -1))
        for at in ats.T:
            k, got = rec.think(np.where(at >= 0, at_place(names, at, np), -1))
            w1, w2, *more = (x[:, :rule.replies] if x.ndim == 2 else x[:, :rule.replies, :rule.answers] for x in got)
            thoughts.append(Thought(at, w1, w2, *more))
            fresh[np.flatnonzero(at >= 0), at[at >= 0]] = False
            names = np.concatenate([names, np.where(k[:, None] >= 0, FIRST + MORE * k[:, None] + some, -1)], 1)
            fresh = np.concatenate([fresh, np.ones((n, len(some)), bool)], 1)
            boards += np.isfinite(w1).sum(1) + np.isfinite(w2).reshape(n, -1).sum(1)


CHANCES, DOUBTFUL = ("v0", "d0", "v1", "d1", "v2", "d2", "w1", "e1", "w2", "e2", "root_v", "root_d", "sf"), ("p1", "p2", "q1", "q2")


def packed(x: dict) -> dict:
    """Two bytes for every number: chances in steps of 1/65534, 65535: nothing there."""
    out = dict(x)
    for k in CHANCES:
        out[k] = np.where(np.isnan(x[k]), 65535, np.rint(np.nan_to_num(x[k]) * 65534)).astype(np.uint16)
    return out | {k: x[k].astype(np.float16) for k in DOUBTFUL} | {"at": x["at"].astype(np.int16)}


def unpacked(x: dict) -> dict:
    out = {k: np.asarray(v) for k, v in x.items()}
    for k in CHANCES:
        out[k] = np.where(out[k] == 65535, np.nan, out[k] / np.float32(65534)).astype(np.float32)
    return out | {k: out[k].astype(np.float32) for k in DOUBTFUL} | {"at": out["at"].astype(np.int64)}
