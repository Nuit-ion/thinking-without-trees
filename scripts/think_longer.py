"""Does it pay to think much longer? (docs/IMAGINATION.md, "Much longer") A measurement; nothing is trained.

    python scripts/think_longer.py think --record data/runs/eight_narrow --judge data/runs/school/school.npz --think configs/second.json --share 0/4
    python scripts/think_longer.py read --labels data/runs/eight_labels --weigh configs/second.json,configs/second_many.json
    python scripts/think_longer.py read --labels data/runs/eight_labels --weigh configs/second_many.json --replay configs/second.json
    python scripts/think_longer.py read --labels data/runs/eight_labels --run glance --replay configs/second_glance.json --against longer,configs/second.json --try theirs=0,0.5,1,1.5

think   The player thinks in recorded positions of the openings to try on, on real boards, by the rule of --think, only that a thought has to be worth no more than --price times what it asks for. After every round
        is written down what the candidates are worth, how many boards it has looked at, and what the best thought that is left would be worth. All that it pictured is kept too, as scripts/record_wider.py keeps it.
read    What it gives away if it stops as soon as no thought is worth so much any more, for many such prices: one run shows all budgets. --weigh: what was pictured until then is weighed by the numbers of these rules;
        the more thoughts there are, the more sharply they want to be weighed.
        That counts too many boards: the run always took all the thoughts of a round, the player leaves out those that are not worth their price. --replay: what the player would have thought by this rule, at each price,
        from the same recordings (ten times as long; this is the table that counts). --against: another recording of the same positions and the rule that belongs to it; position by position, which of the two
        ways of thinking gives away less if both look at as many boards? --try: and with another number in the rule, looked for on the openings with even numbers, judged on the others?

With --same-moves another network thinks about the very candidates of the record, in the order in which it finds them likely itself: then both can be compared move by move, and confer.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

os.environ["KERAS_BACKEND"] = "jax"
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

import record_wider as rw  # noqa: E402
from chessr import encoding as enc, paths, wider  # noqa: E402
from test_deeper import numbers  # noqa: E402

PRICES = (1, 0.5, 0.25, 0.12, 0.06, 0.03, 0.01)


def recorder(tokens, look, K, room, given=None, **more):
    """The player at these positions, its K likeliest moves glanced at; and what it says of the positions themselves, with the numbers of these moves, -1: none. given (n, any): only these moves."""
    bs = [enc.decode_board(t) for t in tokens]
    legal = [list(b.legal_moves) for b in bs]
    ids = [numbers(b, ms) for b, ms in zip(bs, legal)]
    (w, e, _, _, lp), tops, logp, number = look(tokens, ids, whole=True), [], np.full((len(bs), K), -np.inf), np.full((len(bs), K), -1, np.int16)
    for j, (ms, k, p) in enumerate(zip(legal, ids, lp)):
        those = np.argsort(-p[:len(ms)], kind="stable")
        those = (those if given is None else those[np.isin(np.asarray(k)[those], given[j])])[:K]
        tops.append([ms[x] for x in those])
        logp[j, :len(those)], number[j, :len(those)] = p[those], [int(k[x]) for x in those]
    return rw.Recorder(bs, tops, logp, look, room, **more), {"root_v": w, "root_d": e, "moves": number, "sf": np.full(logp.shape, np.nan)}


def think_on(r, rule, rounds):
    """What the candidates are worth after each round (rounds + 1, n, K), the boards looked at, and what the best thought left is worth."""
    worth, boards, left = [], [], []
    for s, b, m in wider.loops(r.rec, rule, rounds):
        logp = r.x["logp"]
        worth.append(wider.choice(m, wider.in_the_end(m, s, rule), logp, rule))
        boards.append(b)
        left.append(wider.wishes(m, s, logp, rule)[2])
        if (left[-1] <= rule.enough).all():
            break
    return np.stack(worth), np.stack(boards), np.stack(left)


def think(a):
    t0, (rule, _), (share, shares) = time.time(), wider.read_rule(a.think), map(int, a.share.split("/"))
    asked, rule = rule.enough, replace(rule, enough=rule.enough * a.price)
    with np.load(Path(a.record) / "positions.npz") as z:
        tokens, group = z["tokens"], z["group"]
    index, moves = (np.concatenate([np.load(f)[k] for f in sorted(Path(a.record).glob("wider_*.npz"))]) for k in ("index", "moves"))
    moves = dict(zip(index.tolist(), moves))
    mine = np.random.default_rng(8).permutation(index[group[index] % 5 < 3])[share::shares][:a.n or None]
    look, out, longest = rw.looker(a), paths.RUNS / a.run, 0.0
    out.mkdir(parents=True, exist_ok=True)
    for s in range(0, len(mine), a.block):
        t, i = time.time(), mine[s:s + a.block]
        if s and t - t0 + 1.15 * longest > 60 * a.until:
            print(f"[{(t - t0) / 60:.1f} min] time is over: {s:,} of {len(mine):,} positions", flush=True)
            break
        r, about = recorder(tokens[i], look, max(rule.candidates, 4), wider.DREAM + rule.each * a.rounds, [moves[k] for k in i.tolist()] if a.same_moves else None, glance=rule.glance)
        worth, boards, left = think_on(r, rule, a.rounds)
        most = int((r.x["at"] >= 0).sum(1).max())
        kept = {k: v[:, :most] if k in ("at", "way", "w1", "e1", "q1", "w2", "e2", "p2", "o1", "od") else v for k, v in r.x.items()}
        np.savez_compressed(out / f"long_{share}_{s:05d}.npz", worth=worth.astype(np.float32), boards=boards.astype(np.int32), left=left.astype(np.float32), index=i, group=group[i], asked=asked,
                            **wider.packed(kept | about))
        longest = max(longest, time.time() - t)
        print(f"[{(time.time() - t0) / 60:.1f} min] {s + len(i):,} positions; the last {len(i)} looked at {boards[-1].mean():.0f} boards each, at most {boards[-1].max():,}; "
              f"{(boards[-1].sum() / (time.time() - t)):.0f} a second", flush=True)


def in_rounds(x, boards, each):
    """The thoughts of a record side by side with the others of their round again, as chessr/wider.py wants them (`settle`). boards (rounds + 1, n): looked at until the end of each round. -> Mind, and the round of each place."""
    (n, J), K, row = x["at"].shape, x["v0"].shape[1], np.arange(len(x["at"]))[:, None]
    there = x["at"] >= 0
    many = np.where(there, np.isfinite(x["w1"]).sum(-1) + np.isfinite(x["w2"]).sum((-2, -1)), 0)
    so_far = 1 + np.isfinite(x["v0"]).sum(1)[:, None] + np.cumsum(many, 1)
    assert (so_far[:, -1] == boards[-1]).all() and (many[there] > 0).all()
    when = (boards[:, :, None] < so_far).sum(0)                                          # the round of each thought
    nth = np.arange(J) - ((when[:, None, :] < when[:, :, None]) & there[:, None, :]).sum(-1)
    place = np.where(when == 0, x["at"], wider.DREAM + each * (when - 1) + nth)
    T = wider.DREAM + each * (len(boards) - 1)
    assert (nth[there & (when > 0)] < each).all() and (x["at"][there & (when == 0)] < wider.DREAM).all()
    old = np.maximum(x["at"] - K, 0)
    at = np.where(x["at"] < K, x["at"], K + wider.NINE * place[row, old // wider.NINE] + old % wider.NINE)
    who, j = np.nonzero(there)

    def put(y, nothing):
        new = np.full((n, T, *y.shape[2:]), nothing, y.dtype)
        new[who, place[who, j]] = y[who, j]
        return new
    w2, e2, p2 = (put(x[k], np.nan) for k in ("w2", "e2", "p2"))
    return wider.Mind(np.concatenate([x["v0"], w2.reshape(n, -1)], 1), np.concatenate([x["d0"], e2.reshape(n, -1)], 1), np.concatenate([x["p0"], p2.reshape(n, -1, 6)], 1),
                      put(at, -1), put(x["way"], 0), *(put(x[k], np.nan) for k in ("w1", "e1", "q1"))), np.r_[np.zeros(wider.DREAM, int), 1 + np.arange(T - wider.DREAM) // each]


def until(m, rounds, stop):
    """Only what was thought until the round `stop` of each position."""
    gone = rounds[None] > stop[:, None]
    T, K = m.at.shape[1], m.v.shape[1] - wider.NINE * m.at.shape[1]
    last = int(stop.max()) if len(stop) else 0
    keep = np.flatnonzero(rounds <= last)
    b = np.r_[np.arange(K), (K + wider.NINE * keep[:, None] + np.arange(wider.NINE)).ravel()]
    off = np.concatenate([np.zeros((len(gone), K), bool), np.repeat(gone[:, keep], wider.NINE, 1)], 1)

    def without(y, off):
        return np.where(off.reshape(*off.shape, *[1] * (y.ndim - 2)), np.nan, y)
    return wider.Mind(without(m.v[:, b], off), without(m.d[:, b], off), without(m.p[:, b], off), np.where(gone[:, keep], -1, m.at[:, keep]), m.way[:, keep],
                      *(without(y[:, keep], gone[:, keep]) for y in (m.v1, m.d1, m.q)))


def weighed(file, rules, prices, each):
    """One file of `think`: for every price what the candidates are worth if it stops there, weighed by each of the rules (prices, rules, n, K)."""
    with np.load(file) as z:
        boards, left, asked = z["boards"], z["left"], float(z["asked"])
        x = wider.unpacked({k: z[k] for k in z.files if k not in ("worth", "boards", "left", "asked", "index", "group")})
    m, rounds = in_rounds(x, boards, each)
    out = []
    for p in prices:
        some = until(m, rounds, stopped({"left": left, "asked": asked}, p))
        out.append([wider.choice(some, wider.settle(some, r.last_word()), x["logp"], r) for r in rules])
    return np.array(out)


def taken(folder) -> dict:
    """All that was thought, the shorter ones filled up with how things stood at their end."""
    P = [dict((k, z[k]) for k in ("worth", "boards", "left", "index", "group", "moves", "asked")) for z in map(np.load, sorted(Path(folder).glob("long_*.npz")))]
    R = max(len(p["worth"]) for p in P)
    d = {k: np.concatenate([np.concatenate([p[k], np.repeat(p[k][-1:], R - len(p[k]), 0)]) for p in P], 1) for k in ("worth", "boards", "left")}
    assert len({float(p["asked"]) for p in P}) == 1
    return d | {k: np.concatenate([p[k] for p in P]) for k in ("index", "group", "moves")} | {"asked": float(P[0]["asked"])}


def stopped(d, price) -> np.ndarray:
    """The round after which each position stops if a thought costs that much (times what the rule asks for)."""
    over = d["left"] <= price * d["asked"] * (1 + 1e-6)
    return np.where(over.any(0), over.argmax(0), len(over) - 1)


def table(d, sf, prices=PRICES, worth=None, first=None):
    """sf (n, K): what the candidates are worth in truth, NaN: none. Every price against the first one. worth (prices, n, K): if it is to be weighed otherwise than in the run. first: to compare with another table's."""
    from try_thinking import interval
    n, best, rows = np.arange(len(sf)), np.nanmax(sf, 1), []
    for j, p in enumerate(prices):
        r = stopped(d, p)
        y = np.where(np.isnan(sf), -np.inf, d["worth"][r, n] if worth is None else worth[j])
        lost, boards = 100 * (best - sf[n, y.argmax(1)]), d["boards"][r, n]
        first = (lost, boards, y.argmax(1)) if first is None else first
        x = interval(first[0] - lost, d["group"])
        rows.append(f"  price {p:5}: {boards.mean():6.0f} boards (a tenth more than {np.quantile(boards, 0.9):5.0f}), gives away {lost.mean():.3f}; less than with price {prices[0]}: {x[0]:+.3f} [{x[1]:+.3f}, {x[2]:+.3f}]; "
                    f"another move in {100 * (y.argmax(1) != first[2]).mean():.1f}%, still thinking at the end {100 * (d['left'][-1] > p * d['asked'] * (1 + 1e-6)).mean():.1f}%")
    return "\n".join(rows), first


def read(a):
    from try_wider import labelled
    d = taken(paths.RUNS / a.run)
    i, sf = labelled({"index": d["index"], "moves": d["moves"]}, np.arange(len(d["index"])), a.labels)
    d, sf = {k: v[:, i] if k in ("worth", "boards", "left") else v[i] if np.ndim(v) else v for k, v in d.items()}, np.where(sf == 65535, np.nan, sf / 65534.0)
    said, first = table(d, sf)
    print(f"{len(i):,} positions of {len(np.unique(d['group'])):,} openings, weighed as in the run\n{said}", flush=True)
    names = [f for f in a.weigh.split(",") if f]
    if names:
        rules, files = [wider.read_rule(f)[0] for f in names], sorted((paths.RUNS / a.run).glob("long_*.npz"))
        with ThreadPoolExecutor(a.workers) as pool:
            W = np.concatenate(list(pool.map(lambda f: weighed(f, rules, PRICES, rules[0].each), files)), 2)[:, :, i]
        for j, name in enumerate(names):
            print(f"weighed by the numbers of {name}\n{table(d, sf, worth=W[:, j], first=first)[0]}", flush=True)


def replayed(job):
    """One file of `think`, as the player would have thought, by several (rule, rounds), each weighed at the end by its own numbers and by those of `words`. -> openings, given away (rules, 1 + words, n), boards (rules, n),
    thoughts that it wanted and nobody has recorded (rules,), which positions."""
    from try_wider import labelled
    file, labels, ways, words = job
    with np.load(file) as z:
        x = wider.unpacked({k: z[k] for k in z.files if k not in ("worth", "boards", "left", "asked")})
    i, sf = labelled(x, np.arange(len(x["index"])), labels)
    x, sf, missed = {k: v[i] for k, v in x.items()}, np.where(sf == 65535, np.nan, sf / 65534.0), []
    lost, boards = np.zeros((len(ways), 1 + len(words), len(i))), np.zeros((len(ways), len(i)), int)
    for j, (rule, rounds) in enumerate(ways):
        rec = wider.Record(x)
        rec.missed = 0
        for rows, s, b, m in wider.thinking(rec, rule, rounds):                                        # who leaves has chosen
            boards[j, rows] = b
            for k, r in enumerate((rule, *words)):
                y = wider.choice(m, wider.settle(m, r.last_word()) if k or r.end else s, x["logp"][rows], r)
                y = np.where(np.isnan(sf[rows]), -np.inf, y)
                lost[j, k, rows] = 100 * (np.nanmax(sf[rows], 1) - sf[rows, y.argmax(1)])
        missed.append(rec.missed)
    return x["group"], lost, boards, np.array(missed), x["index"]


def at_as_many(lost, boards, many):
    """lost, boards (prices, n): the same way of thinking at several prices. If it may look at `many` boards on average: of the two prices that cost just less and just more, each position draws one by lot, so that it comes to
    that many. -> what each position gives away on average (n,), which two, the share of the second. If all of them cost more, or all less: the nearest."""
    cost = boards.mean(1)
    order = np.argsort(cost)
    k = int(np.searchsorted(cost[order], many))
    i, j = order[max(k - 1, 0)], order[min(k, len(order) - 1)]
    share = 0.0 if i == j else (many - cost[i]) / (cost[j] - cost[i])
    return (1 - share) * lost[i] + share * lost[j], (int(i), int(j)), float(share)


def others(rule, text):
    """theirs=0,0.5: the rule with each of these numbers; aside=1+counts=1,aside=2: with several at once. -> what was written, rule."""
    out, key = [], ""
    for one in filter(None, text.split(",")):
        new = {}
        for y in one.split("+"):
            k, _, v = y.rpartition("=")
            key = k or key
            new[key] = float(v)
        out.append((" and ".join(f"{k} {v:g}" for k, v in new.items()), replace(rule, **new)))
    return out


def against(a):
    """Two recordings of the same positions, each thought through again by its own rule: at as many boards, position by position."""
    from multiprocessing import get_context

    from try_thinking import interval
    (run, name), (rule, rounds) = a.against.split(","), wider.read_rule(a.replay)
    prices, (old, old_rounds) = [float(p) for p in a.prices.split(",")], wider.read_rule(name)
    called, rules = zip(("as it is", rule), *others(rule, a.try_))
    ways = [(replace(r, enough=rule.enough * p), rounds) for r in rules for p in prices]                  # in as many rounds as the player has
    with get_context("spawn").Pool(a.workers) as pool:
        sides = []
        for folder, those in ((run, [(old, old_rounds)]), (a.run, ways)):
            group, lost, boards, missed, index = zip(*pool.imap(replayed, [(f, a.labels, those, []) for f in sorted((paths.RUNS / folder).glob("long_*.npz"))]))
            sides.append((np.concatenate(index), np.concatenate(group), np.concatenate(lost, 2)[:, 0], np.concatenate(boards, 1), sum(missed) / sum(map(len, index))))
    both, i, j = np.intersect1d(sides[0][0], sides[1][0], return_indices=True)
    group, lost0, boards0, lost, boards, missed = sides[0][1][i], sides[0][2][0, i], sides[0][3][0, i], sides[1][2][:, j].reshape(len(rules), len(prices), -1), sides[1][3][:, j].reshape(len(rules), len(prices), -1), sides[1][4]
    assert np.array_equal(group, sides[1][1][j])
    print(f"{len(both):,} positions of {len(np.unique(group)):,} openings; {Path(name).stem} on {run}: {boards0.mean():.0f} boards, gives away {lost0.mean():.3f}")

    def less(r, rows):
        """Rule r at as many boards as the old way of thinking has in these positions."""
        many, which, share = at_as_many(lost[r][:, rows], boards[r][:, rows], boards0[rows].mean())
        reached = (1 - share) * boards[r][which[0], rows].mean() + share * boards[r][which[1], rows].mean()
        x = interval(lost0[rows] - many, group[rows])
        return x, f"{reached:.0f} boards (prices {prices[which[0]]:g} and {prices[which[1]]:g}), gives away {many.mean():.3f}; less than the old way: {x[0]:+.3f} [{x[1]:+.3f}, {x[2]:+.3f}]"
    everywhere, even = np.arange(len(both)), group % 2 == 0
    for p, l, b, gone in zip(prices, lost[0], boards[0], missed):
        x = interval(lost0 - l, group)
        print(f"  {Path(a.replay).stem} at price {p:5g}: {b.mean():4.0f} boards, {gone:.2f} thoughts not recorded, gives away {l.mean():.3f}; less than the old way: {x[0]:+.3f} [{x[1]:+.3f}, {x[2]:+.3f}]")
    print(f"AS MANY BOARDS: {less(0, everywhere)[1]}", flush=True)
    if len(rules) > 1:
        got = [less(r, np.flatnonzero(even)) for r in range(len(rules))]
        best = int(np.argmax([x[0] for x, _ in got]))
        for r, (_, said) in enumerate(got):
            print(f"  {called[r]}, openings with even numbers: {said}")
        print(f"{called[best]}, ON THE OTHER OPENINGS: {less(best, np.flatnonzero(~even))[1]}; as it is: {less(0, np.flatnonzero(~even))[1]}", flush=True)


def replay(a):
    from multiprocessing import get_context

    from try_thinking import interval
    rule, rounds = wider.read_rule(a.replay)
    names = [f for f in a.weigh.split(",") if f]
    ways = [(rule, rounds)] + [(replace(rule, enough=rule.enough * p), a.rounds) for p in PRICES[1:-1]]
    jobs = [(f, a.labels, ways, [wider.read_rule(f)[0] for f in names]) for f in sorted((paths.RUNS / a.run).glob("long_*.npz"))]
    with get_context("spawn").Pool(a.workers) as pool:
        group, lost, boards, missed, _ = zip(*pool.imap(replayed, jobs))
    group, lost, boards, missed = np.concatenate(group), np.concatenate(lost, 2), np.concatenate(boards, 1), sum(missed)
    print(f"{len(group):,} positions of {len(np.unique(group)):,} openings, as the player would have thought")
    for k, name in enumerate(["its own numbers", *names]):
        print(f"weighed by {name}")
        for j, p in enumerate(("today's", *PRICES[1:-1])):
            x = interval(lost[0, 0] - lost[j, k], group)
            print(f"  price {p!s:>7}, {ways[j][1]} rounds: {boards[j].mean():6.0f} boards (a tenth more than {np.quantile(boards[j], 0.9):5.0f}), {missed[j] / len(group):.2f} thoughts not recorded, gives away {lost[j, k].mean():.3f}; "
                  f"less than today: {x[0]:+.3f} [{x[1]:+.3f}, {x[2]:+.3f}]", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["think", "read"])
    ap.add_argument("--record", default="", help="the folder with positions.npz and wider_*.npz: only which positions")
    ap.add_argument("--same-moves", action="store_true", help="with think: the candidates of the record instead of this network's own likeliest moves")
    ap.add_argument("--labels", default="", help="what scripts/label_candidates.py wrote")
    ap.add_argument("--weigh", default="", help="with read: rules by whose numbers it is weighed again, a.json,b.json")
    ap.add_argument("--replay", default="", help="with read: the player's rule, a.json; what it would have thought at each price, instead of how the run stood then")
    ap.add_argument("--against", default="", help="with read and --replay: another run of the same positions and its rule, run,b.json")
    ap.add_argument("--prices", default="3,2,1.5,1.25,1,0.8,0.6,0.4", help="with --against: at which prices the new way is thought through")
    ap.add_argument("--try", dest="try_", default="", help="with --against: also with other numbers in the rule, number=a,b,c; several at once: one=a+two=b,one=c")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--judge", default="")
    ap.add_argument("--think", default="")
    ap.add_argument("--run", default="longer")
    ap.add_argument("--price", type=float, default=0.01)
    ap.add_argument("--rounds", type=int, default=60)
    ap.add_argument("--share", default="0/1", help="k/n: of the positions, in an order drawn by lot, every n-th from the k-th on")
    ap.add_argument("--processes", type=int, default=1, help="with think: so many at once, each with its share, on all graphics cards")
    ap.add_argument("--n", type=int, default=0, help="so many of them at most")
    ap.add_argument("--block", type=int, default=128, help="positions at a time")
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--until", type=float, default=1e9, help="minutes; a block that would not be finished by then is not begun")
    ap.add_argument("--base", default=str(paths.RUNS / "rl_long/last.keras"))
    ap.add_argument("--imagination", default=str(paths.RUNS / "imagine_gpu/winner"))
    ap.add_argument("--precision", default="float32")
    a = ap.parse_args()
    {"think": think if a.processes == 1 else lambda a: rw.by_several(a.processes), "read": against if a.against else replay if a.replay else read}[a.what](a)


if __name__ == "__main__":
    main()
