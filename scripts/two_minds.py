"""Two networks think, each for itself, about the same moves, and then confer (docs/IMAGINATION.md, "Two minds"). Reads what scripts/think_longer.py has written of both; nothing is trained.

    python scripts/two_minds.py --one data/runs/longer --two data/runs/wide_thinks --labels data/runs/eight_labels --think configs/second.json
    python scripts/two_minds.py --one data/runs/longer --two data/runs/wide_longer --labels data/runs/eight_labels --think configs/second.json --long configs/second_many.json

Both verdicts on a candidate are what the player would say of it, its worth and a little of the first impression; the mix is share x the second one's + (1 - share) x the first one's. A move may be played if one of the two
has thought about it; what the other one says of it is then perhaps only a glance. The share is chosen on two thirds of the openings and tested on the last third, three times in turn.

Two minds cost as much as one that thinks for twice as long. --long: a rule for that; then both together also have to beat the second one alone that thinks by it (its recordings must go on so far).
"""
from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from multiprocessing import get_context
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from chessr import paths, wider  # noqa: E402

SHARES = np.linspace(0, 1, 21)
PRICES = (1, 2, 4, 8, 1e9)                                      # how long the first one thinks beside the second: a thought has to be worth so many times what the rule asks for; the last one: only its short dream


def verdicts(job):
    """One file of `think`, as the player would have thought by each (rule, rounds). -> index, openings, moves, what it says of every candidate (rules, n, K), has it thought about it, boards (rules, n), and how many
    thoughts it wanted that nobody has recorded (rules,)."""
    file, ways = job
    with np.load(file) as z:
        x = wider.unpacked({k: z[k] for k in z.files if k not in ("worth", "boards", "left", "asked")})
    said, begun, boards, missed = np.zeros((len(ways), *x["logp"].shape)), np.zeros((len(ways), *x["logp"].shape), bool), np.zeros((len(ways), len(x["logp"])), int), np.zeros(len(ways), int)
    for j, (rule, rounds) in enumerate(ways):
        rec = wider.Record(x)
        rec.missed = 0
        for rows, s, b, m in wider.thinking(rec, rule, rounds):                                        # who leaves has finished
            s, K = wider.in_the_end(m, s, rule), said.shape[2]
            said[j, rows], begun[j, rows], boards[j, rows] = wider.score(s, x["logp"][rows], rule.last_word()), s.begun[:, :K] | (m.d[:, :K] == 0), b
        missed[j] = rec.missed
    return x["index"], x["group"], x["moves"], said, begun, boards, missed


def gathered(folder, ways, workers):
    jobs = [(f, ways) for f in sorted(Path(folder).glob("long_*.npz"))]
    assert jobs, f"nothing in {folder}"
    with get_context("spawn").Pool(workers) as pool:
        index, group, moves, said, begun, boards, missed = zip(*pool.imap(verdicts, jobs))
    print(f"{folder}: {sum(map(len, index)):,} positions; thoughts wanted and not recorded, a position: {', '.join(f'{x / sum(map(len, index)):.2f}' for x in sum(missed))}", flush=True)
    return {"index": np.concatenate(index), "group": np.concatenate(group), "moves": np.concatenate(moves), "said": np.concatenate(said, 1), "begun": np.concatenate(begun, 1), "boards": np.concatenate(boards, 1)}


def side_by_side(one, two, labels):
    """The positions that both have thought about and Stockfish has valued, the second one's candidates in the order of the first. Another machine may have rounded differently: positions with other candidates are left out."""
    from try_wider import labelled
    i, sf = labelled(one, np.arange(len(one["index"])), labels)
    place = {int(k): j for j, k in enumerate(two["index"])}
    here = np.array([int(k) in place for k in one["index"][i]])
    i, sf = i[here], sf[here]
    j = np.array([place[int(k)] for k in one["index"][i]], int)
    a, b = one["moves"][i], two["moves"][j]
    same = a[:, :, None] == b[:, None]
    ok = (same.any(2) | (a < 0)).all(1) & ((a >= 0).sum(1) == (b >= 0).sum(1))
    i, j, sf, order, there = i[ok], j[ok], sf[ok], same.argmax(2)[ok], a[ok] >= 0
    first = {k: v[:, i] if k in ("said", "begun", "boards") else v[i] for k, v in one.items()}
    second = {"boards": two["boards"][:, j]} | {k: np.where(there, np.take_along_axis(two[k][:, j], order[None], 2), nothing) for k, nothing in (("said", -np.inf), ("begun", False))}
    return first, second, np.where((sf == 65535) | ~there, np.nan, sf / 65534.0)


def given_away(said, allowed, sf):
    """Per 100 moves (n,). said (n, K), allowed (n, K)."""
    y = np.where(allowed & ~np.isnan(sf), said, -np.inf)
    return 100 * (np.nanmax(sf, 1) - sf[np.arange(len(sf)), y.argmax(1)])


def conferred(a, b, sf, group, seed=0):
    """a, b: (said, begun) of the two. -> what the mix gives away at every position, its share chosen on the other two thirds of the openings each time; these shares; and the table for every share."""
    def mixed(w):
        x, y = (np.where(np.isfinite(v), v, -1e9) for v in (a[0], b[0]))
        return given_away((1 - w) * x + w * y, a[1] | b[1], sf) if 0 < w < 1 else given_away(*((a, b)[int(w)]), sf)
    L = np.stack([mixed(w) for w in SHARES])
    openings = np.random.default_rng(seed).permutation(np.unique(group))
    lost, chosen = np.zeros(len(sf)), []
    for k in range(3):
        test = np.isin(group, openings[k::3])
        best = int(L[:, ~test].mean(1).argmin())
        lost[test] = L[best, test]
        chosen.append(float(SHARES[best]))
    return lost, chosen, L


def told(x) -> str:
    return f"{x[0]:+.3f} [{x[1]:+.3f}, {x[2]:+.3f}]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--one", required=True, help="what the first network thought, best for longer than the rule asks for")
    ap.add_argument("--two", required=True, help="what the second one, the better of the two, thought about the same moves")
    ap.add_argument("--labels", required=True)
    ap.add_argument("--think", required=True)
    ap.add_argument("--long", default="", help="a rule by which the second one alone thinks about twice as long")
    ap.add_argument("--least", type=float, default=0.02, help="so much less than the second one alone, to pass")
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    from try_thinking import interval
    rule, rounds = wider.read_rule(a.think)
    long = [wider.read_rule(a.long)] if a.long else []
    one, two = gathered(a.one, [(replace(rule, enough=rule.enough * p), rounds) for p in PRICES] + long, a.workers), gathered(a.two, [(rule, rounds)] + long, a.workers)
    one, two, sf = side_by_side(one, two, a.labels)
    group, second = one["group"], (two["said"][0], two["begun"][0])
    alone = given_away(*second, sf)
    print(f"{len(sf):,} positions of {len(np.unique(group)):,} openings")
    for j, p in enumerate(PRICES):
        first = (one["said"][j], one["begun"][j])
        lost, shares, L = conferred(first, second, sf, group)
        mine, less, than = given_away(*first, sf), interval(alone - lost, group), interval(given_away(*first, sf) - alone, group)
        print(f"the first one thinks {'only its short dream' if p > 1e6 else 'as the rule says' if p == 1 else f'as long as a thought is worth {p} times as much'}: {one['boards'][j].mean():.0f} boards, gives away {mine.mean():.3f}; "
              f"the second one {two['boards'][0].mean():.0f} boards, {alone.mean():.3f}, less than the first {told(than)}")
        print(f"  both together {lost.mean():.3f} (the second one's share {', '.join(f'{s:.2f}' for s in shares)}), less than the second alone {told(less)}"
              + (f"  {'PASSED' if less[0] >= a.least and less[1] > 0 else 'MISSED'} (at least {a.least}, whole interval above 0)" if p == 1 else ""))
        print("  for every share of the second: " + ", ".join(f"{s:.1f} {x:.3f}" for s, x in zip(SHARES[::2], L.mean(1)[::2])), flush=True)
    if long:
        lost, _, _ = conferred((one["said"][0], one["begun"][0]), second, sf, group)
        far = two["said"][1], two["begun"][1]
        rival, (most, shares, _) = given_away(*far, sf), conferred((one["said"][-1], one["begun"][-1]), far, sf, group)
        less = interval(rival - lost, group)
        print(f"the second one alone by {Path(a.long).name}: {two['boards'][1].mean():.0f} boards, gives away {rival.mean():.3f}, less than by {Path(a.think).name} {told(interval(alone - rival, group))}")
        print(f"  both together by {Path(a.think).name}, {(one['boards'][0] + two['boards'][0]).mean():.0f} boards: {lost.mean():.3f}, less than the second alone for so long {told(less)}"
              f"  {'PASSED' if less[0] >= a.least and less[1] > 0 else 'MISSED'} (at least {a.least}, whole interval above 0)")
        print(f"  both together by {Path(a.long).name}, {(one['boards'][-1] + two['boards'][1]).mean():.0f} boards: {most.mean():.3f} (the second one's share {', '.join(f'{s:.2f}' for s in shares)}), less than the second alone for so long "
              f"{told(interval(rival - most, group))}", flush=True)


if __name__ == "__main__":
    main()
