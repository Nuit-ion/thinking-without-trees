"""Try rules for where to think on, and how much to believe what comes of it, on recorded dreams (scripts/record_thoughts.py, chessr/thinking.py). No network, no graphics card.

    python scripts/try_thinking.py data/runs/thoughts                                  the rules in KNOWN, on the openings to try on
    python scripts/try_thinking.py data/runs/thoughts --search 60 --out found.json     draws rules by lot for so many minutes, then changes the best ones a little, again and again
    python scripts/try_thinking.py data/runs/thoughts --confirm found.json             the best one found, once, on the openings that were kept back

A rule is judged by what the move it chooses gives away per 100 moves, among 4 moves whose values Stockfish has said. Several records (a,b: other networks): the average counts.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict, replace
from multiprocessing import get_context
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from chessr.thinking import Record, Rule, loops, score, unpacked  # noqa: E402

BOARDS = 192                                                        # so many more than the dream's 51, at most: 16 thoughts of 3 replies and 3 answers to each, 32 of 2 and 2
CHUNK, AFTER = 512, (1, 2, 4, 8, 16, 32)
KNOWN = {
    "loops, the favourite's line": Rule(each=1),
    "loops, two lines": Rule(each=2),
    "two lines, a board's own word counts a third": Rule(own=1 / 3, each=2),
    "two lines, soft": Rule(own=1 / 3, soft=0.03, prior=0.5, each=2),
    "doubt": Rule(look="doubt", each=2),
    "doubt, own a third": Rule(own=1 / 3, look="doubt", each=2),
    "doubt, own a third, soft": Rule(own=1 / 3, soft=0.03, prior=0.5, look="doubt", each=2),
    "doubt, own by doubt, soft": Rule(own=0.5, by_doubt=True, soft=0.03, prior=0.5, look="doubt", each=2),
    "doubt, every depth the same, soft": Rule(own=0.5, by_depth=True, soft=0.03, prior=0.5, look="doubt", each=2),
    "two lines, every depth the same, soft": Rule(own=0.5, by_depth=True, soft=0.03, prior=0.5, each=2),
    "doubt, own a third, soft, 4 at once": Rule(own=1 / 3, soft=0.03, prior=0.5, look="doubt", each=4),
    "every depth the same, never satisfied": Rule(own=0.5, by_depth=True, soft=0.03, prior=0.5, look="doubt", each=2, least=0.02, enough=0.0),
    "the same, 2 replies and 2 answers": Rule(own=0.5, by_depth=True, soft=0.03, prior=0.5, look="doubt", each=2, least=0.02, enough=0.0, replies=2, answers=2),
    "the same, 4 at once": Rule(own=0.5, by_depth=True, soft=0.03, prior=0.5, look="doubt", each=4, least=0.02, enough=0.0, replies=2, answers=2),
}


def rounds(rule):
    """How often a rule may think on."""
    return BOARDS // (rule.replies * (1 + rule.answers) * rule.each)


# ------------------------------------------------------------------ the record, shared out among processes
MINE = []


def load(folders, kept_back, part, of):
    """This process's share of the positions, in portions; two bytes a number until they are needed."""
    MINE.clear()
    for net, folder in enumerate(folders.split(",")):
        files = sorted(Path(folder).glob("thoughts_*.npz"))
        assert files, folder
        for f in files:
            with np.load(f) as z:
                x = {k: z[k] for k in z.files}
            i = np.flatnonzero((x["group"] % 5 >= 3) == kept_back)
            i = i[i % of == part]
            MINE.extend({k: v[s] for k, v in x.items()} | {"net": np.full(len(s), net)} for s in np.split(i, range(CHUNK, len(i), CHUNK)) if len(s))


def judge(rule, every=0):
    """What the rule's choice gives away at each position after 0, 1, 2 ... rounds (rounds, n), boards looked at, which opening and network (2, n), how often it wanted a thought that is not recorded.
    every: 0, all positions; n, one portion in n."""
    out = []
    for x in MINE[::every or 1]:
        x = unpacked(x)
        rec = Record(x)
        rec.missed = 0
        sf, rows = x["sf"], np.arange(rec.n)
        best, lost, boards = np.nanmax(sf, 1), [], []
        for s, b in loops(rec, rule, rounds(rule)):
            y = np.where(np.isnan(sf), -np.inf, score(s, x["logp"], rule))
            lost.append(100 * (best - sf[rows, y.argmax(1)]))
            boards.append(b)
        out.append((np.array(lost), np.array(boards), np.stack([x["group"], x["net"]]), rec.missed))
    return *(np.concatenate([o[k] for o in out], 1) for k in range(3)), sum(o[3] for o in out)


def serve(folder, kept_back, part, of, ask, say):
    load(folder, kept_back, part, of)
    for rule, every in iter(ask.get, None):
        say.put((part, judge(rule, every)))


class Crew:
    """Several processes with a share of the positions each."""

    def __init__(self, folder, kept_back, n):
        ctx = get_context("spawn")
        self.ask, self.say, self.n = [ctx.Queue() for _ in range(n)], ctx.Queue(), n
        self.all = [ctx.Process(target=serve, args=(folder, kept_back, i, n, q, self.say), daemon=True) for i, q in enumerate(self.ask)]
        for p in self.all:
            p.start()

    def judge(self, rule, every=0):
        for q in self.ask:
            q.put((rule, every))
        got = dict(self.say.get(timeout=1800) for _ in range(self.n))
        got = [got[i] for i in range(self.n)]
        return *(np.concatenate([g[k] for g in got], -1) for k in range(3)), sum(g[3] for g in got)

    def go_home(self):
        for q in self.ask:
            q.put(None)
        for p in self.all:
            p.join()


# ------------------------------------------------------------------ reading
def interval(x, group, seed=0):
    """Mean and 95% interval; whole openings are drawn again and again: positions of one opening belong together."""
    k = np.unique(group, return_inverse=True)[1]
    size, total = np.bincount(k), np.bincount(k, x)
    draws = np.random.default_rng(seed).integers(0, len(size), (2000, len(size)))
    return [float(x.mean()), *map(float, np.quantile(total[draws].sum(1) / size[draws].sum(1), [.025, .975]))]


def line(name, lost, boards, group, today, missed, after):
    for r in after:
        d, low, high = interval(today - lost[r], group[0])
        each = ", ".join(f"{(today - lost[r])[group[1] == k].mean():+.3f}" for k in np.unique(group[1]))
        print(f"  {name if r == after[0] else '':46s} {r:3d} rounds {boards[r].mean():4.0f} boards  {lost[r].mean():.3f}  ({d:+.3f} [{low:+.3f}, {high:+.3f}]; {each})"
              + (f"  {missed / group.shape[1]:.2f} thoughts a position not recorded" if r == after[-1] else ""), flush=True)


def drawn(rng):
    """A rule by lot."""
    look = ["line", "doubt", "doubt", "doubt"][rng.integers(4)]
    return Rule(own=float(rng.uniform(0, 0.7)), by_doubt=bool(rng.random() < 0.4), by_depth=bool(rng.random() < 0.5), soft=float(rng.choice([0, 1, 1, 1]) * np.exp(rng.uniform(np.log(0.004), np.log(0.15)))), prior=float(rng.uniform(0, 1.2)),
                look=look, each=int(rng.choice([1, 2, 4])), replies=int(rng.choice([2, 3])), answers=int(rng.choice([1, 2, 3])), doubt=float(np.exp(rng.uniform(np.log(0.3), np.log(4)))) if look == "doubt" else 1.0,
                least=float(rng.choice([0, 0.01, 0.03, 0.06])) if look == "doubt" else 0.0, trust=float(rng.choice([0.005, 0.01, 0.02, 0.03])))


def changed(r, rng):
    """A little different."""
    new = {"own": float(np.clip(r.own + rng.normal(0, 0.1), 0, 0.9)), "soft": float(np.clip(r.soft * np.exp(rng.normal(0, 0.4)) if r.soft else rng.choice([0, 0.01]), 0, 0.5)), "prior": float(np.clip(r.prior + rng.normal(0, 0.25), 0, 2)),
           "doubt": float(r.doubt * np.exp(rng.normal(0, 0.4))), "least": float(np.clip(r.least + rng.normal(0, 0.015), 0, 0.2)), "trust": float(np.clip(r.trust * np.exp(rng.normal(0, 0.4)), 0, 0.1)),
           "by_doubt": not r.by_doubt, "by_depth": not r.by_depth, "each": int(rng.choice([1, 2, 4])), "look": "line" if r.look == "doubt" else "doubt", "replies": int(rng.choice([2, 3])), "answers": int(rng.choice([1, 2, 3]))}
    some = [k for k in new if rng.random() < {"by_doubt": 0.1, "by_depth": 0.1, "each": 0.15, "look": 0.05, "replies": 0.1, "answers": 0.1}.get(k, 0.35)] or ["own"]
    return replace(r, **{k: new[k] for k in some})


def search(crew, minutes, seed):
    """Rules drawn by lot on a quarter of the positions, the better half of them on all; then the best ones are changed a little, again and again."""
    rng, t0, found, tried = np.random.default_rng(seed), time.time(), [], 0
    while time.time() - t0 < 60 * minutes:
        early = time.time() - t0 < 20 * minutes or len(found) < 6
        rule = drawn(rng) if early else changed(sorted(found, key=lambda f: f[0])[int(rng.integers(6))][1], rng)
        lost = crew.judge(rule, 4)[0][-1].mean()
        tried += 1
        quick = sorted(f[2] for f in found)
        if len(quick) >= 6 and lost > quick[len(quick) // 2]:
            continue
        L, B, _, _ = crew.judge(rule)
        found.append((float(L[-1].mean()), rule, float(lost), float(B[-1].mean())))
        if found[-1][0] == min(f[0] for f in found):
            print(f"[{(time.time() - t0) / 60:.1f} min] {tried} tried: {found[-1][0]:.3f} with {found[-1][3]:.0f} boards, {rule}", flush=True)
    print(f"{tried} rules tried, {len(found)} on all positions")
    return sorted(found, key=lambda f: f[0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", help="where scripts/record_thoughts.py left its files; several: a,b")
    ap.add_argument("--search", type=float, default=0, help="minutes")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="")
    ap.add_argument("--confirm", default="", help="a file that --search has written: its best rule, on the openings that were kept back")
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    t, crew = time.time(), Crew(a.folder, bool(a.confirm), a.workers)
    base = crew.judge(Rule(each=16))                                # its first round is today's dream
    today, group = base[0][0], base[2]
    print(f"{group.shape[1]:,} positions of {len(np.unique(group[0]))} openings{', kept back until now' if a.confirm else ''}; today's dream gives away {today.mean():.3f} per 100 moves with {base[1][0].mean():.0f} boards",
          "; ".join(f"{f}: {today[group[1] == k].mean():.3f}" for k, f in enumerate(a.folder.split(","))), flush=True)
    if a.confirm:
        best = Rule(**json.loads(Path(a.confirm).read_text())[0]["rule"])
        print(best)
        L, B, G, missed = crew.judge(best)
        line("the best one found", L, B, G, today, missed, [n for n in AFTER if n <= rounds(best)])
    elif a.search:
        found = search(crew, a.search, a.seed)
        if a.out:
            Path(a.out).parent.mkdir(parents=True, exist_ok=True)
            Path(a.out).write_text(json.dumps([{"gives away": f[0], "boards": f[3], "rule": asdict(f[1])} for f in found], indent=1))
        for f in found[:5]:
            print(f[1])
            L, B, G, missed = crew.judge(f[1])
            line("", L, B, G, today, missed, [n for n in AFTER if n <= rounds(f[1])])
    else:
        for name, rule in KNOWN.items():
            L, B, G, missed = crew.judge(rule)
            line(name, L, B, G, today, missed, [n for n in AFTER if n <= rounds(rule)])
    crew.go_home()
    print(f"{(time.time() - t) / 60:.1f} minutes")


if __name__ == "__main__":
    main()
