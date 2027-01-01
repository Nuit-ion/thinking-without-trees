"""Try rules for thinking on and for second looks at a board, on recorded dreams (scripts/record_wider.py, chessr/wider.py). No network, no graphics card.

    python scripts/try_wider.py data/runs/wider_narrow,data/runs/wider_wide          the rules in KNOWN, on the openings to try on
    python scripts/try_wider.py ... --search 60 --out found.json                     changes the rule of today a little, then the best ones found, again and again
    python scripts/try_wider.py ... --search 60 --rounds 8 --out found.json          the same for thinking twice as long
    python scripts/try_wider.py ... --search 60 --rounds 12 --boards 150 --start a/found.json,b/found.json --out found.json          thinking long where it pays, 150 boards a move on average
    python scripts/try_wider.py ... --confirm found.json --rounds 12 --finer data/runs/finer        the best one found, once, on the openings that were kept back; also by the finer ruler (scripts/finer_labels.py)

    python scripts/try_wider.py data/runs/eight_narrow --labels data/runs/eight_labels --today configs/second.json --candidates 8 --rounds 12 --boards 150 --search 50 ...          a record with eight candidates
                                                                                     (scripts/record_wider.py --candidates 8, scripts/label_candidates.py): the new rule knows them all, today's only the first four

A rule is judged by what the move it chooses gives away per 100 moves, among 4 moves whose values Stockfish has said (or 8), against today's rule with as many thoughts. Several records (other networks): the
average counts.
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
sys.path.insert(0, str(Path(__file__).resolve().parent))
from chessr.wider import Record, Rule, choice, fewer, in_the_end, read_rule, thinking, unpacked  # noqa: E402
from try_thinking import interval  # noqa: E402

ROUNDS, CHUNK, TODAY = 4, 512, Rule()                               # 16 thoughts
KNOWN = {f"theirs {t}, ours {o}, share {s}": Rule(theirs=t, ours=o, share=s) for t, o, s in
         ((0.25, 0.25, 0), (0.5, 0.5, 0), (1, 1, 0), (2, 2, 0), (4, 4, 0), (1, 0, 0), (0, 1, 0), (0.5, 0.5, 1), (1, 1, 1), (2, 2, 0.5))}
MINE = []


def labelled(x, i, folder):
    """The rows i whose candidates scripts/label_candidates.py has valued, and these values, two bytes each. Another machine rounds differently: moves that are about as likely may stand in another order there, and
    now and then the last one is another move. Such a position is left out."""
    L = [dict(np.load(f)) for f in sorted(Path(folder).glob("labels_*.npz"))]
    index, moves, sf = (np.concatenate([y[k] for y in L]) for k in ("index", "moves", "sf"))
    place = {int(k): j for j, k in enumerate(index)}
    i = i[[int(k) in place for k in x["index"][i]]]
    j = np.array([place[int(k)] for k in x["index"][i]], int)
    mine, same = x["moves"][i], x["moves"][i][:, :, None] == moves[j][:, None]
    known = (same.any(2) | (mine < 0)).all(1)
    assert (~known).sum() <= max(5, 0.02 * len(known))
    i, v = i[known], np.where(mine < 0, np.nan, np.take_along_axis(sf[j], same.argmax(2), 1))[known]
    return i, np.where(np.isnan(v), 65535, np.rint(np.nan_to_num(v) * 65534)).astype(np.uint16)


def load(folders, kept_back, part, of, finer="", labels=""):
    """This process's share of the positions, in portions; two bytes a number until they are needed. finer, labels: only those that have labels there, and with these labels."""
    MINE.clear()
    if finer:
        from finer_labels import labels_in
        index, *both, _ = labels_in(finer)
        order = np.argsort(np.isnan(both[1]), 1, kind="stable")                             # the record has no gaps between the candidates
        fine, coarse = (np.where(np.isnan(v := np.take_along_axis(x, order, 1)), 65535, np.rint(np.nan_to_num(v) * 65534)).astype(np.uint16) for x in both)
        place = {int(k): j for j, k in enumerate(index)}
    for net, folder in enumerate(folders.split(",")):
        files = sorted(Path(folder).glob("wider_*.npz")) or sorted(Path(folder).glob("part_*.npz"))
        assert files, folder
        for f in files:
            with np.load(f) as z:
                x = {k: z[k] for k in z.files}
            i = np.flatnonzero((x["group"] % 5 >= 3) == kept_back)
            if finer:
                i = i[[int(k) in place for k in x["index"][i]]]
                j = [place[int(k)] for k in x["index"][i]]
                assert (np.abs(x["sf"][i].astype(int) - coarse[j]) <= 1).all()               # the same positions, the same candidates
                x["sf"][i] = fine[j]
            if labels:
                i, sf = labelled(x, i, labels)
                x["sf"][i] = sf
            i = i[i % of == part]
            MINE.extend({k: v[s] for k, v in x.items()} | {"net": np.full(len(s), net)} for s in np.split(i, range(CHUNK, len(i), CHUNK)) if len(s))


def judge(rule, every=0, rounds=ROUNDS):
    """What the rule's choice gives away at each position after 0, 1, 2 ... rounds (rounds, n), boards looked at, which opening and network (2, n), and in one row: thoughts wanted that are not recorded,
    thoughts of each way. every: 0, all positions; n, one portion in n."""
    out = []
    for x in MINE[::every or 1]:
        x = fewer(unpacked(x), rule.candidates)
        rec, sf = Record(x), x["sf"]
        rec.missed = 0
        best, lost, boards, ways = np.nanmax(sf, 1), np.zeros((rounds + 1, rec.n)), np.zeros((rounds + 1, rec.n), int), np.zeros((rec.n, 3), int)
        for r, (rows, s, b, m) in enumerate(thinking(rec, rule, rounds)):
            y = np.where(np.isnan(sf[rows]), -np.inf, choice(m, in_the_end(m, s, rule), x["logp"][rows], rule))
            lost[r:, rows], boards[r:, rows] = 100 * (best[rows] - sf[rows, y.argmax(1)]), b                      # who leaves has chosen
            ways[rows] = np.stack([((m.at >= 0) & (m.way == k)).sum(1) for k in range(3)], 1)
        out.append((lost, boards, np.stack([x["group"], x["net"]]), np.array([rec.missed, *ways.sum(0)])))
    return *(np.concatenate([o[k] for o in out], 1) for k in range(3)), sum(o[3] for o in out)


def serve(folder, kept_back, part, of, ask, say, *labels):
    load(folder, kept_back, part, of, *labels)
    for job in iter(ask.get, None):
        say.put((part, judge(*job)))


class Crew:
    """Several processes with a share of the positions each."""

    def __init__(self, folder, kept_back, n, *labels):
        ctx = get_context("spawn")
        self.ask, self.say, self.n = [ctx.Queue() for _ in range(n)], ctx.Queue(), n
        self.all = [ctx.Process(target=serve, args=(folder, kept_back, i, n, q, self.say, *labels), daemon=True) for i, q in enumerate(self.ask)]
        for p in self.all:
            p.start()

    def judge(self, *job):
        for q in self.ask:
            q.put(job)
        got = dict(self.say.get(timeout=1800) for _ in range(self.n))
        got = [got[i] for i in range(self.n)]
        return *(np.concatenate([g[k] for g in got], -1) for k in range(3)), sum(g[3] for g in got)

    def go_home(self):
        for q in self.ask:
            q.put(None)
        for p in self.all:
            p.join()


def line(name, got, today, rounds):
    lost, boards, group, (missed, *ways) = got
    n = group.shape[1]
    d, low, high = interval(today - lost[-1], group[0])
    each = ", ".join(f"{(today - lost[-1])[group[1] == k].mean():+.3f}" for k in np.unique(group[1]))
    print(f"  {name:36s} {rounds} rounds, {boards[-1].mean():4.0f} boards: {lost[-1].mean():.3f}  less than today's rule {d:+.3f} [{low:+.3f}, {high:+.3f}] ({each}); thoughts on, theirs, ours "
          f"{ways[0] / n - 4:.1f} {ways[1] / n:.1f} {ways[2] / n:.1f}; {missed / n:.2f} not recorded", flush=True)


def changed(r, rng, uneven=False):
    """A little different. uneven: also in when a thought is worth it."""
    new = {"own": float(np.clip(r.own + rng.normal(0, 0.06), 0.01, 0.9)), "soft": float(np.clip(r.soft * np.exp(rng.normal(0, 0.35)), 0.002, 0.3)), "prior": float(np.clip(r.prior + rng.normal(0, 0.15), 0, 2)),
           "doubt": float(r.doubt * np.exp(rng.normal(0, 0.35))), "least": float(np.clip(r.least + rng.normal(0, 0.01), 0, 0.2)), "trust": float(np.clip(r.trust * np.exp(rng.normal(0, 0.4)), 0, 0.1)),
           "theirs": float(np.clip(max(r.theirs, 0.2) * np.exp(rng.normal(0, 0.6)), 0, 20)), "ours": float(np.clip(max(r.ours, 0.2) * np.exp(rng.normal(0, 0.6)), 0, 20)), "share": float(np.clip(r.share + rng.normal(0, 0.3), 0, 1))} | ({"enough": float(np.clip(max(r.enough, 1e-4) * np.exp(rng.normal(0, 0.5)), 1e-5, 0.05))} if uneven else {})
    some = [k for k in new if rng.random() < 0.4] or ["theirs"]
    return replace(r, **{k: new[k] for k in some})


def search(crew, minutes, seed, start, rounds=ROUNDS, target=0):
    """Rules on a quarter of the positions, the better half of them on all; the best six are changed a little, again and again. target: so many boards a move on average; every ten more have to save 0.02."""
    rng, t0, found, tried = np.random.default_rng(seed), time.time(), [], 0

    def mark(got):
        return got[0][-1].mean() + (0.002 * max(got[1][-1].mean() - target, 0) if target else 0)
    while time.time() - t0 < 60 * minutes:
        rule = list(start)[tried] if tried < len(start) else changed(sorted(found, key=lambda f: f[0])[int(rng.integers(min(6, len(found))))][1], rng, bool(target))
        lost = mark(crew.judge(rule, 4, rounds))
        tried += 1
        quick = sorted(f[2] for f in found)
        if len(quick) >= 6 and lost > quick[len(quick) // 2]:
            continue
        got = crew.judge(rule, 0, rounds)
        found.append((float(mark(got)), rule, float(lost), float(got[1][-1].mean())))
        if found[-1][0] == min(f[0] for f in found):
            print(f"[{(time.time() - t0) / 60:.1f} min] {tried} tried: {found[-1][0]:.3f} with {found[-1][3]:.0f} boards, {rule}", flush=True)
    print(f"{tried} rules tried, {len(found)} on all positions")
    return sorted(found, key=lambda f: f[0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", help="where scripts/record_wider.py left its files; several: a,b")
    ap.add_argument("--search", type=float, default=0, help="minutes")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="")
    ap.add_argument("--confirm", default="", help="a file that --search has written: its best rule, on the openings that were kept back")
    ap.add_argument("--rounds", type=int, default=ROUNDS)
    ap.add_argument("--boards", type=float, default=0, help="look for rules that think long where it pays (`enough`), with so many boards a move on average")
    ap.add_argument("--start", default="", help="files that earlier searches have written: their three best rules are tried first")
    ap.add_argument("--finer", default="", help="with --confirm: the folder of the finer labels")
    ap.add_argument("--labels", default="", help="the folder of the values of all candidates, for a record with more than four")
    ap.add_argument("--candidates", type=int, default=4, help="with --search: how many moves the new rule looks at")
    ap.add_argument("--today", default="", help="the rule to compare with, if it is not the first one that thought on (configs/think.json)")
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    t, crew, now = time.time(), Crew(a.folder, bool(a.confirm), a.workers, "", a.labels), (TODAY, 0, ROUNDS if a.boards or a.confirm else a.rounds)
    if a.today:
        rule, rounds = read_rule(a.today)
        now = (rule, 0, rounds)
    base = crew.judge(*now)
    group, today = base[2], base[0][-1]
    print(f"{group.shape[1]:,} positions of {len(np.unique(group[0]))} openings{', kept back until now' if a.confirm else ''}; the dream alone gives away {base[0][0].mean():.3f} per 100 moves; today's rule:")
    line("today", base, today, len(base[0]) - 1)
    if a.confirm:
        best = Rule(**json.loads(Path(a.confirm).read_text())[0]["rule"])
        print(best)
        line("the best one found", crew.judge(best, 0, a.rounds), today, a.rounds)
        if a.finer:
            crew.go_home()
            crew = Crew(a.folder, True, a.workers, a.finer)
            base = crew.judge(*now)
            print(f"the finer ruler, {base[2].shape[1]:,} of these positions; the dream alone gives away {base[0][0].mean():.3f}")
            line("today", base, base[0][-1], len(base[0]) - 1)
            line("the best one found", crew.judge(best, 0, a.rounds), base[0][-1], a.rounds)
    elif a.search:
        start = [TODAY, *KNOWN.values()]
        if a.start:
            start = [Rule(**f["rule"]) for x in a.start.split(",") for f in json.loads(Path(x).read_text())[:3]]
        if a.boards:
            start = [replace(r, enough=e) for r in (start if a.start else [TODAY, KNOWN["theirs 0.5, ours 0.5, share 1"], KNOWN["theirs 1, ours 1, share 1"]]) for e in (0.0005, 0.0015)]
        found = search(crew, a.search, a.seed, [replace(r, candidates=a.candidates) for r in start], a.rounds, a.boards)
        if a.out:
            Path(a.out).parent.mkdir(parents=True, exist_ok=True)
            Path(a.out).write_text(json.dumps([{"gives away": f[0], "boards": f[3], "rule": asdict(f[1])} for f in found], indent=1))
        other = 2 * a.rounds if a.rounds <= ROUNDS else a.rounds // 2                                  # does it pay to think longer, if thoughts may also come back?
        if not a.boards:
            line("today", crew.judge(TODAY, 0, other), today, other)
        for f in found[:5]:
            print(f[1])
            line("", crew.judge(f[1], 0, a.rounds), today, a.rounds)
            if not a.boards:
                line("", crew.judge(f[1], 0, other), today, other)
    else:
        for name, rule in KNOWN.items():
            line(name, crew.judge(rule, 0, a.rounds), today, a.rounds)
    crew.go_home()
    print(f"{(time.time() - t) / 60:.1f} minutes")


if __name__ == "__main__":
    main()
