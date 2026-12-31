"""Where is there something to learn? (docs/IMAGINATION.md, "Lessons where there is doubt")

    python scripts/where_to_learn.py data/kaggle/school_thoughts/data/runs/thoughts_narrow data/kaggle/school_thoughts/data/runs/thoughts_wide

Two networks judged the same positions (scripts/record_thoughts.py), step 8's and the one that began as its copy, twice as wide, and learned for a night. Compared with Stockfish: how the errors
and what that night taught are shared out among boards and positions, from the most doubtful to the surest; and how much more there is to learn in a row if the network may choose
its rows from a pool. Only the openings to try things on.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

PARTS = (0.05, 0.1, 0.2, 0.25, 0.33, 0.5, 0.67, 0.8)


def load(folder) -> dict:
    x = {}
    for f in sorted(Path(folder).glob("thoughts_*.npz")):
        with np.load(f) as z:
            for k in ("v0", "d0", "sf", "root_d", "index", "group"):
                x.setdefault(k, []).append(z[k])
    x = {k: np.concatenate(v) for k, v in x.items()}
    x |= {k: np.where(x[k] == 65535, np.nan, x[k] / 65534) for k in ("v0", "d0", "sf", "root_d")}                # as chessr/thinking.py packs them
    return {k: v[x["group"] % 5 < 3] for k, v in x.items()}


def between(x) -> np.ndarray:
    """The squared error of the differences between the four candidates, a number for each position."""
    e = x["v0"] - x["sf"]
    there = np.isfinite(e)
    e = np.where(there, e, 0)
    return ((e - e.sum(1, keepdims=True) / np.maximum(there.sum(1, keepdims=True), 1)) ** 2 * there).sum(1)


def shares(what, doubt) -> str:
    c = np.cumsum(what[np.argsort(-doubt)]) / what.sum()
    return ", ".join(f"{p:.0%}: {c[int(p * len(c)) - 1]:.0%}" for p in PARTS)


def main():
    a, b = map(load, sys.argv[1:3])
    _, i, j = np.intersect1d(a["index"], b["index"], return_indices=True)
    a, b = {k: v[i] for k, v in a.items()}, {k: v[j] for k, v in b.items()}
    ok = np.isfinite(a["v0"] + a["sf"] + b["v0"]) & (a["d0"] > 0) & (b["d0"] > 0)
    e, f, d = ((a["v0"] - a["sf"])[ok]) ** 2, ((b["v0"] - b["sf"])[ok]) ** 2, a["d0"][ok]
    print(f"{ok.sum():,} boards after the candidates of {len(ok):,} positions: root mean square error {e.mean() ** 0.5:.4f} before the night, {f.mean() ** 0.5:.4f} after it")
    print("doubt before it   boards   of the squared error   of what was learned   error / doubt")
    for low, high in ((0, .02), (.02, .05), (.05, .1), (.1, .14), (.14, .2), (.2, 1)):
        m = (d >= low) & (d < high)
        print(f"  {low:.2f} to {high:.2f}    {m.mean():6.1%}   {e[m].sum() / e.sum():6.1%}                 {(e[m].sum() - f[m].sum()) / (e.sum() - f.sum()):6.1%}                {(e[m].mean() / (d[m] ** 2).mean()) ** 0.5:.2f}")
    error, learned, doubt = between(b), between(a) - between(b), b["root_d"]
    print("by the doubt about the position itself, before its moves are played; in the most doubtful ...")
    print("  the error between the candidates:", shares(error, doubt))
    print("  what the night taught about them:", shares(learned, doubt), "| sorted by the doubt before the night:", shares(learned, a["root_d"]))
    print("a step takes 24 of 24 x pool positions, drawn with weights doubt ** power: a row's error and what the night taught there, as many times as in one drawn blindly;"
          "\nand how often rows still come from the surest fifth, the middle fifth and the most doubtful tenth")
    rng, n = np.random.default_rng(0), len(doubt)
    groups = doubt <= np.quantile(doubt, 0.2), (doubt > np.quantile(doubt, 0.4)) & (doubt <= np.quantile(doubt, 0.6)), doubt > np.quantile(doubt, 0.9)
    for pool in (2, 3, 4, 6):
        for power in (1, 2, np.inf):
            hits = np.zeros(n)
            for _ in range(3000):
                r = rng.integers(0, n, 24 * pool)
                s = np.log(np.maximum(doubt[r], 1e-4)) * min(power, 1e6) + rng.gumbel(size=len(r))
                np.add.at(hits, r[np.argsort(-s)[:24]], 1)
            w = hits / hits.mean()
            print(f"  pool {pool}, power {power:3}:  {(w * error).mean() / error.mean():.2f}  {(w * learned).mean() / learned.mean():.2f}   " + "  ".join(f"{w[g].mean():.2f}" for g in groups))


if __name__ == "__main__":
    main()
