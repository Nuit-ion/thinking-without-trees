"""Did one version gain more from training than another? Paired, opening by opening.

    python scripts/arena_gains.py twin=fullloop_50k/control,rl_twin_50k/rl_twin loops=fullloop_50k/k8,rl_loops_50k/rl_loops

Each argument is name=before,after (files under data/matches). Prints every version's Elo against each
Stockfish setting, each one's gain, and the gain of the second minus the gain of the first, with 95%
bootstrap intervals that resample whole openings for all four files at once.
"""
from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from chessr import paths  # noqa: E402


def elo(s):
    return 400 * np.log10(s / (1 - s))


def table(name: str) -> dict:
    """(opening, position, Stockfish nodes) -> score averaged over both colours."""
    t = {}
    with gzip.open(paths.MATCHES / f"{name}.jsonl.gz", "rt") as f:
        for line in f:
            g = json.loads(line)
            t.setdefault((g["opening"], g["fen"], g["nodes"]), []).append(g["score"])
    return {k: np.mean(v) for k, v in t.items() if len(v) == 2}


def main(args, boot=2000):
    names, files = [], []
    for a in args:
        name, pair = a.split("=")
        for when, f in zip(("before", "after"), pair.split(",")):
            names.append(f"{name} {when}")
            files.append(table(f))
    nodes = sorted({k[2] for k in files[0]})
    ops = sorted({k[:2] for k in files[0]})
    ops = [o for o in ops if all((*o, n) in f for f in files for n in nodes)]
    x = np.array([[[f[(*o, n)] for n in nodes] for f in files] for o in ops])     # openings, versions, rungs
    rng = np.random.default_rng(0)
    bs = np.array([elo(x[rng.integers(0, len(x), len(x))].mean(0)) for _ in range(boot)])
    pt = elo(x.mean(0))
    print(f"{len(ops):,} openings shared, {2 * len(ops) * len(nodes):,} games per version")

    def show(label, point, sample):
        cells = [(f"n{n}", point[i], sample[:, i]) for i, n in enumerate(nodes)] + [("mean", point.mean(), sample.mean(1))]
        print(f"{label:28s}" + "   ".join(
            f"{c} {p:+6.1f} [{np.percentile(s, 2.5):+.1f}, {np.percentile(s, 97.5):+.1f}]" for c, p, s in cells))
    for i, n in enumerate(names):
        show(n, pt[i], bs[:, i])
    gains = [(pt[i + 1] - pt[i], bs[:, i + 1] - bs[:, i]) for i in range(0, len(names), 2)]
    for a, g in zip(args, gains):
        show("gain: " + a.split("=")[0], *g)
    if len(gains) == 2:
        show("second gain minus first", gains[1][0] - gains[0][0], gains[1][1] - gains[0][1])
        show("second minus first, after", pt[3] - pt[1], bs[:, 3] - bs[:, 1])


if __name__ == "__main__":
    main(sys.argv[1:])
