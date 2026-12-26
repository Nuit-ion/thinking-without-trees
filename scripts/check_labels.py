"""How long should Stockfish look at the new boards of step 8? (docs/IMAGINATION.md)

Fewer nodes give more boards with values that are a little less right. Takes positions of step 7's practice (moves that tempted the network, valued with 20,000 nodes) and
values them again in several ways: how many boards a second, and how wrong about the differences between the moves of one position, against a long look.

    python scripts/check_labels.py --practice data/kaggle --workers 4
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

import make_practice  # noqa: E402
from chessr.baselearn import GROUPS  # noqa: E402


def apart(v, ref):
    """How far the values are apart once what the boards of a group share is taken out, and the factor between the differences."""
    a, b = [], []
    for i, j in GROUPS:
        x, y = v[:, i:j], ref[:, i:j]
        ok = np.isfinite(x) & np.isfinite(y)
        some = ok.sum(1) > 1
        x, y, ok = x[some], y[some], ok[some]
        for d, z in ((a, x), (b, y)):
            d.append((z - np.where(ok, z, 0).sum(1, keepdims=True) / ok.sum(1, keepdims=True))[ok])
    a, b = np.concatenate(a), np.concatenate(b)
    return float(np.sqrt(np.mean((a - b) ** 2))), float((a * b).sum() / (b * b).sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--practice", default="data/kaggle", help="where step 7's valued_*.npz are, any depth below")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--n", type=int, default=480, help="positions for each way")
    ap.add_argument("--n-long", type=int, default=160, help="of these, positions that get the long look")
    ap.add_argument("--long", type=int, default=200_000)
    a = ap.parse_args()
    f = make_practice.below(a.practice, "valued_*.npz")[0]
    with np.load(f) as z:
        some = np.isfinite(z["value"][:, 1:5]).all(1)
        d = {k: z[k][some][:a.n] for k in ("tokens", "moves", "value")}
    print(f"{f}: {len(d['tokens'])} positions, {np.isfinite(d['value']).sum():,} boards; {a.workers} workers", flush=True)

    def values(nodes, hash_mb, later, n):
        jobs = [(np.arange(i, min(i + 4, n)), d["tokens"][i:min(i + 4, n)], d["moves"][i:min(i + 4, n)]) for i in range(0, n, 4)]
        out = np.full((n, make_practice.BOARDS), np.nan, np.float32)
        with mp.get_context("spawn").Pool(a.workers, make_practice._start, (nodes, hash_mb, later)) as pool:
            pool.map(make_practice._value, jobs[:a.workers])                         # everything is running before the clock starts
            t = time.time()
            for i, (v, over, _, _) in pool.imap_unordered(make_practice._value, jobs):
                out[i] = np.where(over, np.nan, v)
            return out, time.time() - t
    ref, s = values(a.long, 16, False, a.n_long)
    print(f"the long look, {a.long:,} nodes: {np.isfinite(ref).sum() / s:.0f} boards a second", flush=True)
    print("  nodes  hash  later boards  boards/s  ms each  apart from the long look  factor  apart from step 7's values")
    for nodes, hash_mb, later in ((20000, 4, True), (20000, 4, False), (10000, 4, False), (5000, 4, False), (5000, 1, False), (2500, 1, False), (1, 1, False)):
        v, s = values(nodes, hash_mb, later, a.n)
        n = np.isfinite(v).sum()
        e, k = apart(v[:a.n_long], ref)
        print(f"{nodes:7,}  {hash_mb:4d}  {str(later):12s}  {n / s:8.0f}  {1000 * s * a.workers / n:7.1f}  {e:24.4f}  {k:6.2f}  {apart(v, d['value'])[0]:26.4f}", flush=True)


if __name__ == "__main__":
    main()
