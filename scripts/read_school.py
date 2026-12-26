"""Step 8: what the school brought, from its files, without running a network (docs/IMAGINATION.md).

    python scripts/read_school.py data/kaggle/school_lesson/data/runs/school [--glances .../glances.npz]

The lesson: how wrong the network was on the held-out positions, check by check. Glances (scripts/test_school.py): one look at the board after each of step 3d's candidates,
the network of step 7, the new ones and DeepMind's of the same size on the same moves; what is right or wrong about all moves of a position is taken out.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402


def lesson(folder):
    d = json.loads((Path(folder) / "lesson.json").read_text())
    print(f"{Path(folder).name}: {d['boards a step']:,} boards a step, kept: after {d['best'].get('boards', d['best']['step'] * d['boards a step']) / 1e6:,.1f} million boards")
    print("    minutes  million boards   error  candidates  replies  answers  gives away  move among first 4  same move")
    for r in d["log"]:
        print(f"    {r['minutes']:7.0f}  {r.get('boards', r['step'] * d['boards a step']) / 1e6:14.1f}  {r['error']:.4f}      {r['between candidates']:.4f}   {r['between replies']:.4f}   {r['between answers']:.4f}"
              f"  {r['gives away']:10.2f}  {r['best move among 4']:17.1f}%  {r['same move']:8.1f}%")
    print("    shown, millions:", {k: round(v / 1e6, 2) for k, v in d["shown"].items()}, "there:", {k: round(v / 1e6, 2) for k, v in d["there"].items()})


def glances(path):
    from review_numbers import LONGER, Test, ci
    sf = np.array([r + [np.nan] * (4 - len(r)) for r in json.loads((LONGER / "labels.json").read_text())], np.float64)
    with np.load(path) as z:
        J = {("step 7" if k == "today" else k): np.where(z["moves"] >= 0, z[k], np.nan).astype(np.float64) for k in z.files if k != "moves"}
    J["DeepMind's"] = np.load(LONGER / "dm9m.npy")
    common = np.isfinite(sf) & np.all([np.isfinite(v) for v in J.values()], 0)
    T, R = Test(np.where(common, sf, np.nan)), {}
    print(f"one look after each move, {common.sum():,} moves of {len(sf):,} positions")
    for k, v in J.items():
        c = T.scale(np.where(common, v, np.nan))
        R[k] = (*T.between(c), T.gives_away(c))
        print(f"    {k:18s} error between moves {R[k][0]:.4f} {ci(R[k][1], '.4f')}, gives away {100 * R[k][2].mean():.2f}")
    for a, b in [("step 7", k) for k in J if k != "step 7"] + [("DeepMind's", k) for k in J if k not in ("step 7", "DeepMind's")]:
        (e, q, y), (f, r, z) = R[a], R[b]
        print(f"    {a} -> {b}: error smaller by {(e - f) / e:.1%} {ci(100 * (q - r) / q, '.1f')}, gives away less by {100 * (y - z).mean():.2f} {ci(100 * (y - z)[T.boot].mean(1))}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", nargs="+")
    ap.add_argument("--glances")
    a = ap.parse_args()
    for f in a.folder:
        lesson(f)
    if a.glances:
        glances(a.glances)
