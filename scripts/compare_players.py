"""Step 6, a second look after mark 2 was missed by a hair (docs/IMAGINATION.md): the same players on more positions.

    python scripts/compare_players.py --new data/runs/fair/lesson.npz --rules data/runs/fair_rules/rules.npz --precision mixed_float16

Two sets: the 15,872 held-out positions of step 3b (own games, windows of 8 moves; Stockfish's five best moves), which did not
show the flaw that step 6b repaired, and the 2,000 positions of the marks. Everything happens in the players' own pictures.
Writes compare.json.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ["KERAS_BACKEND"] = "jax"
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
sys.path[:0] = [str(Path(__file__).resolve().parent.parent), str(Path(__file__).resolve().parent)]

import numpy as np  # noqa: E402

from chessr import encoding as enc, paths  # noqa: E402

BEST, NEW, LOOK = "today's best", "new planner", " + closer look"
PAIRS = [(BEST, NEW + LOOK), (BEST, NEW), (NEW, NEW + LOOK), ("planner A on the fair dream" + LOOK, NEW + LOOK), ("rule" + LOOK, NEW + LOOK),
         (BEST, "planner A on the fair dream" + LOOK)]


def main():
    from test_fair import FAIR, TODAY, Dream, load, played
    from train_fair import worth
    ap = argparse.ArgumentParser()
    ap.add_argument("--new", required=True, help="the planner after its lesson")
    ap.add_argument("--rules", required=True, help="step 6b's closer look")
    ap.add_argument("--base", default=str(paths.RUNS / "rl_long/last.keras"))
    ap.add_argument("--imagination", default=str(paths.RUNS / "imagine_gpu/winner"))
    ap.add_argument("--planner", default=str(paths.RUNS / "plan_wins/A.npz"))
    ap.add_argument("--judge", default=str(paths.DATA / "judge_l4/judge/judge.npz"))
    ap.add_argument("--check", default=str(paths.EVAL / "longer"))
    ap.add_argument("--windows", default=str(paths.DATA / "plan/test.npz"))
    ap.add_argument("--precision", default="float32")
    ap.add_argument("--n", type=int, default=10 ** 9, help="positions of each set (for a trial)")
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--out", default=str(paths.RUNS / "fair_compare"))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    z = np.load(a.windows)
    W = {k: z[k].reshape(-1, *z[k].shape[2:])[:a.n] for k in ("tokens", "legal", "twice", "best", "worth")}
    T, bs, sf, *fresh = load(a.check, min(a.n, 2000))
    n, rows = len(W["worth"]), [np.concatenate([np.asarray(W[k]), np.asarray(x).astype(W[k].dtype)]) for k, x in zip(("tokens", "legal", "twice"), fresh)]
    for k, x in zip(("tokens", "legal", "twice"), fresh):
        assert (np.asarray(x).astype(W[k].dtype) == x).all(), k                              # nothing lost by putting them together
    col = [{u: j for j, u in enumerate(x["candidates"])} for x in T]
    print(f"{n:,} held-out positions of step 3b and the {len(T):,} of the marks", flush=True)
    away = {}
    for shape, rules, new_judge, players in ((TODAY, None, False, {BEST: a.planner}), (FAIR, None, True, {"rule": None, NEW: a.new}),
                                             (FAIR, a.rules, True, {"rule" + LOOK: None, "planner A on the fair dream" + LOOK: a.planner, NEW + LOOK: a.new})):
        dream = Dream(a.base, a.imagination, shape, a.judge, a.precision, rules)
        moves, s = played(dream.look(players, new_judge), rows, a.batch)
        for name, mv in moves.items():
            top = W["worth"][:, 0]
            first = 100 * (top - np.minimum(worth(mv[:n, None].astype(np.int32), W["best"].astype(np.int32), W["worth"])[:, 0], top))
            j = [col[i].get(enc.index_to_move(int(m), bs[i].turn).uci()) for i, m in enumerate(mv[n:])]
            second = 100 * (np.nanmax(sf, 1) - np.array([np.nan if k is None else sf[i, k] for i, k in enumerate(j)]))
            away[name] = first, second
            print(f"  {name}: gives away {first.mean():.3f} per 100 moves on step 3b's positions, {np.nanmean(second):.3f} on the 2,000  ({s:.0f}s)", flush=True)
        del dream
    rng, report = np.random.default_rng(0), {"gives_away": {k: [float(x.mean()), float(np.nanmean(y))] for k, (x, y) in away.items()}, "less": {}}
    group = np.arange(n) // 8                                                                # a window is 8 moves of one game
    size, boot = np.bincount(group), rng.integers(0, group[-1] + 1, (4000, group[-1] + 1))
    for x, y in PAIRS:
        d = np.bincount(group, away[x][0] - away[y][0])
        e = away[x][1] - away[y][1]
        e = e[np.isfinite(e)]
        r = [float(d.sum() / n), *np.percentile(d[boot].sum(1) / size[boot].sum(1), [2.5, 97.5]).tolist()]
        q = [float(e.mean()), *np.percentile(e[rng.integers(0, len(e), (4000, len(e)))].mean(1), [2.5, 97.5]).tolist()]
        report["less"][f"{y} than {x}"] = {"step 3b": r, "the 2,000": q}
        print(f"{y} gives away less than {x} by {r[0]:+.3f} [{r[1]:+.3f}, {r[2]:+.3f}] on step 3b's positions, {q[0]:+.3f} [{q[1]:+.3f}, {q[2]:+.3f}] on the 2,000",
              flush=True)
    (out / "compare.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
