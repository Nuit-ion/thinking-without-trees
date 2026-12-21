"""Where do the dream loops lose? (docs/IMAGINATION.md, step 5, after mark 2.)

On the 2,000 fresh positions of step 3d, each player picks one of the 4 candidate moves, best choice always; Stockfish
valued all 4, so what each choice gives away is known. Players: planner A, and the looped planner (step 5) at 0, 2, 4
and 8 loops with the outcome of a continued line taken two ways: "min" (the worst reply, as trained and played) and
"likely" (the replies weighted by the dream's chance of each).

    python scripts/test_loops.py --looped data/runs/plan_loops/L.npz
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ["KERAS_BACKEND"] = "jax"
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

from chessr import encoding as enc, paths  # noqa: E402


def main():
    from chessr.dreamlearn import N_TWICE
    from chessr.judgelearn import legal_ids, tokens_of
    from chessr.looplearn import LoopLearner
    from train_judge import board
    ap = argparse.ArgumentParser()
    ap.add_argument("--looped", default=str(paths.RUNS / "plan_loops/L.npz"))
    ap.add_argument("--planner", default=str(paths.RUNS / "plan_wins/A.npz"))
    ap.add_argument("--check", default=str(paths.EVAL / "longer"))
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--ks", default="0,2,4,8")
    ap.add_argument("--precision", default="float32")
    ap.add_argument("--out", default=str(paths.EVAL / "loops_test.json"))
    a = ap.parse_args()
    base, imag = paths.RUNS / "rl_long/last.keras", paths.RUNS / "imagine_gpu/winner"
    T = json.loads((Path(a.check) / "positions.json").read_text())["fresh"][:a.n]
    lab = json.loads((Path(a.check) / "labels.json").read_text())[:a.n]
    sf = np.full((len(T), 4), np.nan)
    for i, r in enumerate(lab):
        sf[i, :len(r)] = r
    bs = [board(x["fen"], x["moves"]) for x in T]
    tk, lg = tokens_of(bs), legal_ids(bs)
    n, B = len(bs), 64
    pad = -n % B
    tk, lg = np.concatenate([tk, np.repeat(tk[-1:], pad, 0)]), np.concatenate([lg, np.repeat(lg[-1:], pad, 0)])
    tw = np.zeros((B, N_TWICE, 2), np.uint32)
    col = [{u: j for j, u in enumerate(x["candidates"])} for x in T]

    def given_away(moves):
        v = np.array([np.nan if (j := col[i].get(enc.index_to_move(int(m), bs[i].turn).uci())) is None else sf[i, j]
                      for i, m in enumerate(moves[:n])])
        return np.nanmax(sf, 1) - v

    res = {}
    ks = [int(k) for k in a.ks.split(",")]
    for rule in ("min", "likely"):
        Lr = LoopLearner(base, imag, {"A": a.planner, "L": a.looped}, a.precision, K=8, rule=rule)
        players = ([("A", 0, "planner A")] if rule == "min" else []) + [("L", k, f"looped {k} {rule}") for k in ks
                                                                          if rule == "min" or k > 0]
        for arm, k, name in players:
            mv = np.concatenate([Lr.act(arm, k, tk[i:i + B], lg[i:i + B], tw, greedy=True)[0] for i in range(0, len(tk), B)])
            res[name] = given_away(mv)
            print(f"{name}: gives away {np.nanmean(res[name]) * 100:.2f} per 100 moves", flush=True)
        del Lr
    ok = np.all([np.isfinite(v) for v in res.values()], 0)
    print(f"{ok.sum()} of {n} positions: every player chose among the 4 moves Stockfish valued", flush=True)
    rng = np.random.default_rng(0)
    boot = rng.integers(0, ok.sum(), (10000, ok.sum()))

    def diff(x, y):
        """How much more x gives away than y, per 100 moves, with a 95% interval."""
        d = (res[x][ok] - res[y][ok]) * 100
        return [round(float(d.mean()), 3), *[round(float(v), 3) for v in np.percentile(d[boot].mean(1), [2.5, 97.5])]]
    report = {"positions": int(ok.sum()), "given_away": {k: round(float(v[ok].mean() * 100), 3) for k, v in res.items()},
              "vs": {}}
    pairs = [("looped 0 min", "planner A"), *[(f"looped {k} min", "looped 0 min") for k in ks if k],
             *[(f"looped {k} likely", f"looped {k} min") for k in ks if k], *[(f"looped {k} likely", "looped 0 min") for k in ks if k],
             ("looped 8 min", "looped 2 min"), ("looped 8 likely", "looped 2 likely")]
    for x, y in pairs:
        if x in res and y in res:
            report["vs"][f"{x} - {y}"] = diff(x, y)
            print(f"{x} minus {y}: {report['vs'][f'{x} - {y}']}", flush=True)
    Path(a.out).write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
