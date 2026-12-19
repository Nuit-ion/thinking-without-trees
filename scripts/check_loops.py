"""Checks for the dream loops (chessr/looplearn.py), on a few fresh positions of step 3d:

1. with 0 loops and a fresh loop module it chooses exactly as planner A (chessr/planlearn.py);
2. learning recomputes the probability of what it chose in play (all loops and the move);
3. how often the choice changes with 2, 4 and 8 loops; one learning step runs.

    python scripts/check_loops.py --n 32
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

from chessr import paths  # noqa: E402


def main():
    from chessr.dreamlearn import N_TWICE
    from chessr.judgelearn import legal_ids, tokens_of
    from chessr.looplearn import LoopLearner
    from chessr.planlearn import PlanLearner
    from train_judge import board
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=32)
    ap.add_argument("--planner", default=str(paths.RUNS / "plan_wins/A.npz"))
    ap.add_argument("--check", default=str(paths.EVAL / "longer"))
    ap.add_argument("--precision", default="float32")
    a = ap.parse_args()
    base, imag = paths.RUNS / "rl_long/last.keras", paths.RUNS / "imagine_gpu/winner"
    T = json.loads((Path(a.check) / "positions.json").read_text())["fresh"][:a.n]
    bs = [board(x["fen"], x["moves"]) for x in T]
    tk, lg = tokens_of(bs), legal_ids(bs)
    tw = np.zeros((len(bs), N_TWICE, 2), np.uint32)
    P = PlanLearner(base, imag, {"A": (0, False, a.planner)}, a.precision)
    pm, _, plp = P.act(tk, lg, tw, np.zeros((len(bs), 0, 256), np.float32), np.zeros(len(bs), np.int32), greedy=True)[:3]
    Lr = LoopLearner(base, imag, {"A": a.planner}, a.precision, K=8)
    m0, _, lp0 = Lr.act("A", 0, tk, lg, tw, greedy=True)[:3]
    same = float(np.mean(m0 == pm))
    print(f"1. 0 loops: same move as planner A in {same:.0%} of {len(bs)}; largest difference in log probability "
          f"{np.abs(lp0 - plp).max():.2e}", flush=True)
    ok = same == 1.0
    for k in (2, 8):
        move, slot, lp, v, ent, after, rec = Lr.act("A", k, tk, lg, tw)
        b = {**rec, "act": slot}
        again, _ = Lr._jax.device_get(Lr._joint("A", Lr.params["A"], b))
        diff = float(np.abs(again - lp).max())
        print(f"2. {k} loops, drawn choices: learning recomputes their log probability to within {diff:.2e} "
              f"(loops run per position: {rec['done'].sum(1).mean():.2f} of {k})", flush=True)
        ok &= diff < 2e-2
    for k in (2, 4, 8):
        mk = Lr.act("A", k, tk, lg, tw, greedy=True)[0]
        print(f"3. {k} loops: move differs from 0 loops in {np.mean(mk != m0):.0%}", flush=True)
    W, Tw = len(bs) // 8, 8
    s = {key: x[:W * Tw].reshape(W, Tw, *x.shape[1:]) for key, x in {**rec, "act": slot, "lp": lp, "v": v}.items()}
    rng = np.random.default_rng(0)
    s.update(real=np.ones((W, Tw), bool), adv=rng.normal(size=(W, Tw)).astype(np.float32), ret=rng.random((W, Tw)).astype(np.float32))
    up = Lr.update("A", s, W, 1, rng)
    print(f"3. one learning step: {up['updates']} updates, kl {up['kl']:.4f}, grad {up['grad']:.3f}", flush=True)
    print("CHECKS", "PASSED" if ok else "FAILED", flush=True)


if __name__ == "__main__":
    main()
