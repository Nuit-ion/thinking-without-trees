"""Do the graphics cards' copies of a planner stay the same while it learns? (docs/IMAGINATION.md, step 6)

    python scripts/check_copies.py --precision mixed_float16

The same moves are learned from twice: with every card doing all of each step on its own, as until 2026-12-22, and with the cards
sharing each step. Prints how far the copies are apart, and for how many moves the two copies would no longer agree. The rewards are
random numbers: this teaches nothing useful. Needs at least two devices.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ["KERAS_BACKEND"] = "jax"
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
sys.path[:0] = [str(Path(__file__).resolve().parent.parent), str(Path(__file__).resolve().parent)]

import numpy as np  # noqa: E402

from chessr import paths  # noqa: E402


def main():
    from chessr.planlearn import PlanLearner
    from test_fair import load
    ap = argparse.ArgumentParser()
    ap.add_argument("--planner", default=str(paths.RUNS / "plan_wins/A.npz"))
    ap.add_argument("--rules", default=str(paths.RUNS / "fair_rules/rules.npz"))
    ap.add_argument("--precision", default="float32")
    ap.add_argument("--n", type=int, default=1984, help="positions")
    ap.add_argument("--dream", type=int, default=128, help="positions dreamt about at once")
    ap.add_argument("--batch", type=int, default=32, help="windows of 8 moves in a learning step")
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--every", type=int, default=50, help="steps between two looks, with new rewards each time")
    ap.add_argument("--out", default=str(paths.RUNS / "fair_copies"))
    a = ap.parse_args()
    _, _, _, *rows = load(str(paths.EVAL / "longer"), a.n)
    n, report, s = a.n // 8 * 8, {}, None
    for how in ("alone", "shared"):
        L = PlanLearner(paths.RUNS / "rl_long/last.keras", paths.RUNS / "imagine_gpu/winner", {"A": (0, False, a.planner)}, a.precision, 0.15, 3e-5,
                        valuer=str(paths.DATA / "judge_l4/judge/judge.npz"), replies=3, answers=3, rules=a.rules, share=how == "shared")
        jax = L._jax
        jnp, rng = jax.numpy, np.random.default_rng(0)
        assert L.m.n_dev > 1, "one device has one copy"
        if s is None:                                                 # what the planner reads: the same for both
            parts, t1 = [], time.time()
            for i in range(0, n, a.dream):
                j = np.resize(np.arange(i, min(i + a.dream, n)), a.dream)
                read = L.act(*(np.asarray(x)[j] for x in rows), np.zeros((a.dream, 0, 256), np.float32), np.zeros(a.dream, np.int32))[-1]
                parts.append({k: v[:min(a.dream, n - i)] for k, v in read.items()})
            s = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
            print(f"{L.m.n_dev} devices, {n:,} positions dreamt about in {time.time() - t1:.0f}s", flush=True)
        policy = jax.jit(lambda p, x: L.think("A", p, x, jnp.zeros((len(x["ok"]), 0, 256)))[0])

        def of_copy(c):
            """Every candidate's log probability by one device's copy, all computed on the first device."""
            p = [jnp.asarray(np.asarray(w.addressable_shards[c].data)) for w in L.params["A"]]
            res = [np.asarray(policy(p, {k: jnp.asarray(np.resize(v[i:i + 64], (64, *v.shape[1:]))).astype(jnp.float32 if v.dtype == np.float16 else v.dtype)
                                         for k, v in s.items()}))[:min(64, n - i)] for i in range(0, n, 64)]
            return np.concatenate(res)
        report[how] = []
        for k in range(0, a.steps, a.every):
            lp = of_copy(0)
            slot = np.array([rng.choice(4, p=np.exp(q) / np.exp(q).sum()) for q in lp])
            w = {**s, "act": slot.astype(np.int32), "lp": lp[np.arange(n), slot], "v": np.full(n, 0.5, np.float32), "real": np.ones(n, bool),
                 "adv": np.repeat(rng.normal(size=n // 8), 8).astype(np.float32), "ret": np.repeat(rng.integers(0, 2, n // 8), 8).astype(np.float32)}
            w = {x: v.reshape(n // 8, 8, *v.shape[1:]) for x, v in w.items()} | {"notes": np.zeros((n // 8, 0, 256), np.float16)}
            t1, done, kl = time.time(), 0, 0.0
            while done < a.every:
                log = L.update("A", w, min(a.batch, n // 8), 1, rng, max_kl=1e9)
                done, kl = done + log["updates"], log["kl"]
            took, one, other = (time.time() - t1) / done, of_copy(0), of_copy(1)
            ok = s["ok"]
            d = np.where(ok, np.where(ok, other, 0) - np.where(ok, one, 0), 0)
            p = np.where(ok, np.exp(one), 0)
            row = {"steps": k + done, "apart": log["apart"], "kl_between": float((p * -d).sum(-1).mean()), "changed": float((p * (np.abs(np.exp(d) - 1) > 0.2)).sum(-1).mean()),
                   "seconds_a_step": took, "kl": kl}
            report[how].append(row)
            print(f"{how:6s} after {row['steps']:4d} steps: weights apart by {row['apart']:.2e}, kl between the copies {row['kl_between']:.6f}, "
                  f"{row['changed']:.2%} of the moves would be played with another probability; {took:.2f}s a step", flush=True)
        del L
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "report.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
