"""Step 7: the base practises on the moves that tempt it, with and without the jump (docs/IMAGINATION.md).

    python scripts/train_base.py --practice data/practice --precision mixed_float16 --minutes 150

Every version starts as today's base and gets the same number of steps, the slowest first, and the same boards in the same order (scripts/make_practice.py: eleven per position, valued by
Stockfish; every other time with left and right swapped where nobody may castle). They differ only in whether the jump is one of their
lessons, and how much it counts. Some openings are held out: how well a version does there is measured every few minutes, and the
weights that are least wrong about the differences between the candidates are kept.
Writes data/runs/<run>/: <version>.keras (the whole network), <version>.npz (its judge), <version>_jump.npz, lesson.json.
"""
from __future__ import annotations

import argparse
import json
import os
import queue
import sys
import threading
import time
from pathlib import Path

os.environ["KERAS_BACKEND"] = "jax"
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

from chessr import paths  # noqa: E402
from chessr.baselearn import AHEAD, BOARDS, GROUPS  # noqa: E402

ROWS = ("tokens", "moves", "value", "over", "line", "ahead")


def load(folder) -> dict:
    """Everything that was valued, wherever below this folder (several: a,b); a position valued twice counts once, one without candidates
    not at all."""
    from make_practice import below
    parts = []
    for f in [f for x in str(folder).split(",") for f in below(x, "valued_*.npz")]:
        with np.load(f) as z:
            parts.append({k: z[k] for k in z.files})
    if not parts:
        sys.exit(f"no valued boards in {folder}")
    d = {}
    for k in list(parts[0]):
        d[k] = np.concatenate([p.pop(k) for p in parts])
    once = np.unique(d["index"], return_index=True)[1]
    once = once[np.isfinite(d["value"][once, 1:5]).any(1)]
    return {k: v[once] for k, v in d.items()}


def report(d: dict, got: dict) -> dict:
    """How well the network does on these positions. The dream sees the end of a game by itself: there the rules decide."""
    v, ok = d["value"].astype(np.float64), np.isfinite(d["value"]) & ~d["over"]
    win, res = got["win"].astype(np.float64), {}
    res["error"] = float(np.sqrt(np.mean((win - v)[ok] ** 2)))
    e = np.where(ok, win - np.where(ok, v, 0), 0.0)
    for name, (i, j) in zip(("candidates", "replies", "answers"), GROUPS):
        w = ok[:, i:j]
        n = w.sum(1, keepdims=True)
        x = e[:, i:j] - e[:, i:j].sum(1, keepdims=True) / np.maximum(n, 1)
        res[f"between {name}"] = float(np.sqrt(np.mean(x[w & (n > 1)] ** 2)))
    there = np.isfinite(v[:, 1:5])
    worth = np.where(there, 1 - v[:, 1:5], -9.0)
    mine = np.where(there, 1 - np.where(d["over"][:, 1:5], v[:, 1:5], win[:, 1:5]), -9.0)
    some = there.sum(1) > 1
    lost = worth.max(1) - worth[np.arange(len(worth)), mine.argmax(1)]
    res["gives away"] = float(100 * lost[some].mean())                                      # the candidate it likes best after one look at each
    r = got["rank"]
    for name, x, k in (("best move among 4", r[:, :1], 4), ("best reply among 3", r[:, 1:5], 3), ("best answer among 3", r[:, 5:8], 3), ("same move", r, 1)):
        res[name] = float(100 * (x[x >= 0] < k).mean())
    if "state" in got:
        for i, k in enumerate(AHEAD):
            w = got["state"][..., i] >= 0
            res[f"jump {k}"] = [float(got[c][..., i][w].mean()) for c in ("state", "off", "read", "still", "moved")]
    return res


def told(r: dict) -> str:
    s = (f"error {r['error']:.4f}, between candidates {r['between candidates']:.4f}, replies {r['between replies']:.4f}, answers {r['between answers']:.4f}; "
         f"one look gives away {r['gives away']:.2f}; Stockfish's move among its first 4: {r['best move among 4']:.1f}%, reply among 3: "
         f"{r['best reply among 3']:.1f}%, answer among 3: {r['best answer among 3']:.1f}%, same move {r['same move']:.1f}%")
    return s + "".join(f"; {k} ahead: state {x[0]:.3f}, {x[1]:.2f} squares wrong, {x[2]:.2f} read from the state (if nothing changed: {x[3]:.3f}, {x[4]:.2f})"
                       for k in AHEAD if (x := r.get(f"jump {k}")))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--practice", default=str(paths.DATA / "practice"), help="where the valued_*.npz are, any depth below")
    ap.add_argument("--run", default="practised")
    ap.add_argument("--base", default=str(paths.RUNS / "rl_long/last.keras"))
    ap.add_argument("--imagination", default=str(paths.RUNS / "imagine_gpu/winner"))
    ap.add_argument("--rules", default=str(paths.RUNS / "fair_rules/rules.npz"))
    ap.add_argument("--judge", default=str(paths.DATA / "judge_l4/judge/judge.npz"), help="step 4's judge, for comparison")
    ap.add_argument("--precision", default="float32")
    ap.add_argument("--versions", default="jump=1,plain=0", help="name=how much the jump counts")
    ap.add_argument("--between", type=float, default=60.0)
    ap.add_argument("--policy", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=300)
    ap.add_argument("--batch", type=int, default=192, help="positions per step, eleven boards each")
    ap.add_argument("--passes", type=float, default=3)
    ap.add_argument("--minutes", type=float, default=150, help="at most, for each version; the learning rate falls to zero by then")
    ap.add_argument("--checks", type=int, default=12, help="on the held-out positions, spread over the lesson")
    ap.add_argument("--n-valid", type=int, default=12288)
    a = ap.parse_args()
    import jax

    from chessr.baselearn import BaseLearner
    from make_practice import held_out
    out, t0 = paths.RUNS / a.run, time.time()
    out.mkdir(parents=True, exist_ok=True)
    d = load(a.practice)
    away = held_out(d["opening"])
    train, valid = np.flatnonzero(~away), np.flatnonzero(away & d["own"])
    if len(valid) < 64:                                           # a tiny trial
        train, valid = np.arange(len(away))[64:], np.arange(64)
    valid = np.random.default_rng(3).permutation(valid)[:a.n_valid]
    size = min(a.batch * 2, 512, len(valid) // 8 * 8)
    valid = valid[:len(valid) // size * size]
    check = {k: d[k][valid] for k in ROWS}
    n_boards = int((np.isfinite(d["value"][train]) & ~d["over"][train]).sum())
    steps = max(1, int(a.passes * len(train) / a.batch))
    print(f"{jax.devices()}\n{len(train):,} positions with {n_boards:,} valued boards to learn from, {len(valid):,} positions of held-out openings; "
          f"{steps:,} steps of {a.batch * BOARDS:,} boards; {time.time() - t0:.0f}s to load", flush=True)
    history = {}

    def grades(L, weights=None):
        parts = [L.grade({**{k: v[i:i + size] for k, v in check.items()}, "flip": np.zeros(size, bool)}, weights) for i in range(0, len(valid), size)]
        return report(check, {k: np.concatenate([p[k] for p in parts]) for k in parts[0]})

    for name, jump in ((x.split("=")[0], float(x.split("=")[1])) for x in a.versions.split(",")):
        L = BaseLearner(a.base, a.imagination, a.rules, a.precision, between=a.between, policy=a.policy, jump=jump)
        t = time.time()
        if not history:
            z = np.load(a.judge)
            history["step 4's judge"] = grades(L, [z[f"a{i}"] for i in range(len(z.files))])
            print("step 4's judge:", told(history["step 4's judge"]), flush=True)
        log = [{"step": 0, **grades(L)}]
        print(f"== {name} ({jump} for the jump), at the start ({time.time() - t:.0f}s to prepare): {told(log[0])}", flush=True)
        rng, ready, over = np.random.default_rng(1), queue.Queue(6), threading.Event()

        def feed():                                               # the same boards in the same order for every version
            try:
                left, castled = np.zeros(0, np.int64), d["tokens"][:, 64] > 0
                while not over.is_set():
                    if len(left) < a.batch:
                        left = np.concatenate([left, rng.permutation(train)])
                    i, left = np.sort(left[:a.batch]), left[a.batch:]
                    b = {**{k: d[k][i] for k in ROWS}, "flip": (rng.random(a.batch) < 0.5) & ~castled[i]}
                    ready.put(jax.device_put(b, L.m.spread) if L.m.n_dev > 1 else b)
            except Exception as e:                                # shown by the training loop
                ready.put(e)
        threading.Thread(target=feed, daemon=True).start()
        t = said = time.time()
        recent, i, checks, best = [], 0, 1, None
        while True:
            b = ready.get()
            if isinstance(b, Exception):
                raise b
            i += 1
            done = min(1.0, max(i / steps, (time.time() - t) / (60 * a.minutes)))
            recent.append(L.update(b, a.lr * min(1.0, i / a.warmup) * 0.5 * (1 + np.cos(np.pi * done))))
            if len(recent) % 50 == 0:
                jax.block_until_ready(recent[-1])
            if time.time() - said > 120 or done >= 1 or done >= checks / a.checks:
                m = {k: float(np.mean([x[k] for x in jax.device_get(recent)])) for k in recent[0]}
                s = i * a.batch * BOARDS / (time.time() - t)
                print(f"  {(time.time() - t) / 60:.1f} min, step {i:,} ({i * a.batch / len(train):.2f} passes, {s:,.0f} boards a second): " +
                      ", ".join(f"{k} {v:.4f}" for k, v in m.items()), flush=True)
                if not np.isfinite(m["value"]):
                    sys.exit("the lesson is not a number any more")
                recent, said = [], time.time()
                if done >= checks / a.checks or done >= 1:
                    checks = int(done * a.checks) + 1
                    r = {"step": i, "minutes": round((time.time() - t) / 60, 1), "passes": i * a.batch / len(train), "lesson": m, "apart": L.apart(), **grades(L)}
                    L.make_equal()
                    better = best is None or r["between candidates"] < best["between candidates"]
                    log.append(r)
                    print(f"{name}, held out: {told(r)}{'  kept' if better else ''}" +
                          (f"  COPIES APART {r['apart']:.1e}" if r["apart"] > 1e-5 else ""), flush=True)
                    if better:
                        best = r
                        L.save(out, name)
            if done >= 1:
                break
        over.set()
        while not ready.empty():
            ready.get()
        if i < steps:                                             # out of time: the next version gets as many steps, not more
            print(f"{name}: {i:,} of {steps:,} steps in {a.minutes:g} minutes", flush=True)
        steps = min(steps, i)
        history[name] = {"jump": jump, "best": best, "log": log}
        (out / "lesson.json").write_text(json.dumps({"settings": vars(a), "positions": len(train), "boards": n_boards, "held out": len(valid), **history}, indent=1))
        print(f"{name}: kept step {best['step']:,}", flush=True)
        del L


if __name__ == "__main__":
    main()
