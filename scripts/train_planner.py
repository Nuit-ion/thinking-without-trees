"""Three planners, trained side by side on the same dreams (docs/IMAGINATION.md, step 3b).

    python scripts/train_planner.py --data data/plan --run planner --precision mixed_bfloat16 --minutes 110

none: no scratchpad; wiped: a scratchpad for one move; kept: the scratchpad goes along to the next move. Each batch is
`--batch` windows of 8 moves; the dream is made once and all three learn from it. Lesson per candidate: softmax(what
Stockfish says it is worth / 0.03). A candidate outside its five best counts as 1 point worse than the fifth.
Writes data/runs/<run>/: log.jsonl, <version>.npz, result.json (graded on test.npz, intervals over windows).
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
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402

from chessr import paths  # noqa: E402

VERSIONS = {"none": (0, False), "wiped": (8, False), "kept": (8, True)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(paths.DATA / "plan"))
    ap.add_argument("--run", default="planner")
    ap.add_argument("--base", default=str(paths.RUNS / "rl_long/last.keras"))
    ap.add_argument("--imagination", default=str(paths.RUNS / "imagine_gpu/winner"))
    ap.add_argument("--precision", default="float32")
    ap.add_argument("--batch", type=int, default=32, help="windows per step")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--minutes", type=float, default=110, help="for learning; the rate falls to zero by then")
    ap.add_argument("--steps", type=int, default=10 ** 9)
    ap.add_argument("--n-test", type=int, default=2000, help="windows")
    ap.add_argument("--eval-every", type=float, default=30, help="minutes; on a quarter of the test")
    a = ap.parse_args()
    import jax
    import jax.numpy as jnp

    from chessr.dreamlearn import DreamLearner
    from chessr.planner import Plan
    out = paths.RUNS / a.run
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(vars(a), indent=1))
    import keras
    keras.utils.set_random_seed(0)
    m = DreamLearner(a.base, a.imagination, a.precision)
    nets, params = {}, {}
    for n, (notes, _) in VERSIONS.items():
        keras.utils.set_random_seed(1)                       # the shared parts start out the same
        nets[n] = Plan(notes, name=f"plan_{n}")
        nets[n].build()
        assert not nets[n].non_trainable_variables
        params[n] = [jnp.array(v.value) for v in nets[n].trainable_variables]
        print(f"{n}: {nets[n].count_params():,} numbers learn", flush=True)

    def worth(move, best, w):
        """(n, L) what each candidate is worth, from the five best moves. The last search may have stopped halfway:
        then lower lines are from the depth before, may repeat a move (the first counts) or beat the top one (they do not)."""
        w = jnp.minimum(w, w[:, :1])
        hit = (move[:, :, None] == best[:, None, :]) & (best[:, None, :] >= 0)
        low = jnp.where(best >= 0, w, 9.0).min(-1) - 0.01
        return jnp.where(hit.any(-1), jnp.take_along_axis(w, hit.argmax(-1), 1), jnp.maximum(low, 0.0)[:, None])

    def scores(p, n, x, T):
        """Scores (windows * T, L); the kept scratchpad goes from move to move."""
        net, (notes, kept) = nets[n], VERSIONS[n]
        if not kept:
            return net.stateless_call(p, [], x)[0][0]
        by = jax.tree.map(lambda v: jnp.moveaxis(v.reshape(-1, T, *v.shape[1:]), 1, 0), x)
        blank = p[[v.name for v in net.trainable_variables].index("blank")]
        start = jnp.broadcast_to(blank[None], (by["value"].shape[1], notes, blank.shape[-1])).astype(jnp.float32)

        @jax.checkpoint
        def move(notes, x):
            s, notes = net.stateless_call(p, [], x, notes)[0]
            return notes, s
        _, s = jax.lax.scan(move, start, by)
        return jnp.moveaxis(s, 0, 1).reshape(-1, s.shape[-1])

    def dream(fz, tv, b):
        flat = {k: v.reshape(-1, *v.shape[2:]) for k, v in b.items()}
        x = jax.lax.stop_gradient(m.tree(tv, fz, flat["tokens"], flat["legal"], flat["twice"]))
        w = worth(x.pop("move"), flat["best"].astype(jnp.int32), flat["worth"])
        x.pop("after"), x.pop("replies"), x.pop("best")
        return x, w, flat

    def loss(p, n, x, w, T):
        s = scores(p, n, x, T)
        t = jax.nn.softmax(jnp.where(x["ok"], w / 0.03, -jnp.inf), -1)
        return -(jnp.where(x["ok"], t, 0) * jnp.where(x["ok"], jax.nn.log_softmax(s, -1), 0)).sum(-1).mean()

    @jax.jit
    def train(ps, opt, fz, tv, b, lr):
        x, w, _ = dream(fz, tv, b)
        T, new, state, log = b["tokens"].shape[1], {}, {}, {}
        for n in VERSIONS:
            val, g = jax.value_and_grad(loss)(ps[n], n, x, w, T)
            g = [u.astype(jnp.float32) for u in g]
            norm = jnp.sqrt(sum(jnp.vdot(u, u) for u in g))
            g = [u * jnp.minimum(1.0, 1.0 / (norm + 1e-9)) for u in g]
            mu, nu, t = opt[n]
            t = t + 1
            mu, nu = [0.9 * u + 0.1 * v for u, v in zip(mu, g)], [0.99 * u + 0.01 * v * v for u, v in zip(nu, g)]
            c1, c2 = 1 - 0.9 ** t, 1 - 0.99 ** t
            new[n] = [q - lr * (u / c1 / (jnp.sqrt(v / c2) + 1e-8) + (1e-2 * q if q.ndim > 1 else 0)) for q, u, v in zip(ps[n], mu, nu)]
            state[n], log[n] = (mu, nu, t), val
        return new, state, log

    @jax.jit
    def grade(ps, fz, tv, b):
        x, w, flat = dream(fz, tv, b)
        top = flat["worth"][:, 0]
        res = {"among": (jnp.where(x["ok"], w, -1).max(-1) >= top - 1e-6)}
        picks = {"first look": jnp.zeros(len(top), jnp.int32), "rule": jnp.where(x["ok"], x["logp"] + x["q"] / 0.02, -jnp.inf).argmax(-1),
                 **{n: scores(ps[n], n, x, b["tokens"].shape[1]).argmax(-1) for n in VERSIONS}}
        for n, k in picks.items():
            got = jnp.take_along_axis(w, k[:, None], 1)[:, 0]
            res[n] = (got >= top - 1e-6, top - got)
        return res

    test = dict(np.load(Path(a.data) / "test.npz"))
    late = test.pop("late")[:a.n_test]
    test.pop("opening")
    test = {k: v[:a.n_test] for k, v in test.items()}
    rng = np.random.default_rng(0)

    def evaluate(n_win, final=False):
        n_win = n_win // a.batch * a.batch
        parts = [jax.device_get(grade(params, m.fz, m.tv, {k: v[i:i + a.batch] for k, v in test.items()})) for i in range(0, n_win, a.batch)]
        g = jax.tree.map(lambda *x: np.concatenate(x).reshape(n_win, -1).astype(np.float64), *parts)
        lt, boot = late[:n_win], rng.integers(0, n_win, (2000, n_win))

        def stat(v, w):                                       # mean over chosen positions, with an interval over windows
            s, c = (v * w).sum(1), w.sum(1)
            return [float(100 * s.sum() / c.sum()), *np.percentile(100 * s[boot].sum(1) / c[boot].sum(1), [2.5, 97.5]).tolist()]
        sets = {"all": np.ones_like(lt, float), "late": lt.astype(float)}
        res = {"windows": n_win, "among": stat(g["among"], sets["all"])}
        for n in ("first look", "rule", *VERSIONS):
            res[n] = {s: {"best": stat(g[n][0], w), "given_away": stat(g[n][1], w)} for s, w in sets.items()}
        pairs = [(n, "rule") for n in VERSIONS] + [("wiped", "none"), ("kept", "none"), ("kept", "wiped")]
        res["differences"] = {f"{x} - {y}": {s: {"best": stat(g[x][0] - g[y][0], w), "given_away": stat(g[x][1] - g[y][1], w)}
                                             for s, w in sets.items()} for x, y in pairs}
        if final:
            res["by_move_of_window"] = {n: (100 * g[n][0].mean(0)).round(2).tolist() for n in ("rule", *VERSIONS)}
        for n in ("first look", "rule", *VERSIONS):
            r = res[n]
            print(f"   {n:10s} best move {r['all']['best'][0]:.1f}% (late {r['late']['best'][0]:.1f}%)  win chance given away {r['all']['given_away'][0]:.2f}", flush=True)
        for k, r in res["differences"].items():
            print(f"   {k:14s} " + "  ".join(f"{s}: {r[s]['best'][0]:+.2f} [{r[s]['best'][1]:+.2f}, {r[s]['best'][2]:+.2f}]" for s in sets)
                  + f"   given away {r['all']['given_away'][0]:+.3f} [{r['all']['given_away'][1]:+.3f}, {r['all']['given_away'][2]:+.3f}]", flush=True)
        return res

    def batches():
        files, keys = sorted(Path(a.data).glob("train_*.npz")), list(test)
        epoch = 0
        while True:
            order = np.random.default_rng([5, epoch]).permutation(len(files))
            for group in np.array_split(order, max(1, len(files) // 4)):      # mix a few files at a time
                zs = [np.load(files[i]) for i in group]
                d = {k: np.concatenate([z[k] for z in zs]) for k in keys}
                ids = np.random.default_rng([6, epoch, int(group[0])]).permutation(len(d["worth"]))
                for i in range(0, len(ids) - a.batch + 1, a.batch):
                    yield epoch, {k: v[ids[i:i + a.batch]] for k, v in d.items()}
            epoch += 1
    opt = {n: ([jnp.zeros_like(v) for v in p], [jnp.zeros_like(v) for v in p], jnp.zeros((), jnp.int32)) for n, p in params.items()}
    print("before learning:", flush=True)
    evaluate(max(a.batch, a.n_test // 4))
    t0 = last_eval = t = time.time()
    recent, i = [], 0
    for epoch, b in batches():
        i += 1
        frac = min(1.0, max((time.time() - t0) / (60 * a.minutes), i / a.steps))
        params, opt, log = train(params, opt, m.fz, m.tv, b, a.lr * min(1.0, i / 200) * 0.5 * (1 + np.cos(np.pi * frac)))
        recent.append(log)
        if i % 200 == 0 or i == 10:
            r = {n: float(np.mean([float(x[n]) for x in recent])) for n in VERSIONS}
            s = time.time() - t
            print(f"step {i:,} epoch {epoch}  {(time.time() - t0) / 60:.1f} min  loss " + "  ".join(f"{n} {v:.4f}" for n, v in r.items())
                  + f"  | {len(recent) * a.batch * late.shape[1] / s:.0f} positions/s", flush=True)
            if not all(np.isfinite(v) for v in r.values()):
                sys.exit("the loss is not a number")
            with open(out / "log.jsonl", "a") as f:
                f.write(json.dumps({"step": i, "epoch": epoch, "minutes": (time.time() - t0) / 60, **r}) + "\n")
            recent, t = [], time.time()
        if frac < 1 and time.time() - last_eval > 60 * a.eval_every:
            evaluate(max(a.batch, a.n_test // 4))
            last_eval = t = time.time()
        if frac >= 1:
            break
    for n, net in nets.items():
        for v, x in zip(net.trainable_variables, jax.device_get(params[n])):
            v.assign(x)
        np.savez(out / f"{n}.npz", **{f"a{k}": np.asarray(v) for k, v in enumerate(net.trainable_variables)})
    print(f"after {i:,} steps, {(time.time() - t0) / 60:.1f} min:", flush=True)
    res = evaluate(a.n_test, final=True)
    d = res["differences"]
    best = max(VERSIONS, key=lambda n: d[f"{n} - rule"]["all"]["best"][0])
    p = d[f"{best} - rule"]["all"]["best"]
    marks = {"planner": bool(p[0] >= 2 and p[1] > 0), "best": best,
             "scratchpad": any(all(d[f"kept - {o}"][s]["best"][1] > 0 for o in ("none", "wiped")) for s in ("all", "late"))}
    (out / "result.json").write_text(json.dumps({**res, "marks": marks, "steps": i}, indent=1))
    print("MARKS", marks, flush=True)


if __name__ == "__main__":
    main()
