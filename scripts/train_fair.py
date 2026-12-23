"""Step 6, the planner's first lesson on the fair dream (docs/IMAGINATION.md).

    python scripts/train_fair.py --run fair --precision mixed_float16 --minutes 180

Planner A goes on learning, now with 3 replies and 3 answers of ours in front of it. The positions are those of step 3b
(own games; Stockfish's five best moves and what they are worth), and so is the lesson: softmax(worth / 0.03) over the
candidates. How planner A reads a board stays as it is, so what it read in a dream can be kept: every batch of new dreams
is followed by lessons drawn from the last `--keep` dreams, `--reuse` for every dream. The versions differ in how fast
they learn, all from the same dreams; the one that gives away least on the held-out windows is kept.
Writes data/runs/<run>/: log.jsonl, <version>.npz, lesson.npz (the best version), lesson.json.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

os.environ["KERAS_BACKEND"] = "jax"
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402

from chessr import paths  # noqa: E402

READ = ("seen", "value", "there", "over", "logp", "q", "ok", "line")                  # what a planner needs of a dream


def worth(move, best, w):
    """(n, L) what each candidate is worth, from Stockfish's five best moves. The last search may have stopped halfway:
    then lower lines are from the depth before, may repeat a move (the first counts) or beat the top one (they do not)."""
    w = np.minimum(w, w[:, :1])
    hit = (move[:, :, None] == best[:, None, :]) & (best[:, None, :] >= 0)
    low = np.where(best >= 0, w, 9.0).min(-1) - 0.01
    return np.where(hit.any(-1), np.take_along_axis(w, hit.argmax(-1), 1), np.maximum(low, 0.0)[:, None]).astype(np.float32)


def names(tokens):
    """One number per board, without the clock and the mark of a repetition."""
    from chessr.dreamlearn import board_hash
    h = board_hash(np.concatenate([tokens[:, :66], tokens[:, 67:] & 1], 1)).astype(np.uint64)
    return h[:, 0] << np.uint64(32) | h[:, 1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(paths.DATA / "plan"))
    ap.add_argument("--run", default="fair")
    ap.add_argument("--start", default=str(paths.RUNS / "plan_wins/A.npz"))
    ap.add_argument("--judge", default=str(paths.DATA / "judge_l4/judge/judge.npz"), help='"": the base judges its dreams by itself (step 7)')
    ap.add_argument("--base", default=str(paths.RUNS / "rl_long/last.keras"))
    ap.add_argument("--imagination", default=str(paths.RUNS / "imagine_gpu/winner"))
    ap.add_argument("--check", default=str(paths.EVAL / "longer"), help="the 2,000 test positions: never learned from")
    ap.add_argument("--rules", help="step 6b: a closer look at what is allowed on a pictured board")
    ap.add_argument("--replies", type=int, default=3)
    ap.add_argument("--answers", type=int, default=3)
    ap.add_argument("--precision", default="float32")
    ap.add_argument("--versions", default="fast=3e-4,slow=1e-4", help="name=learning rate")
    ap.add_argument("--dream", type=int, default=256, help="positions dreamt about at once")
    ap.add_argument("--batch", type=int, default=256, help="positions per lesson")
    ap.add_argument("--keep", type=int, default=100_000, help="dreams kept in memory, 0.11 MB each")
    ap.add_argument("--first", type=int, default=10_000, help="dreams before the first lesson")
    ap.add_argument("--reuse", type=float, default=2)
    ap.add_argument("--files", type=int, help="learn from the first few files of positions only (for a trial)")
    ap.add_argument("--minutes", type=float, default=180, help="for learning; the rate falls to zero by then")
    ap.add_argument("--dreams", type=int, default=10 ** 9, help="stop after this many")
    ap.add_argument("--n-valid", type=int, default=16_000, help="held-out positions")
    ap.add_argument("--eval-every", type=float, default=20, help="minutes")
    a = ap.parse_args()
    import jax
    import jax.numpy as jnp
    import keras

    from chessr.dreamlearn import DreamLearner
    from chessr.planner import Plan, widen
    out = paths.RUNS / a.run
    out.mkdir(parents=True, exist_ok=True)
    (out / "lesson_config.json").write_text(json.dumps(vars(a), indent=1))
    rates = {x.split("=")[0]: float(x.split("=")[1]) for x in a.versions.split(",")}
    m = DreamLearner(a.base, a.imagination, a.precision, valuer=a.judge or None, replies=a.replies, answers=a.answers, rules=a.rules)
    if a.precision != "float32":                                         # only the dream; lessons need the small gradients
        keras.config.set_dtype_policy("float32")
    was, net, z = Plan(0), Plan(0, replies=a.replies, answers=a.answers), np.load(a.start)
    was.build()
    net.build()
    begun = len([k for k in z.files if k != "critic"]) == len(net.trainable_variables)          # a lesson that was interrupted: it goes on
    start = [z[f"a{i}"] for i in range(len((net if begun else was).trainable_variables))]
    start = [np.asarray(x, np.float32) for x in (start if begun else widen(start, was, net))]
    assert [x.shape for x in start] == [tuple(v.shape) for v in net.trainable_variables]
    frozen = {id(v) for l in (net.ln_board, net.look, net.tell) for v in l.trainable_variables} | {id(net.e_slot), id(net.e_read)}
    learns = [id(v) not in frozen for v in net.trainable_variables]
    print(f"{jax.devices()}, {sum(x.size for x, own in zip(start, learns) if own):,} numbers learn", flush=True)

    def dream(p, tv, fz, tokens, legal, twice):
        x = m.tree(tv, fz, tokens, legal, twice)
        with keras.StatelessScope(state_mapping=list(zip(net.trainable_variables, p))):
            seen = net.read(x["feat"])
        return {**{k: x[k] for k in READ if k != "seen"}, "line": x["line"].astype(jnp.float16), "seen": seen.astype(jnp.float16), "move": x["move"]}
    dream, p0 = m.split(dream, 3), jax.device_put(start, m.same)

    def dreams(d, i):
        """What the planner reads about the positions i, and what the candidates are worth."""
        full = np.concatenate([i, np.repeat(i[:1], a.dream - len(i))])
        x = {k: v[:len(i)] for k, v in jax.device_get(dream(p0, m.tv, m.fz, d["tokens"][full], d["legal"][full], d["twice"][full])).items()}
        x["worth"] = worth(x.pop("move"), d["best"][i].astype(np.int32), d["worth"][i])
        return x

    def score(p, x):
        x = {k: x[k].astype(jnp.float32) if x[k].dtype == jnp.float16 else x[k] for k in READ}
        return net.stateless_call(p, [], x)[0][0]

    def loss(p, x):
        t = jax.nn.softmax(jnp.where(x["ok"], x["worth"] / 0.03, -jnp.inf), -1)
        lp = jax.nn.log_softmax(score(p, x), -1)
        return -(jnp.where(x["ok"], t, 0) * jnp.where(x["ok"], lp, 0)).sum(-1).mean()

    @jax.jit
    def train(ps, opt, x, now):
        new, state, log = {}, {}, {}
        for n, rate in rates.items():
            log[n], g = jax.value_and_grad(loss)(ps[n], x)
            g = [u.astype(jnp.float32) if own else jnp.zeros_like(u, jnp.float32) for u, own in zip(g, learns)]
            norm = jnp.sqrt(sum(jnp.vdot(u, u) for u in g))
            g = [u * jnp.minimum(1.0, 1.0 / (norm + 1e-9)) for u in g]
            mu, nu, t = opt[n]
            t = t + 1
            mu, nu = [0.9 * u + 0.1 * v for u, v in zip(mu, g)], [0.99 * u + 0.01 * v * v for u, v in zip(nu, g)]
            c1, c2, lr = 1 - 0.9 ** t, 1 - 0.99 ** t, rate * now
            new[n] = [q - lr * (u / c1 / (jnp.sqrt(v / c2) + 1e-8) + (1e-2 * q if q.ndim > 1 else 0)) if own else q
                      for q, u, v, own in zip(ps[n], mu, nu, learns)]
            state[n] = (mu, nu, t)
        return new, state, log

    @jax.jit
    def choose(ps, x):
        rule = jnp.where(x["ok"], x["logp"] + x["q"] / 0.02, -jnp.inf).argmax(-1)
        return {"first look": jnp.zeros_like(rule), "rule": rule, **{n: score(p, x).argmax(-1) for n, p in ps.items()}}

    # ---------------------------------------------------------------- the held-out windows, dreamt about once
    t = np.load(Path(a.data) / "test.npz")
    V = {k: t[k].reshape(-1, *t[k].shape[2:])[:a.n_valid] for k in ("tokens", "legal", "twice", "best", "worth")}
    n, t1 = len(V["worth"]) // a.dream * a.dream, time.time()
    parts = [dreams(V, np.arange(i, i + a.dream)) for i in range(0, n, a.dream)]
    valid = {k: np.concatenate([x[k] for x in parts]) for k in parts[0]}
    del parts
    print(f"{n:,} held-out positions dreamt about in {time.time() - t1:.0f}s", flush=True)
    top, windows = V["worth"][:n, 0], np.arange(n) // 8
    boot = np.random.default_rng(0).integers(0, windows[-1] + 1, (2000, windows[-1] + 1))
    w = np.minimum(valid["worth"], top[:, None])

    def evaluate(ps):
        """Win chance given away per 100 moves on the held-out windows, and how much less than the rule (95% interval over windows)."""
        parts = [jax.device_get(choose(ps, jax.device_put({k: v[i:i + a.dream] for k, v in valid.items()}, m.spread))) for i in range(0, n, a.dream)]
        away = {k: 100 * (top - w[np.arange(n), np.concatenate([x[k] for x in parts])]) for k in parts[0]}
        size, res = np.bincount(windows), {}
        for k, v in away.items():
            s = np.bincount(windows, away["rule"] - v)
            res[k] = [float(v.mean()), float(s.sum() / n), *np.percentile(s[boot].sum(1) / size[boot].sum(1), [2.5, 97.5]).tolist()]
        print("   " + ";  ".join(f"{k} {r[0]:.3f}" + (f" ({r[1]:+.3f} [{r[2]:+.3f}, {r[3]:+.3f}])" if k in ps else "") for k, r in res.items()), flush=True)
        return res

    # ---------------------------------------------------------------- the positions to learn from
    test = np.unique(names(np.concatenate([np.asarray(x) for x in _test_boards(a.check)])))
    parts = []
    for f in sorted(Path(a.data).glob("train_*.npz"))[:a.files]:
        z = np.load(f)
        parts.append({k: z[k].reshape(-1, *z[k].shape[2:]) for k in ("tokens", "legal", "twice", "best", "worth")})
    D = {k: np.concatenate([x[k] for x in parts]) for k in parts[0]}
    del parts
    free = np.flatnonzero(~np.isin(names(D["tokens"]), test))
    print(f"{len(free):,} positions to learn from ({len(D['worth']) - len(free)} left out: they are test positions)", flush=True)

    ps = {n: jax.device_put(start, m.same) for n in rates}
    opt = {n: ([jnp.zeros_like(v) for v in p], [jnp.zeros_like(v) for v in p], jnp.zeros((), jnp.int32)) for n, p in ps.items()}
    print("before the lesson" + (" goes on:" if begun else ", planner A on the fair dream:"), flush=True)
    history = [{"minutes": 0, "dreams": 0, **evaluate(ps)}]
    keep, B, rng = min(a.keep, len(free)), None, np.random.default_rng(0)
    t0 = last_eval = last_print = time.time()
    made, lessons, recent, order = 0, 0, [], np.zeros(0, np.int64)

    def keep_best():
        best = min(rates, key=lambda x: history[-1][x][0])
        shutil.copy(out / f"{best}.npz", out / "lesson.npz")
        (out / "lesson.json").write_text(json.dumps({"best": best, "history": history}, indent=1))
        return best
    while True:
        if len(order) < a.dream:
            order = np.concatenate([order, rng.permutation(free)])
        x, order = dreams(D, order[:a.dream]), order[a.dream:]
        if B is None:
            B = {k: np.empty((keep, *v.shape[1:]), v.dtype) for k, v in x.items()}
        for k, v in x.items():
            B[k][np.arange(made, made + a.dream) % keep] = v
        made += a.dream
        done = min(1.0, max((time.time() - t0) / (60 * a.minutes), made / a.dreams))
        while made >= min(a.first, keep) and lessons * a.batch < a.reuse * (made - min(a.first, keep)):
            i = rng.integers(0, min(made, keep), a.batch)
            lessons += 1
            now = min(1.0, lessons / 200) * 0.5 * (1 + np.cos(np.pi * done))
            ps, opt, log = train(ps, opt, jax.device_put({k: v[i] for k, v in B.items()}, m.spread), now)
            recent.append(log)
        if recent and (time.time() - last_print > 120 or done >= 1):
            r = {n: float(np.mean([float(x[n]) for x in recent])) for n in rates}
            print(f"{(time.time() - t0) / 60:.1f} min: {made:,} dreams ({made / (time.time() - t0):.0f} a second), {lessons:,} lessons, loss "
                  + "  ".join(f"{n} {v:.4f}" for n, v in r.items()), flush=True)
            if not all(np.isfinite(v) for v in r.values()):
                sys.exit("the loss is not a number")
            recent, last_print = [], time.time()
        if done >= 1 or time.time() - last_eval > 60 * a.eval_every:
            history.append({"minutes": round((time.time() - t0) / 60, 1), "dreams": made, "lessons": lessons, **evaluate(ps)})
            with open(out / "log.jsonl", "a") as f:
                f.write(json.dumps(history[-1]) + "\n")
            for name, p in ps.items():
                np.savez(out / f"{name}.npz", **{f"a{k}": np.asarray(v) for k, v in enumerate(jax.device_get(p))})
            keep_best()                                                  # after every check: a crash costs no more than the time since
            last_eval = last_print = time.time()
        if done >= 1:
            break
    end, best = history[-1], keep_best()
    print(f"kept: {best}, gives away {end[best][0]:.3f} per 100 moves on the held-out windows; the rule {end['rule'][0]:.3f}, "
          f"before the lesson {history[0][best][0]:.3f}", flush=True)


def _test_boards(check):
    """Tokens of the 2,000 positions of step 3d."""
    from chessr.judgelearn import tokens_of
    from train_judge import board
    T = json.loads((Path(check) / "positions.json").read_text())
    return [tokens_of([board(x["fen"], x["moves"]) for x in T["fresh"]])]


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    main()
