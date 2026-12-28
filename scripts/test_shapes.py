"""Before step 8: which dream gets the most out of the network that practised? Nothing is trained here. (docs/IMAGINATION.md)

    python scripts/test_shapes.py --precision mixed_float16

One big dream (8 candidates, 4 replies to each, 4 answers of ours to each reply: 169 boards) contains every smaller one: its first candidates, first
replies, first answers. So one pass tells what the simple rule would have chosen in all of them. Stockfish values every candidate. Positions: the two
sets of scripts/test_base.py, the 2,000 fresh ones and many more from openings that were kept out of step 7's lesson. Beside them:
    two judges   both networks of step 7 (with and without the jump) answer with one voice. They are wrong equally often, in different places, so
                 together they are wrong less: a taste of what a better network could bring.
    the player   today's best planner on today's shape: what the best player really gives away.
A wider dream costs more boards, and the planner would have to learn it. Everything is kept for a closer look (dreams_*.npz).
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
from test_base import chosen_by, drawer, look_up, positions, stockfish  # noqa: E402

TODAY = (4, 3, 3)


def boards(shape) -> int:
    L, R, A = shape
    return 1 + L + L * R + L * R * A


def inside(x: dict, shape, small):
    """What each of the first candidates is worth in a smaller dream inside a bigger one (`value`, `there` and `over` as DreamLearner.tree gives them:
    root, candidates, replies, answers): a candidate what its worst reply leaves us, a reply what our best answer makes of it."""
    (L, R, A), (l, r, a), n = shape, small, len(x["value"])

    def level(v):
        i, j = 1 + L, 1 + L + L * R
        return v[:, 1:i][:, :l], v[:, i:j].reshape(n, L, R)[:, :l, :r], v[:, j:].reshape(n, L, R, A)[:, :l, :r, :a]
    (first, reply, answer), (_, there2, there3), (over1, over2, _) = level(x["value"]), level(x["there"]), level(x["over"])
    c = np.where(over2, reply, np.where(there3, answer, -np.inf).max(-1))
    return np.where(over1, first, np.where(there2, c, np.inf).min(-1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="shapes")
    ap.add_argument("--shape", type=int, nargs=3, default=[8, 4, 4], help="of the big dream")
    ap.add_argument("--network", default=str(paths.RUNS / "practised/winner.npz"))
    ap.add_argument("--second", default=str(paths.RUNS / "practised/jump.npz"), help="the other judge of \"two judges\"; none: only one judge")
    ap.add_argument("--planner", default=str(paths.RUNS / "practised_wins/best.npz"))
    ap.add_argument("--base", default=str(paths.RUNS / "rl_long/last.keras"))
    ap.add_argument("--imagination", default=str(paths.RUNS / "imagine_gpu/winner"))
    ap.add_argument("--rules", default=str(paths.RUNS / "fair_rules/rules.npz"))
    ap.add_argument("--check", default=str(paths.EVAL / "longer"))
    ap.add_argument("--practice", default=str(paths.DATA / "practice"))
    ap.add_argument("--precision", default="float32")
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--n-held-out", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--workers", type=int, default=0)
    a = ap.parse_args()
    import jax
    import jax.numpy as jnp
    import keras

    from chessr.dreamlearn import DreamLearner
    from chessr.planner import Plan
    out, big = paths.RUNS / a.run, tuple(a.shape)
    out.mkdir(parents=True, exist_ok=True)
    sets, got = positions(a.check, a.practice, a.n, a.n_held_out), {}
    judges_of = {"one judge": a.network} | ({"two judges": [a.network, a.second]} if a.second != "none" else {})
    for who, shape, judges in (("the player", TODAY, a.network), *((who, big, j) for who, j in judges_of.items())):
        m = DreamLearner(a.base, a.imagination, a.precision, valuer=judges, lines=shape[0], replies=shape[1], answers=shape[2], rules=a.rules, lead=True)
        keras.config.set_dtype_policy("float32")                             # only the dream calculates in half precision
        planner, p = None, []
        if who == "the player":
            planner = Plan(0, replies=shape[1], answers=shape[2])
            planner.build()
            with np.load(a.planner) as z:
                p = jax.device_put([np.asarray(z[f"a{i}"], np.float32) for i in range(len(planner.trainable_variables))], m.same)

        def choose(p, tv, fz, tokens, legal, twice):
            x, row = m.tree(tv, fz, tokens, legal, twice), jnp.arange(len(tokens))
            pick = x["q"] + 0.02 * x["logp"] if planner is None else planner.stateless_call(p, [], x)[0][0]
            seen = {k: x[k] for k in ("move", "ok", "logp", "q", "value", "there", "over")}
            return {who: x["move"][row, jnp.where(x["ok"], pick, -jnp.inf).argmax(-1)]}, x["move"], seen
        choose = m.split(choose, 3)
        got[who] = chosen_by(who, lambda *rows: jax.device_get(choose(p, m.tv, m.fz, *rows)), sets, a.batch)
    pool, rng, result = stockfish(a.workers), np.random.default_rng(0), {}
    smaller = [(l, r, k) for l in (2, 3, 4, 5, 6, 8) for r in (2, 3, 4) for k in (1, 2, 3, 4) if l <= big[0] and r <= big[1] and k <= big[2]]
    for where, s in sets.items():
        known, group = s[2], s[4]
        look_up([(i, int(mv)) for g in got.values() for i, line in enumerate(g[where][1]) for mv in line if mv >= 0], s, pool, f"candidates ({where})")
        top, row, keep, away = np.array([max(k.values()) for k in known]), np.arange(len(known)), {}, {}
        for who in judges_of:
            x = got[who][where][2]
            lost = 100 * (top[:, None] - np.array([[known[i].get(int(mv), np.nan) for mv in line] for i, line in enumerate(x["move"])]))
            q = inside(x, big, big)
            assert np.allclose(np.where(x["ok"], q, 0.0), x["q"], atol=1e-3)
            for small in smaller:
                rule = np.full(x["ok"].shape, -np.inf)
                rule[:, :small[0]] = np.where(x["ok"][:, :small[0]], inside(x, big, small) + 0.02 * x["logp"][:, :small[0]], -np.inf)
                away[who, small] = lost[row, rule.argmax(-1)]
            away[who, "best of them"] = np.nanmin(lost, 1)
            keep |= {f"{who}: {k}": v for k, v in x.items()} | {f"{who}: lost": lost}
        x, y = got["the player"][where][2], got["one judge"][where][2]                      # today's dream, dreamt alone and found inside the big one
        both = x["ok"] & (x["move"] == y["move"][:, :TODAY[0]])
        apart = np.abs(x["q"] - inside(y, big, TODAY))[both]
        print(f"  today's dream inside the big one: the same candidate in {both.sum() / x['ok'].sum():.2%} of the places, its worth differs by {apart.mean():.5f}, "
              f"by more than 0.02 in {(apart > 0.02).mean():.2%}", flush=True)
        away["the player", TODAY] = 100 * (top - [known[i][int(mv)] for i, mv in enumerate(got["the player"][where][0]["the player"])])
        np.savez_compressed(out / f"dreams_{where.replace(' ', '_')}.npz", tokens=s[1][0], group=group, player=got["the player"][where][0]["the player"], **keep)
        mean, now = drawer(group, rng), away["one judge", TODAY]
        r = result[where] = {f"{who} {k}": {"gives away": float(v.mean()), "less than today's rule": mean(now - v)} for (who, k), v in away.items()}
        print(f"{where}, {len(known):,} positions, given away per 100 moves; how much less than the rule on today's dream", flush=True)
        for (who, k), v in away.items():
            l = r[f"{who} {k}"]["less than today's rule"]
            print(f"  {who:10s} {str(k):14s} {boards(k) if k in smaller or k == TODAY else '':>4} boards: {v.mean():.3f}   {l[0]:+.3f} [{l[1]:+.3f}, {l[2]:+.3f}]", flush=True)
    pool.terminate()
    if a.n < 2000:
        print(f"TRIAL RUN: the program works; {a.n} positions say nothing about the shapes", flush=True)
    (out / "result.json").write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
