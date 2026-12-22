"""Step 6, marks 1 and 2: what does each player give away on the 2,000 fresh positions of step 3d? (docs/IMAGINATION.md)

    python scripts/test_fair.py --mark 1                                       the simple rule, today's dream against the fair one
    python scripts/test_fair.py --mark 2 --new data/runs/fair/lesson.npz       planner A against the new planner
    python scripts/test_fair.py --speed 6                                      positions per second in either precision

Everything happens in the imagination's own pictures, as in play. A player is: replies, answers of ours to each, whose
judge, and a planner's weights (none: the simple rule). Every choice is one of the 4 moves Stockfish valued.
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

from chessr import encoding as enc, paths  # noqa: E402

TODAY, FAIR = (2, 1), (3, 3)


def seen_twice(b) -> np.ndarray:
    """What a player remembers of the game: the boards that were on the table twice, as chessr/dreamlearn.py wants them."""
    from chessr.dreamlearn import Memory
    b, boards, memory = b.copy(), [], Memory()
    while True:
        boards.append(enc.encode_board(b))
        if not b.move_stack:
            break
        b.pop()
    for x in boards[::-1]:
        twice = memory.look(np.array([0]), x[None])[0]
    return twice


def load(check, n):
    """The positions as the arena hands them over, and what Stockfish says each candidate is worth."""
    from chessr.judgelearn import legal_ids, tokens_of
    from train_judge import board
    T = json.loads((Path(check) / "positions.json").read_text())["fresh"][:n]
    lab = json.loads((Path(check) / "labels.json").read_text())[:n]
    sf = np.full((len(T), 4), np.nan)
    for i, r in enumerate(lab):
        sf[i, :len(r)] = r
    bs = [board(x["fen"], x["moves"]) for x in T]
    return T, bs, sf, tokens_of(bs), legal_ids(bs), np.stack([seen_twice(b) for b in bs])


class Dream:
    """One shape of dream; every player that uses it looks at the same pictures."""

    def __init__(self, base, imagination, shape, judge, precision, rules=None):
        import keras
        from chessr.dreamlearn import DreamLearner
        self.m = DreamLearner(base, imagination, precision, valuer=judge, replies=shape[0], answers=shape[1], rules=rules)
        if precision == "mixed_float16":
            keras.config.set_dtype_policy("float32")
        self.shape, self.fz_old = shape, {k: v for k, v in self.m.fz.items() if k != "valuer"}

    def look(self, players: dict, new_judge: bool, trust: float = 0.02):
        """players: name -> weights or None. Compiled: tokens, legal ids, boards seen twice -> the move each of them plays."""
        import jax.numpy as jnp
        from chessr.planner import Plan, widen
        m, nets, ps = self.m, {}, {}
        for name, path in players.items():
            if path is None:
                continue
            net = Plan(0, replies=self.shape[0], answers=self.shape[1])
            net.build()
            z = np.load(path)
            w = [z[f"a{i}"] for i in range(sum(f[0] == "a" for f in z.files))]
            if len(w) != len(net.trainable_variables):                    # a planner of today's dream
                was = Plan(0)
                was.build()
                w = widen(w, was, net)
            assert [x.shape for x in w] == [tuple(v.shape) for v in net.trainable_variables]
            nets[name], ps[name] = net, [jnp.asarray(x, jnp.float32) for x in w]

        def play(ps, tv, fz, tokens, legal, twice):
            x = m.tree(tv, fz, tokens, legal, twice)
            row, res = jnp.arange(tokens.shape[0]), {}
            for name, path in players.items():
                score = nets[name].stateless_call(ps[name], [], x)[0][0] if path else jnp.where(x["ok"], x["q"] + trust * x["logp"], -jnp.inf)
                res[name] = x["move"][row, score.argmax(-1)]
            return res
        f, fz = m.split(play, 3), m.fz if new_judge else self.fz_old
        return lambda *rows: f(ps, m.tv, fz, *rows)


def played(look, rows, batch):
    """Every player's move ids on all positions, and the seconds it took after the first batch."""
    import jax
    n, res, t = len(rows[0]), [], None
    for i in range(0, n, batch):
        part = [np.concatenate([x[i:i + batch], np.repeat(x[:1], batch - len(x[i:i + batch]), 0)]) for x in rows]
        res.append(jax.device_get(look(*part)))
        t = t or time.time()
    return {k: np.concatenate([r[k] for r in res])[:n] for k in res[0]}, time.time() - t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mark", type=int, choices=[1, 2])
    ap.add_argument("--new", help="mark 2: the new planner")
    ap.add_argument("--speed", type=int, default=0, help="measure the speed on this many batches and stop")
    ap.add_argument("--precisions", default="float32,mixed_float16", help="for --speed")
    ap.add_argument("--base", default=str(paths.RUNS / "rl_long/last.keras"))
    ap.add_argument("--imagination", default=str(paths.RUNS / "imagine_gpu/winner"))
    ap.add_argument("--planner", default=str(paths.RUNS / "plan_wins/A.npz"))
    ap.add_argument("--judge", default=str(paths.DATA / "judge_l4/judge/judge.npz"), help="step 4's judge")
    ap.add_argument("--rules", help="step 6b, mark 2: the fair dream takes a closer look at what is allowed")
    ap.add_argument("--check", default=str(paths.EVAL / "longer"), help="step 3d's positions.json and labels.json")
    ap.add_argument("--precision", default="float32")
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--out", default=str(paths.RUNS / "fair"))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    T, bs, sf, *rows = load(a.check, a.n)
    n = len(bs)
    print(f"{n} positions, {sum(x.any() for x in rows[2])} with a board that was on the table twice", flush=True)
    if a.speed:
        for precision in a.precisions.split(","):
            for shape in (FAIR, TODAY):
                look = Dream(a.base, a.imagination, shape, a.judge, precision).look({"rule": None}, True)
                t = time.time()
                part = [np.tile(x, (1 + (a.speed + 1) * a.batch // n, *[1] * (x.ndim - 1)))[:(a.speed + 1) * a.batch] for x in rows]
                _, s = played(look, part, a.batch)
                print(f"SPEED {precision} {shape}: {a.speed * a.batch / s:.0f} positions a second, {time.time() - t - s:.0f}s to start", flush=True)
        return
    if a.mark == 1:
        plan = {TODAY: {False: {"rule, today's dream": None, "planner A": a.planner}, True: {"rule, today's dream, new judge": None}},
                FAIR: {True: {"rule, fair dream": None, "planner A put on the fair dream": a.planner}, False: {"rule, fair dream, old judge": None}}}
        pairs = [("rule, today's dream", "rule, fair dream"), ("rule, today's dream", "rule, today's dream, new judge"),
                 ("rule, today's dream", "rule, fair dream, old judge"), ("planner A", "rule, fair dream"),
                 ("planner A", "planner A put on the fair dream"), ("rule, fair dream", "planner A put on the fair dream")]
    else:
        plan = {TODAY: {False: {"planner A": a.planner}}, FAIR: {True: {"rule, fair dream": None, "new planner": a.new}}}
        pairs = [("planner A", "new planner"), ("rule, fair dream", "new planner"), ("planner A", "rule, fair dream")]
    col, away, ok = [{u: j for j, u in enumerate(x["candidates"])} for x in T], {}, np.ones(n, bool)
    for shape, judges in plan.items():
        dream = Dream(a.base, a.imagination, shape, a.judge, a.precision, a.rules if a.mark == 2 and shape == FAIR else None)
        for new_judge, players in judges.items():
            moves, s = played(dream.look(players, new_judge), rows, a.batch)
            for name, mv in moves.items():
                j = [col[i].get(enc.index_to_move(int(m), bs[i].turn).uci()) for i, m in enumerate(mv)]
                v = np.array([np.nan if k is None else sf[i, k] for i, k in enumerate(j)])
                away[name] = np.nanmax(sf, 1) - v
                ok &= np.isfinite(v)
                print(f"  {name}: gives away {100 * np.nanmean(away[name]):.2f} per 100 moves  ({s:.0f}s)", flush=True)
        del dream
    print(f"{ok.sum()} of {n} positions: every choice is one of the 4 moves Stockfish valued", flush=True)
    boot = np.random.default_rng(0).integers(0, ok.sum(), (10000, ok.sum()))
    report = {"positions": int(ok.sum()), "gives_away": {k: 100 * float(v[ok].mean()) for k, v in away.items()}, "better": {}}
    for x, y in pairs:
        d = 100 * (away[x] - away[y])[ok]
        r = report["better"][f"{y} than {x}"] = [float(d.mean()), *np.percentile(d[boot].mean(1), [2.5, 97.5]).tolist()]
        print(f"{y} gives away {r[0]:+.2f} [{r[1]:+.2f}, {r[2]:+.2f}] less than {x}", flush=True)
    r = report["better"][f"{pairs[0][1]} than {pairs[0][0]}"]
    report["passed"] = bool(r[1] > 0 and (a.mark == 2 or r[0] >= 0.25)) if n >= 2000 else None
    if n < 2000:
        print(f"TRIAL RUN: the program works; {n} positions are too few to say anything about mark {a.mark}", flush=True)
    else:
        print(f"MARK {a.mark} ({'at least 0.25 less' if a.mark == 1 else 'less than planner A'}, whole interval above 0):",
              "PASSED" if report["passed"] else "FAILED", flush=True)
    (out / f"mark{a.mark}.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    main()
