"""Step 7, the mark: does a base that practised choose better? (docs/IMAGINATION.md)

    python scripts/test_base.py --versions plain,jump --precision mixed_float16

The simple rule chooses on the fair dream (4 candidates, 3 replies, 3 answers, step 6b's closer look), once with today's network and once
with each of the new ones, on two sets of positions that none of them learned from:
    fresh      the 2,000 positions of step 3d, one from each of 2,000 games. They decide the mark.
    held out   positions from openings that were kept out of the lesson. Many more, so that the two versions can be told apart. Neighbouring
               positions of a game are related: the interval comes from drawing whole openings by lot, not positions. (Positions that are as
               good as decided are rarer here than in play, see scripts/make_practice.py.)
A new network is tried twice: as it is meant (it says who is winning and which moves deserve a dream) and "judge only" (it only says who is
winning, the moves stay today's). A chosen move that has no value yet gets one from Stockfish, with as many nodes as the others had.
Today's planner, which knows none of the new networks, chooses from the same dreams. That decides nothing; it says where its lesson starts.
The version that goes on is copied to winner.npz.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import shutil
import sys
import time
from pathlib import Path

os.environ["KERAS_BACKEND"] = "jax"
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

from chessr import encoding as enc, paths  # noqa: E402


def _start(path):
    import make_practice
    from chessr.arena import Uci
    make_practice.ENGINE = Uci(path, 16)


def worth_of(job) -> float:
    """What a move is worth for the player who makes it: rules first, then Stockfish."""
    import make_practice
    b, move, nodes = job
    b = b.copy()
    b.push(enc.index_to_move(move, b.turn))
    if b.is_checkmate():
        return 1.0
    if not any(b.legal_moves) or b.is_insufficient_material() or b.is_repetition(3) or b.is_fifty_moves():
        return 0.5
    make_practice.ENGINE.say("ucinewgame")
    return 1 - make_practice.ask(" moves ".join([b.root().fen(), " ".join(m.uci() for m in b.move_stack)]), nodes)[0]      # it sees repetitions


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="practised")
    ap.add_argument("--versions", default="plain,jump")
    ap.add_argument("--weights", help="where their <version>.npz are, any depth below, if not in the run's folder")
    ap.add_argument("--base", default=str(paths.RUNS / "rl_long/last.keras"))
    ap.add_argument("--imagination", default=str(paths.RUNS / "imagine_gpu/winner"))
    ap.add_argument("--rules", default=str(paths.RUNS / "fair_rules/rules.npz"))
    ap.add_argument("--judge", default=str(paths.DATA / "judge_l4/judge/judge.npz"))
    ap.add_argument("--planner", default=str(paths.RUNS / "fair_wins/straight.npz"), help="today's best")
    ap.add_argument("--check", default=str(paths.EVAL / "longer"))
    ap.add_argument("--practice", default=str(paths.DATA / "practice"))
    ap.add_argument("--precision", default="float32")
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--n-held-out", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--least", type=float, default=0.2, help="the mark: at least this much less given away per 100 moves")
    a = ap.parse_args()
    import jax
    import jax.numpy as jnp
    import keras

    from chessr.dreamlearn import DreamLearner
    from chessr.planner import Plan
    from make_practice import below, held_out
    from test_fair import load as fresh
    from train_base import load
    out = paths.RUNS / a.run
    out.mkdir(parents=True, exist_ok=True)
    m = DreamLearner(a.base, a.imagination, a.precision, valuer=a.judge, replies=3, answers=3, rules=a.rules, lead=False)
    if a.precision != "float32":                                             # only the dream
        keras.config.set_dtype_policy("float32")
    planner, z = Plan(0, replies=3, answers=3), np.load(a.planner)
    planner.build()
    p = jax.device_put([np.asarray(z[f"a{i}"], np.float32) for i in range(len(planner.trainable_variables))], m.same)

    def choose(p, tv, fz, tokens, legal, twice):
        """The rule's move, the planner's move, the four candidates."""
        x, row = m.tree(tv, fz, tokens, legal, twice), jnp.arange(len(tokens))
        rule = jnp.where(x["ok"], x["q"] + 0.02 * x["logp"], -jnp.inf)
        return x["move"][row, rule.argmax(-1)], x["move"][row, planner.stateless_call(p, [], x)[0][0].argmax(-1)], x["move"]
    choose = m.split(choose, 3)                                              # one program for every player: only the weights change
    names, players = a.versions.split(","), {"today": m.fz}
    files = {v: below(a.weights or out, f"{v}.npz")[0] for v in names}
    for v in names:
        players |= {v: m.other(files[v], True), f"{v}, judge only": m.other(files[v], False)}

    # ---------------------------------------------------------------- positions, and what is known about their moves
    T, bs, sf, tokens, legal, twice = fresh(a.check, a.n)
    sets = {"fresh": (bs, (tokens, legal, twice), [{enc.move_to_index(enc.chess.Move.from_uci(u), b.turn): float(sf[i, j]) for j, u in enumerate(x["candidates"])}
                                                   for i, (b, x) in enumerate(zip(bs, T))], 60000, np.arange(len(bs)))}
    d = load(a.practice)
    i = np.flatnonzero(held_out(d["opening"]))
    i = np.random.default_rng(4).permutation(i)[:a.n_held_out]
    if len(i):
        from chessr.judgelearn import legal_ids
        bs = [enc.decode_board(t) for t in d["tokens"][i]]
        known = [{int(mv): 1 - float(v) for mv, v in zip(ms, vs) if mv >= 0 and np.isfinite(v)} for ms, vs in zip(d["moves"][i, :4], d["value"][i, 1:5])]
        sets["held out"] = (bs, (d["tokens"][i], legal_ids(bs), np.zeros((len(i), *twice.shape[1:]), twice.dtype)), known, 20000,
                            np.unique(d["opening"][i], return_inverse=True)[1])
    del d
    pool = multiprocessing.get_context("spawn").Pool(a.workers or os.cpu_count(), _start, (str(paths.stockfish_path()),))
    rng, result = np.random.default_rng(0), {}
    for where, (bs, rows, known, nodes, group) in sets.items():
        n, chosen, tried = len(bs), {}, {}
        for who, fz in players.items():
            t, got = time.time(), []
            for k in range(0, n, a.batch):
                part = [np.concatenate([x[k:k + a.batch], np.repeat(x[:1], a.batch - len(x[k:k + a.batch]), 0)]) for x in rows]
                got.append(jax.device_get(choose(p, m.tv, fz, *part)))
            chosen[who], chosen[f"{who} + planner"], tried[who] = (np.concatenate([g[c] for g in got])[:n].astype(np.int64) for c in range(3))
            print(f"  {where}: {who} chose {n:,} moves, {time.time() - t:.0f}s", flush=True)
        new = sorted({(i, int(mv[i])) for mv in chosen.values() for i in range(n) if int(mv[i]) not in known[i]})
        t = time.time()
        for (i, mv), v in zip(new, pool.map(worth_of, [(bs[i], mv, nodes) for i, mv in new], chunksize=8)):
            known[i][mv] = v
        print(f"  {where}: {len(new):,} chosen moves had no value yet, {time.time() - t:.0f}s", flush=True)
        top = np.array([max(k.values()) for k in known])
        away = {who: 100 * (top - [known[i][int(x)] for i, x in enumerate(mv)]) for who, mv in chosen.items()}
        groups = group.max() + 1
        drawn, size = rng.multinomial(groups, np.full(groups, 1 / groups), 4000).astype(np.float64), np.bincount(group)

        def less(x, y):
            """How much less y gives away than x: mean and 95% interval."""
            g = away[x] - away[y]
            b = drawn @ np.bincount(group, g) / (drawn @ size)
            return [float(g.mean()), *np.percentile(b, [2.5, 97.5]).tolist()]
        pairs = [("today", v) for v in players if v != "today"] + ([(names[0], names[1]), (f"{names[0]}, judge only", f"{names[1]}, judge only")] if len(names) > 1 else [])
        pairs += [("today + planner", f"{v} + planner") for v in names]
        r = result[where] = {"positions": n, "openings": int(groups), "gives away": {k: float(v.mean()) for k, v in away.items()},
                             "new moves tried": {k: float(np.mean([(~np.isin(x, y)).sum() for x, y in zip(tried[k], tried["today"])])) for k in players},
                             "less": {f"{y} than {x}": less(x, y) for x, y in pairs}}
        print(f"{where}, {n:,} positions of {groups:,} {'games' if where == 'fresh' else 'openings'}, given away per 100 moves: " + ", ".join(f"{k} {v:.2f}" for k, v in r["gives away"].items()), flush=True)
        for k, v in r["less"].items():
            print(f"  {k}: {v[0]:+.2f} less [{v[1]:+.2f}, {v[2]:+.2f}]", flush=True)
    pool.terminate()
    result["goes on"] = best = min(names, key=lambda v: result.get("held out", result["fresh"])["gives away"][v])
    shutil.copy(files[best], out / "winner.npz")
    if a.n < 2000:
        print(f"TRIAL RUN: the program works; {a.n} positions are too few to say anything about the mark", flush=True)
    else:
        for v in names:
            r = result["fresh"]["less"][f"{v} than today"]
            result[f"{v} passed"] = bool(r[0] >= a.least and r[1] > 0)
            print(f"MARK, {v} (at least {a.least} less than today, whole interval above 0): {'PASSED' if result[f'{v} passed'] else 'FAILED'}", flush=True)
        result["passed"] = result[f"{best} passed"]
        if len(names) == 2 and "held out" in result:
            r = result["held out"]["less"][f"{names[1]} than {names[0]}"]
            print(f"MARK, {names[1]} against {names[0]} on held-out openings: {r[0]:+.2f} less [{r[1]:+.2f}, {r[2]:+.2f}]: "
                  f"{'better' if r[1] > 0 else 'worse' if r[2] < 0 else 'no difference that can be seen'}", flush=True)
        print(f"{best} gives away less there and {'goes on' if result['passed'] else 'did not reach the mark: the base stays as it is'}", flush=True)
    (out / "mark.json").write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
