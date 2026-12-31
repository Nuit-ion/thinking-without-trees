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


def positions(check, practice, n: int, n_held_out: int) -> dict:
    """name -> the boards, what the dream wants to know of them, what their moves are worth as far as it is known, Stockfish's nodes for the others,
    which of them belong together."""
    from test_fair import load as fresh
    from train_base import load
    from make_practice import held_out
    T, bs, sf, tokens, legal, twice = fresh(check, n)
    sets = {"fresh": (bs, (tokens, legal, twice), [{enc.move_to_index(enc.chess.Move.from_uci(u), b.turn): float(sf[i, j]) for j, u in enumerate(x["candidates"])}
                                                   for i, (b, x) in enumerate(zip(bs, T))], 60000, np.arange(len(bs)))}
    d = load(practice)
    i = np.flatnonzero(held_out(d["opening"]))
    i = np.random.default_rng(4).permutation(i)[:n_held_out]
    if len(i):
        from chessr.judgelearn import legal_ids
        bs = [enc.decode_board(t) for t in d["tokens"][i]]
        known = [{int(mv): 1 - float(v) for mv, v in zip(ms, vs) if mv >= 0 and np.isfinite(v)} for ms, vs in zip(d["moves"][i, :4], d["value"][i, 1:5])]
        sets["held out"] = (bs, (d["tokens"][i], legal_ids(bs), np.zeros((len(i), *twice.shape[1:]), twice.dtype)), known, 20000,
                            np.unique(d["opening"][i], return_inverse=True)[1])
    return sets


def chosen_by(who, look, sets: dict, batch: int) -> dict:
    """look(tokens, legal, twice) -> ({player: the moves it chooses}, the candidates it dreamt about, ...). The same for all positions of every set."""
    import jax
    out = {}
    for where, (bs, rows, *_) in sets.items():
        t, n, got = time.time(), len(bs), []
        for k in range(0, n, batch):
            got.append(look(*[np.concatenate([x[k:k + batch], np.repeat(x[:1], batch - len(x[k:k + batch]), 0)]) for x in rows]))
        out[where] = jax.tree.map(lambda *x: np.concatenate(x)[:n], *got)
        print(f"  {where}: {who} chose {n:,} moves, {time.time() - t:.0f}s", flush=True)
    return out


def look_up(moves, positions, pool, what: str):
    """Asks Stockfish for the worth of those moves (position, move) that have none yet."""
    bs, _, known, nodes, _ = positions
    new, t = sorted({(i, mv) for i, mv in moves if mv not in known[i]}), time.time()
    for (i, mv), v in zip(new, pool.map(worth_of, [(bs[i], mv, nodes) for i, mv in new], chunksize=8)):
        known[i][mv] = v
    print(f"  {len(new):,} {what} had no value yet, {time.time() - t:.0f}s", flush=True)


def drawer(group, rng):
    """Mean and 95% interval of one number per position. Whole openings are drawn by lot: neighbouring positions are related."""
    groups = group.max() + 1
    drawn, size = rng.multinomial(groups, np.full(groups, 1 / groups), 4000).astype(np.float64), np.bincount(group)
    return lambda g: [float(g.mean()), *np.percentile(drawn @ np.bincount(group, g) / (drawn @ size), [2.5, 97.5]).tolist()]


def compared(where, positions, chosen: dict, tried: dict, pairs, pool, rng, out) -> dict:
    """What every player gives away, and how much less one does than the other. A chosen move that has no value yet gets one from Stockfish."""
    _, _, known, _, group = positions
    n, first = len(known), next(iter(tried))
    look_up([(i, int(x)) for mv in chosen.values() for i, x in enumerate(mv)], positions, pool, f"chosen moves ({where})")
    top = np.array([max(k.values()) for k in known])
    away = {who: 100 * (top - [known[i][int(x)] for i, x in enumerate(mv)]) for who, mv in chosen.items()}
    np.savez_compressed(out / f"choices_{where.replace(' ', '_')}.npz", names=list(chosen), moves=np.stack(list(chosen.values())), away=np.stack(list(away.values())), group=group)
    groups, mean = int(group.max() + 1), drawer(group, rng)
    r = {"positions": n, "openings": groups, "gives away": {k: float(v.mean()) for k, v in away.items()},
         "new moves tried": {k: float(np.mean([(~np.isin(x[x >= 0], y)).sum() for x, y in zip(tried[k], tried[first])])) for k in tried},
         "less": {f"{y} than {x}": mean(away[x] - away[y]) for x, y in pairs}}
    print(f"{where}, {n:,} positions of {groups:,} {'games' if where == 'fresh' else 'openings'}, given away per 100 moves: " + ", ".join(f"{k} {v:.2f}" for k, v in r["gives away"].items()), flush=True)
    for k, v in r["less"].items():
        print(f"  {k}: {v[0]:+.2f} less [{v[1]:+.2f}, {v[2]:+.2f}]", flush=True)
    return r


def stockfish(workers: int = 0):
    return multiprocessing.get_context("spawn").Pool(workers or os.cpu_count(), _start, (str(paths.stockfish_path()),))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="practised")
    ap.add_argument("--versions", default="plain,jump")
    ap.add_argument("--weights", help="where their <version>.npz are, any depth below, if not in the run's folder")
    ap.add_argument("--base", default=str(paths.RUNS / "rl_long/last.keras"))
    ap.add_argument("--imagination", default=str(paths.RUNS / "imagine_gpu/winner"))
    ap.add_argument("--rules", default=str(paths.RUNS / "fair_rules/rules.npz"))
    ap.add_argument("--judge", default=str(paths.DATA / "judge_l4/judge/judge.npz"))
    ap.add_argument("--planner", default=str(paths.RUNS / "fair_wins3/best.npz"), help="today's best")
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
    from make_practice import below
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

    sets, got = positions(a.check, a.practice, a.n, a.n_held_out), {}
    for who, fz in players.items():
        def look(*rows):
            rule, plan, tried = jax.device_get(choose(p, m.tv, fz, *rows))
            return {who: rule, f"{who} + planner": plan}, tried
        got[who] = chosen_by(who, look, sets, a.batch)
    pairs = [("today", v) for v in players if v != "today"] + ([(names[0], names[1]), (f"{names[0]}, judge only", f"{names[1]}, judge only")] if len(names) > 1 else [])
    pairs += [("today + planner", f"{v} + planner") for v in names]
    pool, rng, result = stockfish(a.workers), np.random.default_rng(0), {}
    for where in sets:
        result[where] = compared(where, sets[where], {k: v for g in got.values() for k, v in g[where][0].items()}, {who: g[where][1] for who, g in got.items()}, pairs, pool, rng, out)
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
