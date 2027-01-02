"""Steps 8 and 9, mark 1: does the network that went to school choose better than today's? (docs/IMAGINATION.md)

    python scripts/test_school.py --new school=data/runs/school/school.npz --precision mixed_float16
    python scripts/test_school.py --new wide=data/runs/wide/school.npz --today data/runs/school/school.npz --planner data/runs/school_wins/best.npz --run wide ...
    python scripts/test_school.py --think configs/think.json --least 0.15 ...          step 10: no new network, today's dream goes on where it matters
    python scripts/test_school.py --think configs/second.json --today-thinks configs/think.json --least 0.05 ...          it does so already, and now also asks what else could be played

As scripts/test_base.py: the simple rule chooses on today's dream (4 candidates, 3 replies, 3 answers), once with the network of today's best player, once
with each new one; both are judge and name the moves. Positions: the 20,000 of the openings that were kept out of the lessons, they decide the mark; and the 2,000 of
step 3d. Today's planner chooses from the same dreams. That decides nothing; it knows none of the new networks.
Also one look at the board after each of step 3d's candidates, for the comparison with DeepMind's network (glances.npz; scripts/read_school.py).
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
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

from chessr import encoding as enc, paths  # noqa: E402


def candidates(check, n: int):
    """Step 3d's candidates in each of the fresh positions, (n, 4), -1: none."""
    import chess
    T, moves = json.loads((Path(check) / "positions.json").read_text())["fresh"][:n], np.full((n, 4), -1, np.int32)
    for i, p in enumerate(T):
        white = chess.Board(p["fen"] + " 0 1").turn ^ bool(len(p["moves"]) % 2)
        for j, u in enumerate(p["candidates"]):
            moves[i, j] = enc.move_to_index(chess.Move.from_uci(u), white)
    return moves


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--new", default="", help="name=weights, several: a=...,b=...")
    ap.add_argument("--think", help="a rule for thinking on (chessr/thinking.py): every network also with a dream that goes on, `today` too")
    ap.add_argument("--today-thinks", help="with --think: the rule by which `today` thinks on already")
    ap.add_argument("--recall", help="a short judge that remembers the boards before (chessr/recall.py): today's network with it, too")
    ap.add_argument("--recall-thinks", help="with --recall: the rule by which that one thinks on, several: a.json,b.json; without it, as today's does")
    ap.add_argument("--plain", action="store_true", help="only the plain rule on every side, no planner: a fifth faster")
    ap.add_argument("--today", default=str(paths.RUNS / "practised/winner.npz"))
    ap.add_argument("--run", default="school", help="where the result goes")
    ap.add_argument("--base", default=str(paths.RUNS / "rl_long/last.keras"))
    ap.add_argument("--imagination", default=str(paths.RUNS / "imagine_gpu/winner"))
    ap.add_argument("--rules", default=str(paths.RUNS / "fair_rules/rules.npz"))
    ap.add_argument("--planner", default=str(paths.RUNS / "practised_wins/best.npz"), help="today's best")
    ap.add_argument("--check", default=str(paths.EVAL / "longer"))
    ap.add_argument("--practice", default=str(paths.DATA / "practice"), help="where step 7's valued_*.npz are, any depth below")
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
    from chessr.imagine import room_for
    from chessr.planner import Plan
    from chessr.thinking import read_rule
    from test_base import chosen_by, compared, positions, stockfish
    out, files = paths.RUNS / a.run, dict(x.split("=", 1) for x in a.new.split(",") if x)
    out.mkdir(parents=True, exist_ok=True)

    def dreamer(think=None, **more):
        return DreamLearner(a.base, a.imagination, a.precision, valuer=a.today, replies=3, answers=3, rules=a.rules, lead=True, think=think, eyes=not a.plain, **room_for(a.today, *files.values()), **more)
    think = read_rule(a.think) if a.think else None
    now = read_rule(a.today_thinks) if a.today_thinks else None
    m, goes_on = dreamer(now), dreamer(think) if think else None
    assert a.plain or not a.recall
    by_heart = {f"today, remembering ({Path(f).stem})": read_rule(f) for f in (a.recall_thinks or "").split(",") if f} or {"today, remembering": now}
    remembers = {who: dreamer(rule, recall=a.recall) for who, rule in by_heart.items()} if a.recall else {}
    if a.precision != "float32":                                             # only the dream
        keras.config.set_dtype_policy("float32")
    planner, z = Plan(0, replies=3, answers=3), np.load(a.planner)
    planner.build()
    p = jax.device_put([np.asarray(z[f"a{i}"], np.float32) for i in range(len(planner.trainable_variables))], m.same)

    def trust(think):
        """How much the first impression counts in the last word."""
        return think[0].last_word().trust if getattr(think[0], "end", ()) else think[0].trust

    def chooser(m, trust=0.02):
        def choose(p, tv, fz, tokens, legal, twice):
            """The rule's move, the planner's move, the four candidates, how many boards were pictured."""
            x, row = m.tree(tv, fz, tokens, legal, twice, count=True), jnp.arange(len(tokens))
            rule = jnp.where(x["ok"], x["q"] + trust * x["logp"], -jnp.inf)
            boards = x.pop("boards")
            return x["move"][row, rule.argmax(-1)], None if a.plain else x["move"][row, planner.stateless_call(p, [], x)[0][0].argmax(-1)], x["move"], boards
        return m.split(choose, 3)                                            # one program for every network: only the weights change

    def glance(fz, tokens, moves):
        """What the player gets out of each of four moves, by one look at the board after it."""
        z = m.net(fz, "step", [jnp.repeat(m.net(fz, "encode", tokens.astype(jnp.int32)), 4, 0), jnp.maximum(moves, 0).reshape(-1)])
        v = m.net(fz, "valuer", [z, jnp.zeros((z.shape[0], enc.N_MOVES), jnp.float32)])["value"]
        return 1 - m.wp(v.astype(jnp.float32)).reshape(-1, 4)
    glance, plain = m.split(glance, 1), chooser(m, trust(now) if now else 0.02)
    sets, got, seen = positions(a.check, a.practice, a.n, a.n_held_out), {}, {}
    players = {"today": (m.fz, plain), **{k: (m.other(f, True), plain) for k, f in files.items()}}
    if goes_on:
        thinking = chooser(goes_on, trust(think))
        players |= {"today, thinking": (goes_on.fz, thinking), **{f"{k}, thinking": (goes_on.other(f, True), thinking) for k, f in files.items()}}
    players |= {who: (x.fz, chooser(x, trust(by_heart[who]) if by_heart[who] else 0.02)) for who, x in remembers.items()}
    pace, thought = {}, {}
    t, mv = sets["fresh"][1][0], candidates(a.check, a.n)
    for who, (fz, choose) in players.items():
        boards, seconds = [], []

        def look(*rows):
            began = time.time()
            rule, plan, tried, cost = jax.device_get(choose(p, m.tv, fz, *rows))
            boards.append(cost)
            seconds.append(time.time() - began)
            return {who: rule} | ({} if a.plain else {f"{who} + planner": plan}), tried
        got[who] = chosen_by(who, look, sets, a.batch)
        boards = np.concatenate(boards)
        pace[who], thought[who] = 1000 * np.mean(seconds[1:] or seconds) / a.batch, float(boards.mean())
        print(f"  {who}: {boards.mean():.0f} boards a position; quarters {', '.join(f'{x:.0f}' for x in np.quantile(boards, [0.25, 0.5, 0.75]))}, at most {boards.max()}"
              f"; {pace[who]:.0f} ms a position", flush=True)
        if who.endswith("thinking") or who in remembers:
            continue
        full = np.concatenate([np.arange(len(t)), np.zeros(-len(t) % a.batch, int)])
        seen[who] = np.concatenate([np.asarray(glance(fz, t[i], mv[i])) for i in full.reshape(-1, a.batch)])[:len(t)]
    np.savez(out / "glances.npz", moves=mv, **seen)
    new = [v for v in players if v != "today"]
    pairs = [x for v in new for x in (("today", v), ("today + planner", f"{v} + planner"))] 
    if goes_on:                                                              # and does a new network still help if both think on?
        pairs += [x for v in files for x in ((v, f"{v}, thinking"), ("today, thinking", f"{v}, thinking"), ("today, thinking + planner", f"{v}, thinking + planner"))]
    pairs = [p for p in pairs if not a.plain or not any(who.endswith("+ planner") for who in p)]
    pool, rng, result = stockfish(a.workers), np.random.default_rng(0), {"files": files, "ms a position": pace, "boards": thought}
    for where in sets:
        result[where] = compared(where, sets[where], {k: v for g in got.values() for k, v in g[where][0].items()}, {who: g[where][1] for who, g in got.items()}, pairs, pool, rng, out)
    pool.terminate()
    if a.n < 2000:
        print(f"TRIAL RUN: the program works; {a.n} positions are too few to say anything about the mark", flush=True)
    for v in new:
        (less, low, high), fresh = result["held out"]["less"][f"{v} than today"], result["fresh"]["less"][f"{v} than today"][0]
        r = result[f"mark, {v}"] = {"passed": bool(less >= a.least and low > 0 and fresh >= 0), "play": bool(less >= a.least / 2 and low > 0)}
        print(f"MARK 1, {v} (at least {a.least} less than today on the held-out positions, whole interval above 0, and not more on the fresh ones): {less:+.2f} [{low:+.2f}, {high:+.2f}], "
              f"fresh {fresh:+.2f}: {'PASSED' if r['passed'] else 'MISSED, but worth a match' if r['play'] else 'FAILED'}", flush=True)
    if remembers:
        soon = [who for who in remembers if pace[who] <= 1.05 * pace["today"]]
        result["as long"] = max(soon, key=thought.get) if soon else None
        print(f"IN TODAY'S TIME ({pace['today']:.0f} ms a position, and up to a twentieth more): " + (f"{result['as long']}, {thought[result['as long']]:.0f} boards instead of {thought['today']:.0f}" if soon else "none of them"), flush=True)
    result["passed"] = any(result[f"mark, {v}"]["play"] for v in new)
    (out / "mark.json").write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    t0 = time.time()
    main()
    print(f"{(time.time() - t0) / 60:.0f} minutes", flush=True)
