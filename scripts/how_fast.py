"""How fast does the player think on the graphics cards, and do all ways of doing its bookkeeping play the same moves? (docs/IMAGINATION.md, "The bookkeeping")

    python scripts/how_fast.py --judge data/runs/school/school.npz --think configs/second_many.json --precision mixed_float16 --ways 64:0.5,64:0.375,128:0.25,64:0.5:before

The same positions are thought about in several ways, as in a match: so many positions at once on all cards together, so many thoughts at once for each of them, and, with "before", the bookkeeping as it was until
2 January 2027: one group of thoughts after the other (`settle`) instead of all thoughts of a level at once (`by_levels` in chessr/wider.py). Every way is compiled anew and then thinks about all positions twice; the
second time counts. Nothing but the speed may differ, so the moves are compared with those of the first way; half precision rounds a little differently when other positions are in the batch.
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

from chessr import paths, wider  # noqa: E402

LEVELS = wider.by_levels


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", default=str(paths.RUNS / "rl_long/last.keras"))
    ap.add_argument("--imagination", default=str(paths.RUNS / "imagine_gpu/winner"))
    ap.add_argument("--rules", default=str(paths.RUNS / "fair_rules/rules.npz"))
    ap.add_argument("--judge", default=str(paths.RUNS / "school/school.npz"))
    ap.add_argument("--think", default=str(paths.ROOT / "configs/second_many.json"))
    ap.add_argument("--trust", type=float, default=0.0043, help="of the rule that chooses in the end, as in a match")
    ap.add_argument("--check", default=str(paths.EVAL / "longer"))
    ap.add_argument("--precision", default="float32")
    ap.add_argument("--n", type=int, default=256, help="positions, all ways the same")
    ap.add_argument("--ways", default="64:0.5,64:0.5:before")
    ap.add_argument("--until", type=float, default=1e9, help="minutes; a way that would not be finished by then is not begun (the old bookkeeping takes ten minutes to compile)")
    ap.add_argument("--run", default="how_fast")
    a = ap.parse_args(argv)
    import jax
    import jax.numpy as jnp

    from chessr.dreamlearn import DreamLearner
    from test_fair import load
    t0 = time.time()
    _, _, _, t, l, _ = load(a.check, a.n)
    t, l = t[:a.n], l[:a.n]
    print(f"{jax.devices()}, jax {jax.__version__}; {len(t)} positions, {Path(a.judge).parent.name} by {Path(a.think).stem}", flush=True)
    m = DreamLearner(a.base, a.imagination, a.precision, valuer=a.judge, replies=3, answers=3, rules=a.rules, lead=True, think=wider.read_rule(a.think), eyes=False)
    out = []
    for way in a.ways.split(","):
        n, width, *old = way.split(":")
        n, wider.WIDTH = int(n), float(width)
        if old and (time.time() - t0) / 60 + 13 > a.until:
            print(f"no time for {way}", flush=True)
            continue
        wider.by_levels = (lambda x, rule: wider.settle(x, rule, jnp)) if old else LEVELS

        def choose(tv, fz, tokens, legal, twice):
            x = m.tree(tv, fz, tokens, legal, twice, count=True)
            best = jnp.argmax(jnp.where(x["ok"], x["q"] + a.trust * x["logp"], -jnp.inf), 1)
            return jnp.take_along_axis(x["move"], best[:, None], 1)[:, 0], x["boards"]
        parts = [[jax.device_put(x, m.spread) for x in (t[s:s + n], l[s:s + n], np.zeros((n, 8, 2), np.uint32))] for s in range(0, len(t) - n + 1, n)]
        weights, s = [jax.device_put(x, m.same) for x in (m.tv, m.fz)], time.time()
        made = jax.jit(m.mapped(choose, 2, 3)).lower(*weights, *parts[0]).compile()
        took = time.time() - s
        for _ in range(2):
            took_each, moves, boards = [], [], []
            for x in parts:
                s = time.perf_counter()
                move, many = (np.asarray(y) for y in made(*weights, *x))
                took_each.append(time.perf_counter() - s)
                moves.append(move)
                boards.append(many)
        moves, boards, s = np.concatenate(moves), np.concatenate(boards), sum(took_each)
        out.append({"way": way, "compiled": took, "seconds": took_each, "boards": boards.tolist(), "moves": moves.tolist()})
        first = np.array(out[0]["moves"])[:len(moves)]
        print(f"[{(time.time() - t0) / 60:.1f} min] {way:>18}: {s / len(moves) * 64:.2f} s for 64 positions ({min(took_each):.2f} to {max(took_each):.2f} a step), {boards.sum() / s:,.0f} boards a second, {boards.mean():.0f} each; "
              f"compiled in {took:.0f} s; {(moves == first).mean():.1%} of the moves as in the first way", flush=True)
    wider.by_levels = LEVELS
    folder = paths.RUNS / a.run
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{Path(a.judge).parent.name}.json").write_text(json.dumps({"think": a.think, "ways": out}))
    print(json.dumps({"done": True}), flush=True)


if __name__ == "__main__":
    main()
