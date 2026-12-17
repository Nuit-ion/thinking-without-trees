"""A trained planner against the fixed rule, both choosing from the same dream (docs/IMAGINATION.md, step 3b).

    python scripts/duel_planner.py --name planner_vs_rule --run planner --version none --n-openings 300

Result: data/matches/<name>/ as written by scripts/arena.py (score of the planner). Versions with a kept scratchpad get
each game's notes back on the next move. --check: instead of playing, grade the planner on held-out positions.
"""
from __future__ import annotations

import argparse
import gzip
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

from chessr import paths  # noqa: E402


def main():
    from arena import show, summarize
    from chessr.arena import play_match
    from chessr.dreamlearn import DreamLearner, Memory
    from chessr.planner import Plan
    from train_planner import VERSIONS
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="planner_vs_rule")
    ap.add_argument("--run", default="planner")
    ap.add_argument("--version", choices=VERSIONS, default="none")
    ap.add_argument("--base", default=str(paths.RUNS / "rl_long/last.keras"))
    ap.add_argument("--imagination", default=str(paths.RUNS / "imagine_gpu/winner"))
    ap.add_argument("--openings", default=str(paths.EVAL / "book_10ply.epd"))
    ap.add_argument("--n-openings", type=int, default=300)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--group", type=int, default=32)
    ap.add_argument("--max-groups", type=int, default=1, help="groups dreamt at once; 64 boards in float32 need about 5 GB")
    ap.add_argument("--precision", default="float32")
    ap.add_argument("--check", type=int, default=0, help="windows of data/plan/test.npz")
    a = ap.parse_args()
    import jax
    import jax.numpy as jnp
    m = DreamLearner(a.base, a.imagination, a.precision)
    notes, kept = VERSIONS[a.version]
    plan = Plan(notes)
    plan.build()
    z = np.load(paths.RUNS / a.run / f"{a.version}.npz")
    p = [jnp.asarray(z[f"a{i}"]) for i in range(len(plan.trainable_variables))]
    assert [x.shape for x in p] == [tuple(v.shape) for v in plan.trainable_variables]

    @jax.jit
    def decide(p, tv, fz, tokens, legal, twice, n):
        x = m.tree(tv, fz, tokens, legal, twice)
        x.pop("replies"), x.pop("best")
        s, n = plan.stateless_call(p, [], x, n)[0] if notes else (plan.stateless_call(p, [], x)[0][0], n)
        rule = jnp.where(x["ok"], x["logp"] + x["q"] / 0.02, -jnp.inf)
        return x["move"][jnp.arange(len(s)), s.argmax(-1)], x["move"][jnp.arange(len(s)), rule.argmax(-1)], n

    if a.check:
        t = np.load(paths.DATA / "plan/test.npz")
        f = {k: t[k][:a.check].reshape(-1, *t[k].shape[2:]) for k in ("tokens", "legal", "twice", "best")}
        assert not kept
        blank = np.zeros((64, max(notes, 1), 256), np.float32)
        got = [jax.device_get(decide(p, m.tv, m.fz, f["tokens"][i:i + 64], f["legal"][i:i + 64], f["twice"][i:i + 64], blank)[:2])
               for i in range(0, len(f["best"]) // 64 * 64, 64)]
        new, old = (np.concatenate(x) for x in zip(*got))
        b = f["best"][:len(new), 0]
        print(f"{len(new)} held-out positions: planner {100 * (new == b).mean():.1f}%, rule {100 * (old == b).mean():.1f}%, "
              f"another choice in {100 * (new != old).mean():.1f}%")
        return
    fens = [" ".join(x.split()[:4]) for x in Path(a.openings).read_text().splitlines() if x.strip()][:a.n_openings]
    specs = [{"opening": i, "fen": f, "white": w, "nodes": 0, "uid": 2 * i + (not w)} for i, f in enumerate(fens) for w in (True, False)]
    memory, book, other = Memory(), {}, [0, 0]
    blank = np.asarray(p[[v.name for v in plan.trainable_variables].index("blank")], np.float32) if notes else np.zeros((1, 256), np.float32)

    def pick(tokens, legal, uid):
        _, first = np.unique(uid, return_index=True)                  # groups may be repeated to fill the batch
        first = first[(uid[first] >= 0) & (legal[first, 0] >= 0)]
        twice = np.zeros((len(uid), 8, 2), np.uint32)
        twice[first] = memory.look(uid[first], tokens[first])
        n = np.stack([book.get(int(u), blank) for u in uid])
        new, old, n = jax.device_get(decide(p, m.tv, m.fz, tokens, legal, twice, n))
        mine = (tokens[:, 67] & 1) == (uid & 1)                       # even number: the planner is White
        if kept:
            book.update({int(uid[i]): n[i] for i in first if mine[i]})
        other[0] += int((new != old)[first].sum())
        other[1] += len(first)
        return np.where(mine, new, old)
    pick.by_game = True
    out = paths.MATCHES / a.name
    out.mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps(vars(a), indent=1))
    (out / "players.json").write_text(json.dumps(["planner_vs_rule"]))
    t = time.time()
    with gzip.open(out / "planner_vs_rule.part", "wt") as f:
        def keep(r):
            f.write(json.dumps({**r, "score": r["score"] if r["white"] else 1 - r["score"]}) + "\n")
        play_match(pick, specs, str(paths.stockfish_path()), a.workers, a.group, a.max_groups, sink=keep, rep=True,
                   report=lambda s, t: print(f"  {s['games']}/{len(specs)} games, {t:.0f}s, {s['positions'] / t:.1f} moves/s", flush=True))
    (out / "planner_vs_rule.part").replace(out / "planner_vs_rule.jsonl.gz")
    res = summarize(out, 4000)
    (out / "summary.json").write_text(json.dumps(res, indent=1))
    show(res)
    q = res["players"]["planner_vs_rule"]["rungs"][0]
    print(f"{time.time() - t:.0f}s; they disagreed in {100 * other[0] / max(other[1], 1):.1f}% of positions; mark (whole interval above 0): "
          f"{'PASSED' if q['ci95'][0] > 0 else 'FAILED'}", flush=True)


if __name__ == "__main__":
    main()
