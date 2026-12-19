"""Two looping planners against each other, best choices always (docs/IMAGINATION.md, step 5).

    python scripts/duel_loops.py --name loops_vs_A --new data/runs/plan_loops/L.npz:4 --old data/runs/plan_wins/A.npz:0

A side is <weights>:<loops>. Planner A's own file at 0 loops plays exactly as planner A. Result: data/matches/<name>/ as
written by scripts/arena.py (score of the new one). --mark: Elo it has to reach.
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
    from chessr.dreamlearn import N_TWICE, Memory
    from chessr.looplearn import LoopLearner
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--new", required=True)
    ap.add_argument("--old", required=True)
    ap.add_argument("--base", default=str(paths.RUNS / "rl_long/last.keras"))
    ap.add_argument("--imagination", default=str(paths.RUNS / "imagine_gpu/winner"))
    ap.add_argument("--openings", default=str(paths.EVAL / "book_10ply.epd"))
    ap.add_argument("--n-openings", type=int, default=500)
    ap.add_argument("--mark", type=float, default=0.0)
    ap.add_argument("--max-loops", type=int, default=8)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--group", type=int, default=32)
    ap.add_argument("--max-groups", type=int, default=1)
    ap.add_argument("--precision", default="float32")
    a = ap.parse_args()
    sides = {n: (x.rsplit(":", 1)[0], int(x.rsplit(":", 1)[1])) for n, x in (("new", a.new), ("old", a.old))}
    Lr = LoopLearner(a.base, a.imagination, {n: p for n, (p, _) in sides.items()}, a.precision, K=a.max_loops)
    memory = Memory()
    fens = [" ".join(x.split()[:4]) for x in Path(a.openings).read_text().splitlines() if x.strip()][:a.n_openings]
    specs = [{"opening": i, "fen": f, "white": w, "nodes": 0, "uid": 2 * i + (not w)} for i, f in enumerate(fens) for w in (True, False)]

    def pick(tokens, legal, uid):
        _, first = np.unique(uid, return_index=True)                  # groups may be repeated to fill the batch
        first = first[(uid[first] >= 0) & (legal[first, 0] >= 0)]
        twice = np.zeros((len(uid), N_TWICE, 2), np.uint32)
        twice[first] = memory.look(uid[first], tokens[first])
        arm = ((tokens[:, 67] & 1) != (uid & 1)).astype(np.int32)     # even number: the new one (0) is White
        moves = []
        for j, (n, (_, k)) in enumerate(sides.items()):
            moves.append(Lr.act(n, k, tokens, legal, twice, greedy=True)[0] if (arm == j).any() else np.zeros(len(uid), np.int16))
        return np.where(arm == 0, moves[0], moves[1])
    pick.by_game = True
    out = paths.MATCHES / a.name
    out.mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps(vars(a), indent=1))
    (out / "players.json").write_text(json.dumps(["new_vs_old"]))
    t = time.time()

    def sink_to(f):
        def keep(r):
            f.write(json.dumps({**r, "score": r["score"] if r["white"] else 1 - r["score"]}) + "\n")
            memory.forget(r["uid"])
        return keep
    with gzip.open(out / "new_vs_old.part", "wt") as f:
        play_match(pick, specs, str(paths.stockfish_path()), a.workers, a.group, a.max_groups, sink=sink_to(f), rep=True,
                   report=lambda s, t: print(f"  {s['games']}/{len(specs)} games, {t:.0f}s", flush=True))
    (out / "new_vs_old.part").replace(out / "new_vs_old.jsonl.gz")
    res = summarize(out, 4000)
    (out / "summary.json").write_text(json.dumps(res, indent=1))
    show(res)
    q = res["players"]["new_vs_old"]["rungs"][0]
    ok = q["elo_vs_rung"] >= a.mark and q["ci95"][0] > 0
    (out / "verdict.json").write_text(json.dumps({"elo": q["elo_vs_rung"], "ci95": q["ci95"], "mark": a.mark, "passed": bool(ok)}))
    print(f"{a.name}: {q['elo_vs_rung']:+.1f} [{q['ci95'][0]:+.1f}, {q['ci95'][1]:+.1f}], {time.time() - t:.0f}s; mark (+{a.mark:g} Elo, whole interval above 0): "
          f"{'PASSED' if ok else 'FAILED'}", flush=True)


if __name__ == "__main__":
    main()
