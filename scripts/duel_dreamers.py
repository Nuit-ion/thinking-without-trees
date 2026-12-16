"""The one deciding match after a change: two dreamers against each other (docs/IMAGINATION.md).

    python scripts/duel_dreamers.py --name dreams_vs_rl_long --new data/runs/dreams/last.keras --old data/runs/rl_long/last.keras

Both use the same imagination and the same small dream; each opening is played with both colours, best move always.
Result: data/matches/<name>/ as written by scripts/arena.py (score of the new one).
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("KERAS_BACKEND", "jax")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

from chessr import paths  # noqa: E402


def main():
    from arena import show, summarize
    from chessr.arena import play_match
    from chessr.dreamlearn import DreamLearner, Memory
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--new", required=True)
    ap.add_argument("--old", required=True)
    ap.add_argument("--imagination", default=str(paths.RUNS / "imagine_gpu/winner"))
    ap.add_argument("--openings", default=str(paths.EVAL / "book_10ply.epd"))
    ap.add_argument("--n-openings", type=int, default=200)
    ap.add_argument("--lines", type=int, default=3)
    ap.add_argument("--replies", type=int, default=1)
    ap.add_argument("--plies", type=int, default=2)
    ap.add_argument("--trust", type=float, default=0.03)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--precision", default="float32")
    a = ap.parse_args()
    fens = [" ".join(x.split()[:4]) for x in Path(a.openings).read_text().splitlines() if x.strip()][:a.n_openings]
    specs = [{"opening": i, "fen": f, "white": w, "nodes": 0, "uid": 2 * i + (not w)} for i, f in enumerate(fens) for w in (True, False)]
    new, old = (DreamLearner(p, a.imagination, a.precision, lines=a.lines, replies=a.replies, plies=a.plies, trust=a.trust)
                for p in (a.new, a.old))
    memory = Memory()

    def pick(tokens, legal, uid):
        _, first = np.unique(uid, return_index=True)                  # groups may be repeated to fill the batch
        first = first[(uid[first] >= 0) & (legal[first, 0] >= 0)]
        twice = np.zeros((len(uid), 8, 2), np.uint32)
        twice[first] = memory.look(uid[first], tokens[first])
        x, y = (m.act(tokens, legal, twice, greedy=True)[0] for m in (new, old))
        return np.where((tokens[:, 67] & 1) == (uid & 1), x, y)       # even number: the new one is White
    pick.by_game = True
    out = paths.MATCHES / a.name
    out.mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps(vars(a), indent=1))
    (out / "players.json").write_text(json.dumps(["new_vs_old"]))
    t = time.time()
    with gzip.open(out / "new_vs_old.part", "wt") as f:
        def keep(r):
            f.write(json.dumps({**r, "score": r["score"] if r["white"] else 1 - r["score"]}) + "\n")
        play_match(pick, specs, str(paths.stockfish_path()), a.workers, 64, 8, sink=keep, rep=True,
                   report=lambda s, t: print(f"  {s['games']}/{len(specs)} games, {t:.0f}s", flush=True))
    (out / "new_vs_old.part").replace(out / "new_vs_old.jsonl.gz")
    res = summarize(out, 4000)
    (out / "summary.json").write_text(json.dumps(res, indent=1))
    show(res)
    q = res["players"]["new_vs_old"]["rungs"][0]
    print(f"{time.time() - t:.0f}s; mark (+50 Elo, whole interval above 0): {'PASSED' if q['elo_vs_rung'] >= 50 and q['ci95'][0] > 0 else 'FAILED'}", flush=True)


if __name__ == "__main__":
    main()
