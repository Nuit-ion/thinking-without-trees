"""How much stronger would the model be with perfect imagination (chessr/lookahead.py)?

    python scripts/eval_lookahead.py positions --model data/runs/rl_long/last.keras --n 4096
    python scripts/eval_lookahead.py games --model ... --lines 3 --replies 3 --plies 4 --trust 0.02 --openings 200

positions: agreement with the deepest known move on held-out positions, for every depth, number of
lines and replies up to the maximum, from one run. `trust` is chosen on the first half and every
number shown is from the second half.
games: the model with look-ahead against itself with one look, each opening with both colours.
--run data/runs/imagine_gpu/winner: look ahead in the model's own pictures (chessr/dreamer.py) instead of
with the rules; the opponent in games stays the same.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from functools import partial
from pathlib import Path

os.environ.setdefault("KERAS_BACKEND", "jax")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import chess  # noqa: E402
import numpy as np  # noqa: E402

from chessr import encoding as enc, paths  # noqa: E402
from chessr.lookahead import choose, ended, imagine  # noqa: E402

TRUST = [0.0, 0.005, 0.01, 0.02, 0.03, 0.05, 0.08, 0.12, 0.2, 0.4]


def positions(a, player):
    rows = list(csv.DictReader(open(paths.EVAL / "positions_depth_valid_8192.csv", newline="")))[:a.n]
    boards = [chess.Board(r["fen"]) for r in rows]
    best = np.array([enc.move_to_index(chess.Move.from_uci(r["best"]), b.turn) for r, b in zip(rows, boards)])
    hard = np.array([r["hard"] == "1" for r in rows])
    parts, t = [], time.time()
    for i in range(0, len(boards), 512):
        parts.append(a.ahead(boards[i:i + 512], a.lines, a.replies, a.plies))
        print(f"  {min(i + 512, len(boards)):,} positions, {time.time() - t:.0f}s", flush=True)
    d = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    if a.out:
        np.savez_compressed(a.out, best=best, hard=hard, **d)
    half = len(best) // 2
    tune, test = np.arange(len(best)) < half, np.arange(len(best)) >= half
    one = d["moves"][:, 0] == best
    print(f"one look: all {100*one[test].mean():.2f}%  depth matters {100*one[test & hard].mean():.2f}%  "
          f"({test.sum():,} positions, {(test & hard).sum():,} hard)")
    for lines in range(2, a.lines + 1):
        seen = (d["moves"][:, :lines] == best[:, None]).any(1)
        print(f"{lines} candidates contain the best move: all {100*seen[test].mean():.1f}%  depth matters {100*seen[test & hard].mean():.1f}%")
        for replies in range(1, a.replies + 1):
            for plies in range(1, a.plies + 1):
                if plies == 1 and replies > 1:
                    continue
                hit = {c: choose(d, lines, replies, plies, c) == best for c in TRUST}
                c = max(TRUST, key=lambda c: hit[c][tune].mean())
                diff = hit[c].astype(float) - one
                se = [100 * diff[m].std() / np.sqrt(m.sum()) for m in (test, test & hard)]
                print(f"  replies {replies}  half-moves {plies}  trust {c:<5}  all {100*hit[c][test].mean():.2f}% "
                      f"({100*diff[test].mean():+.2f} +- {se[0]:.2f})  depth matters {100*hit[c][test & hard].mean():.2f}% "
                      f"({100*diff[test & hard].mean():+.2f} +- {se[1]:.2f})", flush=True)


def games(a, player):
    fens = [" ".join(x.split()[:4]) for x in (paths.EVAL / "book_10ply.epd").read_text().splitlines()][:a.openings]
    live = [dict(opening=i, white=w, b=enc.board_from_fen(f), plies=0) for i, f in enumerate(fens) for w in (True, False)]
    pair, done, t, last = {}, 0, time.time(), time.time()
    while live:
        ahead = [g for g in live if (g["b"].turn == chess.WHITE) == g["white"]]
        look = [g for g in live if (g["b"].turn == chess.WHITE) != g["white"]]
        mv = []
        if ahead:
            d = a.ahead([g["b"] for g in ahead], a.lines, a.replies, a.plies)
            mv += list(zip(ahead, choose(d, a.lines, a.replies, a.plies, a.trust)))
        for i in range(0, len(look), 512):
            logits, _ = player.evaluate([g["b"] for g in look[i:i + 512]])
            mv += list(zip(look[i:i + 512], logits.argmax(-1)))
        for g, m in mv:
            g["b"].push(enc.index_to_move(int(m), g["b"].turn))
            g["plies"] += 1
            r = ended(g["b"])
            if r is None and g["plies"] >= 600:
                r = 0.5
            if r is not None:
                g["over"] = r if (g["b"].turn == chess.WHITE) == g["white"] else 1 - r
                pair.setdefault(g["opening"], []).append(g["over"])
                done += 1
        live = [g for g in live if "over" not in g]
        if time.time() - last > 60 or not live:
            last = time.time()
            s = np.concatenate([np.array(v) for v in pair.values()]) if pair else np.array([0.5])
            print(f"  {done}/{2*len(fens)} games, score {100*s.mean():.1f}%, {time.time() - t:.0f}s", flush=True)
    s = np.array([np.mean(v) for v in pair.values()])
    rng = np.random.default_rng(0)

    def elo(x):
        x = np.clip(x, 1e-3, 1 - 1e-3)
        return 400 * np.log10(x / (1 - x))
    bs = elo(s[rng.integers(0, len(s), (4000, len(s)))].mean(1))
    allg = np.concatenate([np.array(v) for v in pair.values()])
    print(f"look-ahead {'in its own pictures' if a.run else 'with the rules'} ({a.lines} lines, {a.replies} replies, {a.plies} half-moves, trust {a.trust}) against one look: "
          f"{len(allg)} games, win {100*(allg == 1).mean():.1f}% draw {100*(allg == .5).mean():.1f}% score {100*s.mean():.2f}%  "
          f"Elo {elo(s.mean()):+.1f} [{np.percentile(bs, 2.5):+.1f}, {np.percentile(bs, 97.5):+.1f}]")
    if a.out:
        Path(a.out).write_text(json.dumps({"args": {k: v for k, v in vars(a).items() if k != "ahead"}, "pairs": {int(k): v for k, v in pair.items()}}))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["positions", "games"])
    ap.add_argument("--model", required=True)
    ap.add_argument("--k", type=int, default=1)
    ap.add_argument("--lines", type=int, default=4)
    ap.add_argument("--replies", type=int, default=3)
    ap.add_argument("--plies", type=int, default=5)
    ap.add_argument("--trust", type=float, default=0.02)
    ap.add_argument("--n", type=int, default=4096)
    ap.add_argument("--openings", type=int, default=200)
    ap.add_argument("--out")
    ap.add_argument("--run", help="trained imagination; without it the rules show the boards")
    a = ap.parse_args()
    from chessr.inference import ModelPlayer
    player = ModelPlayer(a.model, k=a.k)
    a.ahead = partial(imagine, player.evaluate)
    if a.run:
        from chessr.dreamer import Dreamer, dream
        a.ahead = partial(dream, Dreamer(a.model, a.run))
    {"positions": positions, "games": games}[a.what](a, player)
