"""How trained planners lose (docs/IMAGINATION.md, step 3c): the costliest own move in each lost game by Stockfish 19,
and whether the better move and the punishing reply were among the moves the model dreams about.

    python scripts/find_collapses.py --matches wins_A_vs_start wins_C_vs_start --games 100
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import random
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

os.environ["KERAS_BACKEND"] = "jax"
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import chess  # noqa: E402
import chess.engine  # noqa: E402
import numpy as np  # noqa: E402

from chessr import encoding as enc  # noqa: E402
from chessr import paths  # noqa: E402


def wp(cp):
    return 1 / (1 + 10 ** (-np.clip(cp, -3000, 3000) / 400))


def judge_game(nodes, g):
    """Own moves of the loser: (game, drop in expected score, value before, after, fen, move, best move, best reply)."""
    b, side, ev, out = chess.Board(g["fen"] + " 0 1"), chess.WHITE if g["white"] else chess.BLACK, [], []
    moves = g["moves"].split()
    with chess.engine.SimpleEngine.popen_uci(str(paths.stockfish_path())) as e:
        e.configure({"Threads": 1, "Hash": 16})
        for u in moves:
            i = e.analyse(b, chess.engine.Limit(nodes=nodes), game=0)
            ev.append((b.fen(), b.turn == side, float(wp(i["score"].pov(side).score(mate_score=10000))), i["pv"][0].uci()))
            b.push_uci(u)
    for k in range(len(moves) - 1):
        if ev[k][1]:
            out.append((ev[k][2] - ev[k + 1][2], ev[k][2], ev[k + 1][2], ev[k][0], moves[k], ev[k][3], ev[k + 1][3]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--matches", nargs="+", required=True)
    ap.add_argument("--games", type=int, default=100, help="lost games per match")
    ap.add_argument("--nodes", type=int, default=30000)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    from chessr.dreamer import Dreamer
    from chessr.lookahead import _log_policy
    rnd, worst, calm = random.Random(0), [], []
    for n in a.matches:
        with gzip.open(paths.MATCHES / n / "new_vs_old.jsonl.gz", "rt") as f:
            lost = [g for g in map(json.loads, f) if g["score"] == 0]
        rnd.shuffle(lost)
        with ProcessPoolExecutor(a.workers) as ex:
            games = list(ex.map(partial(judge_game, a.nodes), lost[:a.games]))
        w = [max(g) for g in games if g]
        print(f"{n}: one move cost 0.3 or more in {np.mean([x[0] >= .3 for x in w]):.0%} of {len(w)} lost games, 0.2 or more in {np.mean([x[0] >= .2 for x in w]):.0%}")
        worst += w
        for g in games:
            quiet = [x for x in g if x[0] < .03 and .15 < x[1] < .85]
            calm += rnd.sample(quiet, min(2, len(quiet)))
    m = Dreamer(paths.RUNS / "rl_long/last.keras", paths.RUNS / "imagine_gpu/winner")

    def rank(boards, moves):
        _, logits, v = m.look(boards)
        return np.array([list(_log_policy(logits[i], b)[0]).index(enc.move_to_index(chess.Move.from_uci(u), b.turn)) + 1
                         for i, (b, u) in enumerate(zip(boards, moves))]), v
    for name, S in (("collapses (0.3 or more)", [x for x in worst if x[0] >= .3]), ("calm moves", calm)):
        if not S:
            continue
        before, after = [chess.Board(x[3]) for x in S], [chess.Board(x[3]) for x in S]
        for b, x in zip(after, S):
            b.push_uci(x[4])
        best, _ = rank(before, [x[5] for x in S])
        reply, v = rank(after, [x[6] for x in S])
        print(f"{name}: {len(S)}; best move among the 4 candidates {(best <= 4).mean():.0%}; best reply among the 2 dreamt {(reply <= 2).mean():.0%}, "
              f"top 4 {(reply <= 4).mean():.0%}; expected score after the move, median: own judge {np.median(1 - v):.2f}, Stockfish {np.median([x[2] for x in S]):.2f}")


if __name__ == "__main__":
    main()
