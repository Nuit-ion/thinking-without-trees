"""Stretches of the model's own games, with what each move is worth (docs/IMAGINATION.md, step 3b).

    python scripts/make_plan_data.py --games data/matches/rl_long_50k/rl_long.jsonl.gz --out data/plan --windows 100000

Each window is `--steps` consecutive moves of the model in one game: the board, its legal moves, boards already seen
twice, and Stockfish's five best moves with the mover's win chance. `late`: the best move of a depth 6 search is not
the final one. Windows from openings below --held-out go to test.npz, the others to train_<n>.npz.
"""
from __future__ import annotations

import argparse
import gzip
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("KERAS_BACKEND", "jax")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import chess  # noqa: E402
import numpy as np  # noqa: E402

from chessr import encoding as enc, paths  # noqa: E402
from chessr.arena import MAX_LEGAL, Game, Uci  # noqa: E402
from chessr.dreamlearn import N_TWICE, board_hash  # noqa: E402
from chessr.labels import cp_to_winprob  # noqa: E402

TOP = 5
_SF = None


def _init(path, nodes):
    global _SF
    _SF = (Uci(path, 32), nodes)
    _SF[0].say(f"setoption name MultiPV value {TOP}")


def worth(fen, n_legal):
    """Five best moves and their win chances for the mover; was the best move of depth 6 another one?"""
    sf, nodes = _SF
    sf.say(f"position fen {fen}\ngo nodes {nodes}")
    lines, early = {}, None
    while True:
        s = sf.p.stdout.readline()
        if not s:
            raise RuntimeError("Stockfish stopped")
        if s.startswith("bestmove"):
            break
        w = s.split()
        if "multipv" not in w or "upperbound" in w or "lowerbound" in w:
            continue
        k, i = int(w[w.index("multipv") + 1]), w.index("score")
        v = cp_to_winprob(int(w[i + 2])) if w[i + 1] == "cp" else float(int(w[i + 2]) > 0)
        lines[k] = (w[w.index("pv") + 1], v)
        if k == 1 and int(w[w.index("depth") + 1]) <= 6:
            early = lines[1][0]
    return [lines[k] for k in sorted(lines)][:min(TOP, n_legal)], early


def window(job):
    g, start, steps = job
    game, rows, mine = Game({"fen": g["fen"], "white": g["white"], "nodes": 1}), [], 0

    def h(b):
        t = enc.encode_board(b)
        return tuple(int(x) for x in board_hash(np.r_[t[:66], t[67] & 1][None])[0])
    count = {h(game.board): 1}
    for u in g["moves"].split():
        if game.models_turn():
            if mine >= start:
                b = game.board
                ids, twice = enc.legal_move_indices(b), np.zeros((N_TWICE, 2), np.uint32)
                again = [k for k, v in count.items() if v >= 2][-N_TWICE:]
                if again:
                    twice[:len(again)] = again
                top, early = worth(b.fen(), len(ids))
                mv, wp = np.full(TOP, -1, np.int16), np.zeros(TOP, np.float32)
                for i, (m, v) in enumerate(top):
                    mv[i], wp[i] = enc.move_to_index(chess.Move.from_uci(m), b.turn), v
                rows.append((enc.encode_board(b, game.repeated()), np.r_[ids, np.full(MAX_LEGAL - len(ids), -1)].astype(np.int16),
                             twice, mv, wp, early is not None and early != top[0][0]))
                if len(rows) == steps:
                    return g["opening"], tuple(np.stack(x) for x in zip(*rows))
            mine += 1
        game.push(chess.Move.from_uci(u))
        k = h(game.board)
        count[k] = count.get(k, 0) + 1
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", required=True)
    ap.add_argument("--out", default=str(paths.DATA / "plan"))
    ap.add_argument("--windows", type=int, default=100_000)
    ap.add_argument("--test-windows", type=int, default=2_000)
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--nodes", type=int, default=40_000)
    ap.add_argument("--held-out", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=max(1, os.cpu_count() - 2))
    ap.add_argument("--shard", type=int, default=5_000)
    a = ap.parse_args()
    out, rng = Path(a.out), np.random.default_rng(3)
    out.mkdir(parents=True, exist_ok=True)
    gs = [json.loads(x) for x in gzip.open(a.games, "rt")]
    n_own = [(g["plies"] + 1) // 2 for g in gs]
    ready = [i for i, n in enumerate(n_own) if n > a.steps + 1]
    test, train = ([i for i in ready if (gs[i]["opening"] < a.held_out) == held] for held in (True, False))
    print(f"{len(train):,} games to learn from, {len(test):,} held out", flush=True)

    def jobs(pool, n):
        for i in rng.choice(pool, n, replace=n > len(pool)):
            yield gs[i], int(rng.integers(0, n_own[i] - a.steps)), a.steps
    names, t0 = ("opening", "tokens", "legal", "twice", "best", "worth", "late"), time.time()
    with mp.get_context("spawn").Pool(a.workers, _init, (str(paths.stockfish_path()), a.nodes)) as pool:
        for name, ids, n in [("test", test, a.test_windows)] + [(f"train_{k:03d}", train, a.shard) for k in range(-(-a.windows // a.shard))]:
            if (out / f"{name}.npz").exists():
                continue
            rows = [r for r in pool.imap_unordered(window, list(jobs(ids, n)), chunksize=4) if r]
            cols = [np.array([r[0] for r in rows], np.int32)] + [np.stack(x) for x in zip(*(r[1] for r in rows))]
            np.savez_compressed(out / f"{name}.tmp.npz", **dict(zip(names, cols)))
            (out / f"{name}.tmp.npz").replace(out / f"{name}.npz")
            print(f"{name}: {len(rows):,} windows, best move comes late in {100 * cols[-1].mean():.1f}% of positions, {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
