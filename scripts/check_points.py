"""Is an advantage worth fewer points when only a few pieces or pawns are left? If so, the player should choose for points and not for win chances (docs/IMAGINATION.md, "Points instead of win chances").

    python scripts/check_points.py look --match think_vs_best                                          Stockfish looks at every third board of a match
    python scripts/check_points.py read --matches think_vs_best,school_vs_best --matches think_vs_stockfish

Points of a board = logistic(steepness * log odds of its win chance + lead of the better player). It matters how the boards are counted: a drawn endgame lasts long, so all its boards together make every advantage
in an endgame look worthless. For the choice of a move only the moment counts at which a game enters such an endgame: one board a game.
"""
from __future__ import annotations

import argparse
import gzip
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from chessr import paths  # noqa: E402

LOOKED = ("game", "ply", "v", "score", "men", "pawns", "quiet")
CUTS = (("pieces", "men", (26, 20, 14, 10, 8, 6, 5)), ("pawns", "pawns", (12, 8, 5, 3, 2, 1, 0)))


def _game(job):
    """Every third board of a game, always from the new player's side: half-move, win chance, points in the end, pieces, pawns, half-moves without a capture or a pawn's move."""
    import chess
    import make_practice
    i, g, nodes = job
    b, out = chess.Board(g["fen"] + " 0 1"), []
    make_practice.ENGINE.say("ucinewgame")
    for k, u in enumerate([*g["moves"].split(), None]):
        if k % 3 == i % 3 and any(b.legal_moves) and not b.is_insufficient_material():
            v = make_practice.ask(b.fen(), nodes)[0]
            out.append((i, k, v if b.turn == g["white"] else 1 - v, g["score"], chess.popcount(b.occupied), chess.popcount(b.pawns), b.halfmove_clock))
        if u:
            b.push_uci(u)
    return out


def look(a):
    import make_practice
    t, file = time.time(), sorted((paths.MATCHES / a.match).glob("new_vs_*.jsonl.gz"))[0]
    G = [json.loads(x) for x in gzip.open(file, "rt")]
    with mp.get_context("spawn").Pool(a.workers, make_practice._start, (a.nodes, 32)) as pool:
        x = np.array([r for rows in pool.imap_unordered(_game, [(i, g, a.nodes) for i, g in enumerate(G)], chunksize=4) for r in rows], np.float32)
    out = paths.RUNS / "points" / f"{a.match}.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **{k: x[:, i] for i, k in enumerate(LOOKED)})
    print(f"{a.match}: {len(x):,} boards of {len(G):,} games, {(time.time() - t) / 60:.1f} min", flush=True)


def steepness(odds, score, match, weight=None) -> float:
    """What the log odds of a win chance have to be multiplied with, after the better player's lead (one number a match) is taken out."""
    from scipy.optimize import minimize
    A = np.c_[odds, match[:, None] == np.unique(match)] * 1.0
    w = np.ones(len(odds)) if weight is None else weight

    def f(c):
        z = A @ c
        return (w * (np.logaddexp(0, z) - score * z)).sum() / w.sum() + 1e-4 * (c @ c), A.T @ (w * (1 / (1 + np.exp(-z)) - score)) / w.sum() + 2e-4 * c
    return minimize(f, np.r_[1.0, np.zeros(A.shape[1] - 1)], jac=True, method="L-BFGS-B").x[0]


def entered(which, game, ply) -> np.ndarray:
    """The first board of each game for which it holds."""
    i = np.flatnonzero(which)
    i = i[np.lexsort((ply[i], game[i]))]
    return i[np.unique(game[i], return_index=True)[1]]


def read(a):
    rng = np.random.default_rng(0)
    for names in a.matches:
        D = []
        for m, name in enumerate(names.split(",")):
            with np.load(paths.RUNS / "points" / f"{name}.npz") as z:
                D.append({k: z[k] for k in LOOKED} | {"match": np.full(len(z["v"]), m)})
            D[-1]["game"] = D[-1]["game"] + 1e6 * m
        d = {k: np.concatenate([x[k] for x in D]) for k in D[0]}
        v = np.clip(d["v"], 0.003, 0.997)
        d["odds"] = np.log(v / (1 - v))
        print(f"{names}: {len(v):,} boards of {len(np.unique(d['game'])):,} games, steepness {steepness(d['odds'], d['score'], d['match']):.2f}")
        for what, key, cuts in CUTS:
            for c in cuts:
                all_, one = np.flatnonzero(d[key] <= c), entered(d[key] <= c, d["game"], d["ply"])
                s = [steepness(d["odds"][one], d["score"][one], d["match"][one], rng.multinomial(len(one), np.full(len(one), 1 / len(one))).astype(float)) for _ in range(200)]
                print(f"  at most {c:2} {what}: {len(one):5} games, steepness when they get there {steepness(*(d[k][one] for k in ('odds', 'score', 'match'))):.2f} [{np.quantile(s, 0.025):.2f}, {np.quantile(s, 0.975):.2f}]; "
                      f"all {len(all_):6,} boards {steepness(*(d[k][all_] for k in ('odds', 'score', 'match'))):.2f}", flush=True)
        for low, high in ((0, 4), (5, 14), (15, 29), (30, 100)):
            q = (d["quiet"] >= low) & (d["quiet"] <= high)
            print(f"  {low:2} to {high:3} quiet half-moves before: {q.sum():6,} boards, steepness {steepness(d['odds'][q], d['score'][q], d['match'][q]):.2f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["look", "read"])
    ap.add_argument("--match", default="", help="with look: a folder of data/matches")
    ap.add_argument("--matches", action="append", default=[], help="with read: matches that are judged together, a,b")
    ap.add_argument("--nodes", type=int, default=10_000)
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    {"look": look, "read": read}[a.what](a)


if __name__ == "__main__":
    main()
