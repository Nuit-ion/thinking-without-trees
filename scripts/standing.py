"""Where does a player stand on our ladder of Stockfish 19, by its games against several of its levels? (docs/IMAGINATION.md)

    python scripts/standing.py data/matches/think_vs_stockfish/new_vs_stockfish.jsonl.gz

One number for all levels: the rating with which the player would be expected to score as many points as it did. The intervals come from drawing the openings again, each with all of its games.
"""
from __future__ import annotations

import argparse
import gzip
import json
import sys
from collections import Counter

import numpy as np

LADDER = {100: -476, 300: -325, 1000: 0, 3000: 430, 10000: 724, 30000: 943, 100000: 1107}            # Stockfish 19's own rungs, with 1,000 nodes a move = 0 (data/matches/sf_ladder)


def rating(points, games, levels) -> float:
    """points, games: how many at each level. The rating that explains them: the sum of the expected scores is the sum of the points."""
    points, games, levels = (np.asarray(x, float) for x in (points, games, levels))
    lo, hi = levels.min() - 1500, levels.max() + 1500
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if (games / (1 + 10 ** ((levels - mid) / 400))).sum() < points.sum() else (lo, mid)
    return (lo + hi) / 2


def elo(score) -> float:
    return float(-400 * np.log10(1 / np.clip(score, 1e-6, 1 - 1e-6) - 1))


def standing(games: list[dict], draws: int = 4000, seed: int = 0) -> dict:
    nodes, openings = sorted({g["nodes"] for g in games}), sorted({g["opening"] for g in games})
    got, many = np.zeros((2, len(openings), len(nodes)))
    for g in games:
        at = openings.index(g["opening"]), nodes.index(g["nodes"])
        got[at] += g["score"]
        many[at] += 1
    levels, rng = [LADDER[n] for n in nodes], np.random.default_rng(seed)
    again = [(got[i].sum(0), many[i].sum(0)) for i in rng.integers(0, len(openings), (draws, len(openings)))]

    def between(x):
        return [float(v) for v in np.percentile(x, [2.5, 97.5])]
    out = {"rating": rating(got.sum(0), many.sum(0), levels), "between": between([rating(*x, levels) for x in again]), "levels": {}}
    for i, n in enumerate(nodes):
        some, score = [g for g in games if g["nodes"] == n], got[:, i].sum() / many[:, i].sum()
        out["levels"][n] = {"games": len(some), "won": sum(g["score"] == 1 for g in some), "drawn": sum(g["score"] == 0.5 for g in some), "lost": sum(g["score"] == 0 for g in some), "score": score,
                            "between": between([p[i] / m[i] for p, m in again if m[i]]), "elo": elo(score), "alone": LADDER[n] + elo(score), "expected": 1 / (1 + 10 ** ((LADDER[n] - out["rating"]) / 400)),
                            "white": float(np.mean([g["score"] for g in some if g["white"]] or [np.nan])), "black": float(np.mean([g["score"] for g in some if not g["white"]] or [np.nan])),
                            "draws": dict(Counter(g["reason"] for g in some if g["score"] == 0.5).most_common())}
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("games", nargs="+", help="new_vs_stockfish.jsonl.gz of one match, or of several parts")
    read = [json.loads(x) for f in ap.parse_args().games for x in gzip.open(f, "rt", encoding="utf-8")]
    r = standing(read)
    sys.stdout.reconfigure(encoding="utf-8")
    for n, x in r["levels"].items():
        print(f"{n:>6,} nodes a move ({LADDER[n]:+d}): {x['games']} games, {x['won']} won, {x['drawn']} drawn, {x['lost']} lost: {x['score']:.1%} [{x['between'][0]:.1%}, {x['between'][1]:.1%}], {x['elo']:+.0f} Elo, so {x['alone']:+.0f} "
              f"by these games alone; White {x['white']:.1%}, Black {x['black']:.1%}; draws: {x['draws']}")
    print(f"on our ladder, all levels together: {r['rating']:+.0f} [{r['between'][0]:+.0f}, {r['between'][1]:+.0f}]; that would be " + ", ".join(f"{x['expected']:.1%} against {n:,}" for n, x in r["levels"].items()))
