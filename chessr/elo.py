"""Maximum-likelihood Elo ratings from game results (Bradley-Terry / logistic, draws = half points),
with a weak prior of one virtual draw per played pairing so 100% scores stay finite, and
bootstrap confidence intervals over games."""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np

_C = np.log(10) / 400.0


def read_pgn_results(pgn_path: str | Path) -> list[tuple[str, str, float]]:
    import chess.pgn

    games = []
    with open(pgn_path, encoding="utf-8", errors="replace") as fh:
        while True:
            h = chess.pgn.read_headers(fh)
            if h is None:
                break
            res = {"1-0": 1.0, "0-1": 0.0, "1/2-1/2": 0.5}.get(h.get("Result", "*"))
            if res is not None:
                games.append((h["White"], h["Black"], res))
    return games


def fit(games, anchor: str, prior_draws: float = 1.0, players: list[str] | None = None) -> dict[str, float]:
    players = players or sorted({g[0] for g in games} | {g[1] for g in games})
    idx = {p: i for i, p in enumerate(players)}
    n = len(players)
    # aggregate: score[i, j] = points i scored vs j, count[i, j] = games
    score = np.zeros((n, n))
    count = np.zeros((n, n))
    for w, b, s in games:
        i, j = idx[w], idx[b]
        score[i, j] += s
        score[j, i] += 1 - s
        count[i, j] += 1
        count[j, i] += 1
    played = count > 0
    score += 0.5 * prior_draws * played
    count += prior_draws * played

    r = np.zeros(n)
    a = idx[anchor]
    free = [i for i in range(n) if i != a]
    for _ in range(100):
        d = r[:, None] - r[None, :]
        p = 1.0 / (1.0 + np.exp(-_C * d))
        grad = _C * (score - count * p).sum(1)
        w = _C * _C * count * p * (1 - p)
        hess = -np.diag(w.sum(1)) + w
        g, H = grad[free], hess[np.ix_(free, free)]
        step = np.linalg.solve(H, -g)
        r[free] += step
        if np.abs(step).max() < 1e-6:
            break
    return {p: float(r[idx[p]]) for p in players}


def bootstrap_samples(games, anchor: str, n: int = 300, seed: int = 0, prior_draws: float = 1.0):
    """Ratings refit on n resamples of the games: {player: np.array(n)}."""
    rng = np.random.default_rng(seed)
    players = sorted({g[0] for g in games} | {g[1] for g in games})
    samples = defaultdict(list)
    for _ in range(n):
        pick = rng.integers(0, len(games), len(games))
        res = fit([games[i] for i in pick], anchor, prior_draws, players)
        for k, v in res.items():
            samples[k].append(v)
    return {k: np.array(v) for k, v in samples.items()}


def ci(x: np.ndarray, level: float = 95.0) -> tuple[float, float]:
    lo = (100 - level) / 2
    return float(np.percentile(x, lo)), float(np.percentile(x, 100 - lo))


def pair_table(games):
    t = defaultdict(lambda: [0.0, 0])
    for w, b, s in games:
        a_, b_ = sorted((w, b))
        t[(a_, b_)][0] += s if w == a_ else 1 - s
        t[(a_, b_)][1] += 1
    return {f"{a} vs {b}": {"score": v[0], "games": v[1], "pct": round(v[0] / v[1], 3)} for (a, b), v in sorted(t.items())}
