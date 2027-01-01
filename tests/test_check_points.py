"""Is an advantage worth fewer points in a small endgame (scripts/check_points.py)?"""
import sys

import numpy as np

from chessr import paths

sys.path.insert(0, str(paths.ROOT / "scripts"))
import check_points  # noqa: E402


def test_long_draws_do_not_make_an_advantage_worthless():
    """Made-up games: everywhere the same steepness, but a drawn endgame lasts ten times as long as a won one. Counted once a game the steepness is found again, counted by boards it is not."""
    rng, n = np.random.default_rng(0), 20_000
    odds, lead = rng.normal(0, 1.5, n), np.where(np.arange(n) % 2, 0.4, -0.3)
    p = 1 / (1 + np.exp(-(1.2 * odds + lead)))
    draw = rng.random(n) < np.minimum(p, 1 - p)                                      # half a point each; the rest is won and lost so that p stays the mean
    score = np.where(draw, 0.5, rng.random(n) < np.clip((p - 0.5 * np.minimum(p, 1 - p)) / (1 - np.minimum(p, 1 - p)), 0, 1))
    long = np.where(draw, 10, 1)
    game = np.repeat(np.arange(n), long)
    ply = np.concatenate([np.arange(k) for k in long])
    order = rng.permutation(len(game))
    game, ply = game[order], ply[order]
    first = check_points.entered(np.ones(len(game), bool), game, ply)
    assert len(first) == n and (ply[first] == 0).all()
    once = check_points.steepness(odds[game[first]], score[game[first]], game[first] % 2)
    often = check_points.steepness(odds[game], score[game], game % 2)
    assert abs(once - 1.2) < 0.06 and often < 0.8
