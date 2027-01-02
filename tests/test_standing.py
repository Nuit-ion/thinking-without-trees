"""Where a player stands on our ladder (scripts/standing.py), from games whose answer is known."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from standing import LADDER, elo, rating, standing  # noqa: E402


def test_the_rating_explains_the_points():
    levels = [LADDER[n] for n in (1000, 3000, 10000)]
    for true in (-300, 250, 665, 1500):
        games = np.array([400, 400, 200])
        points = games / (1 + 10 ** ((np.array(levels) - true) / 400))
        assert rating(points, games, levels) == pytest.approx(true, abs=0.01)
    assert elo(0.5) == 0 and elo(0.75) == pytest.approx(190.85, abs=0.01) and elo(0.25) == pytest.approx(-elo(0.75))


def test_a_match_against_two_levels():
    rng, games = np.random.default_rng(3), []
    for o in range(300):
        for white in (True, False):
            for n in (3000, 10000):
                p = 1 / (1 + 10 ** ((LADDER[n] - 600) / 400))
                x = rng.random()
                score = 1.0 if x < p - 0.1 else 0.5 if x < p + 0.1 else 0.0
                games.append({"opening": o, "nodes": n, "white": white, "score": score, "reason": "repetition" if score == 0.5 else "checkmate"})
    r = standing(games, draws=400)
    lo, hi = r["between"]
    assert lo < 600 < hi and 30 < hi - lo < 80 and abs(r["rating"] - 600) < 40
    for n, x in r["levels"].items():
        assert x["games"] == 600 == x["won"] + x["drawn"] + x["lost"] and x["between"][0] < x["score"] < x["between"][1] and x["score"] == pytest.approx((x["white"] + x["black"]) / 2)
        assert x["draws"] == {"repetition": x["drawn"]}
    one = standing([g for g in games if g["nodes"] == 3000], draws=50)
    assert one["rating"] == pytest.approx(one["levels"][3000]["alone"], abs=0.01)
