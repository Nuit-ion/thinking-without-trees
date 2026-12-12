import numpy as np

from chessr import elo


def test_fit_recovers_known_ratings():
    rng = np.random.default_rng(0)
    true = {"a": 0.0, "b": 200.0, "c": 450.0}
    games = []
    names = list(true)
    for _ in range(6000):
        w, b = rng.choice(names, 2, replace=False)
        p = 1 / (1 + 10 ** (-(true[w] - true[b]) / 400))
        u = rng.random()
        # draws ~ 30% of the time, keeping expected score = p
        d = min(0.3, 2 * min(p, 1 - p))
        s = 0.5 if u < d else (1.0 if u < d + (p - d / 2) else 0.0)
        games.append((str(w), str(b), s))
    r = elo.fit(games, "a", prior_draws=0.0)
    assert abs(r["b"] - 200) < 30 and abs(r["c"] - 450) < 30


def test_perfect_score_is_finite():
    games = [("x", "y", 1.0)] * 50
    r = elo.fit(games, "y")
    assert 300 < r["x"] < 1500
