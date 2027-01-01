"""The arithmetic of scripts/probe_teacher.py: a correction is learned from other openings only, and a better teacher is found out."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from probe_teacher import corrected, level  # noqa: E402


def world(seed=0, n=3000, k=6, d=12):
    rng = np.random.default_rng(seed)
    ok = rng.random((n, k)) < 0.9
    ok[:, :2] = True
    return rng, ok, level(rng.normal(size=(n, k, d)), ok), rng.integers(0, 300, n)


def test_level():
    rng, ok, x, _ = world(n=50)
    assert np.allclose(x.sum(1), 0) and (x[~ok] == 0).all()
    y = level(rng.normal(size=ok.shape) + 7, ok)
    assert np.allclose(y.sum(1), 0) and (y[~ok] == 0).all()


def test_what_the_state_shows_is_found_and_nothing_else():
    rng, ok, x, group = world()
    w = rng.normal(size=12) * 0.02
    wrong = level(x @ w + rng.normal(0, 0.05, ok.shape), ok)
    c = corrected(x, wrong, group)
    assert np.sqrt(((c - level(x @ w, ok)) ** 2).mean()) < 0.006                                  # nearly the true one
    nothing = corrected(x, level(rng.normal(0, 0.05, ok.shape), ok), group)
    assert np.sqrt((nothing ** 2).mean()) < 0.004


def test_the_openings_it_is_measured_on_were_not_learned_from():
    rng, ok, x, group = world(n=1200, d=100)
    lucky = level(rng.normal(0, 0.05, ok.shape), ok)                                              # by heart it could be known, but not from the others
    assert ((lucky - corrected(x, lucky, group)) ** 2).sum() > 0.98 * (lucky ** 2).sum()


def test_a_better_teacher_makes_a_better_correction():
    rng, ok, x, group = world(seed=3)
    truth, blind = level(x @ (rng.normal(size=12) * 0.02), ok), level(x @ (rng.normal(size=12) * 0.01), ok)
    noise = [level(rng.normal(0, 0.05, ok.shape), ok) for _ in range(2)]
    off = [((corrected(x, t, group) - truth) ** 2).sum() for t in (truth + blind + noise[0], truth + noise[1])]
    assert off[1] < 0.2 * off[0]
