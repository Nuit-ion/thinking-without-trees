"""The arithmetic of scripts/check_pupils.py: how wrong a network is about the differences between moves, and by how many percent another one is less wrong."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from check_pupils import less, off  # noqa: E402


def test_only_the_differences_between_the_moves_count():
    truth = np.array([[0.5, 0.4, 0.3, np.nan], [0.9, 0.1, np.nan, np.nan], [0.7, np.nan, np.nan, np.nan]])
    e, free, gives = off(truth + 0.1, truth)                                                      # all of them too high by the same
    assert np.allclose(e, 0) and free.tolist() == [2, 1, 0] and np.allclose(gives, 0)
    said = np.array([[0.4, 0.5, 0.3, 0.9], [0.2, 0.4, 0.99, np.nan], [0.1, np.nan, np.nan, np.nan]])
    e, free, gives = off(said, truth)
    assert np.allclose(e, [0.1 ** 2 + 0.1 ** 2, 2 * 0.5 ** 2, 0]) and np.allclose(gives, [0.1, 0.8, 0])       # what is not known does not count, even if the network likes it best


def test_how_much_less_wrong():
    rng = np.random.default_rng(1)
    group, noise = rng.integers(0, 400, 6000), rng.normal(0, 0.06, (6000, 8))
    truth = rng.uniform(0, 1, (6000, 8))
    a, free, _ = off(truth + noise, truth)
    b, *_ = off(truth + 0.97 * noise, truth)
    d, low, high = less(a, b, free, group)
    assert abs(d - 3) < 1e-6 and abs(low - 3) < 1e-6 and abs(high - 3) < 1e-6                     # the same errors, all of them 3% smaller
    c, *_ = off(truth + rng.normal(0, 0.0594, (6000, 8)), truth)
    d, low, high = less(a, c, free, group)
    assert low < d < high and 0 < d < 2 and high - low < 2
    assert np.sqrt(a.sum() / free.sum()) - 0.06 < 5e-4
