"""The size of the next night's steps, read from a lesson's running averages (scripts/step_size.py)."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import step_size as ss  # noqa: E402
from chessr.schoollearn import power  # noqa: E402


def lesson(best, lr=1.5e-4, apart=(1, 1), hold=0.0, checks=16, widths=(0.1, 0.05), before=()):
    """A night that learns fastest while a step is `best` large (for the two averages best * apart). An average shows where the path was, each moment with its weight."""
    t = np.linspace(0, 1, 2001)
    sizes, log = lr * np.array([ss.share(x, hold) for x in t]), []
    paths = [0.0513 - 0.003 * np.cumsum(np.exp(-np.log(np.maximum(sizes, 1e-9) / (best * f)) ** 2 / 0.18)) / 1000 for f in apart]
    for k in range(checks + 1):
        done = k / checks
        r = {"done": done, "between candidates": 0.052}
        if k:
            upto = t <= done + 1e-9
            r["averages"] = {f"average over {w:g}": {"between candidates": float(np.average(p[upto], weights=(t[upto] / done) ** power(w)))} for w, p in zip(widths, paths)}
        log.append(r)
    return {"settings": {"lr": lr, "hold": hold}, "log": [*before, *log]}


@pytest.mark.parametrize("best", [1.2e-4, 9e-5, 6e-5, 4e-5])
def test_the_size_at_which_a_night_learns_fastest_is_found(best):
    assert 0.8 < ss.read(lesson(best)) / best < 1.25


def test_averages_that_disagree_say_nothing(capsys):
    assert ss.read(lesson(1.2e-4, apart=(1, 0.25))) is None
    assert "cosine" in capsys.readouterr().out


def test_only_the_last_round_counts():
    first = lesson(1.3e-4)["log"][:8]
    assert ss.read(lesson(6e-5, before=first)) == pytest.approx(ss.read(lesson(6e-5)))


def test_a_lesson_without_averages_or_too_short_says_nothing():
    d = lesson(6e-5)
    for r in d["log"]:
        r.pop("averages", None)
    assert ss.read(d) is None
    assert ss.read(lesson(6e-5, checks=3)) is None
