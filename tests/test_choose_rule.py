"""Which way of thinking goes into the match (scripts/choose_rule.py)."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import choose_rule as cr  # noqa: E402

N, FRESH = 4000, 800


def job(folder, name, better, boards, seed=0, off=None):
    """A job whose new way of thinking gives away `better` less than today's player, and whose own best move is now and then better than what another job knows."""
    rng, todays = np.random.default_rng(seed), np.random.default_rng(99)
    d = folder / name / "data/runs/x"
    d.mkdir(parents=True)
    for where, n in (("held_out", N), ("fresh", FRESH)):
        move, lost = todays.integers(0, 1858, n), todays.exponential(1.0, n)                         # today's player, the same in every job
        new = np.where(rng.random(n) < 0.5, (move + 1 + seed) % 1858, move)
        gain = np.where(new != move, rng.normal(2 * better, 0.5, n), 0)
        top = np.where(rng.random(n) < 0.1, 3.0, 0)                                                  # this job has found a better move there
        if off is not None and where == "held_out":
            move = np.where(np.arange(n) < off, 1857, move)
        np.savez(d / f"choices_{where}.npz", names=["today", "today, thinking"], moves=np.stack([move, new]), away=np.stack([lost + top, lost + top - gain]), group=np.arange(n) // 8)
    (folder / name / "job.log").write_text(f'  today: 206 boards a position; quarters 150\\n  today, thinking: {boards} boards a position; quarters\\n')
    return cr.read(folder / name)


def test_a_job_is_read(tmp_path):
    m = job(tmp_path, "a", 0.1, 180)
    assert m.boards == (206, 180) and m.moves.shape == (2, N + FRESH) and (m.group[:N] >= 0).all() and (m.group[N:] < 0).all()
    assert abs((m.away[0] - m.away[1]).mean() - 0.1) < 0.03


def test_the_better_short_rule_wins_if_it_passes(tmp_path):
    a, b, worse, dear = job(tmp_path, "a", 0.1, 180, 1), job(tmp_path, "b", 0.2, 190, 2), job(tmp_path, "c", -0.1, 150, 3), job(tmp_path, "d", 0.3, 207, 4)
    assert cr.choose([a, b]) == cr.choose([b, a]) == "b"
    assert cr.choose([a, dear]) == "a"                                                               # one board too many
    assert cr.choose([worse]) is None
    assert cr.choose([worse], [b]) == "b"


@pytest.mark.parametrize("better, winner", [(0.15, "long"), (0.115, "short"), (0.05, "short")])
def test_the_long_rule_has_to_earn_its_boards(tmp_path, better, winner):
    short, long = job(tmp_path, "short", 0.1, 180, 1), job(tmp_path, "long", better, 384, 2)
    assert cr.choose([short], [long]) == winner


def test_of_two_long_rules_the_better_one_is_asked(tmp_path):
    short, long, both, worse = job(tmp_path, "short", 0.1, 180, 1), job(tmp_path, "long", 0.15, 384, 2), job(tmp_path, "both", 0.25, 480, 3), job(tmp_path, "worse", -0.1, 480, 4)
    assert cr.choose([short], [long, both]) == cr.choose([short], [both, long]) == "both"
    assert cr.choose([short], [long, worse]) == "long" and cr.choose([short], [worse]) == "short"


def test_jobs_are_compared_by_way_of_todays_player(tmp_path):
    """Each job measures from the best move it knows itself; that must not count."""
    a, b = job(tmp_path, "a", 0.1, 180, 1), job(tmp_path, "b", 0.1, 180, 1)
    assert np.allclose(cr.less(a, b), 0)
    c = job(tmp_path, "c", 0.2, 180, 2)
    gain = lambda m: m.away[0] - m.away[1]                                                           # noqa: E731
    other = c.moves[1] != a.moves[1]
    assert np.allclose(cr.less(c, a)[other], (gain(c) - gain(a))[other]) and not cr.less(c, a)[~other].any()
    d = job(tmp_path, "d", 0.2, 180, 2, off=40)                                                      # on 40 positions rounding made today's player choose another move
    assert np.allclose(cr.less(d, a)[40:], cr.less(c, a)[40:]) and np.allclose(cr.less(d, a)[:40], np.where(other, a.away[1] - d.away[1], 0)[:40])
    with pytest.raises(AssertionError, match="different positions"):
        cr.less(a._replace(group=a.group[::-1]), b)
