import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))


def test_loop_counts_grow_and_never_grade_the_first_loop():
    from train_baseline import loop_range
    r = [tuple(int(v) for v in loop_range(t, 8000)) for t in range(0, 8000, 100)]
    assert r[0] == (2, 2) and r[-1] == (6, 12)
    assert all(2 <= lo <= hi <= 12 for lo, hi in r) and r == sorted(r)
    assert tuple(int(v) for v in loop_range(5, 8000, k_start=1, k_final=1)) == (1, 1)
