"""Stockfish looks again (scripts/relabel.py): the same positions in both folders, the old answers as they were, the new ones as a direct question gives them."""
import subprocess
import sys
from pathlib import Path

import chess
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from chessr import encoding as enc, paths  # noqa: E402
import make_practice  # noqa: E402


def position(rng):
    """A position with moves by lot, its 4 candidates, 3 replies to one of them, 3 answers to one of these."""
    b = chess.Board()
    for _ in range(int(rng.integers(6, 40))):
        m = list(b.legal_moves)
        if not m:
            return position(rng)
        b.push(m[int(rng.integers(len(m)))])
    tokens, moves, which = enc.encode_board(b), [], []
    for k in (4, 3, 3):
        m = list(b.legal_moves)
        if not m:
            return position(rng)
        some = [m[i] for i in rng.permutation(len(m))[:k]]
        moves += [enc.move_to_index(x, b.turn) for x in some] + [-1] * (k - len(some))
        which.append(int(rng.integers(len(some))))
        b.push(some[which[-1]])
    return tokens, np.array(moves + which[:2], np.int16)


@pytest.mark.skipif(not Path(paths.stockfish_path()).exists(), reason="no Stockfish here")
def test_both_teachers_say_something_about_the_same_boards(tmp_path):
    rng = np.random.default_rng(4)
    tokens, moves = (np.stack(x) for x in zip(*(position(rng) for _ in range(44))))
    make_practice._start(300, 1, False)
    v, over, line, _ = make_practice._value((None, tokens, moves))[1]
    given = tmp_path / "given/data/practice8"
    given.mkdir(parents=True)
    index = 10 ** 8 + 7 * np.arange(44)
    for f in range(2):
        i = slice(22 * f, 22 * f + 22)
        np.savez(given / f"tempted_{f:04d}.npz", index=index[i], tokens=tokens[i], moves=moves[i], value=v[i], over=over[i], line=line[i], opening=np.full(22, 99, np.uint32), own=np.zeros(22, bool))
    out = tmp_path / "teachers"
    r = subprocess.run([sys.executable, str(ROOT / "scripts/relabel.py"), str(tmp_path / "given"), "--nodes", "2000", "--hash", "4", "--workers", "2", "--shard", "9", "--out", str(out)],
                       capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=300)
    assert not r.returncode, r.stderr[-2000:]
    long, short = ([dict(np.load(f)) for f in sorted((out / name).glob("tempted_*.npz"))] for name in ("long", "short"))
    asked = np.isfinite(v[:, 1:5]).any(1)
    assert len(long) == len(short) == sum(-(-asked[i:i + 22].sum() // 9) for i in (0, 22)) and not list(out.glob("writing*"))
    long, short = ({k: np.concatenate([x[k] for x in y]) for k in y[0]} for y in (long, short))
    for k in ("index", "tokens", "moves", "opening", "own"):
        assert (long[k] == short[k]).all() and long[k].dtype == short[k].dtype
    at = (short["index"] - 10 ** 8) // 7
    assert len(set(at)) == len(at) and set(at) <= set(np.flatnonzero(asked)) and len(at) >= asked.sum() - 3               # one that turns out to be decided is left out
    assert np.array_equal(short["value"], v[at], equal_nan=True) and (short["line"] == line[at][..., :1]).all() and (short["over"] == over[at]).all()
    make_practice._start(2000, 4, False)
    v2, over2, line2, _ = make_practice._value((None, tokens[at], moves[at]))[1]
    assert np.array_equal(long["value"], v2, equal_nan=True) and (long["line"] == line2[..., :1]).all() and (long["over"] == over2).all()
    assert np.nanmax(np.abs(v2 - v[at])) > 0.01                                                                             # and it does make a difference
