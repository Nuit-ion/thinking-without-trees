"""Step 8: what are the centipawns of the other two sources in those of Stockfish 19? (docs/IMAGINATION.md)

    python scripts/fit_curves.py values_500_0.npz [--check values_1234_1.npz]             files of scripts/check_school_data.py

DeepMind's values are Stockfish 16's, those of our own positions come from many versions; the practice, and every check, is valued by Stockfish 19 with 20,000 nodes on the curve
1 / (1 + 10 ** (-centipawns / 400)). A version's centipawns are not the next one's, and not by one factor. Prints the table for chessr/schooldata.py (SCALE) and how
far the values are apart with it. Both sides are noisy, so neither is taken as the truth: boards are sorted by the average of the two, and the
middle of either side in every bin belongs together. Winning and losing count as mirror images. Boards with hardly any pieces are left out of the fit: there the
database looks deeper, and that is no matter of scale.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from chessr.labels import _LICHESS_K  # noqa: E402
from chessr.schooldata import SCALE  # noqa: E402

EDGES = [0, 20, 45, 75, 110, 160, 220, 300, 420, 600, 850, 1300]


def cp(p, k):
    p = np.clip(p.astype(np.float64), 1e-7, 1 - 1e-7)
    return np.log(p / (1 - p)) / k


def win(c):
    return 1 / (1 + 10 ** (-c / 400))


def bend(c, table):
    x, y = table
    return np.sign(c) * (np.interp(np.abs(c), x, y) + np.maximum(np.abs(c) - x[-1], 0))


def fit(a, b):
    table = ((0, 1000), (0, 1200))
    for _ in range(8):
        mid = (bend(a, table) + b) / 2
        side, mid = np.where(mid < 0, -1, 1), np.abs(mid)
        rows = [(np.median((a * side)[w]), np.median((b * side)[w])) for lo, hi in zip(EDGES[1:-1], EDGES[2:]) for w in [(mid >= lo) & (mid < hi)]]
        x, y = np.maximum.accumulate(np.array(rows), 0).T
        table = ((0, *x), (0, *y))
    return tuple(tuple(int(round(v)) for v in t) for t in table)


def samples(files):
    """name, the source's centipawns, Stockfish 19's, pieces left (of 24)"""
    parts = [dict(np.load(f)) for f in files]
    z = {k: np.concatenate([p[k] for p in parts], -1 if k == "stockfish" else 0) for k in parts[0]}
    for name, raw, sf, t in (("DeepMind", z["singles_value"], z["stockfish"][0], z["singles"]), ("database, after a move", z["families_value"], z["stockfish"][1], z["families"]),
                             ("database, the position", z["here_value"], z["stockfish"][2], z["families"])):
        ok, kind = np.isfinite(raw) & np.isfinite(sf), t[:, :64] % 6
        yield name, cp(raw[ok], _LICHESS_K), cp(sf[ok], np.log(10) / 400), (np.isin(kind, (2, 3)).sum(1) + 2 * (kind == 4).sum(1) + 4 * (kind == 5).sum(1))[ok]


def show(files, tables):
    for name, a, b, men in samples(files):
        for what, x in (("as it is", win(a)), ("one factor, 1.25", win(1.25 * a)), ("the table", win(bend(a, tables[name.split(",")[0]])))):
            e, tenth = x - win(b), np.clip(((x + win(b)) * 5).astype(int), 0, 9)
            print(f"{name:24s} {what:18s} apart {np.abs(e).mean():.4f}, root mean square {np.sqrt((e ** 2).mean()):.4f}, shifted {e.mean():+.4f}; by win chance in tenths: "
                  + " ".join(f"{e[tenth == i].mean():+.3f}" for i in range(10)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--check", nargs="*", default=[])
    ap.add_argument("--today", action="store_true", help="no fit: the tables as they are in chessr/schooldata.py")
    a = ap.parse_args()
    S = {n: (x[m > 6], y[m > 6]) for n, x, y, m in samples(a.files)}
    both = tuple(np.concatenate(x) for x in zip(S["database, after a move"], S["database, the position"]))
    tables = SCALE if a.today else {"DeepMind": fit(*S["DeepMind"]), "database": fit(*both)}
    for k, t in tables.items():
        print(f'    "{k}": {t},')
    show(a.files, tables)
    if a.check:
        print("on boards that were not used for it:")
        show(a.check, tables)
