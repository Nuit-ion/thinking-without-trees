"""Which of the new ways of thinking goes into the match? (docs/IMAGINATION.md, "Eight candidates" and "Much longer")

    python scripts/choose_rule.py --short data/kaggle/school_second_mark --short data/kaggle/school_second_mark_four --long data/kaggle/school_second_mark_long [--long data/kaggle/school_second_mark_both]

Every folder holds what one job (plans `second-mark`, `second-mark-four`, `second-mark-long`) has left: the moves that today's player and the new way of thinking choose on the same positions and what
they give away (choices_*.npz), the mark (mark.json), and the log, which says how many boards were pictured. The rules were written down before any of these jobs ran:

- A short rule passes if it gives away less than today's player on the held-out positions, the whole interval above 0, and not more on the fresh ones, and pictures no more boards than today's player.
  Of those that pass, the one that gives away less on all positions together is taken.
- A long one may picture as many boards as it likes. It takes the place of the short one only if it beats today's player in the same way and gives away at least 0.03 less than the short one, the whole interval above 0.
  Of two long ones that beat today's player, the one that gives away less is asked.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import NamedTuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from try_thinking import interval  # noqa: E402

SETS, TODAY, NEW = ("held_out", "fresh"), "today", "today, thinking"


class Mark(NamedTuple):
    """One job. Of every position, for today's player and the new way: the move, what it gives away per 100 moves; the opening (negative for the fresh positions); boards pictured on average."""
    name: str
    moves: np.ndarray
    away: np.ndarray
    group: np.ndarray
    boards: tuple


def read(folder) -> Mark:
    folder = Path(folder)
    got = []
    for s, where in enumerate(SETS):
        with np.load(next(folder.rglob(f"choices_{where}.npz"))) as z:
            i = [list(z["names"]).index(who) for who in (TODAY, NEW)]
            got.append((z["moves"][i], z["away"][i], z["group"] if s == 0 else -1 - z["group"]))
    log = "".join(f.read_text(encoding="utf-8", errors="replace") for f in folder.glob("*.log"))
    boards = [re.search(rf"  {who}: (\d+) boards a position", log) for who in (TODAY, NEW)]
    return Mark(folder.name, *(np.concatenate([g[k] for g in got], -1) for k in range(3)), tuple(int(b[1]) if b else None for b in boards))


def less(a: Mark, b: Mark) -> np.ndarray:
    """How much less the new way of job a gives away than the one of job b, for every position. Each job measures from the best move that it knows itself, so both are first compared with today's player, who is the same in
    both. Only where rounding made even today's player choose two different moves is that not possible."""
    assert np.array_equal(a.group, b.group), "these jobs looked at different positions"
    same = a.moves[0] == b.moves[0]
    return np.where(a.moves[1] == b.moves[1], 0, np.where(same, (b.away[1] - b.away[0]) - (a.away[1] - a.away[0]), b.away[1] - a.away[1]))


def against_today(m: Mark, count_boards: bool) -> bool:
    d, held = m.away[0] - m.away[1], m.group >= 0
    x, fresh = interval(d[held], m.group[held]), interval(d[~held], m.group[~held])
    both = interval(d, m.group)
    cheap = not count_boards or (None not in m.boards and m.boards[1] <= m.boards[0])
    ok = x[1] > 0 and fresh[0] >= 0 and cheap
    print(f"{m.name}: {m.boards[1]} boards instead of {m.boards[0]}; gives away {m.away[1].mean():.3f} instead of {m.away[0].mean():.3f}; less than today's player: held out {x[0]:+.3f} [{x[1]:+.3f}, {x[2]:+.3f}], "
          f"fresh {fresh[0]:+.3f} [{fresh[1]:+.3f}, {fresh[2]:+.3f}], all {both[0]:+.3f} [{both[1]:+.3f}, {both[2]:+.3f}]: {'PASSED' if ok else 'FAILED'}", flush=True)
    return ok


def best_of(marks: list, count_boards: bool) -> Mark | None:
    """Of those that beat today's player, the one that gives away least."""
    best = None
    for m in [m for m in marks if against_today(m, count_boards)]:
        if best is not None:
            d = interval(less(m, best), m.group)
            print(f"{m.name} against {best.name}, on the same positions: {d[0]:+.3f} less given away [{d[1]:+.3f}, {d[2]:+.3f}]", flush=True)
        if best is None or d[0] > 0:
            best = m
    return best


def choose(short: list, long: list = (), least: float = 0.03) -> str | None:
    """The name of the job whose way of thinking goes into the match."""
    best, far = best_of(short, True), best_of(long, False)
    if far is None or best is None:
        return (far or best) and (far or best).name
    d = interval(less(far, best), far.group)
    print(f"{far.name} against {best.name}, on the same positions: {d[0]:+.3f} less given away [{d[1]:+.3f}, {d[2]:+.3f}]; asked for: {least}, the whole interval above 0", flush=True)
    return far.name if d[0] >= least and d[1] > 0 else best.name


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--short", action="append", required=True, help="folder of a job; may be given several times")
    ap.add_argument("--long", action="append", default=[], help="the same for those that may picture more boards")
    a = ap.parse_args()
    marks = [read(f) for f in a.short + a.long]
    for m in marks[1:]:
        print(f"today's player chose the same move in {marks[0].name} and {m.name} on {100 * (marks[0].moves[0] == m.moves[0]).mean():.1f}% of {len(m.group):,} positions", flush=True)
    winner = choose(marks[:len(a.short)], marks[len(a.short):])
    print(json.dumps({"into the match": winner}), flush=True)


if __name__ == "__main__":
    main()
