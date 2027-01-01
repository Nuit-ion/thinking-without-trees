"""How large should the steps of the next TPU night be? (docs/IMAGINATION.md, "How large the steps should be")

    python scripts/step_size.py data/runs/wide_more/lesson.json

While a lesson's steps are large, the weights jitter about a path, and that hides how far it has come. Running averages of the weights do not jitter. Where their error between the moves fell fastest, over three checks in a
row, the steps had the right size, and the next night's stay that large until four fifths of it are over. An average lags behind: what it shows is where the lesson was a little earlier, and that is taken into account.
If the two averages do not agree within a factor of 1.5, they show nothing clear, and the next night is a cosine as planned.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from chessr.schoollearn import power  # noqa: E402

SPAN, AGREE = 3, 1.5                                            # checks in a row; a factor


def last_round(log: list) -> list:
    """The checks of a lesson's last round; a job may have had two (`--until 150,516`)."""
    begins = [k for k in range(1, len(log)) if log[k]["done"] < log[k - 1]["done"]]
    return log[begins[-1]:] if begins else log


def share(done: float, hold: float) -> float:
    from school import size
    return size(done, hold)


def fastest(done, error, width: float, span: int = SPAN) -> tuple:
    """Over which checks did this average fall fastest? -> (how much of the night was over in the middle of it, for the weights that the average shows; fall a tenth of a night)."""
    done, error = np.asarray(done, float), np.asarray(error, float)
    falls = (error[:-span] - error[span:]) / (done[span:] - done[:-span])
    k, g = int(falls.argmax()), power(width)
    return (g + 1) / (g + 2) * (done[k] + done[k + span]) / 2, falls[k] / 10


def read(lesson: dict) -> float | None:
    """The size of a step for the next night, or None if the averages show nothing clear."""
    log, lr, hold = last_round(lesson["log"]), lesson["settings"]["lr"], lesson["settings"].get("hold") or 0
    names = sorted({w for r in log for w in r.get("averages", {})})
    print(f"{'part of the night':>18s} {'a step':>9s} {'as it is':>9s} " + " ".join(f"{w:>18s}" for w in names))
    for r in log:
        print(f"{r['done']:18.3f} {lr * share(r['done'], hold):9.2e} {r['between candidates']:9.4f} " + " ".join(f"{r['averages'][w]['between candidates']:18.4f}" if w in r.get("averages", {}) else f"{'':18s}" for w in names))
    sizes = []
    for w in names:
        rows = [r for r in log if w in r.get("averages", {})]
        if len(rows) <= SPAN:
            continue
        when, fall = fastest([r["done"] for r in rows], [r["averages"][w]["between candidates"] for r in rows], float(w.split()[-1]))
        if fall <= 0:
            continue
        sizes.append(lr * share(when, hold))
        print(f"{w}: fell fastest, by {fall:.5f} a tenth of the night, when {when:.2f} of it was over and a step was {sizes[-1]:.2e}")
    if len(sizes) < 2 or max(sizes) > AGREE * min(sizes):
        print("nothing clear: the next night is a cosine, as planned")
        return None
    got = float(np.exp(np.mean(np.log(sizes))))
    print(f"the next night: --lr {got:.2g} --hold 0.8")
    return got


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("lesson")
    read(json.loads(Path(ap.parse_args().lesson).read_text()))
