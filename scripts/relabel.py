"""A teacher who looks further: Stockfish values boards of an earlier lesson again, for longer (docs/IMAGINATION.md, "The pupil has caught up with its teacher").

    python scripts/relabel.py /kaggle/input --nodes 20000 --share 0/5 --until 690

The tempted_*.npz of a lesson (scripts/school.py) hold positions, the moves that tempted the network there, and what Stockfish said of the eleven boards with few nodes. Here the same positions get answers with
--nodes each. Both are written, position by position in the same places, so that two pupils can learn from the same boards with different answers:

    data/teachers/long/tempted_<share>_<n>.npz      the new answers
    data/teachers/short/tempted_<share>_<n>.npz     the old ones

The files come in an order drawn by lot, every machine takes other ones. Positions that were as good as decided, so that nobody had asked about their moves, are left out.
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import sys
import threading
import time
from pathlib import Path

os.environ.setdefault("KERAS_BACKEND", "jax")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

from chessr import paths  # noqa: E402

KEEP = ("index", "tokens", "moves", "value", "over", "line", "opening", "own")


def _start(nodes, hash_mb):
    import make_practice
    make_practice._start(nodes, hash_mb, False)


def _again(job):
    """The eleven boards of a few positions: win chances, is it over, the best move."""
    import make_practice
    i, tokens, moves = job
    v, over, line, _ = make_practice._value((i, tokens, moves))[1]
    return i, v, over, line[..., :1]


def rows_of(path) -> dict:
    """The rows of a file whose moves somebody had asked about."""
    with np.load(path) as z:
        x = {k: z[k] for k in KEEP}
    x["line"] = x["line"][..., :1]
    some = np.isfinite(x["value"][:, 1:5]).any(1)
    return {k: v[some] for k, v in x.items()}


def both(old: dict, got: dict) -> tuple:
    """old: rows with their answers; got: number of the row -> new answers. The rows that have new ones, with these and with the old ones. A position is left out if the new look
    did not ask about its moves: it turned out to be decided."""
    at = np.array(sorted(i for i, (v, _, _) in got.items() if np.isfinite(v[1:5]).any()), int)
    short = {k: v[at] for k, v in old.items()}
    new = [np.stack([got[i][c] for i in at]) if len(at) else old[k][:0] for c, k in enumerate(("value", "over", "line"))]
    return short | dict(zip(("value", "over", "line"), (x.astype(old[k].dtype) for x, k in zip(new, ("value", "over", "line"))))), short


def main():
    from make_practice import below
    ap = argparse.ArgumentParser()
    ap.add_argument("given", help="where the tempted_*.npz are, any depth below")
    ap.add_argument("--nodes", type=int, default=20_000)
    ap.add_argument("--hash", type=int, default=8, help="megabytes, a processor")
    ap.add_argument("--share", default="0/1")
    ap.add_argument("--until", type=float, default=690, help="minutes")
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--shard", type=int, default=20_000, help="positions in a file")
    ap.add_argument("--out", default=str(paths.DATA / "teachers"))
    ap.add_argument("--most", type=int, default=0, help="only so many positions")
    a = ap.parse_args()
    t0, (k, n), workers, per, out = time.time(), map(int, a.share.split("/")), a.workers or os.cpu_count() or 1, 4, Path(a.out)
    files = [f for f in below(a.given, "tempted_*.npz") if "teachers" not in f.parts]
    files = [files[i] for i in np.random.default_rng(9).permutation(len(files))][k::n]
    for name in ("long", "short"):
        (out / name).mkdir(parents=True, exist_ok=True)
    print(f"{len(files)} files for share {a.share}, {workers} processors, {a.nodes:,} nodes a board", flush=True)
    free, end, waiting = threading.Semaphore(3 * workers), t0 + 60 * a.until, {}

    def jobs():
        """Positions, file by file; `waiting` remembers them until their answers are there."""
        given, number = 0, -1
        for f in files:
            x = rows_of(f)
            for s in range(0, len(x["index"]), a.shard):
                part, number = {c: v[s:s + a.shard] for c, v in x.items()}, number + 1
                waiting[number] = part, {}
                for i in range(0, len(part["index"]), per):
                    free.acquire()
                    if time.time() > end or a.most and given >= a.most:
                        return
                    given += len(part["index"][i:i + per])
                    yield number * a.shard + np.arange(i, min(i + per, len(part["index"]))), part["tokens"][i:i + per], part["moves"][i:i + per]

    done, said, off = 0, time.time(), []

    def write(number):
        part, got = waiting.pop(number)
        if not got:
            return
        long, short = both(part, got)
        for name, x in (("long", long), ("short", short)):
            f = out / name / f"tempted_{k}_{number:04d}.npz"
            np.savez_compressed(out / f"writing_{k}.npz", **x)
            os.replace(out / f"writing_{k}.npz", f)
        d = (long["value"] - short["value"])[np.isfinite(long["value"]) & np.isfinite(short["value"]) & ~long["over"]]
        off.append((len(d), float((d ** 2).sum()), float(d.sum())))
        print(f"[{(time.time() - t0) / 60:.1f} min] file {number}: {len(long['index']):,} positions; {done:,} in all; the answers have moved by {np.sqrt((d ** 2).mean()):.4f}, {d.mean():+.4f} on average, "
              f"another best move on {(long['line'] != short['line'])[np.isfinite(long['value']) & ~long['over']].mean():.1%} of the boards", flush=True)
    with mp.get_context("spawn").Pool(workers, _start, (a.nodes, a.hash)) as pool:
        for i, v, over, line in pool.imap_unordered(_again, jobs()):
            free.release()
            number = int(i[0]) // a.shard
            part, got = waiting[number]
            got.update({int(j) - number * a.shard: (v[r], over[r], line[r]) for r, j in enumerate(i)})
            done += len(i)
            if len(got) == len(part["index"]):
                write(number)
            if time.time() - said > 1200:
                said = time.time()
                print(f"[{(said - t0) / 60:.1f} min] {done:,} positions, {done / (said - t0) * 3600:,.0f} an hour", flush=True)
        pool.terminate()
    for number in list(waiting):                                     # what is not complete counts as well
        write(number)
    if off:
        c, s, m = map(sum, zip(*off))
        print(f"{done:,} positions in {(time.time() - t0) / 60:.0f} minutes; {c:,} boards, moved by {np.sqrt(s / c):.4f}, {m / c:+.4f} on average", flush=True)


if __name__ == "__main__":
    main()
