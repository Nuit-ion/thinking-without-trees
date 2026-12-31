"""A finer ruler: Stockfish looks much longer at the four candidates of recorded positions (docs/IMAGINATION.md, "Loops that doubt").

    python scripts/finer_labels.py label --record data/runs/thoughts_narrow --part 0/2 --n 3000 --run finer        on a free processor
    python scripts/finer_labels.py stockfish --record data/runs/thoughts_narrow --labels data/runs/finer --workers 2     how many nodes does Stockfish need to choose as well?
    python scripts/finer_labels.py read --labels data/runs/finer data/runs/thoughts_narrow data/runs/thoughts_wide   what the players really give away, without a network

Our labels come from 20,000 nodes a board. Of the mistakes the thinking player seems to make, more than half are none when Stockfish looks for 1,000,000 (scripts/check_mistakes.py). Here the same positions
are measured with both, in openings on which no rule was tried.
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

T0, LEVELS = time.time(), (100, 300, 1000, 3000, 10000, 30000, 100000)


def labels_in(folder):
    """number of the position in the record, both labels of its four candidates (as in positions.npz: with gaps), its opening"""
    parts = [dict(np.load(f)) for f in sorted(Path(folder).glob("finer_*.npz"))]
    return [np.concatenate([p[k] for p in parts]) for k in ("index", "fine", "coarse", "group")]


def _look(job):
    """(position, candidate), the board after it -> our win chance there."""
    import make_practice
    k, fen, over = job
    if over is not None:
        return k, over
    make_practice.ENGINE.say("ucinewgame")
    return k, 1 - make_practice.ask(fen, make_practice.SETTINGS[0])[0]


def label(a):
    import make_practice
    from chessr import encoding as enc, paths
    with np.load(Path(a.record) / "positions.npz") as z:
        d = {k: z[k] for k in z.files}
    back = np.flatnonzero(d["group"] % 5 >= 3)                                    # the openings kept back
    part, of = map(int, a.part.split("/"))
    mine = np.random.default_rng(5).permutation(back)[:a.n][part::of]
    fine, jobs, done = np.full((len(mine), 4), np.nan), [], 0
    out = paths.RUNS / a.run
    out.mkdir(parents=True, exist_ok=True)
    for i, r in enumerate(mine):
        b = enc.decode_board(d["tokens"][r])
        for c, (m, v) in enumerate(zip(d["moves"][r], d["sf"][r])):
            if m >= 0 and np.isfinite(v):
                x = b.copy(stack=False)
                x.push(enc.index_to_move(int(m), b.turn))
                over = None if any(x.legal_moves) and not x.is_insufficient_material() else 1.0 if x.is_checkmate() else 0.5
                jobs.append(((i, c), x.fen(), over))
    left, last = np.bincount([i for (i, _), *_ in jobs], minlength=len(mine)), time.time()

    def keep():
        whole = left == 0
        np.savez_compressed(out / f"finer_{part}.npz", index=mine[whole], fine=fine[whole].astype(np.float32), coarse=d["sf"][mine[whole]].astype(np.float32), group=d["group"][mine[whole]], nodes=a.nodes)
        print(f"[{(time.time() - T0) / 60:.1f} min] {whole.sum():,} of {len(mine):,} positions", flush=True)
    with mp.get_context("spawn").Pool(a.workers, make_practice._start, (a.nodes, 128)) as pool:
        for (i, c), v in pool.imap(_look, jobs):
            fine[i, c], left[i], done = v, left[i] - 1, done + 1
            if time.time() - last > 600:
                last = time.time()
                keep()
            if time.time() - T0 > 60 * a.until:
                break
        pool.terminate()
    keep()


def _plays(job):
    """Which of the candidates Stockfish plays with so many nodes in all, for every level."""
    import chess.engine
    from chessr import encoding as enc, paths
    tokens, moves, there = job
    with chess.engine.SimpleEngine.popen_uci(str(paths.stockfish_path())) as e:
        e.configure({"Hash": 16, "Threads": 1})
        out = []
        for t, m, ok in zip(tokens, moves, there):
            b, at = enc.decode_board(t), np.flatnonzero(ok)
            ms = [enc.index_to_move(int(m[k]), b.turn) for k in at]
            out.append([at[ms.index(e.play(b, chess.engine.Limit(nodes=n), root_moves=ms, game=object()).move)] for n in LEVELS])
    return out


def stockfish(a):
    index, fine, *_ = labels_in(a.labels)
    with np.load(Path(a.record) / "positions.npz") as z:
        tokens, moves = z["tokens"][index], z["moves"][index]
    lots = np.array_split(np.arange(len(index)), a.workers)
    with mp.get_context("spawn").Pool(a.workers) as pool:
        got = np.array([x for y in pool.map(_plays, [(tokens[s], moves[s], np.isfinite(fine[s])) for s in lots]) for x in y])
    np.savez(Path(a.labels) / "stockfish_choices.npz", index=index, chosen=got, levels=LEVELS)
    print(f"{len(index):,} positions, {(time.time() - T0) / 60:.1f} minutes")


def read(a):
    from chessr.thinking import Record, Rule, loops, read_rule, score, unpacked
    from try_thinking import interval
    index, fine, coarse, group = labels_in(a.labels)
    if (f := Path(a.labels) / "stockfish_choices.npz").exists():
        with np.load(f) as z:
            assert (z["index"] == index).all()
            for n, c in zip(z["levels"], z["chosen"].T):
                x, y = (interval(100 * (np.nanmax(v, 1) - v[np.arange(len(v)), c]), group) for v in (coarse, fine))
                print(f"  Stockfish, {n:7,d} nodes a move: coarse {x[0]:.3f} [{x[1]:.3f}, {x[2]:.3f}]   fine {y[0]:.3f} [{y[1]:.3f}, {y[2]:.3f}]")
    front = np.argsort(np.isnan(coarse), 1, kind="stable")                                 # where a candidate is missing, the record has closed the gap
    fine, coarse = (np.take_along_axis(x, front, 1) for x in (fine, coarse))
    off = (fine - np.nanmean(fine, 1, keepdims=True)) - (coarse - np.nanmean(coarse, 1, keepdims=True))
    print(f"{len(index):,} positions; between the moves of a position the coarse labels are {np.sqrt(np.nanmean(off ** 2)):.4f} away from the fine ones")
    rule, rounds = read_rule(a.think)
    for folder in a.records:
        rows = []
        for f in sorted(Path(folder).glob("thoughts_*.npz")):
            with np.load(f) as z:
                x = {k: z[k] for k in z.files}
            i = np.flatnonzero(np.isin(x["index"], index))
            for s in np.split(i, range(512, len(i), 512)):
                if not len(s):
                    continue
                y = unpacked({k: v[s] for k, v in x.items()})
                at = {int(v): k for k, v in enumerate(index)}
                k = np.array([at[int(v)] for v in y["index"]])
                assert np.allclose(coarse[k], y["sf"], atol=1e-3, equal_nan=True), "not the same candidates"
                rec, there = Record(y), np.isfinite(fine[k])
                logp = np.where(there, y["logp"], -np.inf)
                chosen = {"one look": logp.argmax(1)}
                got = list(loops(rec, rule, rounds))
                chosen["today's dream"] = np.where(there, score(next(iter(loops(rec, Rule(), 0)))[0], logp, Rule()), -np.inf).argmax(1)
                chosen["thinking on"] = np.where(there, score(got[-1][0], logp, rule), -np.inf).argmax(1)
                n = np.arange(len(k))
                rows.append({"group": y["group"]} | {(who, name): 100 * (np.nanmax(v[k], 1) - v[k][n, c]) for who, c in chosen.items() for name, v in (("coarse", coarse), ("fine", fine))}
                            | {("Stockfish, coarse", "fine"): 100 * (np.nanmax(fine[k], 1) - fine[k][n, np.nanargmax(coarse[k], 1)])})
        r = {k: np.concatenate([x[k] for x in rows]) for k in rows[0]}
        print(f"\n{folder}: {len(r['group']):,} positions, given away per 100 moves among the four candidates")
        for who in ("one look", "today's dream", "thinking on"):
            c, f = (interval(r[who, name], r["group"]) for name in ("coarse", "fine"))
            print(f"  {who:20s} coarse {c[0]:.3f} [{c[1]:.3f}, {c[2]:.3f}]   fine {f[0]:.3f} [{f[1]:.3f}, {f[2]:.3f}]")
        f = interval(r["Stockfish, coarse", "fine"], r["group"])
        print(f"  whoever always takes the move the coarse labels call best: fine {f[0]:.3f} [{f[1]:.3f}, {f[2]:.3f}]")
        for who in ("one look", "today's dream", "thinking on"):
            f = interval(r[who, "fine"] - r["Stockfish, coarse", "fine"], r["group"])
            print(f"  {who:20s} gives away {f[0]:.3f} [{f[1]:.3f}, {f[2]:.3f}] more than that by the fine labels")
        for name in ("coarse", "fine"):
            before, after = r["today's dream", name], r["thinking on", name]
            d = interval(before - after, r["group"])
            print(f"  thinking on gives away less by the {name} labels: {d[0]:+.3f} [{d[1]:+.3f}, {d[2]:+.3f}], that is {d[0] / before.mean():.0%} less")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["label", "stockfish", "read"])
    ap.add_argument("records", nargs="*")
    ap.add_argument("--record")
    ap.add_argument("--labels")
    ap.add_argument("--think", default=str(Path(__file__).resolve().parent.parent / "configs/think.json"))
    ap.add_argument("--part", default="0/1")
    ap.add_argument("--n", type=int, default=3000)
    ap.add_argument("--nodes", type=int, default=1_000_000)
    ap.add_argument("--until", type=float, default=150, help="minutes")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--run", default="finer")
    a = ap.parse_args()
    {"label": label, "stockfish": stockfish, "read": read}[a.what](a)


if __name__ == "__main__":
    main()
