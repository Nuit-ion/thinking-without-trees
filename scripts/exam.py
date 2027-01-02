"""The network's exam for any other chess engine: what is a board worth after one look? (docs/IMAGINATION.md, "Who sees better?")

    python scripts/exam.py take --engine <program> --name leela_256 [--option WeightsFile=... --option Backend=eigen] [--nodes 1] [--processes 4]
    python scripts/exam.py read [--glances data/runs/school/glances.npz --glances ...]

take: the program is asked, by the UCI protocol, about the board after each of the 7,765 moves that step 3d's 2,000 fresh positions were asked about (data/eval/longer/positions.json), with as many nodes as it
may look at; what it answers, as the chance of the side that has moved, goes to data/eval/longer/exam_<name>.npy. No network of ours has learned from these positions.
read: everybody who has taken it, and the networks of these glances (scripts/test_school.py), against Stockfish's values. Each one's scale is bent to Stockfish's first (fitted on the other half of the positions),
and what is right or wrong about all moves of a position is taken out, so that only the comparison between the moves counts. Then in pairs: are their mistakes the same, and how good are they together?
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402

EXAM = ROOT / "data/eval/longer"


def boards(path) -> list:
    """[(position, number of the move, board after it)]"""
    import chess
    out = []
    for i, x in enumerate(json.loads(Path(path).read_text())["fresh"]):
        b = chess.Board(x["fen"] + " 0 1")
        for u in x["moves"]:
            b.push_uci(u)
        for j, u in enumerate(x["candidates"]):
            after = b.copy()
            after.push_uci(u)
            out.append((i, j, after))
    return out


def chance(score) -> float:
    """A program's answer about the board as the chance of the side to move. Who gives wins, draws and losses is taken at its word; centipawns go through a fixed curve, whose form does not matter: `read` bends it."""
    import chess.engine
    if score is None:
        return math.nan
    if "wdl" in score:
        return score["wdl"].pov(score["wdl"].turn).expectation()
    s = score["score"].relative
    return s.wdl(model="lichess", ply=30).expectation() if isinstance(s, chess.engine.Cp) else float(s > chess.engine.Cp(0))


def ask(engine, options, nodes, part) -> list:
    import chess
    import chess.engine
    out = []
    with chess.engine.SimpleEngine.popen_uci(engine, timeout=300) as e:
        e.configure({k: v for k, v in options.items() if k in e.options})
        for i, j, b in part:
            r = b.outcome()
            if r is not None:
                out.append((i, j, 0.5 if r.winner is None else float(r.winner != b.turn)))
                continue
            out.append((i, j, 1 - chance(e.analyse(b, chess.engine.Limit(nodes=nodes), game=object()))))
    return out


def take(a):
    rows = boards(a.positions)[:a.n or None]
    options, t = {"UCI_ShowWDL": True, **dict(x.split("=", 1) for x in a.option)}, time.time()
    with ThreadPoolExecutor(a.processes) as pool:                         # the work is done by the programs, these threads only wait for them
        got = [x for part in pool.map(lambda k: ask(a.engine, options, a.nodes, rows[k::a.processes]), range(a.processes)) for x in part]
    out = np.full((max(i for i, _, _ in rows) + 1, 4), np.nan)
    for i, j, v in got:
        out[i, j] = v
    Path(a.out).mkdir(parents=True, exist_ok=True)
    np.save(Path(a.out) / f"exam_{a.name}.npy", out)
    print(f"{a.name}: {np.isfinite(out).sum():,} boards with {a.nodes} nodes each in {time.time() - t:.0f}s, mean chance {np.nanmean(out):.3f}", flush=True)


def read(a):
    from review_numbers import Test, ci
    sf = np.array([r + [np.nan] * (4 - len(r)) for r in json.loads((EXAM / "labels.json").read_text())], np.float64)
    J = {"DeepMind's 9M": np.load(EXAM / "dm9m.npy")}
    for path in a.glances:
        with np.load(path) as z:
            J.update({{"today": "before"}.get(k, k) + ("" if len(a.glances) == 1 else f" ({Path(path).parent.name})"): np.where(z["moves"] >= 0, z[k], np.nan).astype(np.float64) for k in z.files if k != "moves"})
    J.update({f.stem.removeprefix("exam_"): np.load(f) for f in sorted(EXAM.glob("exam_*.npy")) if len(np.load(f)) == len(sf)})
    common = np.isfinite(sf) & np.all([np.isfinite(v) for v in J.values()], 0)
    T, R = Test(np.where(common, sf, np.nan)), {}
    print(f"one look after each move, {common.sum():,} moves of {len(sf):,} positions")
    for k, v in J.items():
        c = T.scale(np.where(common, v, np.nan))
        R[k] = (c, *T.between(c), T.gives_away(c))
        print(f"    {k:36s} error between moves {R[k][1]:.4f} {ci(R[k][2], '.4f')}, gives away {100 * R[k][3].mean():.2f} {ci(100 * R[k][3][T.boot].mean(1))}")

    def off(c):
        e = c - T.sf
        return e - np.nanmean(e, 1, keepdims=True)
    print("in pairs: how alike their mistakes are, and the error of their average")
    names = list(R)
    for i, x in enumerate(names):
        for y in names[i + 1:]:
            (cx, ex, qx, gx), (cy, ey, qy, gy) = R[x], R[y]
            p, q = off(cx)[common], off(cy)[common]
            c = (cx + cy) / 2                                             # both are on Stockfish's scale; bending the average once more would only add noise
            (e, b), g, best, rest = T.between(c), T.gives_away(c), *((ex, qx) if ex <= ey else (ey, qy))
            print(f"    {x} + {y}: alike to {100 * (p * q).sum() / math.sqrt((p * p).sum() * (q * q).sum()):.0f}%, together {e:.4f}, {100 * (1 - e / best):.1f}% less than the better one {ci(100 * (rest - b) / rest, '.1f')}, "
                  f"gives away {100 * g.mean():.2f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="what", required=True)
    p = sub.add_parser("take")
    p.add_argument("--engine", required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--option", action="append", default=[])
    p.add_argument("--nodes", type=int, default=1)
    p.add_argument("--processes", type=int, default=1)
    p.add_argument("--positions", default=str(EXAM / "positions.json"))
    p.add_argument("--out", default=str(EXAM))
    p.add_argument("--n", type=int, default=0)
    p = sub.add_parser("read")
    p.add_argument("--glances", action="append", default=[])
    a = ap.parse_args()
    {"take": take, "read": read}[a.what](a)
