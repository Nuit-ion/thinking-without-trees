"""The network's exam, for ours and for any other chess program: what is a board worth after one look? (docs/IMAGINATION.md, "Who sees better?")

    python scripts/exam.py take --engine <program> --name leela_256 [--option WeightsFile=... --option Backend=blas] [--nodes 1] [--processes 4] [--minutes 60]
    python scripts/exam.py ours --new wide=data/runs/wide/school.npz,wide_more=data/runs/wide_more/school.npz
    python scripts/exam.py label --nodes 1000000 --share 0/3
    python scripts/exam.py read [--glances data/runs/school/glances.npz --glances ...] [--from data/runs/exam] [--ruler data/runs/exam]

take: the program is asked, by the UCI protocol, about the board after each of the 7,765 moves that step 3d's 2,000 fresh positions were asked about (data/eval/longer/positions.json), with as many nodes as it
may look at. Its answer is the chance of the side that has moved, and a second number, how likely it thinks a draw is. No network of ours has learned from these positions.
ours: our networks take the same exam, once on the real board after the move and once on the picture of it, which is all the player has. The second number is how unsure the network is.
label: a finer ruler. Step 3d's values came from Stockfish with 60,000 nodes a board; here it looks at the same boards with more, on several machines (--share).
read: everybody who has taken it, and the networks of these glances (scripts/test_school.py), against Stockfish's values. Each one's scale is bent to Stockfish's first (fitted on the other half of the positions; where
there is a second number also with both), and what is right or wrong about all moves of a position is taken out, so that only the comparison between the moves counts. Then in pairs: are their mistakes the same,
and how good are they together?
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402

from chessr import paths  # noqa: E402

EXAM, OUT = paths.EVAL / "longer", paths.RUNS / "exam"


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


def over(b):
    """What the side that has moved gets if the game is over, else None."""
    r = b.outcome()
    return None if r is None else 0.5 if r.winner is None else float(r.winner != b.turn)


def chance(score) -> tuple:
    """A program's answer about the board: the chance of the side to move, and of a draw. Who gives wins, draws and losses is taken at its word; centipawns go through a fixed curve, whose form does not matter: `read` bends it."""
    import chess.engine
    if "wdl" in score:
        w = score["wdl"].relative
        return w.expectation(), w.drawing_chance()
    s = score["score"].relative
    return (s.wdl(model="lichess", ply=30).expectation() if isinstance(s, chess.engine.Cp) else float(s > chess.engine.Cp(0))), math.nan


def ask(engine, options, nodes, part, until) -> list:
    import chess
    import chess.engine
    out, engine = [], os.environ.get(engine, engine)                      # STOCKFISH is where a job of Kaggle's has put it
    with chess.engine.SimpleEngine.popen_uci(engine, timeout=300) as e:   # the first answer may take its time: a large network is read then
        missing = [k for k in options if k not in e.options]
        assert not [k for k in missing if k != "UCI_ShowWDL"], f"it does not know {missing}, only {sorted(e.options)}"
        e.configure({k: v for k, v in options.items() if k not in missing})
        for i, j, b in part:
            if time.time() > until:
                break
            r = over(b)
            if r is not None:
                out.append((i, j, r, math.nan, 0))
                continue
            info = e.analyse(b, chess.engine.Limit(nodes=nodes), game=object())
            w, d = chance(info)
            out.append((i, j, 1 - w, d, info.get("nodes", 0)))
    return out


def save(out, name, n, rows, **more):
    """rows: (position, move, value, second number)"""
    value, second = np.full((2, n, 4), np.nan)
    for i, j, v, d in rows:
        value[i, j], second[i, j] = v, d
    Path(out).mkdir(parents=True, exist_ok=True)
    np.savez(Path(out) / f"exam_{name}.npz", value=value, second=second, **more)
    return value


def take(a):
    rows, t = boards(a.positions)[:a.n or None], time.time()
    options = {"UCI_ShowWDL": True, **dict(x.split("=", 1) for x in a.option)}
    with ThreadPoolExecutor(a.processes) as pool:                         # the work is done by the programs, these threads only wait for them
        got = [x for part in pool.map(lambda k: ask(a.engine, options, a.nodes, rows[k::a.processes], t + 60 * a.minutes), range(a.processes)) for x in part]
    looked = [x[4] for x in got]                                          # a program may look at a few more than it was told to
    value = save(a.out, a.name, 1 + max(i for i, _, _ in rows), [x[:4] for x in got], nodes=a.nodes, looked=np.mean(looked))
    print(f"{a.name}: {np.isfinite(value).sum():,} of {len(rows):,} boards with {a.nodes} node{'s' * (a.nodes > 1)} each (by its own count {np.mean(looked):.2f}, at most {max(looked)}) in {time.time() - t:.0f}s, "
          f"mean chance {np.nanmean(value):.3f}", flush=True)


def ours(a):
    os.environ["KERAS_BACKEND"] = "jax"
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
    import chess
    import jax
    import jax.numpy as jnp

    from chessr import encoding as enc
    from chessr.dreamlearn import DreamLearner
    from chessr.imagine import room_for
    from record_thoughts import encoded, facts
    files, rows = dict(x.split("=", 1) for x in a.new.split(",")), boards(a.positions)[:a.n or None]
    m = DreamLearner(a.base, a.imagination, a.precision, valuer=next(iter(files.values())), replies=3, answers=3, rules=a.rules, lead=True, **room_for(*files.values()))
    net, before, moves = m.net, [], []
    for _, _, b in rows:
        b = b.copy()
        u = b.pop()
        before.append(b)
        moves.append(enc.move_to_index(u, b.turn == chess.WHITE))
    before, after, moves = encoded([facts(b) for b in before]), encoded([facts(b) for _, _, b in rows]), np.array(moves, np.int32)

    @jax.jit
    def look(fz, before, move, after):
        """(2, B, 2): the chance of the side that has moved, and how unsure the network is; on the real board, and on the picture of it."""
        said = []
        for z in (net(fz, "encode", after.astype(jnp.int32)), net(fz, "step", [net(fz, "encode", before.astype(jnp.int32)), move])):
            p = jax.nn.softmax(net(fz, "valuer", [z, jnp.zeros((z.shape[0], enc.N_MOVES), jnp.float32)])["value"].astype(jnp.float32), -1)
            c = (jnp.arange(p.shape[-1]) + 0.5) / p.shape[-1]
            w = p @ c
            said.append(jnp.stack([1 - w, jnp.sqrt((p * (c - w[:, None]) ** 2).sum(-1))], -1))
        return jnp.stack(said)
    full, n = np.concatenate([np.arange(len(rows)), np.zeros(-len(rows) % a.batch, int)]), 1 + max(i for i, _, _ in rows)
    for name, f in files.items():
        t, fz = time.time(), m.other(f, True)
        said = np.concatenate([np.asarray(look(fz, before[k], moves[k], after[k])) for k in full.reshape(-1, a.batch)], 1)[:, :len(rows)]
        for way, got in zip(("", "_pictured"), said):
            value = save(a.out, name + way, n, [(i, j, *x) if (r := over(b)) is None else (i, j, r, math.nan) for (i, j, b), x in zip(rows, got.tolist())], nodes=1)
        print(f"{name}: {len(rows):,} boards, real and pictured, in {time.time() - t:.0f}s, mean chance {np.nanmean(value):.3f}, the picture changes the answer by {np.sqrt(np.mean((said[0, :, 0] - said[1, :, 0]) ** 2)):.4f}", flush=True)


def label(a):
    """What the boards are worth when Stockfish looks longer, on the scale of all our labels."""
    import multiprocessing as mp

    import make_practice
    from finer_labels import _look
    k, of = map(int, a.share.split("/"))
    rows, t = boards(a.positions)[:a.n or None], time.time()
    jobs, got, said = [((i, j), b.fen(), over(b)) for i, j, b in rows][k::of], [], 1
    with mp.get_context("spawn").Pool(a.workers or os.cpu_count(), make_practice._start, (a.nodes, 128)) as pool:
        for (i, j), v in pool.imap(_look, jobs):
            got.append((i, j, v))
            if time.time() - t > said * 600:
                said += 1
                print(f"[{(time.time() - t) / 60:.0f} min] {len(got):,} of {len(jobs):,} boards", flush=True)
            if time.time() - t > 60 * a.minutes:
                break
        pool.terminate()
    value = np.full((1 + max(i for i, _, _ in rows), 4), np.nan)
    for i, j, v in got:
        value[i, j] = v
    Path(a.out).mkdir(parents=True, exist_ok=True)
    np.savez(Path(a.out) / f"ruler_{k}.npz", value=value, nodes=a.nodes)
    print(f"{len(got):,} of {len(jobs):,} boards, {a.nodes:,} nodes each, in {(time.time() - t) / 60:.1f} minutes", flush=True)


def ruler(folder, old) -> tuple:
    """The finer values of this folder, as far as they are there, and with how many nodes; without a folder those of step 3d."""
    parts = sorted(Path(folder).glob("ruler_*.npz")) if folder else []
    if not parts:
        return old, 60000
    new = np.full(old.shape, np.nan)
    for f in parts:
        with np.load(f) as z:
            new[np.isfinite(z["value"])], nodes = z["value"][np.isfinite(z["value"])], int(z["nodes"])
    return new, nodes


def bend(T, v, second=None) -> np.ndarray:
    """v on Stockfish's scale: an increasing curve, fitted on the other half of the positions. With a second number, what that says besides is added: a small smooth surface, fitted on the other half, too."""
    c = T.scale(v)
    if second is None:
        return c
    there = np.isfinite(c) & np.isfinite(second)
    u, w = 2 * c - 1, (second - np.nanmean(second[there])) / np.nanstd(second[there])
    X, out = np.stack([u ** i * w ** j for i in range(4) for j in range(3)], -1), c.copy()
    for h in (T.half, ~T.half):
        k, new = there & h[:, None], there & ~h[:, None]
        A, r = X[k], (T.sf - c)[k]
        out[new] += X[new] @ np.linalg.solve(A.T @ A + 1e-3 * len(A) * np.eye(A.shape[1]), A.T @ r)
    return np.clip(out, 0, 1)


def everybody(a) -> dict:
    """{who: (values, second numbers or None)}"""
    ends = {(i, j): r for i, j, b in boards(a.positions) if (r := over(b)) is not None}
    J = {"DeepMind's 9M": (np.load(EXAM / "dm9m.npy"), None)} if (EXAM / "dm9m.npy").exists() else {}
    for path in a.glances:
        with np.load(path) as z:
            J.update({{"today": "before"}.get(k, k) + ("" if len(a.glances) == 1 else f" ({Path(path).parent.name})"): (np.where(z["moves"] >= 0, z[k], np.nan).astype(np.float64), None) for k in z.files if k != "moves"})
    for f in sorted(x for folder in (a.folder or [OUT]) for x in Path(folder).glob("exam_*.npz")):
        with np.load(f) as z:
            J[f.stem.removeprefix("exam_")] = z["value"], z["second"] if np.isfinite(z["second"]).any() else None
    for v, _ in J.values():
        for (i, j), r in ends.items():                                    # the rules say what these are worth; nobody has to look
            v[i, j] = r
    return J


def read(a):
    from review_numbers import Test, ci
    old = np.array([r + [np.nan] * (4 - len(r)) for r in json.loads((EXAM / "labels.json").read_text())], np.float64)
    sf, nodes = ruler(a.ruler, old)
    J = {k: x for k, x in everybody(a).items() if len(x[0]) == len(sf)}
    if a.only:
        J = {k: J[k] for k in a.only.split(",")}
    common = np.isfinite(sf) & np.all([np.isfinite(v) for v, _ in J.values()], 0)
    T, R = Test(np.where(common, sf, np.nan)), {}
    print(f"one look after each move, {common.sum():,} moves of {len(sf):,} positions, against Stockfish with {nodes:,} nodes")
    if sf is not old:
        print(f"    the old ruler's own error between moves, against the new one: {T.between(np.where(common, old, np.nan))[0]:.4f}")
    for k, (v, second) in J.items():
        c = bend(T, np.where(common, v, np.nan))
        R[k] = (c, *T.between(c), T.gives_away(c))
        both = "" if second is None else f"; bent with its second number, too, {T.between(d := bend(T, np.where(common, v, np.nan), second))[0]:.4f}, gives away {100 * T.gives_away(d).mean():.2f}"
        print(f"    {k:28s} error between moves {R[k][1]:.4f} {ci(R[k][2], '.4f')}, gives away {100 * R[k][3].mean():.2f} {ci(100 * R[k][3][T.boot].mean(1))}{both}")

    def off(c):
        e = c - T.sf
        return e - np.nanmean(e, 1, keepdims=True)
    print("in pairs: how much less wrong the second one is, how alike their mistakes are, and the error of their average")
    names = list(R)
    for i, x in enumerate(names):
        for y in names[i + 1:]:
            (cx, ex, qx, gx), (cy, ey, qy, gy) = R[x], R[y]
            p, q = off(cx)[common], off(cy)[common]
            c = (cx + cy) / 2                                             # both are on Stockfish's scale; bending the average once more would only add noise
            (e, b), g, best, rest = T.between(c), T.gives_away(c), *((ex, qx) if ex <= ey else (ey, qy))
            print(f"    {x} -> {y}: {100 * (1 - ey / ex):+.1f}% {ci(100 * (qx - qy) / qx, '+.1f')}, gives away {100 * (gx - gy).mean():+.2f} less {ci(100 * (gx - gy)[T.boot].mean(1))}; "
                  f"alike to {100 * (p * q).sum() / math.sqrt((p * p).sum() * (q * q).sum()):.0f}%; together {e:.4f}, {100 * (1 - e / best):.1f}% less than the better one {ci(100 * (rest - b) / rest, '.1f')}, gives away {100 * g.mean():.2f}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--positions", default=str(EXAM / "positions.json"))
    sub = ap.add_subparsers(dest="what", required=True)
    p = sub.add_parser("take")
    p.add_argument("--engine", required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--option", action="append", default=[])
    p.add_argument("--nodes", type=int, default=1)
    p.add_argument("--processes", type=int, default=1)
    p.add_argument("--minutes", type=float, default=600, help="then it stops, with what it has")
    p.add_argument("--out", default=str(OUT))
    p.add_argument("--n", type=int, default=0)
    p = sub.add_parser("ours")
    p.add_argument("--new", required=True, help="name=weights, several: a=...,b=...")
    p.add_argument("--base", default=str(paths.RUNS / "rl_long/last.keras"))
    p.add_argument("--imagination", default=str(paths.RUNS / "imagine_gpu/winner"))
    p.add_argument("--rules", default=str(paths.RUNS / "fair_rules/rules.npz"))
    p.add_argument("--precision", default="float32")
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--out", default=str(OUT))
    p.add_argument("--n", type=int, default=0)
    p = sub.add_parser("label")
    p.add_argument("--nodes", type=int, default=1_000_000)
    p.add_argument("--share", default="0/1", help="k/n: every n-th board, from the k-th on")
    p.add_argument("--minutes", type=float, default=600, help="then it stops, with what it has")
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--out", default=str(OUT))
    p.add_argument("--n", type=int, default=0)
    p = sub.add_parser("read")
    p.add_argument("--glances", action="append", default=[])
    p.add_argument("--from", dest="folder", action="append", help="where the answers are, several times")
    p.add_argument("--only", help="only these, in this order: a,b,c")
    p.add_argument("--ruler", help="where the finer values are (ruler_*.npz); without it step 3d's")
    a = ap.parse_args(argv)
    {"take": take, "ours": ours, "label": label, "read": read}[a.what](a)


if __name__ == "__main__":
    main()
