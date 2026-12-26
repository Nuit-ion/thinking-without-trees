"""Step 7, the material: boards of our own dreams, what Stockfish says they are worth, and where its best play leads
(docs/IMAGINATION.md).

    python scripts/make_practice.py roots                              here: positions from our own games, in random order
    python scripts/make_practice.py grow  --minutes 300                the dream names the moves it likes
    python scripts/make_practice.py nodes                              how long does Stockfish have to look?
    python scripts/make_practice.py label --part 0/5 --minutes 680     Stockfish values every board

Eleven boards belong to a position ("root"), in this order:
    0       the position itself
    1 - 4   after each of the 4 moves the dream would try
    5 - 7   after one of these moves (by lot) and each of the 3 replies it would expect
    8 - 10  after one of these replies (by lot) and each of our 3 answers it would try
So every root has three groups of boards that compete with each other: 4 candidates, 3 replies, 3 answers. Step 4 valued
all boards of a dream; here every root gives fewer, and there are many more roots.

A position that is as good as decided (win chance below 0.03 or above 0.99: 18% of them, with 1% of what our players give away)
gets all its boards only in one case of four, otherwise only the first.

Kept apart: positions of step 3d's test and their neighbours in whatever game they occur (3 half-moves either way), and all
games of some openings, to see how well it does on games it never learned from.

Files: roots.npz; grown_<n>.npz (the n-th 20,480 roots); valued_<part>_<n>.npz with index (n,: the root's number in roots.npz), tokens (n, 68), opening (n,), own (n,),
moves (n, 12: candidates, replies, answers, which candidate, which reply), value (n, 11: win chance for the side to move there, nan if there is no such
board), over (n, 11), line (n, 11, 8: Stockfish's best play, each move as its mover sees it, -1 after its end),
ahead (n, 11, 3, 68: the boards 2, 4 and 8 half-moves down that line, zeros if it is shorter).
"""
from __future__ import annotations

import argparse
import glob
import gzip
import json
import multiprocessing
import os
import sys
import threading
import time
import zlib
from pathlib import Path

os.environ.setdefault("KERAS_BACKEND", "jax")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import chess  # noqa: E402
import numpy as np  # noqa: E402

from chessr import encoding as enc  # noqa: E402
from chessr import paths  # noqa: E402
from chessr.baselearn import AHEAD, BOARDS, GROUPS, LINE  # noqa: E402

# games of players that dream; the two matches behind step 3d's test are not among them
OWN = ("matches/fair_vs_A", "matches/planner_none_vs_rule", "matches/wins_C_vs_start", "matches/wins_check_A", "matches/wins_check_C",
       "matches/dreamer_sf/dreamer.jsonl.gz", "kaggle/loops_gpu_v3/data/matches/loops_vs_A", "kaggle/loops_match/data/matches/loops_8_vs_2",
       "kaggle/fair_match2_gpu/data/matches/fair2_vs_fair")
ONE_LOOK = ("matches/dreams_r20_one_look", "matches/dreamer_sf/one_look.jsonl.gz", "matches/rl_long_50k")
HELD_OUT = 6                                                   # percent of the openings


def below(folder, name: str) -> list[Path]:
    """The files of this name at any depth below a folder, links followed (Kaggle hands in the output of other jobs in its own way)."""
    return [Path(f) for f in sorted(glob.glob(f"{folder}/**/{name}", recursive=True))]


def held_out(opening) -> np.ndarray:
    """opening: crc32 of the position a game started from."""
    return np.asarray(opening) % 100 < HELD_OUT


# ------------------------------------------------------------------ roots (here)
def games(place):
    p = paths.DATA / place
    for f in [p] if p.is_file() else sorted(p.glob("*.jsonl.gz")):
        with gzip.open(f, "rt") as g:
            yield from map(json.loads, g)


def roots(a, out):
    rng = np.random.default_rng(7)
    apart, met = set(), set()
    for part in json.loads((paths.EVAL / "longer/positions.json").read_text()).values():
        for x in part:
            b = chess.Board(x["fen"] + " 0 1")
            for u in x["moves"]:
                b.push_uci(u)
            apart.add(hash(b._transposition_key()))
    seen, rows, count, t = set(), [], {}, time.time()
    for place in OWN + ONE_LOOK:
        for g in games(place):
            moves, opening = g["moves"].split(), zlib.crc32(" ".join(g["fen"].split()[:4]).encode())
            b, keys, boards = enc.board_from_fen(g["fen"]), [], {}
            want = range(len(moves)) if place in OWN else set(rng.choice(len(moves), min(len(moves), a.per_game), replace=False).tolist()) if moves else ()
            for k in range(len(moves) + 1):
                keys.append(hash(b._transposition_key()))
                if k in want and any(b.legal_moves):
                    boards[k] = enc.encode_board(b, b.is_repetition(2))
                if k < len(moves):
                    b.push_uci(moves[k])
            test = [k for k, h in enumerate(keys) if h in apart]
            met.update(keys[k] for k in test)
            for k, tokens in boards.items():
                if keys[k] not in seen and not any(abs(k - q) <= 3 for q in test):
                    seen.add(keys[k])
                    rows.append((tokens, opening, place in OWN))
                    count[place] = count.get(place, 0) + 1
        print(f"  {place}: {count.get(place, 0):,} positions, {time.time() - t:.0f}s", flush=True)
    order = rng.permutation(len(rows))
    tokens, opening, own = np.stack([r[0] for r in rows])[order], np.array([r[1] for r in rows], np.uint32)[order], np.array([r[2] for r in rows])[order]
    np.savez_compressed(out / "roots.npz", tokens=tokens, opening=opening, own=own)
    print(f"{len(rows):,} roots, {100 * own.mean():.0f}% from our dreaming players' games; {100 * held_out(opening).mean():.1f}% held out "
          f"({len(np.unique(opening[held_out(opening) & own]))} openings of our own games); {len(met):,} of {len(apart):,} test positions occur in these games: "
          "left out with their neighbours", flush=True)


# ------------------------------------------------------------------ grow
def grow(a, out):
    from chessr.baselearn import Grower
    z = np.load(out / "roots.npz")
    tokens, opening, own = z["tokens"][:a.roots], z["opening"][:a.roots], z["own"][:a.roots]
    G, t, made = Grower(a.base, a.imagination, a.rules, a.precision), time.time(), 0
    assert a.first % a.chunk == 0, "whole files only: their number says which roots they hold"
    for n in range(a.first, len(tokens), a.chunk):
        f = out / f"grown_{n // a.chunk:03d}.npz"
        if f.exists():
            continue
        if made and time.time() - t > 60 * a.minutes:
            print("out of time", flush=True)
            break
        x = tokens[n:n + a.chunk]
        full = np.concatenate([x, np.repeat(x[:1], -len(x) % a.batch, 0)])
        lots = np.random.default_rng((7, n)).random((len(full), 2), np.float32)
        moves = np.concatenate([G(full[i:i + a.batch], lots[i:i + a.batch]) for i in range(0, len(full), a.batch)])[:len(x)]
        made += len(x)
        tmp = out / "growing.npz"
        np.savez_compressed(tmp, tokens=x, opening=opening[n:n + a.chunk], own=own[n:n + a.chunk], moves=moves)
        tmp.replace(f)
        print(f"{f.name}: {n + len(x):,} roots, {made / (time.time() - t):.0f} a second, {(moves[:, 9] >= 0).mean():.1%} have all 11 boards", flush=True)


# ------------------------------------------------------------------ label
ENGINE = None


def ask(fen: str, nodes: int):
    """Win chance for the side to move and Stockfish's best line."""
    ENGINE.say(f"position fen {fen}\ngo nodes {nodes}")
    last = None
    while True:
        s = ENGINE.p.stdout.readline()
        if not s:
            raise RuntimeError("Stockfish stopped")
        if s.startswith("bestmove"):
            break
        if " pv " in s and "bound" not in s:
            last = s
    w = last.split()
    i = w.index("score")
    cp = int(w[i + 2]) if w[i + 1] == "cp" else 10000 if int(w[i + 2]) > 0 else -10000
    return 1 / (1 + 10 ** (-max(-3000, min(3000, cp)) / 400)), w[w.index("pv") + 1:]


def boards_of(tokens, moves) -> list:
    """The eleven boards of a root (None: there is no such board)."""
    root = enc.decode_board(tokens)
    out = [root] + [None] * (BOARDS - 1)

    def after(b, m):
        if b is None or m < 0:
            return None
        mv = enc.index_to_move(int(m), b.turn)
        if mv not in b.legal_moves:                            # the dream believes in a forbidden move now and then
            return None
        c = b.copy(stack=False)
        c.push(mv)
        return c
    for j in range(4):
        out[1 + j] = after(root, moves[j])
    for j in range(3):
        out[5 + j] = after(out[1 + moves[10]], moves[4 + j])
    for j in range(3):
        out[8 + j] = after(out[5 + moves[11]], moves[7 + j])
    return out


def value_root(tokens, moves, nodes: int, all_boards: bool = False, later: bool = True):
    """later: also the boards 2, 4 and 8 half-moves later (only the jump of step 7 needed them)."""
    value, over = np.full(BOARDS, np.nan, np.float32), np.zeros(BOARDS, bool)
    line, ahead = np.full((BOARDS, LINE), -1, np.int16), np.zeros((BOARDS, len(AHEAD) * later, 68), np.uint8)
    ENGINE.say("ucinewgame")
    for i, b in enumerate(boards_of(tokens, moves)):
        if b is None:
            continue
        if not any(b.legal_moves) or b.is_insufficient_material():
            value[i], over[i] = 0.0 if b.is_checkmate() else 0.5, True
            continue
        value[i], pv = ask(b.fen(), nodes)
        c = b.copy(stack=False)
        for p, u in enumerate(pv[:LINE]):
            m = chess.Move.from_uci(u)
            line[i, p] = enc.move_to_index(m, c.turn)
            if not later:                                      # the best move is all that is asked for
                break
            c.push(m)
            if p + 1 in AHEAD:
                ahead[i, AHEAD.index(p + 1)] = enc.encode_board(c)
        if i == 0 and not all_boards and not 0.03 <= value[0] <= 0.99 and zlib.crc32(tokens.tobytes()) % 4:
            break
    return value, over, line, ahead


def _start(nodes, hash_mb: int = 4, later: bool = True):
    global ENGINE, SETTINGS
    from chessr.arena import Uci
    ENGINE, SETTINGS = Uci(str(paths.stockfish_path()), hash_mb), (nodes, hash_mb, later)


def _value(job):
    i, tokens, moves = job
    out, (nodes, _, later) = [], SETTINGS
    for t, m in zip(tokens, moves):
        try:
            out.append(value_root(t, m, nodes, later=later))
        except Exception as e:                                 # one position must not end twelve hours of work
            print("left out:", enc.decode_board(t).fen(), repr(e)[:80], flush=True)
            _start(*SETTINGS)
            out.append((np.full(BOARDS, np.nan, np.float32), np.zeros(BOARDS, bool), np.full((BOARDS, LINE), -1, np.int16),
                        np.zeros((BOARDS, len(AHEAD) * later, 68), np.uint8)))
    return i, tuple(np.stack(x) for x in zip(*out))


def label(a, out):
    k, n = map(int, a.part.split("/"))
    parts = [{"index": int(f.stem.split("_")[1]) * a.chunk + np.arange(len(z["own"])), **z} for f in below(a.grown or out, "grown_*.npz") for z in [dict(np.load(f))]]
    d = {c: np.concatenate([p[c] for p in parts]) for c in parts[0]}
    mine = np.flatnonzero((d["index"] >= a.first) & (d["index"] < a.roots))[k::n]
    d = {c: x[mine] for c, x in d.items()}
    del parts
    old = sorted(out.glob(f"valued_{k:02d}_*.npz")) + (below(a.known, "valued_*.npz") if a.known else [])       # interrupted before: go on
    if old:
        todo = ~np.isin(d["index"], np.concatenate([np.load(f)["index"] for f in old]))
        d = {c: x[todo] for c, x in d.items()}
    workers, per = a.workers or os.cpu_count() or 1, 8
    free, t, end = threading.Semaphore(3 * workers), time.time(), time.time() + 60 * a.minutes
    print(f"{len(d['own']):,} roots for part {a.part}, {workers} workers, {a.nodes} nodes a board", flush=True)

    def jobs():
        for i in range(0, len(d["own"]), per):
            free.acquire()
            if time.time() > end:
                return
            yield np.arange(i, min(i + per, len(d["own"]))), d["tokens"][i:i + per], d["moves"][i:i + per]
    rows, done, shard, said, boards = [], 0, len(old), time.time(), 0

    def write():
        nonlocal rows, shard
        if not rows:
            return
        i = np.concatenate([r[0] for r in rows])
        order = np.argsort(i)
        v = [np.concatenate([r[1][c] for r in rows])[order] for c in range(4)]
        tmp = out / f"writing_{k}.npz"
        np.savez_compressed(tmp, **{c: x[i[order]] for c, x in d.items()}, **dict(zip(("value", "over", "line", "ahead"), v)))
        tmp.replace(out / f"valued_{k:02d}_{shard:03d}.npz")
        rows, shard = [], shard + 1
    pool = multiprocessing.Pool(workers, _start, (a.nodes,))
    for r in pool.imap_unordered(_value, jobs()):
        free.release()
        rows.append(r)
        done += len(r[0])
        boards += int((np.isfinite(r[1][0]) & ~r[1][1]).sum())
        if sum(len(x[0]) for x in rows) >= a.shard:
            write()
        if time.time() - said > 600:
            said = time.time()
            print(f"  {(said - t) / 60:.0f} min: {done:,} roots, {boards:,} boards, {boards / (said - t):.0f} a second", flush=True)
    write()
    print(f"valued {boards:,} boards of {done:,} roots in {(time.time() - t) / 60:.0f} minutes", flush=True)
    pool.terminate()


# ------------------------------------------------------------------ nodes
def _look(job):
    tokens, moves, nodes = job
    t = time.time()
    v, over, line, _ = value_root(tokens, moves, nodes, True)
    return v, over, line[:, :4], time.time() - t


def nodes(a, out):
    """The same boards with less and less time for Stockfish, against a long look at each."""
    d = np.load(below(a.grown or out, "grown_*.npz")[0])
    T, M, res = d["tokens"][:a.n], d["moves"][:a.n], {}
    with multiprocessing.Pool(a.workers or os.cpu_count(), _start, (0,)) as pool:
        for n in [int(x) for x in a.try_nodes.split(",")]:
            res[n] = [np.stack(x) for x in zip(*pool.map(_look, [(t, m, n) for t, m in zip(T, M)], chunksize=1))]
    best = max(res)
    v0, over, l0, _ = res[best]
    ok = np.isfinite(v0) & ~over

    def within(e):
        """Without what the boards of a group share."""
        parts = []
        for x, y in GROUPS:
            w = ok[:, x:y]
            mean = np.where(w, e[:, x:y], 0).sum(1) / np.maximum(w.sum(1), 1)
            parts.append((e[:, x:y] - mean[:, None])[w & (w.sum(1) > 1)[:, None]])
        return np.concatenate(parts)
    own = np.where(ok, 1 - v0, np.nan)[:, 1:5]                 # the candidates, for the player
    loses = np.nanmax(own, 1, keepdims=True) - own
    print(f"{ok.sum()} boards of {len(T)} roots, compared with {best:,} nodes a board")
    for n in sorted(res):
        v, _, l, s = res[n]
        mine = np.where(ok, 1 - v, np.nan)[:, 1:5]
        gap = np.nanmax(mine, 1, keepdims=True) - mine
        bad = loses >= 0.1
        pick = np.nanargmax(mine, 1)
        e = v - v0
        print(f"{n:9,} nodes: {1000 * s.sum() / ok.sum():6.1f} ms a board | error {np.sqrt(np.mean(e[ok] ** 2)):.4f}, between moves "
              f"{np.sqrt(np.mean(within(np.where(ok, e, 0)) ** 2)):.4f} | of {bad.sum()} bad candidates (0.10 worse) {np.mean(gap[bad] >= 0.05):.0%} look bad | "
              f"its choice gives away {100 * np.mean(loses[np.arange(len(pick)), pick]):.2f} | same best line: " +
              ", ".join(f"{(l[ok][:, :p] == l0[ok][:, :p]).all(1).mean():.0%} for {p}" for p in (1, 2, 4)), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["roots", "grow", "nodes", "label"])
    ap.add_argument("--out", default=str(paths.DATA / "practice"))
    ap.add_argument("--grown", help="label, nodes: where the grown_*.npz are, if not in --out")
    ap.add_argument("--base", default=str(paths.RUNS / "rl_long/last.keras"))
    ap.add_argument("--imagination", default=str(paths.RUNS / "imagine_gpu/winner"))
    ap.add_argument("--rules", default=str(paths.RUNS / "fair_rules/rules.npz"))
    ap.add_argument("--precision", default="float32")
    ap.add_argument("--per-game", type=int, default=18, help="positions from a game of a player that does not dream")
    ap.add_argument("--first", type=int, default=0, help="grow, label: from this root on")
    ap.add_argument("--roots", type=int, default=10 ** 9, help="grow, label: before this one")
    ap.add_argument("--chunk", type=int, default=20480)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--minutes", type=float, default=60)
    ap.add_argument("--part", default="0/1", help="label: k/n takes every n-th of these roots, from the k-th")
    ap.add_argument("--known", help="label: leave out what is already valued, wherever below this folder")
    ap.add_argument("--nodes", type=int, default=20000)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--shard", type=int, default=10000)
    ap.add_argument("--n", type=int, default=60, help="nodes: how many roots")
    ap.add_argument("--try-nodes", default="5000,10000,20000,30000,1000000")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    {"roots": roots, "grow": grow, "nodes": nodes, "label": label}[a.what](a, out)


if __name__ == "__main__":
    main()
