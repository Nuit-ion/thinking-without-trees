"""Step 8: is the material of the school what we take it for? (docs/IMAGINATION.md; on Kaggle: python kaggle/push_school.py run data)

    python scripts/check_school_data.py --shards /kaggle/input

1. One real file of DeepMind's, read by our reader and, record by record, by python-chess: the same boards, moves and values?
2. The values: Stockfish 19 looks at the same boards with 20,000 nodes, as it does for the practice. Are DeepMind's (Stockfish 16, 50 ms) and those of our own
   positions (Lichess' database) on the same scale once they are bent to step 7's curve? And without bending?
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import struct
import sys
import time
from pathlib import Path

os.environ.setdefault("KERAS_BACKEND", "jax")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import chess  # noqa: E402
import numpy as np  # noqa: E402

from chessr import encoding as enc, paths, schooldata as data  # noqa: E402
from chessr.labels import _LICHESS_K  # noqa: E402


def one_by_one(raw: bytes, which) -> tuple:
    """The slow way: python-chess reads the FEN. Returns tokens, moves, values and how many records it cannot read."""
    ends = np.frombuffer(raw, "<u8", offset=struct.unpack("<Q", raw[-8:])[0]).astype(np.int64)
    out, bad = [], 0
    for i in which:
        r = raw[ends[i - 1] if i else 0:ends[i]]
        fen, rest = r[1:1 + r[0]].decode(), r[1 + r[0]:]
        uci, p = rest[1:1 + rest[0]].decode(), struct.unpack(">d", rest[1 + rest[0]:])[0]
        b = chess.Board(fen)
        m = chess.Move.from_uci(uci)
        if m not in b.legal_moves:
            bad += 1
        out.append((enc.encode_board(b), enc.move_to_index(m, b.turn), data.our_curve(1 - p, "DeepMind")))
    t, m, v = zip(*out)
    return np.stack(t), np.array(m), np.array(v, np.float32), bad


def ask_all(job):
    """[(tokens, move or -1)] -> what Stockfish says the board after the move is worth for the side to move there (nan: the game is over)."""
    from make_practice import ask
    out = []
    for t, m in job:
        b = enc.decode_board(t)
        if m >= 0:
            b.push(enc.index_to_move(int(m), b.turn))
        try:
            out.append(np.nan if not any(b.legal_moves) or b.is_insufficient_material() else ask(b.fen(), NODES)[0])
        except (RuntimeError, OSError) as e:                                                             # it does not like the position: another engine, and on
            print("left out:", b.fen(), b.status(), repr(e)[:80], flush=True)
            start(NODES)
            out.append(np.nan)
    return out


def start(nodes):
    global NODES
    import make_practice
    NODES = nodes
    make_practice._start(nodes)


def compare(name, ours, sf):
    """Prints how far the values are from Stockfish 19's, and how steep they are against its."""
    ok = np.isfinite(sf) & np.isfinite(ours)
    ours, sf = np.clip(ours[ok].astype(np.float64), 1e-6, 1 - 1e-6), np.clip(sf[ok], 1e-6, 1 - 1e-6)

    def cp(p):
        return 400 * np.log10(p / (1 - p))
    a, b = cp(ours), cp(sf)
    mid = (np.abs(a) + np.abs(b) > 100) & (np.abs(a) + np.abs(b) < 1200)                                  # neither level nor decided
    steep = np.exp(np.median(np.log(np.abs(a[mid]) + 20) - np.log(np.abs(b[mid]) + 20)))
    print(f"  {name:44s} {ok.sum():6,} boards: apart {np.abs(ours - sf).mean():.4f} on average (median {np.median(np.abs(ours - sf)):.4f}), shifted by {(ours - sf).mean():+.4f}, "
          f"centipawns {steep:.2f} times Stockfish 19's", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", type=int, default=500)
    ap.add_argument("--shards", required=True)
    ap.add_argument("--n", type=int, default=20000)
    ap.add_argument("--n-values", type=int, default=2500)
    ap.add_argument("--nodes", type=int, default=20000)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    from make_practice import below
    rng = np.random.default_rng(a.seed)
    t = time.time()
    raw = data.fetch(data.URL.format(a.file))
    t1 = time.time()
    rows = data.bag_rows(raw)
    n = (len(raw) - struct.unpack("<Q", raw[-8:])[0]) // 8
    print(f"DeepMind's file {a.file}: {len(raw) / 1e6:.1f} MB in {t1 - t:.1f}s, {n:,} records read in {time.time() - t1:.1f}s, {n - len(rows['move']):,} left out", flush=True)
    which = np.sort(rng.choice(n, a.n, replace=False))
    tokens, move, value, bad = one_by_one(raw, which)
    if len(rows["move"]) == n:
        same = [(rows["tokens"][which] == tokens).all(1), rows["move"][which] == move, np.abs(rows["value"][which] - value) < 1e-5]
        print(f"  against python-chess, {a.n:,} records: boards the same {same[0].mean():.4%}, moves {same[1].mean():.4%}, values {same[2].mean():.4%}; {bad} moves it does not allow", flush=True)
        for i in np.flatnonzero(~np.all(same, 0))[:5]:
            print("   ", enc.decode_board(tokens[i]).fen(), np.flatnonzero(rows["tokens"][which[i]] != tokens[i]), rows["move"][which[i]], move[i], rows["value"][which[i]], value[i])
    print(f"  castling rights {np.mean(rows['tokens'][:, 64] > 0):.1%}, en passant {np.mean(rows['tokens'][:, 65] > 0):.2%}, Black to move {np.mean(rows['tokens'][:, 67] & 1):.1%}, "
          f"clock {rows['tokens'][:, 66].mean():.1f}; a position occurs {len(rows['move']) / len(np.unique(data.key_of(rows['tokens']))):.3f} times in the file", flush=True)
    shard = below(a.shards, "train-*.tfrecord*")
    shard = shard[int(rng.integers(len(shard)))]
    t = time.time()
    fam = data.shard_rows(shard)
    print(f"our own positions, {Path(shard).name}: {len(fam['moves']):,} families in {time.time() - t:.1f}s, moves each {np.bincount((fam['moves'] >= 0).sum(1), minlength=6)[3:]}", flush=True)
    i, j = rng.choice(len(rows["move"]), a.n_values, replace=False), rng.choice(len(fam["moves"]), a.n_values, replace=False)
    k = (rng.random(a.n_values) * (fam["moves"][j] >= 0).sum(1)).astype(int)
    asked = [*zip(rows["tokens"][i], rows["move"][i]), *zip(fam["tokens"][j], fam["moves"][j, k]), *((x, -1) for x in fam["tokens"][j])]
    t = time.time()
    with mp.get_context("spawn").Pool(a.workers, start, (a.nodes,)) as pool:
        sf = np.concatenate(pool.map(ask_all, [asked[s:s + 25] for s in range(0, len(asked), 25)], chunksize=1)).reshape(3, -1)
    print(f"Stockfish 19, {a.nodes:,} nodes: {len(asked) / (time.time() - t):.0f} boards a second", flush=True)
    dm, ours, here = rows["value"][i], fam["value"][j, 1 + k], fam["value"][j, 0]

    def lichess(v, source):                                                                               # back to how they came
        v = np.clip(v.astype(np.float64), 1e-9, 1 - 1e-9)
        (x, y), c = data.SCALE[source], 400 * np.log10(v / (1 - v))
        c = np.sign(c) * (np.interp(np.abs(c), y, x) + np.maximum(np.abs(c) - y[-1], 0))
        return 1 / (1 + np.exp(-c * _LICHESS_K))
    for name, v, s in (("DeepMind's", dm, sf[0]), ("DeepMind's, as they came", lichess(dm, "DeepMind"), sf[0]), ("our own positions, after a move", ours, sf[1]),
                       ("our own, after a move, as they came", lichess(ours, "database"), sf[1]), ("our own positions themselves", here, sf[2])):
        compare(name, v, s)
    out = paths.RUNS / "school_data"                                                                      # to fit the curves (scripts/fit_curves.py)
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / f"values_{a.file}_{a.seed}.npz", singles=rows["tokens"][i], singles_move=rows["move"][i], singles_value=lichess(dm, "DeepMind"), families=fam["tokens"][j], families_move=fam["moves"][j, k],
                        families_value=lichess(ours, "database"), here_value=lichess(here, "database"), stockfish=sf)


if __name__ == "__main__":
    main()
