"""What are the recorded candidates worth? All of them, by the same ruler (docs/IMAGINATION.md, "The fifth to eighth move").

    python scripts/label_candidates.py data/runs/eight_narrow --run eight_labels --share 0/2 --until 100

scripts/record_wider.py --candidates 8 keeps the network's eight likeliest moves of every position; Stockfish has said only of four what they are worth, with 20,000 nodes each. Here it says it of all eight, with
--nodes each, the memory emptied before every position but not between its moves. Written: labels_<k>.npz with index (which position), moves and sf (n, 8), what they are worth for the player. They are compared
with the old ones where there are any. scripts/try_wider.py --labels reads them.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

from chessr import encoding as enc, paths  # noqa: E402
from test_base import stockfish  # noqa: E402

NONE = 65535                                                         # chessr/wider.py, packed


def values(job) -> list:
    """What these moves (numbers in the vocabulary, -1: none) are worth for the player who makes them: rules first, then Stockfish."""
    import make_practice
    tokens, moves, nodes = job
    root, out = enc.decode_board(tokens), []
    make_practice.ENGINE.say("ucinewgame")
    for k in moves:
        if k < 0:
            out.append(np.nan)
            continue
        b = root.copy()
        b.push(enc.index_to_move(int(k), b.turn))
        end = 1.0 if b.is_checkmate() else 0.5 if not any(b.legal_moves) or b.is_insufficient_material() or b.is_fifty_moves() else None
        out.append(1 - make_practice.ask(b.fen(), nodes)[0] if end is None else end)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("record")
    ap.add_argument("--run", required=True)
    ap.add_argument("--nodes", type=int, default=100_000)
    ap.add_argument("--share", default="0/1", help="k/n: of the positions every n-th, from the k-th on")
    ap.add_argument("--try-on", action="store_true", help="only positions of the openings to try on, none of those kept back")
    ap.add_argument("--until", type=float, default=1e9, help="minutes")
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--portion", type=int, default=256)
    a = ap.parse_args()
    t, folder, out, (share, shares) = time.time(), Path(a.record), paths.RUNS / a.run, map(int, a.share.split("/"))
    out.mkdir(parents=True, exist_ok=True)
    with np.load(folder / "positions.npz") as z:
        tokens, group = z["tokens"], z["group"]
    index, moves, old = [], [], []
    for f in sorted(folder.glob("wider_*.npz")):
        with np.load(f) as z:
            for x, k in ((index, "index"), (moves, "moves"), (old, "sf")):
                x.append(z[k])
    index, moves, old = map(np.concatenate, (index, moves, old))
    some = np.flatnonzero(group[index] % 5 < 3) if a.try_on else np.arange(len(index))
    index, moves, old = (x[some][share::shares] for x in (index, moves, old))
    pool, sf, said = stockfish(a.workers), np.zeros((0, moves.shape[1])), 0
    for s in range(0, len(index), a.portion):
        if time.time() - t > 60 * a.until:
            break
        sf = np.concatenate([sf, pool.map(values, [(tokens[i], m, a.nodes) for i, m in zip(index[s:s + a.portion], moves[s:s + a.portion])], chunksize=4)])
        np.savez_compressed(out / f"labels_{share}.npz", index=index[:len(sf)], moves=moves[:len(sf)], sf=sf, nodes=a.nodes)
        if time.time() - t > said * 600:
            said += 1
            print(f"[{(time.time() - t) / 60:.1f} min] {len(sf):,} of {len(index):,} positions", flush=True)
    pool.close()
    was = np.where(old[:len(sf)] == NONE, np.nan, old[:len(sf)] / 65534)
    off, y = (sf - was)[np.isfinite(sf - was)], np.where(np.isnan(sf), -1.0, sf)
    top = y.max(1)
    print(f"{len(sf):,} positions, {np.isfinite(sf).sum(1).mean():.1f} moves each. Against the old values of {len(off):,} moves: on average {off.mean():+.4f}, {np.abs(off).mean():.4f} without the sign")
    print("given away per 100 moves by the likeliest move " + f"{100 * (top - y[:, 0]).mean():.2f}, by the best of the first " + ", ".join(f"{k}: {100 * (top - y[:, :k].max(1)).mean():.2f}" for k in range(2, y.shape[1])), flush=True)


if __name__ == "__main__":
    main()
