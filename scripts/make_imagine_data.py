"""Positions to practise imagining from, and the held-out lines to be graded on (docs/IMAGINATION.md).

    python scripts/make_imagine_data.py --model data/runs/rl_long/last.keras --out data/imagine

train_fens.txt: positions from the training shards. test_random.npz: random lines from the validation
shards. test_model.npz: lines where each move is one of the model's three most likely.
"""
from __future__ import annotations

import argparse
import os
import random
import sys
from pathlib import Path

os.environ.setdefault("KERAS_BACKEND", "jax")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402

from chessr import encoding as enc, paths  # noqa: E402
from chessr.imagine_data import legal_bits, play  # noqa: E402


def fens(files, per):
    import tensorflow as tf
    spec, out = {"fen": tf.io.FixedLenFeature([], tf.string)}, set()
    for f in files:
        n = 0
        for raw in tf.data.TFRecordDataset(f, compression_type="GZIP").batch(4096):
            for x in tf.io.parse_example(raw, spec)["fen"].numpy():
                out.add(" ".join(x.decode().split()[:4]))
                n += 1
            if n >= per:
                break
    return out


def usable(key):
    b = enc.board_from_fen(key)
    return b.is_valid()


def main():
    from chessr.inference import ModelPlayer
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--shards", default=str(paths.DATA / "shards_v1"))
    ap.add_argument("--out", default=str(paths.DATA / "imagine"))
    ap.add_argument("--files", type=int, default=100)
    ap.add_argument("--per-file", type=int, default=12_000)
    ap.add_argument("--n-test", type=int, default=8192)
    ap.add_argument("--plies", type=int, default=6)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    train = sorted(Path(a.shards).glob("train-*"))
    random.Random(0).shuffle(train)
    test = fens([str(p) for p in sorted(Path(a.shards).glob("valid-*"))], 40_000)
    keys = fens([str(p) for p in train[:a.files]], a.per_file) - test
    (out / "train_fens.txt").write_text("\n".join(sorted(k for k in keys if usable(k))) + "\n")
    test = [k for k in sorted(test) if usable(k)]
    rng = np.random.default_rng(0)
    rng.shuffle(test)
    print(f"{len(keys):,} training positions, {len(test):,} test positions", flush=True)

    def save(name, lines):
        boards, moves, legal = (np.stack(x) for x in zip(*lines))
        np.savez_compressed(out / name, boards=boards, moves=moves, legal=legal)
        print(f"{name}: {len(moves):,} lines of {moves.shape[1]}", flush=True)
    lines, i = [], 0
    while len(lines) < a.n_test:
        r = play(test[i], a.plies, rng)
        i += 1
        if r:
            lines.append(r)
    save("test_random.npz", lines)

    player, lines = ModelPlayer(a.model, k=1), []
    while len(lines) < a.n_test:
        games = [[enc.board_from_fen(k), [], [], []] for k in test[i:i + 512]]
        i += 512
        for p in range(a.plies + 1):
            for g in games:
                g[1].append(enc.encode_board(g[0]))
                g[3].append(legal_bits(g[0]))
            if p == a.plies:
                break
            games = [g for g in games if any(g[0].legal_moves)]
            logits, _ = player.evaluate([g[0] for g in games])
            for g, lg in zip(games, logits):
                top = np.argsort(-lg)[:min(3, g[0].legal_moves.count())]
                m = int(rng.choice(top))
                g[2].append(m)
                g[0].push(enc.index_to_move(m, g[0].turn))
        lines += [(np.stack(g[1]), np.array(g[2], np.int16), np.stack(g[3])) for g in games if len(g[2]) == a.plies]
    save("test_model.npz", lines[:a.n_test])


if __name__ == "__main__":
    main()
