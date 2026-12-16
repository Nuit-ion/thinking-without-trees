"""One more readout of a pictured board: is the side to move in check? (docs/IMAGINATION.md, step 2)

    python scripts/train_check.py --base data/runs/rl_long/last.keras --run data/runs/imagine_gpu/winner

Needed to tell checkmate from stalemate in the model's own pictures. The module and the model stay frozen.
Examples: practice positions, half of the moves giving check where possible; states are pictured, not real.
Graded on positions left out of training, and on checkmates and stalemates apart.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("KERAS_BACKEND", "jax")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import chess  # noqa: E402
import keras  # noqa: E402
import numpy as np  # noqa: E402

from chessr import encoding as enc  # noqa: E402
from chessr.dreamer import Dreamer, build_check  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--fens", default="data/imagine/train_fens.txt")
    ap.add_argument("--n", type=int, default=40_000)
    a = ap.parse_args()
    rng = np.random.default_rng(5)
    keras.utils.set_random_seed(5)
    fens = open(a.fens).read().splitlines()
    m = Dreamer(a.base, a.run, check=False)

    def example():
        while True:
            if rng.random() < 0.1:              # few pieces: where stalemates happen
                b, sq = chess.Board(None), rng.permutation(64)
                b.turn = bool(rng.integers(2))
                for s, (p, c) in zip(sq, [(6, b.turn), (6, not b.turn), (int(rng.choice([1, 4, 5])), b.turn),
                                          (int(rng.choice([1, 1, 2, 3])), not b.turn)][:int(rng.integers(3, 5))]):
                    b.set_piece_at(int(s), chess.Piece(p, c))
                if not b.is_valid():
                    continue
            else:
                b = enc.board_from_fen(fens[rng.integers(len(fens))])
            ms = list(b.legal_moves)
            if ms:
                break
        give = [x for x in ms if b.gives_check(x)]
        mv = rng.choice(give if give and rng.random() < 0.7 else ms)
        t, k = enc.encode_board(b), enc.move_to_index(mv, b.turn)
        b.push(mv)
        return t, k, b.is_check(), b.is_checkmate(), b.is_stalemate()
    t, k, check, mate, stale = (np.array(x) for x in zip(*(example() for _ in range(a.n))))
    z = m._run(m.step, m._run(m.encode, t.astype(np.int32)), k.astype(np.int32))
    cut = int(0.85 * a.n)
    net = build_check(z.shape[-1])
    net.compile(optimizer=keras.optimizers.Adam(keras.optimizers.schedules.CosineDecay(2e-3, 30 * (cut // 256))),
                loss=keras.losses.BinaryCrossentropy(from_logits=True))
    net.fit(z[:cut], check[:cut].astype("float32"), batch_size=256, epochs=30, verbose=0)
    right = (m._run(net, z[cut:])[:, 0] > 0) == check[cut:]
    for name, w in (("all", np.ones(a.n - cut, bool)), ("in check", check[cut:]), ("not in check", ~check[cut:]),
                    ("checkmate", mate[cut:]), ("stalemate", stale[cut:])):
        print(f"{name:13s} {100 * right[w].mean():.2f}% right of {w.sum():,}")
    net.save_weights(Path(a.run) / "check.weights.h5")


if __name__ == "__main__":
    main()
