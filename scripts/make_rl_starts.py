"""Start positions for learning from wins: half openings, half balanced positions from the
training shards (win probability 0.35-0.65, at least --min-men pieces). None is an opening used
by the evaluation matches.

    python scripts/make_rl_starts.py --book data/eval/book_10ply_seed1.epd --out data/rl/starts.epd
"""
import argparse
import os
import random
import sys
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import chess  # noqa: E402

from chessr import encoding as enc, paths  # noqa: E402


def possible(key: str) -> bool:
    """A position a game could reach, by piece counts and python-chess's checks, with a legal move.
    The database has a few that are not (more than 32 men, 9 pawns); Stockfish 19 quits on them."""
    b = enc.board_from_fen(key)
    if not b.is_valid() or not any(b.generate_legal_moves()):
        return False
    for c in chess.COLORS:
        n = {p: len(b.pieces(p, c)) for p in chess.PIECE_TYPES}
        promoted = (max(n[chess.KNIGHT] - 2, 0) + max(n[chess.BISHOP] - 2, 0) + max(n[chess.ROOK] - 2, 0)
                    + max(n[chess.QUEEN] - 1, 0))
        if promoted + n[chess.PAWN] > 8:
            return False
    return True


def main():
    import tensorflow as tf
    from chessr import tfrecords
    ap = argparse.ArgumentParser()
    ap.add_argument("--book", required=True)
    ap.add_argument("--exclude", default=f"{paths.EVAL / 'book_10ply.epd'},{paths.EVAL / 'book_8ply.epd'}")
    ap.add_argument("--shards", default=str(paths.DATA / "shards_v1"))
    ap.add_argument("--n-positions", type=int, default=100_000)
    ap.add_argument("--min-men", type=int, default=8)
    ap.add_argument("--out", default=str(paths.DATA / "rl" / "starts.epd"))
    a = ap.parse_args()

    def keys(path):
        return [" ".join(line.split()[:4]) for line in Path(path).read_text().splitlines() if line.strip()]
    banned = {k for p in a.exclude.split(",") for k in keys(p)}
    book = [k for k in keys(a.book) if k not in banned]
    files = sorted(tf.io.gfile.glob(f"{a.shards}/train-*"))
    random.Random(0).shuffle(files)
    files, per = files[:20], a.n_positions // 20
    spec = {"fen": tf.io.FixedLenFeature([], tf.string), "wp": tf.io.FixedLenFeature([], tf.float32)}
    pos = set()
    for f in files:
        n = 0
        for raw in tf.data.TFRecordDataset(f, compression_type="GZIP").batch(4096):
            x = tf.io.parse_example(raw, spec)
            for fen, wp in zip(x["fen"].numpy(), x["wp"].numpy()):
                key = " ".join(fen.decode().split()[:4])
                men = sum(c.isalpha() for c in key.split()[0])
                if 0.35 <= wp <= 0.65 and men >= a.min_men and key not in banned and key not in pos \
                        and possible(key):
                    pos.add(key)
                    n += 1
                    if n >= per:
                        break
            if n >= per:
                break
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text("\n".join([f"{k} c1 \"opening\";" for k in book]
                                     + [f"{k} c1 \"position\";" for k in sorted(pos)]) + "\n")
    print(f"{len(book):,} openings ({len(keys(a.book)) - len(book)} dropped: used in evaluation), "
          f"{len(pos):,} positions -> {a.out}")


if __name__ == "__main__":
    main()
