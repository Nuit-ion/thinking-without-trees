"""Freeze the puzzle evaluation set.

Samples --n puzzles (default 10,000, as in ChessBench) stratified over rating buckets
with a fixed seed, writes data/eval/puzzles_eval.csv, and writes every position the
solver has to move in to data/eval/exclude_fens.txt so build_shards.py can keep them
out of training.

Lichess puzzle format: FEN is the position *before* the opponent's move; Moves[0] is
that opponent move, then solver and opponent alternate.
"""
from __future__ import annotations

import argparse
import csv
import io
import random
import sys
from collections import defaultdict
from pathlib import Path

import chess
import zstandard as zstd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from chessr import encoding as enc  # noqa: E402
from chessr import paths  # noqa: E402

BUCKETS = [(0, 1000), (1000, 1250), (1250, 1500), (1500, 1750), (1750, 2000),
           (2000, 2250), (2250, 2500), (2500, 2750), (2750, 9999)]


def bucket_of(r: int) -> int:
    for i, (lo, hi) in enumerate(BUCKETS):
        if lo <= r < hi:
            return i
    return len(BUCKETS) - 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=10_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--min-plays", type=int, default=100, help="skip rarely played (noisy-rating) puzzles")
    a = ap.parse_args()

    src = paths.RAW / "lichess_db_puzzle.csv.zst"
    by_bucket: dict[int, list[dict]] = defaultdict(list)
    total = 0
    with open(src, "rb") as fh:
        text = io.TextIOWrapper(zstd.ZstdDecompressor().stream_reader(fh), encoding="utf-8")
        for row in csv.DictReader(text):
            total += 1
            if int(row["NbPlays"]) < a.min_plays or int(row["RatingDeviation"]) > 90:
                continue
            by_bucket[bucket_of(int(row["Rating"]))].append(row)
    print(f"read {total:,} puzzles")

    rng = random.Random(a.seed)
    per = a.n // len(BUCKETS)
    chosen = []
    for b in range(len(BUCKETS)):
        pool = by_bucket[b]
        rng.shuffle(pool)
        chosen += pool[:per]
        print(f"bucket {BUCKETS[b]}: {len(pool):,} available, took {min(per, len(pool))}")
    chosen.sort(key=lambda r: r["PuzzleId"])

    paths.EVAL.mkdir(parents=True, exist_ok=True)
    keep = ["PuzzleId", "FEN", "Moves", "Rating", "RatingDeviation", "Popularity", "NbPlays", "Themes"]
    with open(paths.EVAL / "puzzles_eval.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keep, extrasaction="ignore")
        w.writeheader()
        w.writerows(chosen)

    exclude = set()
    for r in chosen:
        board = enc.board_from_fen(r["FEN"])
        for i, uci in enumerate(r["Moves"].split()):
            if i % 2 == 1:
                exclude.add(enc.fen_key(board))
            board.push(chess.Move.from_uci(uci))
    (paths.EVAL / "exclude_fens.txt").write_text("\n".join(sorted(exclude)) + "\n")
    print(f"wrote {len(chosen)} puzzles, {len(exclude)} excluded positions -> {paths.EVAL}")


if __name__ == "__main__":
    main()
