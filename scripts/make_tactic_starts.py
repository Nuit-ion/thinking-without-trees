"""Start positions with a tactic to find, for learning from wins: Lichess puzzles at the moment the
solver must move. Only the position is used, never the solution. No position of either puzzle test
set (data/eval/puzzles_eval.csv, puzzles_deepmind.csv) or of the match openings is included.

    python scripts/make_tactic_starts.py --base data/rl/starts.epd --out data/rl/starts_tactics.epd

The output is the base file plus the new lines, marked "tactic".
"""
from __future__ import annotations

import argparse
import csv
import io
import random
import sys
from pathlib import Path

import chess
import zstandard as zstd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from chessr import encoding as enc, paths  # noqa: E402
from scripts.make_rl_starts import possible  # noqa: E402


def key4(board: chess.Board) -> str:
    return " ".join(board.fen().split()[:4])


def positions(fen: str, moves: str) -> list[str]:
    """Every position of a puzzle, from the one before the opponent's first move to the last."""
    b = chess.Board(fen)
    out = [key4(b)]
    for u in moves.split():
        b.push(chess.Move.from_uci(u))
        out.append(key4(b))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=str(paths.DATA / "rl" / "starts.epd"))
    ap.add_argument("--out", default=str(paths.DATA / "rl" / "starts_tactics.epd"))
    ap.add_argument("--n", type=int, default=100_000)
    ap.add_argument("--ratings", type=int, nargs=2, default=[1000, 2400])
    ap.add_argument("--min-plays", type=int, default=100)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()

    banned, ids = set(), set()
    for name in ("puzzles_eval.csv", "puzzles_deepmind.csv"):
        for r in csv.DictReader(open(paths.EVAL / name, newline="")):
            banned.update(positions(r["FEN"], r["Moves"]))
            ids.add(r.get("PuzzleId"))
    for name in ("book_10ply.epd", "book_8ply.epd"):
        banned.update(" ".join(x.split()[:4]) for x in (paths.EVAL / name).read_text().splitlines() if x.strip())
    print(f"{len(banned):,} test positions are off limits")

    pool = []
    with open(paths.RAW / "lichess_db_puzzle.csv.zst", "rb") as fh:
        for r in csv.DictReader(io.TextIOWrapper(zstd.ZstdDecompressor().stream_reader(fh), encoding="utf-8")):
            if (a.ratings[0] <= int(r["Rating"]) < a.ratings[1] and int(r["NbPlays"]) >= a.min_plays
                    and int(r["RatingDeviation"]) <= 90 and r["PuzzleId"] not in ids):
                pool.append((r["FEN"], r["Moves"]))
    random.Random(a.seed).shuffle(pool)
    out, dropped = set(), 0
    for fen, moves in pool:
        if len(out) >= a.n:
            break
        ps = positions(fen, moves)
        if not banned.isdisjoint(ps) or not possible(ps[1]):
            dropped += 1
            continue
        out.add(ps[1])
    base = Path(a.base).read_text().rstrip("\n")
    Path(a.out).write_text(base + "\n" + "\n".join(f'{k} c1 "tactic";' for k in sorted(out)) + "\n")
    print(f"{len(pool):,} puzzles in range; {len(out):,} tactical starts, {dropped:,} dropped (test sets or impossible) -> {a.out}")


if __name__ == "__main__":
    main()
