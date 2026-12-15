"""Were drawn arena games thrown away? Material balance at the end of each draw.

A game is "clearly ahead" when the model has at least 5 points more material (a rook's worth;
pawn 1, knight and bishop 3, rook 5, queen 9) in the final position, "clearly behind" for the reverse.

    python scripts/arena_draws.py data/matches/retrofit_50k/k8.jsonl.gz ...
"""
import gzip
import json
import sys
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path

import chess

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from chessr import encoding as enc  # noqa: E402

VALUE = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9}


def balance(line: str):
    g = json.loads(line)
    if g["score"] != 0.5:
        return None
    b = enc.board_from_fen(g["fen"])
    for u in g["moves"].split():
        b.push(chess.Move.from_uci(u))
        b._stack.clear()
    us = chess.WHITE if g["white"] else chess.BLACK
    return g["reason"], sum(v * (len(b.pieces(p, us)) - len(b.pieces(p, not us))) for p, v in VALUE.items())


def main():
    for path in sys.argv[1:]:
        lines = gzip.open(path, "rt").readlines()
        with Pool(8) as pool:
            rows = [r for r in pool.imap_unordered(balance, lines, chunksize=500) if r]
        t = defaultdict(Counter)
        for reason, m in rows:
            t[reason]["ahead" if m >= 5 else "behind" if m <= -5 else "close"] += 1
        print(f"{Path(path).name}: {len(lines):,} games, {len(rows):,} draws")
        for reason, c in sorted(t.items(), key=lambda kv: -sum(kv[1].values())) + [("all", sum(t.values(), Counter()))]:
            n = sum(c.values())
            print(f"  {reason:22s} {n:6,}   model clearly ahead {c['ahead'] / n:6.1%}   close {c['close'] / n:6.1%}   behind {c['behind'] / n:6.1%}")


if __name__ == "__main__":
    main()
