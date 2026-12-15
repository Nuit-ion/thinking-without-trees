"""A large book of different, roughly balanced openings for scripts/arena.py.

Like make_book.py but cheap enough for tens of thousands: from the start position, each ply is
drawn from Stockfish's top 6 moves within --window cp (at --nodes), and a position is kept if a
deeper look (--check-nodes) says it is within +-max_cp. Each opening is played with both colours,
so a small imbalance cancels out. Single-threaded searches and fixed seeds: reproducible for a
given --workers.

    python scripts/make_big_book.py --n 12500 --plies 10 --workers 4
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import random
import sys
import time
from pathlib import Path

import chess
import chess.engine

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from chessr import encoding as enc  # noqa: E402
from chessr import paths  # noqa: E402


def make(args) -> list[str]:
    seed, n, plies, window, nodes, check_nodes, max_cp = args
    rng = random.Random(seed)
    eng = chess.engine.SimpleEngine.popen_uci(str(paths.stockfish_path()))
    eng.configure({"Threads": 1, "Hash": 32})
    book, cache = {}, {}
    while len(book) < n:
        b = chess.Board()
        for _ in range(plies):
            key = enc.fen_key(b)
            if key not in cache:        # the first plies come up again and again
                infos = eng.analyse(b, chess.engine.Limit(nodes=nodes), multipv=6)
                sc = [(i["pv"][0], i["score"].relative.score(mate_score=10_000)) for i in infos if "pv" in i]
                best = max(s for _, s in sc)
                cache[key] = [m for m, s in sc if s >= best - window]
            b.push(rng.choice(cache[key]))
            if b.is_game_over():
                break
        key = enc.fen_key(b)
        if b.is_game_over() or key in book:
            continue
        cp = eng.analyse(b, chess.engine.Limit(nodes=check_nodes))["score"].white().score(mate_score=10_000)
        if abs(cp) <= max_cp:
            book[key] = f'{key} c0 "{cp}";'
    eng.quit()
    return list(book.values())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=12500)
    ap.add_argument("--plies", type=int, default=10)
    ap.add_argument("--window", type=int, default=50)
    ap.add_argument("--nodes", type=int, default=3000)
    ap.add_argument("--check-nodes", type=int, default=30000)
    ap.add_argument("--max-cp", type=int, default=80)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(paths.EVAL / "book_10ply.epd"))
    a = ap.parse_args()
    t0, per = time.time(), int(1.1 * a.n / a.workers) + 10        # spare ones, for duplicates between workers
    with mp.Pool(a.workers) as pool:
        parts = pool.map(make, [(1000 * a.seed + w, per, a.plies, a.window, a.nodes, a.check_nodes, a.max_cp)
                                for w in range(a.workers)])
    book = list({line.split(" c0 ")[0]: line for p in parts for line in p}.values())
    random.Random(a.seed).shuffle(book)
    if len(book) < a.n:
        sys.exit(f"only {len(book)} different openings")
    Path(a.out).write_text("\n".join(book[:a.n]) + "\n")
    print(f"{len(book)} different openings found, wrote {a.n} -> {a.out} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
