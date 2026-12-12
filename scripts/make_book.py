"""Build a reproducible, balanced opening book (EPD) for engine matches.

From the start position, play --plies plies choosing uniformly among Stockfish's
MultiPV moves within --window cp of the best, then keep the position only if a deeper
check says it is within +-max_cp. Node-limited single-thread search keeps it deterministic.
"""
from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import chess
import chess.engine

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from chessr import encoding as enc  # noqa: E402
from chessr import paths  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--plies", type=int, default=8)
    ap.add_argument("--window", type=int, default=40)
    ap.add_argument("--max-cp", type=int, default=60)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(paths.EVAL / "book_8ply.epd"))
    a = ap.parse_args()

    rng = random.Random(a.seed)
    eng = chess.engine.SimpleEngine.popen_uci(str(paths.stockfish_path()))
    eng.configure({"Threads": 1, "Hash": 32})
    seen, book = set(), []
    tries = 0
    while len(book) < a.n:
        tries += 1
        b = chess.Board()
        for _ in range(a.plies):
            infos = eng.analyse(b, chess.engine.Limit(nodes=20_000), multipv=6)
            scored = [(i["pv"][0], i["score"].relative.score(mate_score=10_000)) for i in infos if "pv" in i]
            best = max(s for _, s in scored)
            b.push(rng.choice([m for m, s in scored if s >= best - a.window]))
        if b.is_game_over():
            continue
        key = enc.fen_key(b)
        if key in seen:
            continue
        cp = eng.analyse(b, chess.engine.Limit(nodes=300_000))["score"].white().score(mate_score=10_000)
        if abs(cp) > a.max_cp:
            continue
        seen.add(key)
        book.append(f"{key} c0 \"{cp}\";")
        if len(book) % 50 == 0:
            print(f"{len(book)}/{a.n} (tries {tries})", flush=True)
    eng.quit()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text("\n".join(book) + "\n")
    print(f"wrote {len(book)} openings -> {a.out}")


if __name__ == "__main__":
    main()
