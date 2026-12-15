"""Puzzle accuracy on the frozen set (data/eval/puzzles_eval.csv).

A puzzle counts as solved only if every solver move is right. As on Lichess, any move
that gives immediate checkmate is accepted in place of the stored move.

Usage:
    python scripts/eval_puzzles.py --model data/runs/baseline_v0/best.keras
    python scripts/eval_puzzles.py --stockfish-nodes 1000      # engine reference point
    python scripts/eval_puzzles.py --dm9m D:/chess_research_data/external/dm9m_bc/raw_params.npz
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import chess  # noqa: E402
import chess.engine  # noqa: E402

from chessr import encoding as enc  # noqa: E402
from chessr import paths  # noqa: E402

BUCKETS = [0, 1000, 1250, 1500, 1750, 2000, 2250, 2500, 2750]


def bucket_label(r: int) -> str:
    lo = max(b for b in BUCKETS if b <= r)
    i = BUCKETS.index(lo)
    return f"{lo}-{BUCKETS[i + 1] if i + 1 < len(BUCKETS) else ''}"


def load_puzzles(path: Path, limit: int | None):
    rows = list(csv.DictReader(open(path)))
    return rows[:limit] if limit else rows


def solve_all(rows, choose):
    """choose(list[Board]) -> list[Move]. Plays all puzzles in lock-step, one solver move per round."""
    state = []
    for r in rows:
        b = enc.board_from_fen(r["FEN"])
        moves = [chess.Move.from_uci(u) for u in r["Moves"].split()]
        b.push(moves[0])
        state.append({"board": b, "moves": moves, "i": 1, "ok": True, "done": False})
    while True:
        active = [s for s in state if not s["done"]]
        if not active:
            break
        picks = choose([s["board"] for s in active])
        for s, mv in zip(active, picks):
            want = s["moves"][s["i"]]
            b = s["board"]
            if mv != want:
                b2 = b.copy(stack=False)
                b2.push(mv)
                if not b2.is_checkmate():
                    s["ok"], s["done"] = False, True
                    continue
                s["done"] = True  # alternative mate ends the puzzle successfully
                continue
            b.push(want)
            if s["i"] + 1 < len(s["moves"]):
                b.push(s["moves"][s["i"] + 1])
            s["i"] += 2
            if s["i"] >= len(s["moves"]):
                s["done"] = True
    return [s["ok"] for s in state]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model")
    ap.add_argument("--stockfish-nodes", type=int)
    ap.add_argument("--dm9m", help="DeepMind's 9M behavioural-cloning weights (.npz from import_searchless.py)")
    ap.add_argument("--puzzles", default=str(paths.EVAL / "puzzles_eval.csv"))
    ap.add_argument("--limit", type=int)
    ap.add_argument("--out")
    ap.add_argument("--k", default="8", help="Thinker loop counts, e.g. 1,2,4,8,16,32,64 (one result each)")
    a = ap.parse_args()
    rows = load_puzzles(Path(a.puzzles), a.limit)

    if a.model:
        from chessr.inference import ModelPlayer
        player = ModelPlayer(a.model)
        base = Path(a.model).parent.name + "/" + Path(a.model).stem
        ks = [int(k) for k in a.k.split(",")] if player.looped else [None]
        for k in ks:
            if k is not None:
                player.k = k

            def choose(boards):
                return [m for m, _ in player.best_moves(boards)]
            report(rows, choose, base if k is None else f"{base}-k{k}", a.out if len(ks) == 1 else None)
        return
    elif a.dm9m:
        import numpy as np
        from chessr import searchless as sl
        dm = sl.build_dm9m()
        sl.load_dm9m_weights(dm, a.dm9m)
        name = "deepmind-9M-bc"

        def choose(boards):
            out = []
            for i in range(0, len(boards), 512):
                bs = boards[i:i + 512]
                x = {"tokens": np.stack([sl.tokenize(b.fen()) for b in bs]),
                     "legal": np.stack([sl.legal_mask(b) for b in bs])}
                top = np.asarray(dm.predict_on_batch(x)["policy"]).argmax(-1)
                out += [chess.Move.from_uci(sl.DM_MOVES[t]) for t in top]
            return out
    elif a.stockfish_nodes:
        eng = chess.engine.SimpleEngine.popen_uci(str(paths.stockfish_path()))
        eng.configure({"Threads": 1, "Hash": 16})
        name = f"sf19-n{a.stockfish_nodes}"

        def choose(boards):
            return [eng.play(b, chess.engine.Limit(nodes=a.stockfish_nodes)).move for b in boards]
    else:
        sys.exit("give --model, --dm9m or --stockfish-nodes")

    report(rows, choose, name, a.out)
    if a.stockfish_nodes:
        eng.quit()


def report(rows, choose, name, out=None):
    ok = solve_all(rows, choose)
    per = defaultdict(lambda: [0, 0])
    for r, good in zip(rows, ok):
        k = bucket_label(int(r["Rating"]))
        per[k][0] += good
        per[k][1] += 1
    result = {"player": name, "n": len(ok), "accuracy": sum(ok) / len(ok),
              "by_rating": {k: round(v[0] / v[1], 4) for k, v in sorted(per.items(), key=lambda kv: int(kv[0].split('-')[0]))}}
    print(json.dumps(result, indent=2))
    out = Path(out) if out else paths.EVAL / "results" / f"puzzles_{name.replace('/', '_')}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
