"""The dreamer (chessr/dreamer.py) and the same model with one look against Stockfish at fixed nodes, on this computer.

    python scripts/play_stockfish.py --name dreamer_sf --model data/runs/rl_long/last.keras \
        --run data/runs/imagine_gpu/winner --n-openings 200 --sf-nodes 300 100 1000

Same openings, rules and Stockfish settings as scripts/arena.py, and the same files, so
`scripts/arena.py --name dreamer_sf --analyze-only` compares the players opening by opening. One process: the
dreamer needs each game's earlier boards, which the fast arena does not pass on. Finished rungs are not replayed.
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("KERAS_BACKEND", "jax")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402

from chessr import encoding as enc, paths  # noqa: E402


def play(choose_moves, specs, sf, label):
    from chessr.arena import Game
    games = [(Game(s), enc.board_from_fen(s["fen"])) for s in specs]     # the second keeps the whole history
    live, done, t0, last = list(games), [], time.time(), time.time()

    def push(g, b, mv):
        g.push(mv)
        b.push(mv)
    while live:
        his = [x for x in live if x[0].over is None and not x[0].models_turn()]
        if hasattr(sf, "moves"):                 # several engines at once (scripts/rate_player.py)
            for (g, b), mv in zip(his, sf.moves([g for g, _ in his])):
                push(g, b, mv)
        else:
            for g, b in his:
                push(g, b, sf.move(g.start, g.moves, g.spec["nodes"]))
        mine = [x for x in live if x[0].over is None]
        for i in range(0, len(mine), 512):
            part = mine[i:i + 512]
            for (g, b), m in zip(part, choose_moves([b for _, b in part])):
                push(g, b, enc.index_to_move(int(m), b.turn))
        done += [g.result() for g, _ in live if g.over is not None]
        live = [x for x in live if x[0].over is None]
        if time.time() - last > 60 or not live:
            last = time.time()
            s = 100 * np.mean([r["score"] for r in done]) if done else float("nan")
            print(f"  {label}: {len(done)}/{len(specs)} games, score {s:.1f}%, {time.time() - t0:.0f}s", flush=True)
    return done


def main():
    from chessr.arena import Uci
    from chessr.dreamer import Dreamer, dream
    from chessr.inference import ModelPlayer
    from chessr.lookahead import choose
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--openings", default=str(paths.EVAL / "book_10ply.epd"))
    ap.add_argument("--n-openings", type=int, default=200)
    ap.add_argument("--sf-nodes", type=int, nargs="+", default=[300, 100, 1000])
    ap.add_argument("--lines", type=int, default=3)
    ap.add_argument("--replies", type=int, default=1)
    ap.add_argument("--plies", type=int, default=2)
    ap.add_argument("--trust", type=float, default=0.03)
    a = ap.parse_args()
    out = paths.MATCHES / a.name
    out.mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps(vars(a), indent=1))
    fens = [" ".join(x.split()[:4]) for x in Path(a.openings).read_text().splitlines() if x.strip()][:a.n_openings]
    one, dreamer = ModelPlayer(a.model, k=1), Dreamer(a.model, a.run)
    players = {"one_look": lambda bs: one.evaluate(bs)[0].argmax(-1),
               "dreamer": lambda bs: choose(dream(dreamer, bs, a.lines, a.replies, a.plies), a.lines, a.replies, a.plies, a.trust)}
    (out / "players.json").write_text(json.dumps(list(players)))
    sf = Uci(str(paths.stockfish_path()))
    for n in a.sf_nodes:
        specs = [{"opening": i, "fen": f, "white": w, "nodes": n} for i, f in enumerate(fens) for w in (True, False)]
        for p, pick in players.items():
            f = out / f"{p}.n{n}.json"
            if not f.exists():
                f.write_text(json.dumps(play(pick, specs, sf, f"{p} vs {n} nodes")))
            with gzip.open(out / f"{p}.jsonl.gz", "wt") as g:
                for part in sorted(out.glob(f"{p}.n*.json")):
                    g.writelines(json.dumps(r) + "\n" for r in json.loads(part.read_text()))
    sf.close()


if __name__ == "__main__":
    main()
