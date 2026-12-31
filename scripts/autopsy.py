"""How are the points lost against Stockfish? By a few big mistakes or by many small ones, and when? Stockfish looks at every board of the games; what a move gave away is how much the win chance fell.

    python scripts/autopsy.py look --match school_vs_stockfish --under data/matches --levels 3000,10000      (a free processor; about 100,000 boards an hour)
    python scripts/autopsy.py read data/runs/autopsy/school_vs_stockfish.npz

Our labelled positions say how well the player chooses among four moves on an average board. Games are not lost on average boards.
"""
from __future__ import annotations

import argparse
import gzip
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from chessr import paths  # noqa: E402

T0 = time.time()
PHASES = ((33, 25, "25 to 32 pieces"), (24, 17, "17 to 24"), (16, 9, "9 to 16"), (8, 2, "8 or fewer"))
SIZES = ((0.30, 2), (0.15, 0.30), (0.05, 0.15), (0.02, 0.05), (0, 0.02))


def _game(job):
    """Every board of a game: win chance of the side to move, how many pieces, was it our move."""
    import chess
    import make_practice
    g, nodes = job
    b = chess.Board(g["fen"] + " 0 1")
    out = []
    make_practice.ENGINE.say("ucinewgame")
    for u in [*g["moves"].split(), None]:
        if b.is_checkmate():
            v = 0.0
        elif not any(b.legal_moves) or b.is_insufficient_material():
            v = 0.5
        else:
            v = make_practice.ask(b.fen(), nodes)[0]
        out.append((v, len(b.piece_map()), (b.turn == chess.WHITE) == g["white"]))
        if u:
            b.push_uci(u)
    return g["uid"], g["nodes"], g["score"], out


def look(a):
    import make_practice
    files = [Path(a.match)] if Path(a.match).is_file() else sorted(Path(a.under).rglob(f"{a.match}/new_vs_*.jsonl.gz"))
    levels = [int(x) for x in a.levels.split(",")]
    G = [g for x in gzip.open(files[0], "rt") for g in [json.loads(x)] if g["nodes"] in levels]
    order = np.random.default_rng(0).permutation(len(G))[:a.games or None]
    out, done, last = paths.RUNS / "autopsy" / f"{a.name or a.match}.npz", [], time.time()
    out.parent.mkdir(parents=True, exist_ok=True)
    print(f"{files[0]}: {len(order)} of {len(G)} games", flush=True)

    def keep():
        x = [(i, *p) for i, d in enumerate(done) for p in d[3]]
        np.savez_compressed(out, uid=[d[0] for d in done], level=[d[1] for d in done], score=[d[2] for d in done], game=np.array([p[0] for p in x], np.int32), v=np.array([p[1] for p in x], np.float32),
                            pieces=np.array([p[2] for p in x], np.int8), ours=np.array([p[3] for p in x], bool), nodes=a.nodes)
        print(f"[{(time.time() - T0) / 60:.1f} min] {len(done)} games, {len(x):,} boards", flush=True)
    with mp.get_context("spawn").Pool(a.workers, make_practice._start, (a.nodes, 64)) as pool:
        for d in pool.imap_unordered(_game, [(G[i], a.nodes) for i in order]):
            done.append(d)
            if time.time() - last > 300:
                last = time.time()
                keep()
            if time.time() - T0 > 60 * a.until:
                break
        pool.terminate()
    keep()


def falls(z):
    """For every move: which game, by us?, the win chance before it, how much it fell, how many pieces."""
    same = z["game"][1:] == z["game"][:-1]
    fell = z["v"][:-1] - (1 - z["v"][1:])
    return {"game": z["game"][:-1][same], "ours": z["ours"][:-1][same], "before": z["v"][:-1][same], "fell": np.maximum(fell[same], 0), "pieces": z["pieces"][:-1][same]}


def read(a):
    z = dict(np.load(a.file))
    f = falls(z)
    print(f"{len(z['uid'])} games, Stockfish looked at every board for {int(z['nodes']):,} nodes; given away per 100 moves, all moves allowed")
    for level in np.unique(z["level"]):
        of = z["level"][f["game"]] == level
        s = z["score"][z["level"] == level]
        print(f"\nagainst Stockfish with {level:,} nodes: {len(s)} games, {s.mean():.1%}; we give away {100 * f['fell'][of & f['ours']].mean():.2f}, Stockfish {100 * f['fell'][of & ~f['ours']].mean():.2f}")
        for high, low, name in PHASES:
            at = of & (f["pieces"] <= high) & (f["pieces"] >= low)
            alive = at & (f["before"] > 0.05) & (f["before"] < 0.95)
            if (at & f["ours"]).any():
                print(f"  {name:16s} {(at & f['ours']).sum() / len(s):5.1f} of our moves a game; we give away {100 * f['fell'][at & f['ours']].mean():.2f}, Stockfish {100 * f['fell'][at & ~f['ours']].mean():.2f}; "
                      f"where the game is still open {100 * f['fell'][alive & f['ours']].mean():.2f} and {100 * f['fell'][alive & ~f['ours']].mean():.2f}")
        for name, want in (("lost", 0.0), ("drawn", 0.5)):
            g = np.flatnonzero((z["level"] == level) & (z["score"] == want))
            m = np.isin(f["game"], g) & f["ours"]
            total = f["fell"][m].sum()
            parts = [(f["fell"][m] >= low) & (f["fell"][m] < high) for low, high in SIZES]
            print(f"  {name} games ({len(g)}): what we gave away, {total / max(len(g), 1):.2f} a game, went in moves of "
                  + ", ".join(f"{low:.2f}+: {f['fell'][m][p].sum() / total:.0%} ({p.sum() / len(g):.1f} a game)" for (low, _), p in zip(SIZES, parts)))
        g = np.flatnonzero((z["level"] == level) & (z["score"] == 0))
        turn = []                                                                                        # where a lost game was last level, and what we gave away in the next three moves of ours
        for i in g:
            k = np.flatnonzero((f["game"] == i) & f["ours"])
            ok = np.flatnonzero(f["before"][k] >= 0.4)
            if len(ok):
                j = k[ok[-1]:ok[-1] + 3]
                turn.append((f["pieces"][k[ok[-1]]], f["fell"][k[ok[-1]]], f["fell"][j].sum()))
        t = np.array(turn).reshape(-1, 3)
        print(f"  lost games were last level (0.4 or more) with {np.median(t[:, 0]):.0f} pieces on the board (quarters {np.quantile(t[:, 0], .25):.0f} and {np.quantile(t[:, 0], .75):.0f}); that move gave away {np.median(t[:, 1]):.2f} "
              f"(middle), {(t[:, 1] >= 0.15).mean():.0%} of them 0.15 or more")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="what", required=True)
    p = sub.add_parser("look")
    p.add_argument("--match", required=True, help="its name, or the file with its games")
    p.add_argument("--under", default=str(paths.MATCHES), help="where to look for it, any depth below")
    p.add_argument("--name", default="", help="what to call the result")
    p.add_argument("--levels", default="3000,10000")
    p.add_argument("--nodes", type=int, default=20_000)
    p.add_argument("--games", type=int, default=0, help="so many, drawn by lot; 0: all")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--until", type=float, default=100, help="minutes")
    p = sub.add_parser("read")
    p.add_argument("file")
    a = ap.parse_args()
    {"look": look, "read": read}[a.what](a)


if __name__ == "__main__":
    main()
