"""Would longer dreams notice the danger? (docs/IMAGINATION.md, step 3d check). Nothing is trained.

    python scripts/check_longer_dreams.py label --out data/eval/longer        (Stockfish, processor)
    python scripts/check_longer_dreams.py dream --out data/eval/longer        (the frozen model)
    python scripts/check_longer_dreams.py report --out data/eval/longer
"""
from __future__ import annotations

import argparse
import gzip
import json
import multiprocessing
import os
import pickle
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ["KERAS_BACKEND"] = "jax"
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import chess  # noqa: E402
import chess.engine  # noqa: E402
import numpy as np  # noqa: E402

from chessr import encoding as enc  # noqa: E402
from chessr import paths  # noqa: E402

LINES, REPLIES, PLIES, TRUST = 4, 4, 9, 0.02
ENGINE = None


def wp(cp):
    return 1 / (1 + 10 ** (-np.clip(cp, -3000, 3000) / 400))


def board(fen, moves):
    b = chess.Board(fen + " 0 1")
    for u in moves:
        b.push_uci(u)
    return b


def analyse(b, nodes):
    global ENGINE
    if ENGINE is None:
        ENGINE = chess.engine.SimpleEngine.popen_uci(str(paths.stockfish_path()))
        ENGINE.configure({"Threads": 1, "Hash": 32})
    return ENGINE.analyse(b, chess.engine.Limit(nodes=nodes), game=random.random())


def value_for(b, side, nodes):
    """Expected score for side, rules first (the position may already be a third repetition)."""
    if b.is_checkmate():
        return 0.0 if b.turn == side else 1.0
    if b.is_stalemate() or b.is_insufficient_material() or b.is_repetition(3) or b.is_fifty_moves():
        return 0.5
    return float(wp(analyse(b, nodes)["score"].pov(side).score(mate_score=10000)))


def label_fresh(x):
    b = board(x["fen"], x["moves"])
    side, out = b.turn, []
    for u in x["candidates"]:
        b.push_uci(u)
        out.append(value_for(b, side, 60000))
        b.pop()
    return out


def label_collapse(x):
    return [m.uci() for m in analyse(board(x["fen"], x["moves"] + [x["played"]]), 500000).get("pv", [])]


def fresh_positions():
    """One random own move of A from each of 2,000 games."""
    rnd, out = random.Random(3), []
    for name, a_is_new in (("wins_A_vs_start", True), ("wins_C_vs_A", False)):
        with gzip.open(paths.MATCHES / name / "new_vs_old.jsonl.gz", "rt") as f:
            for g in map(json.loads, f):
                moves, first = g["moves"].split(), chess.Board(g["fen"] + " 0 1").turn == chess.WHITE
                white = g["white"] == a_is_new                        # A's colour
                own = [k for k in range(len(moves)) if ((k % 2 == 0) == first) == white]
                if own:
                    k = rnd.choice(own)
                    out.append({"fen": g["fen"], "moves": moves[:k], "played": moves[k]})
    return out


def collapses(path):
    """The costliest own move of every lost game, where it cost 0.3 or more (from scripts/find_collapses.py's first run)."""
    out = []
    for g in pickle.load(open(path, "rb")):
        moves, side, worst = g["moves"].split(), chess.WHITE if g["loser_white"] else chess.BLACK, None
        turn = chess.Board(g["fen"] + " 0 1").turn
        for k in range(len(moves) - 1):
            if (turn if k % 2 == 0 else not turn) == side:
                d = wp(g["ev"][k][0]) - wp(g["ev"][k + 1][0])
                if worst is None or d > worst[0]:
                    worst = (d, k)
        if worst[0] >= .3:
            out.append({"fen": g["fen"], "moves": moves[:worst[1]], "played": moves[worst[1]]})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["positions", "label", "dream", "report"])
    ap.add_argument("--out", default=str(paths.EVAL / "longer"))
    ap.add_argument("--blunders", help="for positions: games with Stockfish values")
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.what == "report":
        return report(out)
    if a.what == "label":
        P = json.loads((out / "positions.json").read_text())
        with ProcessPoolExecutor(a.workers) as ex:
            (out / "pv.json").write_text(json.dumps(list(ex.map(label_collapse, P["collapses"]))))
            print("best play after the collapses: done", flush=True)
            v = []
            for i, r in enumerate(ex.map(label_fresh, P["fresh"], chunksize=4)):
                v.append(r)
                if i % 200 == 199:
                    print(i + 1, "labelled", flush=True)
            (out / "labels.json").write_text(json.dumps(v))
            print("labels done", flush=True)
            for c in multiprocessing.active_children():           # the engine's thread would keep them alive for ever
                c.terminate()
            os._exit(0)
    from chessr.dreamer import Dreamer, dream
    from chessr.lookahead import _log_policy
    m = Dreamer(paths.RUNS / "rl_long/last.keras", paths.RUNS / "imagine_gpu/winner")
    if a.what == "positions":
        P = {"fresh": fresh_positions()[:a.limit], "collapses": collapses(a.blunders)[:a.limit]}
        for i in range(0, len(P["fresh"]), 256):
            part = P["fresh"][i:i + 256]
            B = [board(x["fen"], x["moves"]) for x in part]
            _, logits, _ = m.look(B)
            for x, b, lg in zip(part, B, logits):
                x["candidates"] = [enc.index_to_move(int(k), b.turn).uci() for k in _log_policy(lg, b)[0][:LINES]]
        (out / "positions.json").write_text(json.dumps(P))
        print(len(P["fresh"]), "fresh,", len(P["collapses"]), "collapses; played move among the candidates:",
              np.mean([x["played"] in x["candidates"] for x in P["fresh"]]))
        return
    P, t = json.loads((out / "positions.json").read_text()), time.time()
    for name in ("collapses", "fresh"):
        keep = []
        for i in range(0, len(P[name]), 64):
            B = [board(x["fen"], x["moves"]) for x in P[name][i:i + 64]]
            d = dream(m, B, LINES, REPLIES, PLIES)
            d["uci"] = np.array([[enc.index_to_move(int(k), b.turn).uci() if k >= 0 else "" for k in r] for r, b in zip(d["moves"], B)])
            keep.append(d)
            print(name, i + len(B), f"{time.time() - t:.0f}s", flush=True)
        np.savez_compressed(out / f"dream_{name}.npz", **{k: np.concatenate([d[k] for d in keep]) for k in ("uci", "logp", "value")})
    pv, see = json.loads((out / "pv.json").read_text()), []
    for x, line in zip(P["collapses"], pv):                      # the judge along Stockfish's best play
        b, B = board(x["fen"], x["moves"]), []
        side = b.turn
        b.push_uci(x["played"])
        for u in [None] + line[:12]:
            if u:
                b.push_uci(u)
            B.append(b.copy())
        live = [c for c in B if any(c.legal_moves)]
        v = iter(m.look(live)[2]) if live else iter(())
        row = []
        for c in B:
            q = next(v) if any(c.legal_moves) else (0.0 if c.is_check() else 0.5)
            row.append(float(q if c.turn == side else 1 - q))
        see.append(row)
    (out / "judge_on_pv.json").write_text(json.dumps(see))
    print("dreams done", flush=True)


def report(out):
    P = json.loads((out / "positions.json").read_text())
    d = np.load(out / "dream_collapses.npz")
    row = [list(u).index(x["played"]) if x["played"] in u else -1 for u, x in zip(d["uci"], P["collapses"])]
    ok = np.array(row) >= 0
    own = np.array([d["value"][i, j] for i, j in enumerate(row) if j >= 0])                       # replies, plies
    worst = lambda v: np.where(np.isnan(v), np.inf, v).min(-2)                                    # noqa: E731
    print(f"COLLAPSES {ok.sum()} of {len(ok)} (median expected score of the bad move as the model sees it, share it sees as 0.3 or less)")
    see = json.loads((out / "judge_on_pv.json").read_text())
    for p in range(PLIES):
        w2, w4 = worst(own[:, :2])[:, p], worst(own)[:, p]
        line = np.array([s[min(p, len(s) - 1)] for s in see])
        print(f"  {p + 1} half-moves: own dream, 2 replies {np.median(w2):.2f} {(w2 <= .3).mean():.0%} | 4 replies {np.median(w4):.2f} {(w4 <= .3).mean():.0%}"
              f" | Stockfish's line {np.median(line):.2f} {(line <= .3).mean():.0%}")
    line = np.array([s[-1] for s in see])
    print(f"  Stockfish's line, 12 replies on: {np.median(line):.2f} {(line <= .3).mean():.0%}")
    d, L = np.load(out / "dream_fresh.npz"), json.loads((out / "labels.json").read_text())
    n = len(L)
    sf = np.full((n, LINES), -np.inf)
    for i, r in enumerate(L):
        assert [u for u in d["uci"][i] if u] == P["fresh"][i]["candidates"], i
        sf[i, :len(r)] = r
    loss = sf.max(1, keepdims=True) - sf                          # against the best of the 4 candidates
    at = np.arange(n)
    rng = np.random.default_rng(0)
    boot = rng.integers(0, n, (10000, n))

    def pick(replies, plies):
        v = worst(d["value"][:, :, :replies])[:, :, plies - 1]
        return np.where(np.isfinite(sf), v + TRUST * np.where(np.isfinite(d["logp"]), d["logp"], 0), -np.inf).argmax(1)
    base = loss[at, pick(2, 3)]

    def show(name, x):
        g = (base - x)[boot].mean(1)
        lo, hi = np.percentile(g, [2.5, 97.5])
        print(f"  {name:34s} loses {x.mean() * 100:.2f} per 100 moves; better than now by {(base - x).mean() * 100:+.2f} [{lo * 100:+.2f}, {hi * 100:+.2f}]"
              f" ({(base - x).mean() / base.mean():+.0%}); costs 0.2 or more: {(x >= .2).mean():.1%}")
        return (base - x).mean() / base.mean(), lo
    print(f"FRESH {n} positions, one a game")
    show("first choice, no dream", loss[:, 0])
    for r in (2, 4):
        for p in range(1, PLIES + 1):
            show(f"rule, {r} replies, {p} half-moves", loss[at, pick(r, p)])
    got = [P["fresh"][i]["candidates"].index(P["fresh"][i]["played"]) if P["fresh"][i]["played"] in P["fresh"][i]["candidates"] else -1 for i in at]
    got = np.array(got)
    print(f"  (A's move is a candidate in {(got >= 0).mean():.1%})")
    show("planner A as played (3 half-moves)", np.where(got >= 0, loss[at, np.maximum(got, 0)], base))
    q, lo = show("MARK: rule, 2 replies, 7 half-moves", loss[at, pick(2, 7)])
    print("MARK", "PASSED" if q >= .10 and lo > 0 else "FAILED")


if __name__ == "__main__":
    main()
