"""A rating for the dreamer: games against Stockfish 19's rated levels (UCI_Elo).

    python scripts/rate_player.py --name rated --model data/runs/rl_long/last.keras \
        --run data/runs/imagine_gpu/winner --levels 1500 1800 2100 2400 2700 --n-openings 50

Stockfish's authors calibrated these levels on the CCRL 40/4 computer list at 120 s + 1 s per game. At such a
level it chooses its move when the search reaches depth 1 + level (Skill in search.h and search.cpp, sf_19), so the clock
matters little; here every search goes to --depth, deeper than any level used needs. The rating is the one that
best explains all scores together; intervals resample openings. It is a computer-list rating, not a human one.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ.setdefault("KERAS_BACKEND", "jax")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

from chessr import paths  # noqa: E402

PLAYERS = {"one_look": None, "dreamer": (3, 1, 2, 0.03), "dreamer_deep": (4, 2, 3, 0.02)}


def skill(elo):
    """Stockfish's own formula."""
    e = (elo - 1320) / (3190 - 1320)
    return float(np.clip(((37.2473 * e - 40.8525) * e + 22.2943) * e - 0.311438, 0, 19))


class Rated:
    """Several Stockfish processes; an opening always meets the same one."""

    def __init__(self, n, depth, hash_mb=128):
        from chessr.arena import Uci
        self.engines, self.depth = [Uci(str(paths.stockfish_path()), hash_mb) for _ in range(n)], depth
        for e in self.engines:
            e.say("setoption name UCI_LimitStrength value true")
        self.pool = ThreadPoolExecutor(n)

    def moves(self, games):
        import chess
        res = [None] * len(games)

        def serve(k):
            e = self.engines[k]
            for i, g in enumerate(games):
                if g.spec["opening"] % len(self.engines) == k:
                    e.say(f"setoption name UCI_Elo value {g.spec['nodes']}")
                    e.say(f"position fen {g.start}" + (" moves " + " ".join(g.moves) if g.moves else "") + f"\ngo depth {self.depth}")
                    res[i] = chess.Move.from_uci(e.until("bestmove").split()[1])
        list(self.pool.map(serve, range(len(self.engines))))
        return res


def fit(levels, scores):
    """The rating whose expected scores add up to the points won."""
    lo, hi = 0.0, 4500.0
    for _ in range(50):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if (1 / (1 + 10 ** ((levels - mid) / 400))).sum() < scores.sum() else (lo, mid)
    return lo


def report(out):
    res, rng = {}, np.random.default_rng(0)
    for p in PLAYERS:
        f = out / f"{p}.json"
        if not f.exists():
            continue
        gs = json.loads(f.read_text())
        lv, sc, op = (np.array([g[k] for g in gs], float) for k in ("nodes", "score", "opening"))
        by = [np.flatnonzero(op == o) for o in np.unique(op)]
        boot = [fit(lv[i], sc[i]) for i in (np.concatenate([by[j] for j in rng.integers(0, len(by), len(by))]) for _ in range(1000))]
        res[p] = {"rating": fit(lv, sc), "ci95": np.percentile(boot, [2.5, 97.5]).tolist(), "games": len(gs),
                  "scores": {int(x): float(sc[lv == x].mean()) for x in np.unique(lv)}}
        print(f"{p}: rating {res[p]['rating']:.0f} [{res[p]['ci95'][0]:.0f}, {res[p]['ci95'][1]:.0f}] from {len(gs)} games; " + "  ".join(
            f"vs {x}: {100*s:.1f}%" + (f" ({x + 400*np.log10(s/(1-s)):.0f})" if 0 < s < 1 else "") for x, s in res[p]["scores"].items()), flush=True)
    (out / "summary.json").write_text(json.dumps(res, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--openings", default=str(paths.EVAL / "book_10ply.epd"))
    ap.add_argument("--n-openings", type=int, default=50)
    ap.add_argument("--levels", type=int, nargs="+", default=[1500, 1800, 2100, 2400, 2700])
    ap.add_argument("--depth", type=int, default=13)
    ap.add_argument("--engines", type=int, default=5)
    a = ap.parse_args()
    from play_stockfish import play
    from chessr.dreamer import Dreamer, dream
    from chessr.inference import ModelPlayer
    from chessr.lookahead import choose
    need = max(1 + int(skill(x)) for x in a.levels)
    if a.depth < need:
        sys.exit(f"these levels choose at depth {need}: --depth must be at least that")
    out = paths.MATCHES / a.name
    out.mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps(vars(a), indent=1))
    fens = [" ".join(x.split()[:4]) for x in Path(a.openings).read_text().splitlines() if x.strip()][:a.n_openings]
    specs = [{"opening": i, "fen": f, "white": w, "nodes": n} for n in a.levels for i, f in enumerate(fens) for w in (True, False)]
    one, m, sf = ModelPlayer(a.model, k=1), Dreamer(a.model, a.run), Rated(a.engines, a.depth)
    for p, s in PLAYERS.items():
        f = out / f"{p}.json"
        if not f.exists():
            pick = (lambda bs: one.evaluate(bs)[0].argmax(-1)) if s is None else \
                (lambda bs, s=s: choose(dream(m, bs, *s[:3]), *s))
            f.write_text(json.dumps(play(pick, specs, sf, p)))
        report(out)
    for e in sf.engines:
        e.close()


if __name__ == "__main__":
    main()
