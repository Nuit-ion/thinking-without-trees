"""Thousands of games against Stockfish at fixed nodes, with paired comparisons between versions.

Every version plays the same openings, with both colours, against the same Stockfish settings, so
differences between versions are measured opening by opening. Games: 2 x openings x rungs each.

    python scripts/arena.py --name retrofit --openings data/eval/book_10ply.epd --n-openings 12500 \
        --sf-nodes 100 300 --player baseline=data/runs/baseline_v0/best.keras \
        --player k1=data/runs/retrofit_probe/last.keras:1 --player k8=data/runs/retrofit_probe/last.keras:8
    python scripts/arena.py --name retrofit --analyze-only

Two models against each other (2 games per opening, the second player is the opponent):
    python scripts/arena.py --name new_vs_old --duel new=a.keras:1 old=b.keras:1

Results: data/matches/<name>/<player>.jsonl.gz (one game per line, with its moves), summary.json.
A version whose file is complete is not played again, so an interrupted run can be restarted.
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

os.environ.setdefault("KERAS_BACKEND", "jax")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402

from chessr import paths  # noqa: E402


def elo_of(score):
    s = np.clip(score, 1e-4, 1 - 1e-4)
    return 400 * np.log10(s / (1 - s))


def summarize(out_dir: Path, boot: int = 1000) -> dict:
    games = {}
    order = json.loads((out_dir / "players.json").read_text())
    for p in order:
        f = out_dir / f"{p}.jsonl.gz"
        if f.exists():
            games[p] = [json.loads(line) for line in gzip.open(f, "rt")]
    rng = np.random.default_rng(0)
    res, tables = {"players": {}, "differences": {}}, {}
    for p, gs in games.items():
        row = {"n": len(gs), "rungs": {}, "draws": dict(Counter(g["reason"] for g in gs if g["score"] == 0.5)),
               "mean_plies": float(np.mean([g["plies"] for g in gs])),
               "distinct_games": len({(g["fen"], g["white"], g["nodes"], g["moves"]) for g in gs})}
        for n in sorted({g["nodes"] for g in gs}):
            r = [g for g in gs if g["nodes"] == n]
            pair = {}                                    # both colours of an opening, averaged
            for g in r:
                pair.setdefault(g["opening"], []).append(g["score"])
            ops = np.array(sorted(pair))
            s = np.array([np.mean(pair[o]) for o in ops])
            tables[p, n] = dict(zip(ops.tolist(), s.tolist()))
            b = elo_of(s[rng.integers(0, len(s), (boot, len(s)))].mean(1)) if len(s) * boot < 4e7 else \
                elo_of(np.array([s[rng.integers(0, len(s), len(s))].mean() for _ in range(boot)]))
            row["rungs"][n] = {"games": len(r), "win": sum(g["score"] == 1 for g in r) / len(r),
                               "draw": sum(g["score"] == 0.5 for g in r) / len(r),
                               "score": float(s.mean()), "elo_vs_rung": float(elo_of(s.mean())),
                               "ci95": [float(x) for x in np.percentile(b, [2.5, 97.5])]}
        res["players"][p] = row
    names = list(games)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            d = {}
            rungs = [n for n in res["players"][a]["rungs"] if (b, n) in tables]
            point, samples = [], []
            for n in rungs:
                ops = sorted(set(tables[a, n]) & set(tables[b, n]))
                x = np.array([[tables[a, n][o], tables[b, n][o]] for o in ops])
                point.append(elo_of(x[:, 1].mean()) - elo_of(x[:, 0].mean()))
                bs = np.array([x[rng.integers(0, len(x), len(x))].mean(0) for _ in range(boot)])
                samples.append(elo_of(bs[:, 1]) - elo_of(bs[:, 0]))
                d[f"n{n}"] = {"elo": float(point[-1]), "ci95": [float(v) for v in np.percentile(samples[-1], [2.5, 97.5])]}
            if rungs:
                m = np.mean(samples, axis=0)
                d["all rungs"] = {"elo": float(np.mean(point)), "ci95": [float(v) for v in np.percentile(m, [2.5, 97.5])]}
            res["differences"][f"{b} - {a}"] = d
    return res


def show(res: dict):
    for p, r in res["players"].items():
        print(f"{p}: {r['n']:,} games ({r['distinct_games']:,} different), {r['mean_plies']:.0f} plies on average")
        for n, q in r["rungs"].items():
            print(f"   vs {'sf19-n' + str(n) if int(n) else 'the other model'}: win {q['win']*100:.1f}%  draw {q['draw']*100:.1f}%  score {q['score']*100:.2f}%"
                  f"  Elo {q['elo_vs_rung']:+.1f} [{q['ci95'][0]:+.1f}, {q['ci95'][1]:+.1f}]")
        print("   draws by: " + ", ".join(f"{k} {v}" for k, v in sorted(r["draws"].items(), key=lambda kv: -kv[1])))
    for k, d in res["differences"].items():
        print(f"{k}: " + "  ".join(f"{n} {v['elo']:+.1f} [{v['ci95'][0]:+.1f}, {v['ci95'][1]:+.1f}]" for n, v in d.items()))


def main():
    from chessr.arena import duel_picker, model_picker, play_match
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--player", action="append", default=[], help="name=checkpoint[:k]")
    ap.add_argument("--openings", default=str(paths.EVAL / "book_10ply.epd"))
    ap.add_argument("--n-openings", type=int)
    ap.add_argument("--sf-nodes", type=int, nargs="+", default=[100, 300])
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--group", type=int, default=128, help="games per group; each worker runs two groups")
    ap.add_argument("--max-groups", type=int, default=8)
    ap.add_argument("--analyze-only", action="store_true")
    ap.add_argument("--duel", nargs=2, metavar="NAME=CHECKPOINT[:K]")
    a = ap.parse_args()
    out_dir = paths.MATCHES / a.name
    out_dir.mkdir(parents=True, exist_ok=True)

    if not a.analyze_only:
        fens = [" ".join(line.split()[:4]) for line in Path(a.openings).read_text().splitlines() if line.strip()]
        fens = fens[:a.n_openings]
        if a.n_openings and len(fens) < a.n_openings:
            sys.exit(f"{a.openings} has only {len(fens)} openings")
        specs = [{"opening": i, "fen": f, "white": w, "nodes": n}
                 for i, f in enumerate(fens) for n in a.sf_nodes for w in (True, False)]
        if a.duel:
            (one, x), (two, y) = (p.split("=", 1) for p in a.duel)
            specs = [{"opening": i, "fen": f, "white": w, "nodes": 0, "uid": 2 * i + (not w)}
                     for i, f in enumerate(fens) for w in (True, False)]
            a.player = [f"{one}_vs_{two}="]
        players = dict(p.split("=", 1) for p in a.player)
        (out_dir / "players.json").write_text(json.dumps(list(players)))
        for name, spec in players.items():
            final = out_dir / f"{name}.jsonl.gz"
            if final.exists():
                print(f"{name}: already played", flush=True)
                continue

            def load(spec):
                path, _, k = spec.rpartition(":")
                return model_picker(path, int(k)) if k.isdigit() else model_picker(spec, None)
            pick = duel_picker(load(x), load(y)) if a.duel else load(spec)

            def keep(r):
                if a.duel and not r["white"]:      # self-play scores are White's: make them the first player's
                    r = {**r, "score": 1 - r["score"]}
                f.write(json.dumps(r) + "\n")
            part = final.with_suffix(".part")
            with gzip.open(part, "wt") as f:
                def report(s, t):
                    print(f"  {name}: {s['games']:,}/{len(specs):,} games, {t:.0f}s, "
                          f"{s['positions'] / t:,.0f} model moves/s", flush=True)
                st = play_match(pick, specs, str(paths.stockfish_path()), a.workers, a.group, a.max_groups,
                                report=report, sink=keep,
                                rep=pick.rep)
            part.replace(final)
            print(f"{name}: {st['games']:,} games in {st['seconds']:.0f}s ({st['games'] / st['seconds']:.1f}/s, "
                  f"{st['positions'] / st['seconds']:,.0f} model moves/s, waiting on the model "
                  f"{100 * st['model_s'] / st['seconds']:.0f}%)", flush=True)
    res = summarize(out_dir)
    (out_dir / "summary.json").write_text(json.dumps(res, indent=2))
    show(res)


if __name__ == "__main__":
    t = time.time()
    main()
    print(f"total {time.time() - t:.0f}s")
