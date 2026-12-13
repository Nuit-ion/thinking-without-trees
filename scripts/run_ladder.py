"""Engine matches with cutechess-cli and an Elo ladder fit.

Phase 0 gate run (Stockfish 19 against itself at fixed node counts, round robin):
    python scripts/run_ladder.py --name sf_ladder --sf-nodes 1000 3000 10000 30000 100000 --rounds 40

Put a trained model on the ladder (gauntlet: the model plays every Stockfish rung):
    python scripts/run_ladder.py --name baseline_v0 --model data/runs/baseline_v0/best.keras \
        --sf-nodes 1000 3000 10000 --mode gauntlet --rounds 50

Re-fit ratings from an existing PGN:   --analyze-only
Results: data/matches/<name>/{games.pgn, cutechess.log, ladder.json}
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from chessr import elo, paths  # noqa: E402


def sf_name(n: int) -> str:
    return f"sf19-n{n // 1000}k" if n % 1000 == 0 else f"sf19-n{n}"


def build_cmd(a, out_dir: Path) -> list[str]:
    cc = str(paths.cutechess_path())
    sf = str(paths.stockfish_path())
    cmd = [cc, "-tournament", "gauntlet" if a.mode == "gauntlet" else "round-robin",
           "-concurrency", str(a.concurrency), "-rounds", str(a.rounds), "-games", "2", "-repeat",
           "-openings", f"file={a.book}", "format=epd", "order=random",
           "-srand", str(a.seed),
           "-resign", "movecount=4", "score=1000", "twosided=true",
           "-draw", "movenumber=40", "movecount=8", "score=10",
           "-maxmoves", "300", "-recover",
           "-pgnout", str(out_dir / "games.pgn"), "min",
           "-each", "proto=uci", "tc=inf"]
    engines = []
    if a.model:  # in gauntlet mode the first engine is the one under test
        py = sys.executable
        engines += ["-engine", f"name={a.model_name}", f"cmd={py}", f"dir={ROOT}",
                    f"arg={ROOT / 'scripts' / 'uci_engine.py'}", "arg=--model", f"arg={Path(a.model).resolve()}",
                    "arg=--k", f"arg={a.k}", "arg=--search-nodes", f"arg={a.search_nodes}"]
        if a.gpu:
            engines += ["arg=--gpu"]
    for n in a.sf_nodes:
        engines += ["-engine", f"name={sf_name(n)}", f"cmd={sf}", f"nodes={n}",
                    "option.Threads=1", "option.Hash=16"]
    return cmd + engines


def analyze(out_dir: Path, sf_nodes: list[int], boot: int, anchor_pgns: list[str] = ()) -> dict:
    games = elo.read_pgn_results(out_dir / "games.pgn")
    n_own = len(games)
    for pgn in anchor_pgns:   # e.g. the Stockfish-only ladder, so the rungs stay tied to each other
        games = games + elo.read_pgn_results(Path(pgn))
    if not games:
        sys.exit("no finished games in PGN")
    anchor = sf_name(min(sf_nodes))
    ratings = elo.fit(games, anchor)
    samples = elo.bootstrap_samples(games, anchor, n=boot)
    table = {p: {"elo": round(r), "ci95": [round(x) for x in elo.ci(samples[p])]}
             for p, r in sorted(ratings.items(), key=lambda kv: kv[1])}
    rungs = sorted(sf_nodes)
    steps = []
    for lo, hi in zip(rungs, rungs[1:]):
        d = samples[sf_name(hi)] - samples[sf_name(lo)]
        steps.append({"from": sf_name(lo), "to": sf_name(hi), "node_ratio": hi / lo,
                      "delta": round(ratings[sf_name(hi)] - ratings[sf_name(lo)]),
                      "ci95": [round(x) for x in elo.ci(d)]})
    return {"anchor": f"{anchor} = 0", "n_games": n_own, "n_anchor_games": len(games) - n_own,
            "anchor_pgns": [str(x) for x in anchor_pgns], "ratings": table,
            "sf_steps": steps, "pairings": elo.pair_table(games)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--sf-nodes", type=int, nargs="+", default=[1000, 3000, 10000, 30000, 100000])
    ap.add_argument("--model")
    ap.add_argument("--model-name")
    ap.add_argument("--k", type=int, default=8, help="loop count when --model is a Thinker")
    ap.add_argument("--search-nodes", type=int, default=0,
                    help="model plays with a PUCT search of this many nodes (0 = searchless)")
    ap.add_argument("--gpu", action="store_true", help="model engine uses the GPU (use --concurrency 1)")
    ap.add_argument("--mode", choices=["round-robin", "gauntlet"], default="round-robin")
    ap.add_argument("--rounds", type=int, default=40, help="each pairing plays 2*rounds games")
    ap.add_argument("--concurrency", type=int, default=10)
    ap.add_argument("--book", default=str(paths.EVAL / "book_8ply.epd"))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--bootstrap", type=int, default=300)
    ap.add_argument("--analyze-only", action="store_true")
    ap.add_argument("--anchor-pgn", nargs="*", default=[],
                    help="extra PGNs fitted together with this match (e.g. data/matches/sf_ladder/games.pgn)")
    a = ap.parse_args()
    if a.model and not a.model_name:
        a.model_name = Path(a.model).parent.name

    out_dir = paths.MATCHES / a.name
    out_dir.mkdir(parents=True, exist_ok=True)
    if not a.analyze_only:
        if not Path(a.book).exists():
            sys.exit(f"missing opening book {a.book}; run scripts/make_book.py")
        cmd = build_cmd(a, out_dir)
        (out_dir / "command.txt").write_text(subprocess.list2cmdline(cmd))
        t0 = time.time()
        with open(out_dir / "cutechess.log", "w") as log:
            proc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT)
        print(f"cutechess exit {proc.returncode} after {time.time() - t0:.0f}s; log: {out_dir / 'cutechess.log'}")

    res = analyze(out_dir, a.sf_nodes, a.bootstrap, a.anchor_pgn)
    (out_dir / "ladder.json").write_text(json.dumps(res, indent=2))
    print(f"\n{res['n_games']} games (+{res['n_anchor_games']} anchor games), anchor {res['anchor']}")
    for p, r in res["ratings"].items():
        print(f"  {p:>18}  {r['elo']:>6}  [{r['ci95'][0]}, {r['ci95'][1]}]")
    for s in res["sf_steps"]:
        print(f"  {s['from']} -> {s['to']} (x{s['node_ratio']:g}): {s['delta']:+d}  [{s['ci95'][0]}, {s['ci95'][1]}]")


if __name__ == "__main__":
    main()
