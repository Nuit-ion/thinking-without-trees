"""Phase 0 gate: does the harness reproduce a sensible Elo ladder for Stockfish 19 at
1k, 10k and 100k nodes?

Pass criteria (all must hold):
  1. Ratings strictly increase with node count across every rung.
  2. Each 10x step in nodes (1k->10k, 10k->100k) gains between MIN and MAX Elo,
     and the bootstrap 95% CI of that gain lies entirely above zero.
  3. The two 10x gains agree within a factor of 2.5 (diminishing returns are expected,
     but a wildly uneven ladder points at a harness bug, e.g. nodes not being applied).

    python scripts/check_gate0.py --ladder data/matches/sf_ladder/ladder.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from chessr import elo, paths  # noqa: E402

MIN_GAIN, MAX_GAIN = 100, 900


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ladder", default=str(paths.MATCHES / "sf_ladder" / "ladder.json"))
    a = ap.parse_args()
    lad_path = Path(a.ladder)
    lad = json.loads(lad_path.read_text())
    r = {k: v["elo"] for k, v in lad["ratings"].items() if k.startswith("sf19-")}
    nodes = {k: int(k.split("-n")[1].replace("k", "000")) for k in r}
    order = sorted(r, key=nodes.get)
    checks = []

    mono = all(r[x] < r[y] for x, y in zip(order, order[1:]))
    checks.append(("ratings increase with nodes: " + " < ".join(f"{k}({r[k]})" for k in order), mono))

    games = elo.read_pgn_results(lad_path.parent / "games.pgn")
    samples = elo.bootstrap_samples(games, order[0], n=300)
    gains = []
    for lo, hi in (("sf19-n1k", "sf19-n10k"), ("sf19-n10k", "sf19-n100k")):
        if lo not in r or hi not in r:
            checks.append((f"{lo} and {hi} both on the ladder", False))
            continue
        g = r[hi] - r[lo]
        c = elo.ci(samples[hi] - samples[lo])
        gains.append(g)
        checks.append((f"{lo} -> {hi}: {g:+d} Elo, 95% CI [{c[0]:.0f}, {c[1]:.0f}] within [{MIN_GAIN}, {MAX_GAIN}] and CI > 0",
                       MIN_GAIN <= g <= MAX_GAIN and c[0] > 0))
    if len(gains) == 2:
        ratio = max(gains) / max(1, min(gains))
        checks.append((f"10x gains consistent (ratio {ratio:.2f} <= 2.5)", ratio <= 2.5))

    for msg, ok in checks:
        print(f"[{'PASS' if ok else 'FAIL'}] {msg}")
    passed = all(ok for _, ok in checks)
    print("\nGATE 0:", "PASSED" if passed else "FAILED")
    (lad_path.parent / "gate0.json").write_text(json.dumps(
        {"passed": passed, "checks": [{"check": m, "ok": o} for m, o in checks]}, indent=2))
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
