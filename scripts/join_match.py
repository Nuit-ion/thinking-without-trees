"""Puts the parts of a match together that several machines played (scripts/duel_planners.py --part), and only then says the result.

    python scripts/join_match.py --name fair2_vs_fair --parts data/kaggle/fair_match2_*/data/matches/fair2_vs_fair --openings 500

Every opening has to be there once with either colour, and all parts must have been played by the same two players.
Result: data/matches/<name>/ as written by scripts/duel_planners.py
"""
from __future__ import annotations

import argparse
import gzip
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from chessr import paths  # noqa: E402
from duel_planners import verdict  # noqa: E402

SAME = ("new", "old", "base", "imagination", "openings", "valuer", "new_judge", "old_leads", "dream", "rules", "same_dream", "max_plies", "think", "old_thinks", "old_think")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--parts", nargs="+", required=True, help="folders with new_vs_old.jsonl.gz and args.json")
    ap.add_argument("--openings", type=int, default=500)
    ap.add_argument("--mark", type=float, default=0.0)
    a = ap.parse_args()
    games, players = [], set()
    for p in map(Path, a.parts):
        was = json.loads((p / "args.json").read_text())
        players.add(json.dumps([was.get(k) for k in SAME]))
        part = [json.loads(x) for x in gzip.open(p / "new_vs_old.jsonl.gz", "rt")]
        print(f"{p}: part {was['part']}, {len(part)} games, {was['precision']}")
        games += part
    assert len(players) == 1, "the parts were played by different players"
    seen = Counter((g["opening"], g["white"]) for g in games)
    missing = [(i, w) for i in range(a.openings) for w in (True, False) if not seen[i, w]]
    if missing or len(games) != 2 * a.openings:
        sys.exit(f"{len(games)} games, {len(missing)} missing, {sum(v - 1 for v in seen.values())} too many: no result")
    out = paths.MATCHES / a.name
    out.mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps({**was, "part": None, "parts": len(a.parts)}, indent=1))
    (out / "players.json").write_text(json.dumps(["new_vs_old"]))
    with gzip.open(out / "new_vs_old.jsonl.gz", "wt") as f:
        for g in sorted(games, key=lambda g: g["uid"]):
            f.write(json.dumps(g) + "\n")
    verdict(out, a.name, a.mark)


if __name__ == "__main__":
    main()
