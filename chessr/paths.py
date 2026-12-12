"""Central paths. Override the data root with the CHESSR_DATA environment variable."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = Path(os.environ.get("CHESSR_DATA", ROOT / "data"))

RAW = DATA / "raw"                # downloaded / streamed source files
SHARDS = DATA / "shards"          # TFRecord shards
EVAL = DATA / "eval"              # frozen evaluation sets (puzzles, opening book)
RUNS = DATA / "runs"              # checkpoints, logs
MATCHES = DATA / "matches"        # cutechess PGNs and ladder results
ENGINES = DATA / "engines"


def _first(pattern: str) -> Path | None:
    hits = sorted(ENGINES.glob(pattern))
    return hits[0] if hits else None


def stockfish_path() -> Path:
    p = os.environ.get("STOCKFISH") or _first("sf19/**/stockfish*.exe") or _first("sf19/**/stockfish*")
    if not p:
        raise FileNotFoundError("Stockfish 19 not found; run scripts/setup_engines.py or set STOCKFISH")
    return Path(p)


def cutechess_path() -> Path:
    p = os.environ.get("CUTECHESS") or _first("cutechess/**/cutechess-cli.exe") or _first("cutechess/**/cutechess-cli")
    if not p:
        raise FileNotFoundError("cutechess-cli not found; run scripts/setup_engines.py or set CUTECHESS")
    return Path(p)
