"""Convert streamed eval parts (data/raw/evals/*.jsonl.zst) into TFRecord shards.

One raw part -> one train shard + one valid shard (1% of positions, chosen by a hash of
the position, so the split is stable across rebuilds). Positions listed in
data/eval/exclude_fens.txt (the frozen puzzle eval set) are dropped from both.

Usage:
    python scripts/build_shards.py --workers 10
    # v1 extension: parts 40+ into their own directory (v1 = data/shards + data/shards_v1)
    python scripts/build_shards.py --first-part 40 --out data/shards_v1
"""
from __future__ import annotations

import argparse
import io
import json
import os
import sys
import time
import zlib
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from chessr import paths  # noqa: E402

VALID_PERCENT = 1
_EXCLUDE: set[str] = set()
_OUT = paths.SHARDS


def _init(exclude_path: str | None, out: str):
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
    global _EXCLUDE, _OUT
    _OUT = Path(out)
    if exclude_path and Path(exclude_path).exists():
        _EXCLUDE = set(Path(exclude_path).read_text().splitlines())


def convert(part: str) -> dict:
    import zstandard as zstd

    from chessr import labels, tfrecords

    part = Path(part)
    stem = part.name.split(".")[0]
    out_train = _OUT / f"train-{stem}.tfrecord.gz"
    out_valid = _OUT / f"valid-{stem}.tfrecord.gz"
    if out_train.exists() and out_valid.exists():
        return {"part": stem, "skipped": True}
    stats = {"part": stem, "train": 0, "valid": 0, "dropped": 0, "excluded": 0}
    tmp_t, tmp_v = out_train.with_suffix(".tmp"), out_valid.with_suffix(".tmp")
    wt, wv = tfrecords.writer(tmp_t), tfrecords.writer(tmp_v)
    with open(part, "rb") as fh:
        text = io.TextIOWrapper(zstd.ZstdDecompressor().stream_reader(fh), encoding="utf-8")
        for line in text:
            try:
                ex = labels.example_from_record(json.loads(line))
            except Exception:
                ex = None
            if ex is None:
                stats["dropped"] += 1
                continue
            if ex.fen in _EXCLUDE:
                stats["excluded"] += 1
                continue
            if zlib.crc32(ex.fen.encode()) % 100 < VALID_PERCENT:
                wv.write(tfrecords.serialize(ex))
                stats["valid"] += 1
            else:
                wt.write(tfrecords.serialize(ex))
                stats["train"] += 1
    wt.close()
    wv.close()
    tmp_t.replace(out_train)
    tmp_v.replace(out_valid)
    (_OUT / f"{stem}.stats.json").write_text(json.dumps(stats))
    return stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--exclude", default=str(paths.EVAL / "exclude_fens.txt"))
    ap.add_argument("--max-parts", type=int, default=None)
    ap.add_argument("--first-part", type=int, default=0, help="skip raw parts numbered below this")
    ap.add_argument("--out", default=str(paths.SHARDS), help="shard directory")
    a = ap.parse_args()
    out = Path(a.out)

    parts = sorted(str(p) for p in (paths.RAW / "evals").glob("evals_*.jsonl.zst")
                   if int(p.name.split(".")[0].split("_")[1]) >= a.first_part)[: a.max_parts]
    if not parts:
        sys.exit("no raw parts; run scripts/download_data.py evals first")
    if not Path(a.exclude).exists():
        print(f"WARNING: {a.exclude} missing; run scripts/make_puzzle_set.py first to keep eval puzzles out of training")
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    totals = {"train": 0, "valid": 0, "dropped": 0, "excluded": 0}
    with Pool(a.workers, initializer=_init, initargs=(a.exclude, str(out))) as pool:
        for s in pool.imap_unordered(convert, parts):
            print(json.dumps(s), flush=True)
            for k in totals:
                totals[k] += s.get(k, 0)
    totals = {k: 0 for k in totals}  # recount over every built part, including skipped ones
    for f in out.glob("*.stats.json"):
        st = json.loads(f.read_text())
        for k in totals:
            totals[k] += st.get(k, 0)
    totals["parts"] = len(list(out.glob("*.stats.json")))
    totals["seconds"] = round(time.time() - t0, 1)
    print("TOTAL", json.dumps(totals))
    (out / "build_stats.json").write_text(json.dumps(totals, indent=2))


if __name__ == "__main__":
    main()
