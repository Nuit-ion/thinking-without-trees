"""Phase 0 data download.

* Puzzles: downloads lichess_db_puzzle.csv.zst (~0.3 GB) whole.
* Eval DB: the full file is ~22.5 GB compressed (394M positions), so it is *streamed*:
  decompressed on the fly and re-split into part files of --part-size positions until
  --limit positions are kept. Parts are re-compressed jsonl.zst, so they keep every depth
  of every eval and can be re-mined later (Phase 2 depth-disagreement).
  --stride k keeps every k-th position, to sample further into the file.
  --resume keeps the complete parts already on disk and continues after them (it re-reads
  the skipped part of the stream, but writes nothing for it); network drops are retried
  the same way.

Usage:
    python scripts/download_data.py puzzles
    python scripts/download_data.py evals --limit 20000000
    python scripts/download_data.py evals --limit 100000000 --resume   # extend to 100M
"""
from __future__ import annotations

import argparse
import io
import json
import sys
import time
from pathlib import Path

import requests
import zstandard as zstd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from chessr import paths  # noqa: E402

EVAL_URL = "https://database.lichess.org/lichess_db_eval.jsonl.zst"
PUZZLE_URL = "https://database.lichess.org/lichess_db_puzzle.csv.zst"
UA = {"User-Agent": "chessr-research-downloader"}


def download_puzzles():
    out = paths.RAW / "lichess_db_puzzle.csv.zst"
    out.parent.mkdir(parents=True, exist_ok=True)
    with requests.get(PUZZLE_URL, stream=True, headers=UA, timeout=60) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        tmp = out.with_suffix(".part")
        done = 0
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
                done += len(chunk)
        if total and done != total:
            raise IOError(f"short download {done}/{total}")
        tmp.replace(out)
    print(f"puzzles -> {out} ({done / 1e6:.0f} MB)")


def existing_parts(out_dir: Path) -> int:
    """Number of complete parts evals_0000, evals_0001, ... present without a gap."""
    n = 0
    while (out_dir / f"evals_{n:04d}.jsonl.zst").exists():
        n += 1
    return n


def last_fen(part: Path) -> str:
    with open(part, "rb") as fh:
        text = io.TextIOWrapper(zstd.ZstdDecompressor().stream_reader(fh), encoding="utf-8")
        line = None
        for line in text:
            pass
    return json.loads(line)["fen"]


def stream_evals(limit: int, part_size: int, stride: int, resume: bool = False):
    out_dir = paths.RAW / "evals"
    out_dir.mkdir(parents=True, exist_ok=True)
    cctx = zstd.ZstdCompressor(level=6)
    part = existing_parts(out_dir) if resume else 0
    kept = part * part_size
    skip = kept * stride          # source lines already turned into parts
    seen = 0
    if kept >= limit:
        print(f"already have {kept:,} positions in {part} parts")
        return
    if skip:
        print(f"resuming after {part} parts: skipping {skip:,} source lines", flush=True)
    part_fh = part_w = None
    t0 = time.time()
    kept0 = kept

    def open_part(i):
        fh = open(out_dir / f"evals_{i:04d}.jsonl.zst.tmp", "wb")
        return fh, cctx.stream_writer(fh)

    def close_part(i, fh, w):
        w.close()
        (out_dir / f"evals_{i:04d}.jsonl.zst.tmp").replace(out_dir / f"evals_{i:04d}.jsonl.zst")

    try:
        with requests.get(EVAL_URL, stream=True, headers=UA, timeout=60) as r:
            r.raise_for_status()
            reader = zstd.ZstdDecompressor().stream_reader(r.raw)
            text = io.TextIOWrapper(io.BufferedReader(reader, 1 << 20), encoding="utf-8")
            for line in text:
                seen += 1
                if seen <= skip:
                    if seen % 5_000_000 == 0:
                        print(f"skipped {seen:,} lines", flush=True)
                    if seen == skip and stride == 1:
                        # the file is re-published monthly: check it still starts the same way
                        if json.loads(line)["fen"] != last_fen(out_dir / f"evals_{part - 1:04d}.jsonl.zst"):
                            raise SystemExit("the online file no longer matches the parts on disk "
                                             "(its order changed); download into a fresh directory")
                        print("resume point matches the last part on disk", flush=True)
                    continue
                if (seen - 1) % stride:
                    continue
                if part_w is None:
                    part_fh, part_w = open_part(part)
                part_w.write(line.encode())
                kept += 1
                if kept % part_size == 0:
                    close_part(part, part_fh, part_w)
                    part_w = None
                    part += 1
                    rate = (kept - kept0) / (time.time() - t0)
                    print(f"kept {kept:,} (seen {seen:,}) {rate:,.0f}/s", flush=True)
                if kept >= limit:
                    break
    except BaseException:
        if part_w is not None:
            part_w.close()   # release the unfinished .tmp part so a retry can delete it
        raise
    if part_w is not None:
        close_part(part, part_fh, part_w)
    print(f"done: kept {kept:,} positions in {part + (1 if kept % part_size else 0)} parts -> {out_dir}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="what", required=True)
    sub.add_parser("puzzles")
    e = sub.add_parser("evals")
    e.add_argument("--limit", type=int, default=20_000_000)
    e.add_argument("--part-size", type=int, default=500_000)
    e.add_argument("--stride", type=int, default=1)
    e.add_argument("--resume", action="store_true", help="continue after the complete parts on disk")
    e.add_argument("--retries", type=int, default=20, help="with --resume: restarts after network errors")
    a = ap.parse_args()
    if a.what == "puzzles":
        download_puzzles()
        return
    for attempt in range(a.retries + 1 if a.resume else 1):
        try:
            stream_evals(a.limit, a.part_size, a.stride, resume=a.resume)
            return
        except (requests.RequestException, zstd.ZstdError, OSError) as e:
            if not a.resume or attempt == a.retries:
                raise
            for tmp in (paths.RAW / "evals").glob("*.tmp"):
                tmp.unlink()          # the unfinished part is rebuilt from its start
            print(f"stream error ({type(e).__name__}: {e}); retry {attempt + 1}/{a.retries} in 30 s", flush=True)
            time.sleep(30)


if __name__ == "__main__":
    main()
