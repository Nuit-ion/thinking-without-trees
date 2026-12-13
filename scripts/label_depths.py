"""Label shard positions with Stockfish's answer at increasing depths (depth-indexed targets).

One depth-12 search per position yields the best move at every depth 1..12 (from Stockfish's
per-depth info lines). Each output record is the input record plus:
    sf_best  int64[8]   best move at depths 1, 2, 3, 4, 6, 8, 10, 12 (vocab id, side-to-move frame)
    sf_wp    float[8]   side-to-move win probability at those depths
Records keep every original feature, so the train/valid split and all other targets are
unchanged. Work is per input shard and resumable (finished outputs are skipped). Only the main
process loads TensorFlow; the workers run python-chess and Stockfish, so memory stays low.

    python scripts/label_depths.py --src D:/chess_research_data/shards_pv --out data/shards_depth \
        --stride 10 --workers 10
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

DEPTHS = (1, 2, 3, 4, 6, 8, 10, 12)
_ENGINE = None


def _engine():
    global _ENGINE
    if _ENGINE is None:
        import chess.engine
        from chessr import paths
        _ENGINE = chess.engine.SimpleEngine.popen_uci(str(paths.stockfish_path()))
        _ENGINE.configure({"Threads": 1, "Hash": 16})
    return _ENGINE


def label_board(board) -> tuple[list[int], list[float]] | None:
    import chess.engine
    from chessr import encoding as enc
    from chessr.labels import cp_to_winprob
    best, wp = {}, {}
    with _engine().analysis(board, chess.engine.Limit(depth=max(DEPTHS))) as an:
        for info in an:
            d, pv, sc = info.get("depth"), info.get("pv"), info.get("score")
            if d is None or not pv or sc is None or info.get("multipv", 1) != 1:
                continue
            s = sc.pov(board.turn)
            best[d] = pv[0]
            wp[d] = (1.0 if s.mate() > 0 else 0.0) if s.is_mate() else cp_to_winprob(s.score())
    if not best:
        return None
    out_b, out_w, last = [], [], None
    for d in DEPTHS:
        got = [x for x in best if x <= d]
        if got:
            last = max(got)
        if last is None:          # first info line came after depth d: use the shallowest seen
            last = min(best)
        out_b.append(enc.move_to_index(best[last], board.turn))
        out_w.append(float(wp[last]))
    return out_b, out_w


def label_fen(fen: str):
    """Worker: python-chess + Stockfish only (no TensorFlow, so each worker stays small).
    If the engine dies, start a new one and retry once; a position that fails twice is skipped."""
    global _ENGINE
    from chessr import encoding as enc
    for attempt in (1, 2):
        try:
            return label_board(enc.board_from_fen(fen))
        except Exception as e:  # engine crash or protocol error
            print(f"engine error on {fen!r} (attempt {attempt}): {type(e).__name__}: {e}",
                  file=sys.stderr, flush=True)
            try:
                _ENGINE.quit()
            except Exception:
                pass
            _ENGINE = None
    return None


def label_shard(pool, src: str, dst: str, stride: int) -> dict:
    """Main process: read every stride-th record, label in the pool, write the extended records."""
    import tensorflow as tf
    t0 = time.time()
    recs = [tf.train.Example.FromString(raw.numpy())
            for i, raw in enumerate(tf.data.TFRecordDataset(src, compression_type="GZIP")) if i % stride == 0]
    fens = [r.features.feature["fen"].bytes_list.value[0].decode() for r in recs]
    kept = 0
    tmp = dst + ".tmp"
    with tf.io.TFRecordWriter(tmp, options=tf.io.TFRecordOptions(compression_type="GZIP")) as w:
        for ex, lab in zip(recs, pool.imap(label_fen, fens, chunksize=32)):
            if lab is None:
                continue
            ex.features.feature["sf_best"].int64_list.value.extend(lab[0])
            ex.features.feature["sf_wp"].float_list.value.extend(lab[1])
            w.write(ex.SerializeToString())
            kept += 1
    os.replace(tmp, dst)
    return {"shard": Path(src).name, "positions": len(recs), "kept": kept, "seconds": round(time.time() - t0, 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="shard directory with train-*/valid-* .tfrecord.gz")
    ap.add_argument("--out", required=True)
    ap.add_argument("--stride", type=int, default=10, help="label every n-th record")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--max-shards", type=int, default=None, help="per split, for tests")
    ap.add_argument("--splits", default="valid,train")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    jobs = []
    for split in a.splits.split(","):
        srcs = sorted(Path(a.src).glob(f"{split}-*.tfrecord.gz"))[: a.max_shards]
        for s in srcs:
            dst = out / s.name
            if not dst.exists():
                jobs.append((str(s), str(dst), a.stride))
    print(f"{len(jobs)} shards to label with {a.workers} workers, depths {DEPTHS}", flush=True)
    t0, total = time.time(), 0
    with Pool(a.workers) as pool:
        for src, dst, stride in jobs:
            r = label_shard(pool, src, dst, stride)
            total += r["kept"]
            print(json.dumps(r), flush=True)
    stats = {"depths": DEPTHS, "stride": a.stride, "labelled_this_run": total,
             "seconds": round(time.time() - t0, 1)}
    (out / "label_stats.json").write_text(json.dumps(stats))
    print("TOTAL", json.dumps(stats), flush=True)


if __name__ == "__main__":
    main()
