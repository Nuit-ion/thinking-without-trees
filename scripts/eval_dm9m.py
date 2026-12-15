"""DeepMind's 9M model against our models on the same held-out positions.

Move accuracy against the database's deepest answer, on all positions and on the "depth
matters" slice (Stockfish's depth-1 and depth-12 moves differ), as in eval_depth.py. Optional:
our baseline on the same positions.

    python scripts/eval_dm9m.py --npz D:/chess_research_data/external/dm9m_bc/raw_params.npz \
        --baseline data/runs/baseline_v0/best.keras --n 8192 --out data/eval/dm9m.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402


def main():
    import chess
    import tensorflow as tf
    from chessr import encoding as enc, paths, searchless as sl, tfrecords
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True)
    ap.add_argument("--baseline")
    ap.add_argument("--n", type=int, default=8192)
    ap.add_argument("--shards", default=str(paths.DATA / "shards_depth"))
    ap.add_argument("--out")
    a = ap.parse_args()

    spec = {**tfrecords._TRAIN_SPEC, **tfrecords._DEPTH_SPEC, "fen": tf.io.FixedLenFeature([], tf.string)}
    parse = tfrecords.parse_batch_fn(64)
    pattern = f"{a.shards}/valid-*.tfrecord*"
    ds = tf.data.TFRecordDataset(sorted(tf.io.gfile.glob(pattern)),
                                 compression_type=tfrecords._compression_of(pattern)).batch(512)
    ours, fens, best, sf = [], [], [], []
    for raw in ds:
        x, _ = parse(raw)
        f = tf.io.parse_example(raw, spec)
        ours.append({k: v.numpy() for k, v in x.items()})
        fens += [s.decode() for s in f["fen"].numpy()]
        best.append(f["best"].numpy())
        sf.append(f["sf_best"].numpy())
        if len(fens) >= a.n:
            break
    n = min(a.n, len(fens))
    fens, best, sf = fens[:n], np.concatenate(best)[:n], np.concatenate(sf)[:n]
    hard = sf[:, 0] != sf[:, -1]
    boards = [enc.board_from_fen(f) for f in fens]
    target = np.array([sl.our_to_dm(int(b_), bd.turn) for b_, bd in zip(best, boards)])

    dm = sl.build_dm9m()
    sl.load_dm9m_weights(dm, a.npz)
    picks = []
    for i in range(0, n, 512):
        bs = boards[i:i + 512]
        x = {"tokens": np.stack([sl.tokenize(b.fen()) for b in bs]), "legal": np.stack([sl.legal_mask(b) for b in bs])}
        picks.append(np.asarray(dm.predict_on_batch(x)["policy"]).argmax(-1))
    mv = np.concatenate(picks)
    res = {"n": n, "n_hard": int(hard.sum()),
           "deepmind_9m_bc": {"all": float((mv == target).mean()), "hard": float((mv[hard] == target[hard]).mean())}}
    if a.baseline:
        import keras
        import zipfile
        import chessr.model  # noqa: F401  (registers the baseline's layers)
        with zipfile.ZipFile(a.baseline) as z:
            cfg = z.read("config.json").decode()
        bm = keras.saving.deserialize_keras_object(json.loads(cfg.replace("mixed_float16", "float32")))
        bm.load_weights(a.baseline)
        bp = np.concatenate([np.asarray(bm.predict_on_batch(x)["policy"]).argmax(-1) for x in ours])[:n]
        res["baseline"] = {"all": float((bp == best).mean()), "hard": float((bp[hard] == best[hard]).mean())}
    res["stockfish_d1"] = {"all": float((sf[:, 0] == best).mean()), "hard": float((sf[hard, 0] == best[hard]).mean())}
    res["stockfish_d12"] = {"all": float((sf[:, -1] == best).mean()), "hard": float((sf[hard, -1] == best[hard]).mean())}
    for k, v in res.items():
        if isinstance(v, dict):
            print(f"{k:16s} all {v['all']*100:5.2f}%   depth matters {v['hard']*100:5.2f}%")
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
