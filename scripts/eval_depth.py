"""Does thinking longer find deeper moves? Loop scaling on depth-labelled held-out positions.

For each loop count k, move accuracy against the database's deepest answer and against
Stockfish at each depth, on all positions and on the "depth matters" slice (Stockfish's depth-1
and depth-12 moves differ). Works on a depth-matched (readout) checkpoint, a scratchpad
checkpoint (probe 4) or an ordinary Thinker. For a scratchpad model it also reports the line it
wrote: each ply's agreement with Stockfish's line, and the "first guess" (ply 0, written after
loops_per_ply loops) against the deepest answer, to compare with the final policy.

    python scripts/eval_depth.py --model data/runs/thinker_depth_probe/last.keras \
        --k 1,2,4,8,16,32,64 --n 4096 --out data/eval/depth_probe.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402


def load_play_model(path: str, wipe_notes: bool = False):
    import json
    import zipfile

    import keras
    import chessr.retrofit  # noqa: F401  (these two register their layers for loading)
    import chessr.scratchpad  # noqa: F401
    from chessr.thinker import play_model
    # GPU runs save mixed-precision models; rebuild in float32 (CPUs only emulate float16)
    with zipfile.ZipFile(path) as z:
        config = z.read("config.json").decode()
    m = keras.saving.deserialize_keras_object(json.loads(config.replace("mixed_float16", "float32")))
    m.load_weights(path)
    if wipe_notes:
        m.get_layer("core").wipe_notes = True
    names = {i.name for i in m.inputs}
    if "k" in names:
        return m, m
    return play_model(m), m


def load_positions(pattern: str, n: int, batch: int):
    import tensorflow as tf
    from chessr import tfrecords
    spec = {**tfrecords._TRAIN_SPEC, **tfrecords._DEPTH_SPEC, **tfrecords._PV_SPEC}
    parse = tfrecords.parse_batch_fn(64)
    out = []
    files = sorted(tf.io.gfile.glob(pattern))
    ds = tf.data.TFRecordDataset(files, compression_type=tfrecords._compression_of(pattern)).batch(batch)
    seen = 0
    for raw in ds:
        x, _ = parse(raw)
        f = tf.io.parse_example(raw, spec)
        out.append(({k: v.numpy() for k, v in x.items()}, f["best"].numpy(), f["sf_best"].numpy(),
                    f["pv"].numpy()))
        seen += len(out[-1][1])
        if seen >= n:
            break
    return out


def main():
    from chessr import paths
    from chessr.tfrecords import SF_DEPTHS
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--k", default="1,2,4,8,16,32,64")
    ap.add_argument("--n", type=int, default=4096)
    ap.add_argument("--shards", default=str(paths.DATA / "shards_depth"))
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--wipe-notes", action="store_true",
                    help="retrofit models: blank the scratchpad before every read")
    ap.add_argument("--out")
    a = ap.parse_args()
    ks = [int(x) for x in a.k.split(",")]

    from chessr.rules import apply_line
    model, raw = load_play_model(a.model, a.wipe_notes)
    batches = load_positions(f"{a.shards}/valid-*.tfrecord*", a.n, a.batch)
    db = np.concatenate([b[1] for b in batches])[:a.n]
    sf = np.concatenate([b[2] for b in batches])[:a.n]
    pv = np.concatenate([b[3] for b in batches])[:a.n]
    hard = sf[:, 0] != sf[:, -1]          # depth 1 and depth 12 disagree

    rows = []
    for k in ks:
        t0 = time.time()
        moves, lines = [], []
        for x, *_ in batches:
            r = model.predict_on_batch({**x, "k": np.full((len(x["tokens"]), 1), k, np.int32)})
            moves.append(np.asarray(r["policy"]).argmax(-1))
            if "pv" in r:
                lines.append(np.asarray(r["pv"]).argmax(-1))
        mv = np.concatenate(moves)[:a.n]
        row = {"k": k, "db_all": float((mv == db).mean()), "db_hard": float((mv[hard] == db[hard]).mean()),
               "seconds": round(time.time() - t0, 1)}
        if lines:   # scratchpad: the line written so far (unwritten plies are all-zero logits)
            ln = np.concatenate(lines)[:a.n]
            written = np.asarray(r["pv"]).std(-1).max(0) > 0          # plies with any logits
            row["first_all"] = float((ln[:, 0] == db).mean()) if written[0] else None
            row["first_hard"] = float((ln[hard, 0] == db[hard]).mean()) if written[0] else None
            row["ply_acc"] = [float((ln[pv[:, p] >= 0, p] == pv[pv[:, p] >= 0, p]).mean()) if written[p] else None
                              for p in range(ln.shape[1])]
            # is the written line playable? share of lines still plausible after each written ply
            tokens = np.concatenate([b[0]["tokens"] for b in batches])[:a.n]
            n_w = int(written.sum())
            ok = np.asarray(apply_line(tokens, ln[:, :n_w])[1]) if n_w else np.zeros((len(ln), 0), bool)
            row["line_plausible"] = [float(ok[:, p].mean()) for p in range(n_w)]
        for j, d in enumerate(SF_DEPTHS):
            row[f"sf{d}"] = float((mv == sf[:, j]).mean())
        rows.append(row)
        print(f"k={k:>3}  vs deepest: all {row['db_all']*100:5.2f}%  depth-matters {row['db_hard']*100:5.2f}%  |  "
              + "  ".join(f"d{d} {row[f'sf{d}']*100:4.1f}" for d in SF_DEPTHS), flush=True)
        if row.get("first_all") is not None:
            print(f"       first guess (ply 0): all {row['first_all']*100:5.2f}%  depth-matters "
                  f"{row['first_hard']*100:5.2f}%  |  line plies vs Stockfish: "
                  + " ".join("--" if v is None else f"{v*100:.1f}" for v in row["ply_acc"]), flush=True)
            print("       line still plausible after each ply: "
                  + " ".join(f"{v*100:.1f}" for v in row["line_plausible"]), flush=True)
    ref = {f"sf{d}_db_all": float((sf[:, j] == db).mean()) for j, d in enumerate(SF_DEPTHS)}
    ref.update({f"sf{d}_db_hard": float((sf[hard, j] == db[hard]).mean()) for j, d in enumerate(SF_DEPTHS)})
    print("Stockfish itself vs deepest (all / depth-matters): "
          + "  ".join(f"d{d} {ref[f'sf{d}_db_all']*100:.1f}/{ref[f'sf{d}_db_hard']*100:.1f}" for d in SF_DEPTHS))
    res = {"model": a.model, "n": int(len(db)), "n_hard": int(hard.sum()), "rows": rows, "stockfish": ref}
    if "board_acc" in raw.output_names if hasattr(raw, "output_names") else False:
        acc = np.concatenate([np.asarray(raw.predict_on_batch(x)["board_acc"]) for x, *_ in batches])[:a.n]
        graded = acc >= 0
        res["boards"] = {"exact": [float(acc[graded[:, j], j].mean()) if graded[:, j].any() else None
                                   for j in range(acc.shape[1])],
                         "graded": [float(graded[:, j].mean()) for j in range(acc.shape[1])]}
        print("imagined board, all 64 squares right (board 0 = the real position): "
              + " ".join("--" if v is None else f"{v*100:.1f}" for v in res["boards"]["exact"]))
        print("share of lines graded at each board: "
              + " ".join(f"{v*100:.1f}" for v in res["boards"]["graded"]))
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
