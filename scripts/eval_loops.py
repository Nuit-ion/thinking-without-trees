"""Loop scaling of a Thinker checkpoint on held-out positions (E1 / E3 groundwork).

For each loop count k: move accuracy against the Stockfish label, value error (win
probability), and how far the answer still is from the longest-thinking answer (move
agreement and policy KL against the largest k). A flat accuracy curve with near-zero KL means
extra loops change nothing.

    python scripts/eval_loops.py --model data/runs/thinker_pilot/last.keras --k 1,2,4,8,16,32 --n 4096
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

from chessr import paths, tfrecords  # noqa: E402
from chessr.inference import ModelPlayer  # noqa: E402


def softmax(x, axis=-1):
    x = x - x.max(axis, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis, keepdims=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--k", default="1,2,4,8,16,32")
    ap.add_argument("--n", type=int, default=4096, help="held-out positions (first n of the v0 valid shards)")
    ap.add_argument("--shards", default=str(paths.SHARDS))
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--out")
    a = ap.parse_args()
    ks = [int(x) for x in a.k.split(",")]

    player = ModelPlayer(a.model)
    if not player.looped:
        sys.exit("not a Thinker checkpoint (no k input)")
    bins = player.model.output["value"].shape[-1]
    centers = (np.arange(bins) + 0.5) / bins
    ds = tfrecords.dataset(f"{a.shards}/valid-*.tfrecord*", a.batch, bins, shuffle=False, repeat=False)
    batches, seen = [], 0
    for x, y in ds:
        batches.append(({k: v.numpy() for k, v in x.items()},
                        y["policy"].numpy(), y["value"].numpy() @ centers))
        seen += len(batches[-1][1])
        if seen >= a.n:
            break

    out = {}
    for k in ks:
        t0 = time.time()
        logits, wps = [], []
        for x, _, _ in batches:
            r = player.model.predict_on_batch({**x, "k": np.full((len(x["tokens"]), 1), k, np.int32)})
            logits.append(np.asarray(r["policy"], np.float64))
            wps.append(softmax(np.asarray(r["value"], np.float64)) @ centers)
        out[k] = (np.concatenate(logits)[:a.n], np.concatenate(wps)[:a.n], time.time() - t0)
    labels = np.concatenate([b[1] for b in batches])[:a.n]
    true_wp = np.concatenate([b[2] for b in batches])[:a.n]
    legal = np.concatenate([b[0]["legal"] for b in batches])[:a.n] > 0

    kmax = max(ks)
    p_ref = softmax(np.where(legal, out[kmax][0], -1e9))
    rows = []
    for k in ks:
        lg, wp, secs = out[k]
        p = softmax(np.where(legal, lg, -1e9))
        kl = np.where(legal, p_ref * (np.log(p_ref + 1e-12) - np.log(p + 1e-12)), 0).sum(-1).mean()
        rows.append({"k": k, "move_acc": round(float((lg.argmax(-1) == labels).mean()), 4),
                     "wp_err": round(float(np.abs(wp - true_wp).mean()), 4),
                     f"agree_k{kmax}": round(float((lg.argmax(-1) == out[kmax][0].argmax(-1)).mean()), 4),
                     f"kl_from_k{kmax}": round(float(kl), 5), "seconds": round(secs, 1)})
    res = {"model": a.model, "n": int(len(labels)), "rows": rows}
    print(f"{'k':>4} {'move acc':>9} {'wp err':>7} {'agree':>7} {'KL':>9}")
    for r in rows:
        print(f"{r['k']:>4} {r['move_acc']*100:>8.2f}% {r['wp_err']*100:>6.2f} {r[f'agree_k{kmax}']*100:>6.1f}% {r[f'kl_from_k{kmax}']:>9.5f}")
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
