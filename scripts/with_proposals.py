"""Puts one of the copies that have learned to propose moves (scripts/try_proposals.py) into the network it came from: a file like any other judge. Nothing else in it changes, so it values boards as before.

    python scripts/with_proposals.py --judge data/runs/school/school.npz --copies data/runs/proposals/copies.npz --kind optimist --out data/runs/school_optimist/school.npz
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ["KERAS_BACKEND"] = "jax"
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402

from chessr import paths  # noqa: E402


def empty(base, imagination, judge):
    """The net of the judge in this file, without its weights."""
    from chessr.imagine import has_relations, is_wide, split
    from chessr.rl import load_for_rl
    return split(load_for_rl(base, "float32"), json.loads((Path(imagination) / "config.json").read_text())["cut"], has_relations(judge), is_wide(judge))[1]


def heads(net) -> list[int]:
    """Where the weights of the layer that scores the moves are among net.variables, in the order of scripts/try_proposals.py."""
    layer, at = net.get_layer("policy_head"), {id(v): i for i, v in enumerate(net.variables)}
    return [at[id(v)] for d in (layer.q, layer.k, layer.promo) for v in (d.kernel, d.bias)]


def put_in(net, judge, copies, kind, out):
    """-> by how much the layer's weights have moved, a share of their size."""
    from chessr.imagine import judge_arrays, save_judge
    a = judge_arrays(net, judge)
    with np.load(copies) as z:
        new = [z[f"a{i}"][list(z["kinds"]).index(kind)] for i in range(6)]
    moved = np.sqrt(sum(((a[i] - x) ** 2).sum() for i, x in zip(heads(net), new)) / sum((a[i] ** 2).sum() for i in heads(net)))
    for i, x in zip(heads(net), new):
        assert a[i].shape == x.shape, (a[i].shape, x.shape)
        a[i] = x
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    save_judge(net, a, out)
    return float(moved)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--judge", default=str(paths.RUNS / "school/school.npz"))
    ap.add_argument("--copies", default=str(paths.RUNS / "proposals/copies.npz"))
    ap.add_argument("--kind", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--base", default=str(paths.RUNS / "rl_long/last.keras"))
    ap.add_argument("--imagination", default=str(paths.RUNS / "imagine_gpu/winner"))
    a = ap.parse_args()
    moved = put_in(empty(a.base, a.imagination, a.judge), a.judge, a.copies, a.kind, a.out)
    print(f"{a.out}: {a.judge}, but its moves are named by the copy '{a.kind}'; the layer has moved by {moved:.1%} of its size")


if __name__ == "__main__":
    main()
