"""Export DeepMind's 9M behavioural-cloning checkpoint (Orbax / Flax) to a plain .npz.

Runs in a separate environment with orbax-checkpoint and jax installed (the project's own
environment does not need them):
    curl -O https://storage.googleapis.com/searchless_chess/checkpoints/9M_behavioral_cloning.zip
    unzip 9M_behavioral_cloning.zip -d <dir>
    <venv with orbax>/python scripts/import_searchless.py <dir>/9M_behavioral_cloning <dir>/raw_params.npz
Then chessr.searchless.load_dm9m_weights(model, "<dir>/raw_params.npz").
The weights are CC-BY 4.0 (DeepMind); keep the .npz out of the repository.
"""
import ast
import json
import sys

import jax
import numpy as np
import orbax.checkpoint as ocp


def main(src: str, dst: str):
    meta = json.load(open(f"{src}/_METADATA"))["tree_metadata"]
    args = {}
    for key in meta:
        d = args
        ks = ast.literal_eval(key)                     # keys are stored as python tuple literals
        for k in ks[:-1]:
            d = d.setdefault(k, {})
        d[ks[-1]] = ocp.ArrayRestoreArgs(sharding=jax.sharding.SingleDeviceSharding(jax.devices()[0]))
    tree = ocp.PyTreeCheckpointer().restore(src, restore_args=args)
    flat = {}

    def walk(d, pre=()):
        if isinstance(d, dict):
            for k, v in d.items():
                walk(v, pre + (k,))
        else:
            flat["|".join(pre)] = np.asarray(d)
    walk(tree)
    np.savez(dst, **flat)
    print(f"{len(flat)} arrays, {sum(v.size for v in flat.values()):,} parameters -> {dst}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
