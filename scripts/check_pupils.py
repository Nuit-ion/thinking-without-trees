"""Which pupil is less wrong? Networks that learned from the same boards with different answers (docs/IMAGINATION.md, "The pupil has caught up with its teacher").

    python scripts/check_pupils.py short=data/runs/pupil_short/last.npz long=data/runs/pupil_long/last.npz --start data/runs/school/school.npz
           --record data/runs/eight_narrow --labels data/runs/eight_labels --finer data/runs/finer

One look of every network at the boards after the moves of a position, pictured as in a dream. Two rulers: the network's eight likeliest moves, for which Stockfish had 100,000 nodes each (scripts/label_candidates.py),
and four candidates with 1,000,000 nodes each (scripts/finer_labels.py). What counts is how wrong a network is about the differences between the moves of a position. The mark compares the second network with the
first one: less wrong by the first ruler, the whole interval above 0 (and by at least --least percent), and not more wrong by the second.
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
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

from chessr import paths  # noqa: E402


def off(said, truth):
    """(n, moves), nan: no such move -> squares of the errors between the moves of each position (n,), how many of them count (n,), and what the move with the highest value gives away (n,)."""
    ok = np.isfinite(said) & np.isfinite(truth)
    k = ok.sum(1)
    e = np.where(ok, np.nan_to_num(said) - np.nan_to_num(truth), 0.0)
    e = np.where(ok, e - e.sum(1, keepdims=True) / np.maximum(k, 1)[:, None], 0.0)
    best = np.where(ok, np.nan_to_num(said), -9.0).argmax(1)
    y = np.where(ok, np.nan_to_num(truth), -9.0)
    return (e ** 2).sum(1), np.maximum(k - 1, 0), np.where(k > 0, y.max(1) - y[np.arange(len(y)), best], 0.0)


def less(a, b, free, group, times: int = 2000, seed: int = 0) -> tuple:
    """By how many percent b's error is smaller than a's, with its 95% interval over the openings. a, b: squares (n,); free: how many errors they are made of."""
    i = np.unique(group, return_inverse=True)[1]
    x, y = np.bincount(i, a), np.bincount(i, b)
    many = np.random.default_rng(seed).multinomial(len(x), np.full(len(x), 1 / len(x)), times)
    r = 100 * (1 - np.sqrt(many @ y / (many @ x)))
    return 100 * (1 - np.sqrt(b.sum() / a.sum())), *np.quantile(r, [0.025, 0.975])


def rulers(a) -> dict:
    """name -> tokens (n, 68), moves (n, K), what they are worth (n, K), opening (n,)"""
    out = {}
    if a.labels:
        with np.load(Path(a.record) / "positions.npz") as z:
            tokens, group = z["tokens"], z["group"]
        x = [dict(np.load(f)) for f in sorted(Path(a.labels).glob("labels_*.npz"))]
        index, moves, sf = (np.concatenate([p[k] for p in x]) for k in ("index", "moves", "sf"))
        out["eight moves, 100,000 nodes"] = tokens[index], moves, np.where(moves >= 0, sf, np.nan), group[index]
    if a.finer:
        from finer_labels import labels_in
        with np.load(Path(a.record) / "positions.npz") as z:
            d = {k: z[k] for k in ("tokens", "moves", "group")}
        index, fine, _, group = labels_in(a.finer)
        assert (group == d["group"][index]).all()
        out["four moves, 1,000,000 nodes"] = d["tokens"][index], d["moves"][index], np.where(d["moves"][index] >= 0, fine, np.nan), group
    return {k: tuple(x[:a.n] if a.n else x for x in v) for k, v in out.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pupils", nargs="+", help="name=weights; the mark compares the second with the first")
    ap.add_argument("--start", required=True, help="the network both began as")
    ap.add_argument("--record", required=True, help="the folder with positions.npz")
    ap.add_argument("--labels", default="")
    ap.add_argument("--finer", default="")
    ap.add_argument("--base", default=str(paths.RUNS / "rl_long/last.keras"))
    ap.add_argument("--imagination", default=str(paths.RUNS / "imagine_gpu/winner"))
    ap.add_argument("--rules", default=str(paths.RUNS / "fair_rules/rules.npz"))
    ap.add_argument("--precision", default="float32")
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--n", type=int, default=0, help="only so many positions")
    ap.add_argument("--least", type=float, default=0.0, help="percent")
    ap.add_argument("--run", default="pupils")
    a = ap.parse_args()
    import jax
    import jax.numpy as jnp

    from chessr.dreamlearn import DreamLearner
    from chessr.imagine import room_for
    from chessr import encoding as enc
    files, sets = dict(x.split("=", 1) for x in a.pupils), rulers(a)
    m = DreamLearner(a.base, a.imagination, a.precision, valuer=a.start, replies=3, answers=3, rules=a.rules, lead=True, **room_for(a.start, *files.values()))

    def glance(fz, tokens, moves):
        """What the player gets out of each of the moves, by one look at the board after it, pictured."""
        n, k = moves.shape
        z = m.net(fz, "step", [jnp.repeat(m.net(fz, "encode", tokens.astype(jnp.int32)), k, 0), jnp.maximum(moves.astype(jnp.int32), 0).reshape(-1)])
        v = m.net(fz, "valuer", [z, jnp.zeros((z.shape[0], enc.N_MOVES), jnp.float32)])["value"]
        return 1 - m.wp(v.astype(jnp.float32)).reshape(n, k)
    look, result = m.split(glance, 1), {}
    nets = {"the start": m.fz, **{k: m.other(f, True) for k, f in files.items()}}
    batch = max(a.batch // m.n_dev, 1) * m.n_dev
    out = paths.RUNS / a.run
    out.mkdir(parents=True, exist_ok=True)
    for name, (tokens, moves, truth, group) in sets.items():
        full, said = np.resize(np.arange(len(tokens)), -(-len(tokens) // batch) * batch), {}
        for who, fz in nets.items():
            y = np.concatenate([np.asarray(jax.device_get(look(fz, tokens[i], moves[i]))) for i in full.reshape(-1, batch)])[:len(tokens)].astype(np.float64)
            said[who] = np.where(np.isfinite(truth), y, np.nan)
        np.savez_compressed(out / f"said_{len(result)}.npz", truth=truth, group=group, **said)
        got = {who: off(y, truth) for who, y in said.items()}
        free = got["the start"][1]
        print(f"{name}: {len(tokens):,} positions of {len(np.unique(group)):,} openings", flush=True)
        r = result[name] = {}
        for who, (e, _, gives) in got.items():
            r[who] = {"between": float(np.sqrt(e.sum() / free.sum())), "gives away": float(100 * gives[free > 0].mean())}
            r[who]["less wrong than the start"] = less(got["the start"][0], e, free, group)
            print(f"  {who:12s} error between the moves {r[who]['between']:.4f}, one look gives away {r[who]['gives away']:.3f}; less wrong than the start by "
                  "{:+.2f}% [{:+.2f}, {:+.2f}]".format(*r[who]["less wrong than the start"]), flush=True)
        if len(files) > 1:
            one, two = list(files)[:2]
            r["mark"] = less(got[one][0], got[two][0], free, group)
            print(f"  {two} less wrong than {one} by " + "{:+.2f}% [{:+.2f}, {:+.2f}]".format(*r["mark"]), flush=True)
    if len(files) > 1:
        marks = [r["mark"] for r in result.values()]
        passed = marks[0][0] >= a.least and marks[0][1] > 0 and all(x[0] >= 0 for x in marks[1:])
        print(f"MARK (at least {a.least}% less wrong by the first ruler, the whole interval above 0, and not more wrong by the others): {'PASSED' if passed else 'FAILED'}" +
              (" (a trial with few positions says nothing)" if a.n else ""), flush=True)
        result["passed"] = bool(passed)
    (out / "result.json").write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
