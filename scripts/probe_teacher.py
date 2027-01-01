"""Does a position show what a shallow teacher overlooks? A forecast, before anything is trained (docs/IMAGINATION.md, "The pupil has caught up with its teacher").

    python scripts/label_candidates.py data/runs/eight_narrow --nodes 5000 --run probe/n5000                 the lesson's teacher values the eight likeliest moves of every position
    python scripts/label_candidates.py data/runs/eight_narrow --nodes 20000 --run probe/n20000               the next one too; data/runs/eight_labels has what 100,000 nodes say
    python scripts/probe_teacher.py look data/runs/eight_narrow --judge data/runs/school/school.npz          what the network says of the boards after these moves, and its last state there
    python scripts/probe_teacher.py read --truth data/runs/eight_labels                                       the comparison; no network

The network stays as it is. On top of its last state a correction is learned, once from each teacher, on four fifths of the openings; on the last fifth it is measured how wrong the corrected values are about the
differences between the moves of a position, against 100,000 nodes. If the correction from the deeper teacher is better than the one from the shallow teacher, then the position shows some of what the shallow
one overlooks, and a network could learn it. If not, that proves little: a network that learns as a whole may see what its last state does not show today. Only the openings to try on are used.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ["KERAS_BACKEND"] = "jax"
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

from chessr import paths  # noqa: E402

RIDGES = tuple(10.0 ** k for k in range(-1, 6))


def look(a):
    import jax
    import jax.numpy as jnp

    from chessr import encoding as enc
    from chessr.dreamlearn import DreamLearner
    from chessr.imagine import room_for
    t, out = time.time(), paths.RUNS / a.run
    out.mkdir(parents=True, exist_ok=True)
    with np.load(Path(a.record) / "positions.npz") as z:
        tokens, group = z["tokens"], z["group"]
    x = [dict(np.load(f)) for f in sorted(Path(a.record).glob("wider_*.npz"))]
    index, moves = (np.concatenate([p[k] for p in x]) for k in ("index", "moves"))
    try_on = np.flatnonzero(group[index] % 5 < 3)[:a.n or None]
    index, moves = index[try_on], moves[try_on]
    m = DreamLearner(a.base, a.imagination, a.precision, valuer=a.judge, replies=3, answers=3, rules=a.rules, lead=True, **room_for(a.judge))

    def glance(fz, tokens, moves):
        n, k = moves.shape
        z = m.net(fz, "step", [jnp.repeat(m.net(fz, "encode", tokens.astype(jnp.int32)), k, 0), jnp.maximum(moves.astype(jnp.int32), 0).reshape(-1)])
        r = m.net(fz, "valuer", [z, jnp.zeros((z.shape[0], enc.N_MOVES), jnp.float32)])
        f = r["feat"].astype(jnp.float32)
        return 1 - m.wp(r["value"].astype(jnp.float32)).reshape(n, k), jnp.concatenate([f.mean(1), f.max(1)], -1).astype(jnp.float16).reshape(n, k, -1)
    one, batch = m.split(glance, 1), max(a.batch // m.n_dev, 1) * m.n_dev
    said, state = [], []
    for s in range(0, len(index), batch):
        i = np.minimum(np.arange(s, s + batch), len(index) - 1)
        v, f = jax.device_get(one(m.fz, tokens[index[i]], moves[i]))
        k = min(batch, len(index) - s)
        said.append(v[:k])
        state.append(f[:k])
        if s // batch % 50 == 5:
            print(f"[{(time.time() - t) / 60:.1f} min] {s + k:,} of {len(index):,} positions", flush=True)
    np.savez_compressed(out / "looks.npz", index=index, moves=moves, group=group[index], said=np.concatenate(said).astype(np.float32), state=np.concatenate(state))
    print(f"{len(index):,} positions, {(time.time() - t) / 60:.1f} minutes")


def valued(folder, index, moves):
    """What a teacher says of these moves; nan for the positions it has not reached."""
    x = [dict(np.load(f)) for f in sorted(Path(folder).glob("labels_*.npz"))]
    i, m, sf = (np.concatenate([p[k] for p in x]) for k in ("index", "moves", "sf"))
    place, out = {int(k): j for j, k in enumerate(i)}, np.full(moves.shape, np.nan)
    have = np.array([int(k) in place for k in index])
    j = np.array([place[int(k)] for k in index[have]], int)
    assert (m[j] == moves[have]).all()
    out[have] = sf[j]
    return out


def level(x, ok):
    """What is left of x (n, moves, ...) when the mean over the moves of a position is taken away; 0 where there is no move."""
    w = ok.reshape(*ok.shape, *[1] * (x.ndim - 2))
    x = np.where(w, x, 0)
    return np.where(w, x - x.sum(1, keepdims=True) / np.maximum(w.sum(1, keepdims=True), 1), 0)


def corrected(state, wrong, group, folds: int = 5, inner: int = 4):
    """state (n, moves, d) and what is wrong with the network's values (n, moves), both level -> the correction learned on the other openings (n, moves). How strongly the numbers are held back is chosen
    there too, by a second division of the openings."""
    n, k, d = state.shape
    out, scale = np.zeros((n, k)), state.reshape(-1, d).std(0) + 1e-6
    x = (state / scale).astype(np.float64)
    parts = [(np.einsum("nki,nkj->ij", x[i], x[i], optimize=True), np.einsum("nki,nk->i", x[i], wrong[i], optimize=True)) for i in ((group // folds % folds == f) & (group // folds ** 2 % inner == g)
                                                                                                                                 for f in range(folds) for g in range(inner))]
    for f in range(folds):
        mine = [parts[f2 * inner + g] for f2 in range(folds) if f2 != f for g in range(inner)]
        where = [(f2, g) for f2 in range(folds) if f2 != f for g in range(inner)]
        cost = np.zeros(len(RIDGES))
        for g in range(inner):
            A, b = (sum(p[c] for p, (_, g2) in zip(mine, where) if g2 != g) for c in (0, 1))
            B, c = (sum(p[c] for p, (_, g2) in zip(mine, where) if g2 == g) for c in (0, 1))
            for r, ridge in enumerate(RIDGES):
                w = np.linalg.solve(A + ridge * np.eye(d), b)
                cost[r] += w @ B @ w - 2 * w @ c
        A, b = (sum(p[c] for p in mine) for c in (0, 1))
        w, here = np.linalg.solve(A + RIDGES[int(cost.argmin())] * np.eye(d), b), group // folds % folds == f
        out[here] = x[here] @ w
    return out


def read(a):
    from check_pupils import less
    folder = paths.RUNS / a.run
    with np.load(folder / "looks.npz") as z:
        x = {k: z[k] for k in z.files}
    teachers = {p.name.removeprefix("n"): valued(p, x["index"], x["moves"]) for p in sorted(folder.glob("n*"), key=lambda p: int(p.name[1:]))}
    truth = teachers["100000"] = valued(a.truth, x["index"], x["moves"])
    ok = np.all([np.isfinite(y) for y in teachers.values()], 0) & (x["moves"] >= 0)
    some = ok.sum(1) > 1
    ok, x, teachers = ok[some], {k: v[some] for k, v in x.items()}, {k: v[some] for k, v in teachers.items()}
    state, said, y = level(x["state"].astype(np.float32), ok), level(x["said"].astype(np.float64), ok), {k: level(v, ok) for k, v in teachers.items()}
    free, truth, group, r = ok.sum(1) - 1, y["100000"], x["group"], {}

    def size(e):
        return float(np.sqrt((e ** 2).sum() / free.sum()))
    print(f"{len(ok):,} positions of {len(np.unique(group))} openings, {ok.sum():,} moves. Off from what 100,000 nodes say: " + ", ".join(f"Stockfish with {k} nodes {size(v - truth):.4f}" for k, v in y.items() if k != "100000"))
    print(f"the network as it is {size(said - truth):.4f}; with a correction on top of its last state, learned from")
    e = {k: corrected(state, v - said, group) for k, v in y.items()}
    first = next(iter(e))
    for k, c in e.items():
        off = ((said + c - truth) ** 2).sum(1)
        r[k] = {"error": size(said + c - truth), "less than as it is": less(((said - truth) ** 2).sum(1), off, free, group), f"less than from {first}": less(((said + e[first] - truth) ** 2).sum(1), off, free, group)}
        print(f"  {k:>7s} nodes: {r[k]['error']:.4f}; " + "less wrong than as it is by {:+.2f}% [{:+.2f}, {:+.2f}]".format(*r[k]["less than as it is"]) +
              f"; than from {first} nodes by " + "{:+.2f}% [{:+.2f}, {:+.2f}]".format(*r[k][f"less than from {first}"]))
        if k != "100000":
            seen = corrected(state, truth - y[k], group)
            print(f"           of what these nodes overlook, the last state shows {100 * (1 - ((truth - y[k] - seen) ** 2).sum() / ((truth - y[k]) ** 2).sum()):.1f}% (of the square)", flush=True)
    (folder / "result.json").write_text(json.dumps(r, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["look", "read"])
    ap.add_argument("record", nargs="?", default="")
    ap.add_argument("--judge", default="")
    ap.add_argument("--truth", default="")
    ap.add_argument("--run", default="probe")
    ap.add_argument("--base", default=str(paths.RUNS / "rl_long/last.keras"))
    ap.add_argument("--imagination", default=str(paths.RUNS / "imagine_gpu/winner"))
    ap.add_argument("--rules", default=str(paths.RUNS / "fair_rules/rules.npz"))
    ap.add_argument("--precision", default="float32")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--n", type=int, default=0, help="only so many positions")
    a = ap.parse_args()
    {"look": look, "read": read}[a.what](a)


if __name__ == "__main__":
    main()
