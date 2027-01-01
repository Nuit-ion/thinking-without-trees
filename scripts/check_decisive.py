"""Is the network worse on the boards that decide its dreams than on those it practises on? (docs/IMAGINATION.md, "Practise what decides") A measurement; nothing is trained.

    python scripts/check_decisive.py --record data/runs/eight_narrow --judge data/runs/school/school.npz --think configs/second.json

A dream picks its move by comparing what it expects at its last boards. It looks for the best, so it is drawn to boards where the network errs in its favour. Practice boards are picked by lot: four likely moves,
three replies to one of them, three answers to one of those (chessr/schoollearn.py, `name`). Here the player thinks in recorded positions of the openings to try on, on real boards, and Stockfish (--nodes) values

    practice   the boards that the lesson would have taken from this position
    decisive   of the two best candidates, the last boards that count most for them
    any        last boards of the same dream, drawn by lot

The judge's errors there, as win chances for the player: how large, and do they lean to one side? Written: decisive.npz, one row a board.
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

os.environ["KERAS_BACKEND"] = "jax"
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

import make_practice  # noqa: E402
import record_wider as rw  # noqa: E402
from check_mistakes import _look, pictured  # noqa: E402
from chessr import encoding as enc, paths, wider  # noqa: E402
from test_deeper import numbers  # noqa: E402

KINDS = ("practice", "decisive", "any")
SIDES = ("nobody's", "the move played", "its best rival")


def after(b, path):
    c = b.copy(stack=False)
    for m in path:
        c.push(m)
    return c


def chosen_boards(r, s, m, logp, rule, rng, each=3) -> list:
    """(kind, position, path from there, the network's win chance for us, doubt, how much it counts, side) of the boards to ask about. Boards after which the game is over are left out."""
    x, out, names, K = r.x, [], pictured(r.rec, m), r.K
    y = wider.choice(m, s, logp, rule)
    for i in range(len(y)):
        order, last = np.argsort(-y[i]), r.last
        for c in range(4):                                              # the lesson's: all four moves, three replies to one of them, three answers to one of those
            if (i, c) in last and x["d0"][i, c] > 0:
                out.append((0, i, last[i, c][0], x["v0"][i, c], x["d0"][i, c], 0.0, 0))
        some = [c for c in range(4) if (i, c) in last and last[i, c][1]]
        if some:
            c = some[rng.integers(len(some))]
            t, (path, replies) = r.rec.starts[i, c, 0], last[i, c]
            for k, mv in enumerate(replies[:3]):
                if x["e1"][i, t, k] > 0:
                    out.append((0, i, (*path, mv), x["w1"][i, t, k], x["e1"][i, t, k], 0.0, 0))
            k = rng.integers(min(len(replies), 3))
            for a in range(3):
                name = K + wider.NINE * t + 3 * k + a
                if (i, name) in last and x["e2"][i, t, k, a] > 0:
                    out.append((0, i, last[i, name][0], x["w2"][i, t, k, a], x["e2"][i, t, k, a], 0.0, 0))
        leaf = (names[i] >= 0) & ~s.begun[i] & (m.d[i] > 0) & np.isfinite(m.v[i])
        for side, c in enumerate(order[:2], 1):
            if np.isfinite(y[i, c]):
                mine = np.flatnonzero(leaf & (s.who[i] == c))
                for b in mine[np.argsort(-s.weight[i, mine])][:each]:
                    out.append((1, i, last[i, names[i, b]][0], m.v[i, b], m.d[i, b], s.weight[i, b], side))
        mine = np.flatnonzero(leaf)
        for b in rng.permutation(mine)[:2 * each]:
            out.append((2, i, last[i, names[i, b]][0], m.v[i, b], m.d[i, b], s.weight[i, b], 0))
    return out


def told(d: dict, group, times=2000) -> str:
    """d: kind, position, depth, value, truth, doubt, side of every board."""
    off, out, i = d["value"] - d["truth"], [], np.unique(group[d["position"]], return_inverse=True)[1]
    many = np.random.default_rng(0).multinomial(i.max() + 1, np.full(i.max() + 1, 1 / (i.max() + 1)), times)

    def mean(w, x):
        """Mean of x over these boards, with its 95% interval over the openings."""
        a, n = np.bincount(i[w], x[w], i.max() + 1), np.bincount(i[w], minlength=i.max() + 1)
        return x[w].mean(), *np.quantile(many @ a / np.maximum(many @ n, 1), [0.025, 0.975])
    for k, name in enumerate(KINDS):
        w = d["kind"] == k
        e, b = np.sqrt(np.maximum(mean(w, off ** 2), 0)), mean(w, off)
        out.append(f"  {name:9s} {w.sum():6,} boards: off by {100 * e[0]:.2f} [{100 * e[1]:.2f}, {100 * e[2]:.2f}] (root mean square), {100 * np.abs(off[w]).mean():.2f} without the sign; on average {100 * b[0]:+.2f} "
                   f"[{100 * b[1]:+.2f}, {100 * b[2]:+.2f}]; its doubt there {100 * np.sqrt((d['doubt'][w] ** 2).mean()):.2f}; half-moves from the position {d['depth'][w].mean():.1f}")
    for side in (1, 2):
        w = (d["kind"] == 1) & (d["side"] == side)
        b = mean(w, off)
        out.append(f"    decisive, {SIDES[side]}: on average {100 * b[0]:+.2f} [{100 * b[1]:+.2f}, {100 * b[2]:+.2f}], off by {100 * np.sqrt((off[w] ** 2).mean()):.2f}")
    for lo, hi in ((1, 1), (2, 3), (4, 5), (6, 7), (8, 99)):
        parts = [(name, (d["kind"] == k) & (d["depth"] >= lo) & (d["depth"] <= hi)) for k, name in enumerate(KINDS)]
        out.append(f"    {lo} to {hi} half-moves deep: " + "; ".join(f"{name} {w.sum():,} off by {100 * np.sqrt((off[w] ** 2).mean()):.2f}" for name, w in parts if w.sum() > 30))
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--record", required=True, help="the folder with positions.npz and wider_*.npz: only which positions")
    ap.add_argument("--judge", required=True)
    ap.add_argument("--think", required=True)
    ap.add_argument("--run", default="decisive")
    ap.add_argument("--base", default=str(paths.RUNS / "rl_long/last.keras"))
    ap.add_argument("--imagination", default=str(paths.RUNS / "imagine_gpu/winner"))
    ap.add_argument("--precision", default="float32")
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--skip", type=int, default=0)
    ap.add_argument("--nodes", type=int, default=50_000)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    t0, (rule, rounds) = time.time(), wider.read_rule(a.think)
    with np.load(Path(a.record) / "positions.npz") as z:
        tokens, group = z["tokens"], z["group"]
    index = np.concatenate([np.load(f)["index"] for f in sorted(Path(a.record).glob("wider_*.npz"))])
    mine = np.random.default_rng(5).permutation(index[group[index] % 5 < 3])[a.skip:a.skip + a.n]
    look, rng = rw.looker(a), np.random.default_rng(6)
    bs = [enc.decode_board(t) for t in tokens[mine]]
    legal = [list(b.legal_moves) for b in bs]
    ids, K = [numbers(b, ms) for b, ms in zip(bs, legal)], max(rule.candidates, 4)
    lp, tops, logp = look(tokens[mine], ids, whole=True)[4], [], np.full((len(bs), K), -np.inf)
    for j, (ms, p) in enumerate(zip(legal, lp)):
        those = np.argsort(-p[:len(ms)], kind="stable")[:K]
        tops.append([ms[x] for x in those])
        logp[j, :len(those)] = p[those]
    r = rw.Recorder(bs, tops, logp, look, wider.DREAM + rule.each * rounds)
    *_, (s, boards, m) = wider.loops(r.rec, rule, rounds)
    s = wider.in_the_end(m, s, rule)
    print(f"[{(time.time() - t0) / 60:.1f} min] thought in {len(bs)} positions, {boards.mean():.0f} boards each", flush=True)
    rows = chosen_boards(r, s, m, logp, rule, rng)
    with mp.get_context("spawn").Pool(a.workers, make_practice._start, (a.nodes, 32)) as pool:
        truth = {k: v for k, v, _ in pool.imap_unordered(_look, [(after(bs[i], path), n) for n, (_, i, path, *_) in enumerate(rows)], chunksize=4)}
    d = {"kind": [x[0] for x in rows], "position": [x[1] for x in rows], "depth": [len(x[2]) for x in rows], "value": [x[3] for x in rows], "doubt": [x[4] for x in rows], "weight": [x[5] for x in rows],
         "side": [x[6] for x in rows], "truth": [truth[n] if len(x[2]) % 2 else 1 - truth[n] for n, x in enumerate(rows)]}                                 # for us: whoever moved last is we after our own moves
    d = {k: np.array(v) for k, v in d.items()}
    out = paths.RUNS / a.run
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / f"decisive_{a.skip}.npz", **d, index=mine, group=group[mine], nodes=a.nodes)
    print(f"[{(time.time() - t0) / 60:.1f} min] Stockfish has looked at {len(rows):,} boards, {a.nodes:,} nodes each. The network there, in win chances of 100:")
    print(told(d, group[mine]), flush=True)


if __name__ == "__main__":
    main()
