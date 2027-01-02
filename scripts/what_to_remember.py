"""Before a short judge that remembers has learned anything (docs/IMAGINATION.md, "A judge that remembers the boards before"): what should it be handed from the boards before, and how many blocks should it have?

    python scripts/what_to_remember.py --judge data/runs/school/school.npz --earlier <tempted_*.npz of earlier lessons> --practice <step 7's valued_*.npz>

The short judge comes in where the whole one has so many blocks left. Its way in is calculated by least squares from some of the new boards of an earlier lesson, as in chessr/recall.py, but from other states of
the two boards before: the last one, the one at the very place where the short judge comes in, both, or all from there on. Then it goes along the lines of the positions that the school is graded on, as in
play: it remembers what it understood itself. What does that cost, compared with the whole judge?
Writes data/runs/<run>/remember.json.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("KERAS_BACKEND", "jax")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

from chessr import paths  # noqa: E402
from learn_recall import GROUPS, library, more  # noqa: E402
from school import report, say  # noqa: E402

LAST = "last"


class Looker:
    """The whole judge, block by block, on the eleven boards of a row and on the position with the other side to move."""

    def __init__(self, base, imagination, judge, rules, most: int | None = None):
        """most: a short judge has so many blocks, at most (the states further down are not looked at)."""
        import jax
        import jax.numpy as jnp
        import keras

        from chessr import encoding as enc
        from chessr.baselearn import GROUPS as PARTS
        from chessr.imagine import MIRROR
        from chessr.recall import MARKS, RecallLearner, parts_of, passed
        self.L = L = RecallLearner(base, imagination, judge, rules, blocks=1, kinds=("both",))
        m, net = L.m, L.m.judge_net
        blocks, (norm, value, _) = parts_of(net)
        self.n, self.w = len(blocks), net.output["feat"].shape[-1]
        self.levels = [*range(max(1, self.n - (most or self.n)), self.n), LAST]               # a state for so many blocks that have been done, and the last state
        mine = {id(v): i for i, v in enumerate(net.variables)}
        deep = keras.Model(net.input[0], [blocks[l - 1].output for l in self.levels[:-1]] + [net.output["feat"]])
        own = [mine[id(v)] for v in deep.variables]
        assert not deep.non_trainable_variables
        recall, whole, fz, d = L.short.get_layer("recall"), L.whole, m.fz, net.input[0].shape[-1]
        groups = [(i - 1, j - 1) for i, j in PARTS]
        self.sizes = {"board": d, **{(l, k): self.w for l in self.levels for k in (0, 1)}, "moves": 2 * MARKS, "place": enc.N_TOKENS}
        place = jnp.eye(enc.N_TOKENS, dtype=jnp.float32)

        def call(layer, x):
            return layer.stateless_call([whole[mine[id(v)]] for v in layer.variables], [], x)[0]

        def states(b):
            """Of every row: pictures (n, 11, 68, d), the states (levels, n, 12, 68, w), the twelfth being the position with the other side to move; the moves, the line, which boards there are."""
            t, z, _, go, which, there = L._pictures(fz, {**b, "flip": jnp.zeros(b["tokens"].shape[0], bool)})
            n = go.shape[0]
            z, other = z.reshape(n, 11, 68, d), m.net(fz, "encode", passed(t))
            x = jnp.concatenate([z, other[:, None]], 1).reshape(-1, 68, d)
            s = deep.stateless_call([whole[i] for i in own], [], x)[0]
            return z, jnp.stack([y.astype(jnp.float32).reshape(n, 12, 68, self.w) for y in s]), go, which, there

        def line(go, which):
            """For each of the ten boards after a move: the board before, the one before that (11: the position with the other side to move), the last two moves."""
            n, row = go.shape[0], jnp.arange(go.shape[0])
            c, r = 1 + which[:, 0], 5 + which[:, 1]
            zero = jnp.zeros(n, jnp.int32)
            before = jnp.stack([zero] * 4 + [c] * 3 + [r] * 3, 1)
            that = jnp.stack([zero + 11] * 4 + [zero] * 3 + [c] * 3, 1)
            last = jnp.stack([zero - 1] * 4 + [go[row, which[:, 0]]] * 3 + [go[row, 4 + which[:, 1]]] * 3, 1)
            return before, that, jnp.stack([go, last], -1)

        def seen(z, before, that, moves):
            """What the way in may be made of (N, 68, all sizes). before, that: a state for every level (levels, N, 68, w)."""
            out = [z.astype(jnp.float32)]
            for i in range(len(self.levels)):
                out += [before[i][:, MIRROR], that[i]]
            return jnp.concatenate([*out, recall.marks(moves, jnp.float32), jnp.broadcast_to(place, (z.shape[0], *place.shape))], -1)

        def sums(b):
            z, s, go, which, there = states(b)
            n = go.shape[0]
            row, (before, that, moves) = jnp.arange(n)[:, None], line(go, which)
            x = seen(z[:, 1:].reshape(-1, 68, d), *(s[:, row, i].reshape(len(s), -1, 68, self.w) for i in (before, that)), moves.reshape(-1, 2)).reshape(n * 680, -1)
            k = jnp.repeat(there.reshape(-1), 68)[:, None].astype(jnp.float32)
            y = [s[i, :, 1:11].reshape(-1, self.w) for i in range(len(s) - 1)]
            return (x * k).T @ x, jnp.stack([(x * k).T @ v for v in y]), jnp.stack([(v * v * k).sum() for v in y]), jnp.stack([(v * k).sum(0) for v in y]), k.sum()

        def rest(x, done):
            """The blocks after `done`. -> the states at every level (None: it has not been there), the win chance of the side to move."""
            out = {done: x}
            for i in range(done, self.n):
                x = call(blocks[i], x)
                out[i + 1] = x
            x = call(norm, x)
            out[LAST] = x
            return [out.get(l) for l in self.levels], m.wp(call(value, x).astype(jnp.float32))

        def begin(b):
            """What `go_along` begins with: the pictures, the whole judge's states on the table and with the other side to move, the line; and the whole judge's win chances (n, 11)."""
            z, s, go, which, _ = states(b)
            n = go.shape[0]
            win = m.wp(call(value, s[-1, :, :11].reshape(-1, 68, self.w).astype(net.compute_dtype)).astype(jnp.float32)).reshape(n, 11)
            return (z, s[:, :, 0], s[:, :, 11], go, which), win

        def go_along(start, way, done):
            """(n, 11): the win chances by a short judge that comes in after so many blocks, with this way in; it remembers what it understood itself."""
            z, before, that, go, which = start
            n, row = go.shape[0], jnp.arange(go.shape[0])
            _, _, moves = line(go, which)
            wins = [jnp.zeros((n, 1))]
            for j, (a, e) in enumerate(groups):
                k = e - a
                x = seen(z[:, a + 1:e + 1].reshape(-1, 68, d), *(jnp.repeat(v, k, 1) for v in (before, that)), moves[:, a:e].reshape(-1, 2)) @ way
                now, win = rest(x.astype(z.dtype), done)
                wins.append(win.reshape(n, k))
                if j < 2:
                    that = before
                    before = jnp.stack([jnp.zeros_like(before[0]) if v is None else v.astype(jnp.float32).reshape(n, k, 68, self.w)[row, which[:, j]] for v in now])
            return jnp.concatenate(wins, 1)

        self.sums, self.begin, self.along = jax.jit(sums), jax.jit(begin), jax.jit(go_along, static_argnums=2)

    def kinds(self, done: int) -> dict:
        """What may be remembered by a short judge that comes in after so many blocks: name -> levels."""
        return {"nothing": [], "the last state": [LAST], "the state where it comes in": [done], "both": [done, LAST], "all from there on": [*range(done, self.n), LAST]}

    def at(self, done: int) -> int:
        """Which of the levels is the one after so many blocks?"""
        return self.levels.index(done)

    def use(self, levels) -> np.ndarray:
        return np.concatenate([np.full(n, k in ("board", "moves", "place") or k[0] in levels) for k, n in self.sizes.items()])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="what_to_remember")
    ap.add_argument("--base", default=str(paths.RUNS / "rl_long/last.keras"))
    ap.add_argument("--imagination", default=str(paths.RUNS / "imagine_gpu/winner"))
    ap.add_argument("--rules", default=str(paths.RUNS / "fair_rules/rules.npz"))
    ap.add_argument("--judge", default=str(paths.RUNS / "school/school.npz"))
    ap.add_argument("--earlier", default="")
    ap.add_argument("--n-earlier", type=int, default=2)
    ap.add_argument("--practice", default=str(paths.DATA / "kaggle"))
    ap.add_argument("--room", type=int, default=200_000)
    ap.add_argument("--folder", default=str(paths.DATA / "practice_recall"))
    ap.add_argument("--readers", type=int, default=2)
    ap.add_argument("--left", default="3,2,4,5", help="how many blocks the short judge has, one after the other")
    ap.add_argument("--fit", type=int, default=2048)
    ap.add_argument("--n-valid", type=int, default=1024)
    ap.add_argument("--look", type=int, default=16)
    ap.add_argument("--ridge", type=float, default=1e-3)
    a = ap.parse_args()
    from chessr.recall import way_in
    out, lib, n = paths.RUNS / a.run, library(a), a.look
    out.mkdir(parents=True, exist_ok=True)
    S = Looker(a.base, a.imagination, a.judge, a.rules, max(map(int, a.left.split(","))))
    while lib.wait.get("practice") or lib.old.n < a.fit and lib.wait.get("earlier"):
        time.sleep(1)
    names, add = ("tokens", "moves", "over"), None
    for _ in range(max(1, a.fit // n)):
        x = [np.asarray(v, np.float64) for v in S.sums({k: v for k, v in lib.old.draw(n).items() if k in names})]
        add = x if add is None else [u + v for u, v in zip(add, x)]
    xx, xy, yy, y, count = add
    say(f"{a.fit} rows are added up: {xx.shape[0]} numbers a square to look at")
    rows = {k: np.concatenate([x[k] for x in lib.held]) for k in lib.held[0]}
    order = np.random.default_rng(3).permutation(np.unique(rows["index"], return_index=True)[1])[:a.n_valid // n * n]
    check, log = {k: v[order] for k, v in rows.items()}, []

    def told(wins):
        win = np.concatenate([np.asarray(w) for w in wins])
        return report(check, win, np.full(win.shape, -1))
    starts, wins = zip(*(S.begin({k: check[k][i:i + n] for k in names}) for i in range(0, len(order), n)))
    whole = told(wins)
    say("the whole judge: between " + ", ".join(f"{g} {whole[f'between {g}']:.4f}" for g in GROUPS) + f"; a board {whole['error']:.4f}")
    for left in map(int, a.left.split(",")):
        done = S.n - left
        for name, levels in S.kinds(done).items():
            i = S.at(done)
            way, off = way_in(xx, xy[i], float(yy[i]), S.use(levels), a.ridge)
            missed = off / (float(yy[i]) - (y[i] ** 2).sum() / count)
            r = told(S.along(x, way.astype(np.float32), done) for x in starts)
            log.append({"blocks": left, "remembers": name, "missed": missed, "more": more({"short": r, "whole": whole}, "short"), **{f"between {g}": r[f"between {g}"] for g in GROUPS}, "error": r["error"]})
            say(f"{left} blocks, remembers {name}: {100 * log[-1]['more']:+.1f}% more wrong; between " + ", ".join(f"{g} {r[f'between {g}']:.4f}" for g in GROUPS) + f"; a board {r['error']:.4f}; "
                f"its way in misses {missed:.4f} of the state there")
            (out / "remember.json").write_text(json.dumps({"settings": vars(a), "whole": {k: float(v) for k, v in whole.items() if np.ndim(v) == 0}, "log": log}, indent=1))
    for p in lib.readers:
        p.terminate()
    os._exit(0)


if __name__ == "__main__":
    main()
