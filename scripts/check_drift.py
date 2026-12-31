"""Does the judge read a picture as well as a real board, the further the dream goes? (docs/IMAGINATION.md, "Loops that doubt")

    python scripts/check_drift.py --judges narrow=data/runs/school/school.npz,wide=data/runs/wide/school.npz --practice data/kaggle

Lines of 12 half-moves from held-out positions; each move is one of the three the first judge likes best there, drawn by lot. The judge reads every board of a line in four ways:
    pictured   as the dream does: picture after picture, all the way from the real position
    one step   the board one half-move earlier was read off its picture and went through the eyes again like a real one; then one picture. Most boards of the lessons were like that
    afresh     the board itself was read off its picture and went through the eyes again
    real       the real board; the player does not have it
The measure is what Stockfish says about the real board. The lessons went 3 half-moves deep; a dream that thinks on goes further.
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

from chessr import encoding as enc, paths  # noqa: E402
from chessr.arena import MAX_LEGAL  # noqa: E402

WAYS, SLOTS = ("pictured", "one step", "afresh", "real"), ("castling", "ep", "clock", "side")
FAR = {"1": (1, 1), "2": (2, 2), "3": (3, 3), "4 to 6": (4, 6), "7 to 9": (7, 9), "10 to 12": (10, 12)}


def reader(m):
    """How a judge reads boards: programs for one half-move of every line, and for real boards alone."""
    import jax
    import jax.numpy as jnp
    net = m.net

    def shown(fz, z):
        s = net(fz, "read", z)
        return jnp.concatenate([s["board"].argmax(-1)] + [s[k].argmax(-1)[:, None] for k in SLOTS], 1).astype(jnp.int32)

    def judged(fz, z, may):
        r = net(fz, "valuer", [z, may.astype(jnp.float32)])
        p = jax.nn.softmax(r["value"].astype(jnp.float32), -1)
        c = (jnp.arange(p.shape[-1]) + 0.5) / p.shape[-1]
        w = p @ c
        return w, jnp.sqrt((p * (c - w[:, None]) ** 2).sum(-1)), jnp.where(may, r["policy"].astype(jnp.float32), -jnp.inf)

    @jax.jit
    def half_move(fz, zp, tokens, move, real, legal):
        """zp: the pictured states so far; tokens: the boards as they were read off the other pictures; real, legal: the real boards after the move and what is allowed there."""
        z1 = net(fz, "step", [net(fz, "encode", tokens), move])
        zp, tokens, truth = net(fz, "step", [zp, move]), shown(fz, z1), m.mask_of(legal) > 0
        said, lists, best = [], [], []
        for z in (zp, z1, net(fz, "encode", tokens), net(fz, "encode", real.astype(jnp.int32))):
            may = net(fz, "read", z)["legal"] + net(fz, "rules", z)["legal"] > 0
            v, d, lg = judged(fz, z, may)
            said.append(jnp.stack([v, d], -1))
            lists.append((may != truth).sum(-1))
            best.append(lg.argmax(-1))
        return zp, tokens, jnp.stack(said, 1), jnp.stack(lists, 1), jnp.stack(best, 1), shown(fz, zp)

    @jax.jit
    def glance(fz, tokens, legal):
        return jax.lax.top_k(judged(fz, net(fz, "encode", tokens.astype(jnp.int32)), m.mask_of(legal) > 0)[2], 3)
    start = jax.jit(lambda fz, tokens: net(fz, "encode", tokens.astype(jnp.int32)))
    return half_move, glance, start


def lines(m, bs, a):
    """The lines, played out on real boards. tokens (n, deep + 1, 68), what is allowed there (n, deep + 1, MAX_LEGAL), moves (n, deep; -1: it was over), what to ask Stockfish: (line, half-move, board, move)."""
    import jax
    from record_thoughts import encoded, facts, over
    from test_deeper import numbers
    n, rng, glance = len(bs), np.random.default_rng(12), reader(m)[1]
    tokens, legal, moves, ask = np.zeros((n, a.deep + 1, 68), np.uint8), np.full((n, a.deep + 1, MAX_LEGAL), -1, np.int16), np.full((n, a.deep), -1, np.int32), []
    alive, lists = np.ones(n, bool), [None] * n

    def now(k):
        tokens[:, k] = encoded([facts(b) for b in bs])
        for i in np.flatnonzero(alive):
            lists[i] = list(bs[i].legal_moves)
            ids = numbers(bs[i], lists[i])
            legal[i, k, :len(ids)] = ids
            alive[i] = over(bs[i], lists[i]) is None
    now(0)
    for k in range(a.deep):
        which = np.concatenate([jax.device_get(glance(m.fz, tokens[s:s + a.batch, k], legal[s:s + a.batch, k])[1]) for s in range(0, n, a.batch)])
        new = []
        for i in np.flatnonzero(alive):
            move = int(which[i, rng.integers(min(3, len(lists[i])))])
            new.append((i, k, bs[i].copy(), move))
            moves[i, k] = move
            bs[i].push(enc.index_to_move(move, bs[i].turn))
        now(k + 1)
        ask += [x for x in new if alive[x[0]]]                                # where the game is over there is nothing to judge
    return tokens, legal, moves, ask


def follow(m, tokens, legal, moves, a) -> dict:
    """What the judge says on every board of every line, in the four ways; and what can be read off the pictures."""
    import jax
    half_move, _, start = reader(m)
    n, D = moves.shape
    got = {k: [] for k in ("said", "lists", "best", "chain", "fresh")}
    for s in range(0, n, a.batch):
        part = slice(s, s + a.batch)
        zp, seen, rows = start(m.fz, tokens[part, 0]), tokens[part, 0].astype(np.int32), {k: [] for k in got}
        for k in range(D):
            zp, seen, said, lists, best, chain = half_move(m.fz, zp, seen, np.maximum(moves[part, k], 0), tokens[part, k + 1], legal[part, k + 1])
            for name, x in zip(rows, (said, lists, best, chain, seen)):
                rows[name].append(x)
        for name, x in jax.device_get(rows).items():
            got[name].append(np.stack(x, 1))
        print(f"  {s + len(zp)} lines, {time.time() - T0:.0f}s", flush=True)
    return {k: np.concatenate(v) for k, v in got.items()}


def report(who, r, tokens, moves, sf, rng) -> dict:
    """Per distance: how far each way of reading is from the real board and from Stockfish; differences to the pictures of today, whole lines drawn by lot."""
    n, D = moves.shape
    there = np.isfinite(sf)
    said, truth = r["said"][..., 0].astype(np.float64), tokens[:, 1:].astype(int)
    out = {"boards": int(there.sum())}
    wrong = {name: r[k] != truth for name, k in (("pictures", "chain"), ("read afresh every time", "fresh"))}
    for name, x in wrong.items():
        out[f"not as on the real board, {name}"] = {k: float(x[there][:, where].any(-1).mean()) for k, where in (("squares", slice(0, 64)), *((s, slice(64 + j, 65 + j)) for j, s in enumerate(SLOTS)))}
    print(f"\n{who}: {out['boards']:,} boards. Read off wrongly:", {k: {a: round(b, 5) for a, b in v.items()} for k, v in out.items() if k != "boards"}, flush=True)
    draws = rng.integers(0, n, (2000, n))
    for name, (lo, hi) in FAR.items():
        at = there & (np.arange(1, D + 1) >= lo) & (np.arange(1, D + 1) <= hi)
        if not at.any():
            continue
        off, size = np.where(at[..., None], said - sf[..., None], 0), at.sum(1)

        def mean(x):
            """x (n, D) summed over each line -> mean, interval"""
            x = np.where(at, x, 0).sum(1)
            return [float(x.sum() / size.sum()), *np.quantile(x[draws].sum(1) / np.maximum(size[draws].sum(1), 1), [0.025, 0.975]).tolist()]
        row = out[name] = {"boards": int(at.sum())}
        for j, way in enumerate(WAYS):
            row[way] = {"from the real board": float(np.abs(said[..., j] - said[..., 3])[at].mean()), "root mean square error": float(np.sqrt((off[..., j] ** 2)[at].mean())),
                        "doubt": float(r["said"][..., j, 1][at].mean()), "wrong lists of moves": float((r["lists"][..., j] > 0)[at].mean()), "same best move as on the real board": float((r["best"][..., j] == r["best"][..., 3])[at].mean()),
                        "squared error less than in pictures, x 1000": mean(1000 * (off[..., 0] ** 2 - off[..., j] ** 2))}
        print(f"  half-move {name} ({row['boards']:,} boards)", flush=True)
        for way in WAYS:
            x = row[way]
            less = x["squared error less than in pictures, x 1000"]
            print(f"    {way:9s} {x['from the real board']:.4f} from the real board, error {x['root mean square error']:.4f}, doubt {x['doubt']:.4f}, wrong lists {x['wrong lists of moves']:.2%}, "
                  f"same best move {x['same best move as on the real board']:.1%}, squared error x 1000 less than in pictures {less[0]:+.3f} [{less[1]:+.3f}, {less[2]:+.3f}]", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--judges", default=f"narrow={paths.RUNS / 'school/school.npz'}", help="name=weights,name=weights; the first one chooses the lines")
    ap.add_argument("--base", default=str(paths.RUNS / "rl_long/last.keras"))
    ap.add_argument("--imagination", default=str(paths.RUNS / "imagine_gpu/winner"))
    ap.add_argument("--rules", default=str(paths.RUNS / "fair_rules/rules.npz"))
    ap.add_argument("--practice", default=str(paths.DATA / "practice"))
    ap.add_argument("--precision", default="float32")
    ap.add_argument("--run", default="drift")
    ap.add_argument("--skip", type=int, default=0)
    ap.add_argument("--n", type=int, default=512)
    ap.add_argument("--deep", type=int, default=12)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--nodes", type=int, default=20000)
    ap.add_argument("--workers", type=int, default=0)
    a = ap.parse_args()
    from chessr.dreamlearn import DreamLearner
    from chessr.imagine import room_for
    from test_base import stockfish, worth_of
    from test_deeper import positions
    out, judges = paths.RUNS / a.run, dict(x.split("=", 1) for x in a.judges.split(","))
    out.mkdir(parents=True, exist_ok=True)
    d = positions(a)
    bs = [enc.decode_board(t) for t in d["tokens"]]
    bs = bs[:len(bs) // a.batch * a.batch]
    drawn, result = None, {}
    for who, path in judges.items():
        m = DreamLearner(a.base, a.imagination, a.precision, valuer=path, lead=True, rules=a.rules, **room_for(path))
        if drawn is None:
            tokens, legal, moves, ask = drawn = lines(m, bs, a)
            print(f"{len(bs)} lines, {len(ask):,} boards, {time.time() - T0:.0f}s", flush=True)
            pool, sf = stockfish(a.workers), np.full(moves.shape, np.nan)
            for (i, k, _, _), v in zip(ask, pool.map(worth_of, [(b, mv, a.nodes) for _, _, b, mv in ask], chunksize=8)):
                sf[i, k] = 1 - v                                              # for the side to move after the move
            pool.terminate()
            print(f"Stockfish has said what they are worth, {time.time() - T0:.0f}s", flush=True)
        tokens, legal, moves, _ = drawn
        r = follow(m, tokens, legal, moves, a)
        result[who] = report(who, r, tokens, moves, sf, np.random.default_rng(0))
        np.savez_compressed(out / f"{who}.npz", said=r["said"].astype(np.float32), lists=r["lists"].astype(np.uint8), best=r["best"].astype(np.int16), moves=moves, sf=sf, group=d["group"][:len(bs)])
        (out / "drift.json").write_text(json.dumps(result, indent=1))


T0 = time.time()
if __name__ == "__main__":
    main()
    print(f"{(time.time() - T0) / 60:.1f} minutes", flush=True)
