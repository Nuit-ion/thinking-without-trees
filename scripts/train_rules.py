"""Step 6b: a closer look at what is allowed on a pictured board (docs/IMAGINATION.md).

    python scripts/train_rules.py --fens data/imagine/train_fens.txt --tests data/imagine --out data/runs/fair_rules --minutes 40

The imagination misses one mate in ten: it believes in a reply that a pin or a check forbids. Here a small network
(chessr/imagine.py, build_rules) looks at the pictured state once more and corrects the list of allowed moves and "am I in
check?". Everything else stays frozen. It practises on boards pictured after 1 to 3 half-moves of made-up lines with many
checks and mates, from real positions and from our own games; the right answers come from python-chess. It is graded on
lines from positions it never practises on. Writes rules.npz and rules.json. --start goes on from earlier weights; --pawns:
the share of lines that start with a pawn one step from promotion.
"""
from __future__ import annotations

import argparse
import json
import os
import queue
import sys
import threading
import time
from pathlib import Path

os.environ["KERAS_BACKEND"] = "jax"
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402

from chessr import encoding as enc, paths  # noqa: E402

PIECES = ".PNBRQKpnbrqk"


def fen_of(t) -> str:
    """The position behind the 68 tokens, with the side to move as White."""
    rows = []
    for r in range(7, -1, -1):
        row = "".join(PIECES[p] for p in t[8 * r:8 * r + 8])
        for k in range(8, 0, -1):
            row = row.replace("." * k, str(k))
        rows.append(row)
    rights = "".join(c for bit, c in enumerate("KQkq") if t[64] >> bit & 1) or "-"
    return "/".join(rows) + f" w {rights} " + (f"{'abcdefgh'[t[65] - 1]}6" if t[65] else "-")


def near(fen) -> bool:
    """Does a pawn stand one step from promotion?"""
    rows = fen.split()[0].split("/")
    return "P" in rows[1] or "p" in rows[6]


def main():
    import chess

    from chessr.imagine_data import Lines, rule_line
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=str(paths.RUNS / "rl_long/last.keras"))
    ap.add_argument("--imagination", default=str(paths.RUNS / "imagine_gpu/winner"))
    ap.add_argument("--fens", default=str(paths.DATA / "imagine/train_fens.txt"))
    ap.add_argument("--tests", default=str(paths.DATA / "imagine"), help="folder with test_random.npz and test_model.npz")
    ap.add_argument("--own", default=str(paths.DATA / "plan"), help="own-game positions (train_*.npz), as many as the others")
    ap.add_argument("--n-own", type=int, default=400_000)
    ap.add_argument("--check", default=str(paths.EVAL / "longer"), help="the 2,000 test positions: never practised on")
    ap.add_argument("--out", default=str(paths.RUNS / "fair_rules"))
    ap.add_argument("--start", help="earlier weights to go on from")
    ap.add_argument("--pawns", type=float, default=0.0, help="at least this share of the lines starts with a pawn one step from promotion")
    ap.add_argument("--blocks", type=int, default=2)
    ap.add_argument("--plies", type=int, default=3)
    ap.add_argument("--batch", type=int, default=768, help="lines per step")
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--minutes", type=float, default=40, help="the learning rate falls to zero by then")
    ap.add_argument("--steps", type=int, default=10 ** 9)
    ap.add_argument("--n-test", type=int, default=4096, help="lines from each of the two test files")
    ap.add_argument("--eval-every", type=float, default=8, help="minutes")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--precision", default="float32", help="of the frozen parts; what learns stays in float32")
    a = ap.parse_args()
    import jax
    import jax.numpy as jnp
    import keras

    from chessr.dreamlearn import DreamLearner
    from chessr.imagine import build_rules, load_rules
    from train_fair import _test_boards, names
    out, P, rng = Path(a.out), a.plies, np.random.default_rng(0)
    out.mkdir(parents=True, exist_ok=True)
    m = DreamLearner(a.base, a.imagination, a.precision)
    keras.config.set_dtype_policy("float32")
    keras.utils.set_random_seed(0)
    d = m.judge_net.input[0].shape[-1]
    rules = build_rules(d, a.blocks)
    if a.start:
        for l in load_rules(a.start, d).layers:                          # by name: earlier ones have no corrections by pawn
            if l.weights:
                rules.get_layer(l.name).set_weights(l.get_weights())
    q = jax.device_put([np.asarray(v.value) for v in rules.variables], m.same)
    print(f"{jax.devices()}, {sum(x.size for x in q):,} numbers learn", flush=True)

    # ---------------------------------------------------------------- positions: other people's games and as many of our own
    t0, taken = time.time(), np.unique(names(np.asarray(_test_boards(a.check)[0])))
    own = []
    for f in sorted(Path(a.own).glob("train_*.npz")):
        x = np.load(f)["tokens"].reshape(-1, 68)
        x = x[~np.isin(names(x), taken)]
        own.append(x[rng.permutation(len(x))[:a.n_own // 20 + 1]])
        if sum(map(len, own)) >= a.n_own:
            break
    fens = [fen_of(x) for x in np.concatenate(own)] if own else []
    with open(a.fens) as f:
        other = f.read().splitlines()
    if fens:
        fens += [other[i] for i in rng.integers(0, len(other), len(fens))]
    else:
        fens = other
    close = [f for f in fens if near(f)]
    more = int((a.pawns * len(fens) - len(close)) / (1 - a.pawns))
    if more > 0:
        close += [f for f in other if near(f)]
        fens = fens + [close[i] for i in rng.integers(0, len(close), more)]
    mixed = out / "positions.txt"
    mixed.write_text("\n".join(fens))
    print(f"{len(fens):,} positions to start from, {100 * np.mean([near(f) for f in fens]):.1f}% with a pawn one step from promotion, "
          f"{time.time() - t0:.0f}s", flush=True)

    # ---------------------------------------------------------------- held-out lines, sorted by what makes them hard
    T = []
    for name in ("random", "model"):
        z = np.load(Path(a.tests) / f"test_{name}.npz")["boards"][:a.n_test, 0]
        T += [rule_line(fen_of(x), P, rng) for x in z]
    test = dict(zip(("start", "moves", "legal", "check", "there"), (np.stack(x) for x in zip(*T))))
    kind = np.full(test["there"].shape, "", object)
    for i in range(len(T)):
        b = chess.Board(fen_of(test["start"][i]) + " 0 1")
        for p in range(P):
            if not test["there"][i, p]:
                break
            b.push(enc.index_to_move(int(test["moves"][i, p]), b.turn))
            stuck = not any(b.legal_moves)
            pin = any(b.is_pinned(b.turn, s) for s in chess.SquareSet(b.occupied_co[b.turn]))
            promote = b.pawns & b.occupied_co[b.turn] & (chess.BB_RANK_7 if b.turn else chess.BB_RANK_2)
            kind[i, p] = ("mate" if stuck and b.is_check() else "stalemate" if stuck else "in check" if b.is_check() else "a pinned piece" if pin
                          else "a pawn to promote" if promote else "nothing special")
    kinds = ("nothing special", "a pinned piece", "a pawn to promote", "in check", "mate", "stalemate")
    print("held out:", {k: int((kind == k).sum()) for k in kinds}, flush=True)

    def unbits(x):
        return jnp.unpackbits(x, axis=-1)[..., :enc.N_MOVES].astype(jnp.float32)

    def pictures(fz, b):
        """The pictured states after every half-move (n P, 68, d), line by line, and what the imagination says about them so far."""
        z, zs = m.net(fz, "encode", b["start"].astype(jnp.int32)), []
        for p in range(P):
            z = m.net(fz, "step", [z, b["moves"][:, p].astype(jnp.int32)])
            zs.append(z)
        z = jnp.stack(zs, 1).reshape(-1, *z.shape[1:])                  # line by line: every device keeps its own share
        return z, m.net(fz, "read", z)["legal"], m.net(fz, "check", z)[:, 0]

    def says(q, z, legal, check):
        r = rules.stateless_call(q, [], z.astype(jnp.float32))[0]
        return legal + r["legal"], check + r["check"]

    def bce(x, y):
        return jnp.maximum(x, 0) - x * y + jnp.log1p(jnp.exp(-jnp.abs(x)))

    def loss(q, z, legal, check, b):
        x, c = says(q, z, legal, check)
        w = b["there"].reshape(-1).astype(jnp.float32)
        e = bce(x, unbits(b["legal"].reshape(-1, b["legal"].shape[-1]))).sum(-1) + bce(c, b["check"].reshape(-1).astype(jnp.float32))
        return (e * w).sum() / w.sum()

    @jax.jit
    def train(q, opt, fz, b, lr):
        z, legal, check = jax.lax.stop_gradient(pictures(fz, b))
        v, g = jax.value_and_grad(loss)(q, z, legal, check, b)
        norm = jnp.sqrt(sum(jnp.vdot(x, x) for x in g))
        g = [x * jnp.minimum(1.0, 1.0 / (norm + 1e-9)) for x in g]
        mu, nu, t = opt
        t = t + 1
        mu, nu = [0.9 * u + 0.1 * x for u, x in zip(mu, g)], [0.98 * u + 0.02 * x * x for u, x in zip(nu, g)]
        c1, c2 = 1 - 0.9 ** t, 1 - 0.98 ** t
        q = [w - lr * (u / c1 / (jnp.sqrt(v / c2) + 1e-8) + (1e-2 * w if w.ndim > 1 else 0)) for w, u, v in zip(q, mu, nu)]
        return q, (mu, nu, t), v

    @jax.jit
    def grade(q, fz, b):
        """Per half-move and line: forbidden moves believed in, allowed ones not seen, taken for the end of the game, taken for check."""
        z, legal, check = pictures(fz, b)
        y = unbits(b["legal"].reshape(-1, b["legal"].shape[-1])) > 0
        x, c = says(q, z, legal, check)
        g = x > 0
        return jnp.stack([(g & ~y).sum(-1), (~g & y).sum(-1), ~g.any(-1), c > 0], -1).reshape(-1, P, 4)

    def evaluate(q):
        n, D = len(T), m.n_dev * 256
        parts = []
        for i in range(0, n, D):
            j = np.arange(i, i + D) % n
            parts.append(np.asarray(jax.device_get(grade(q, m.fz, jax.device_put({k: v[j] for k, v in test.items()}, m.spread)))))
        r, res = np.concatenate(parts)[:n], {}                                               # (n, P, 4)
        for k in kinds:
            x = kind == k
            if x.any():
                e = r[x]
                res[k] = {"boards": int(x.sum()), "a mistake": float(100 * (e[:, :2].sum(-1) > 0).mean()), "forbidden believed": float(e[:, 0].mean()),
                          "allowed not seen": float(e[:, 1].mean()), "game over": float(100 * e[:, 2].mean()), "in check": float(100 * e[:, 3].mean())}
        print("    " + ";  ".join(f"{k}: mistake in {v['a mistake']:.2f}%" + (f", seen as over {v['game over']:.1f}%" if k in ("mate", "stalemate") else "") +
                                  (f", as check {v['in check']:.2f}%" if k != "stalemate" else "") for k, v in res.items()), flush=True)
        return res

    def save(q):
        np.savez(out / "rules.npz", blocks=a.blocks, by_pawn=1, **{f"a{i}": np.asarray(x) for i, x in enumerate(jax.device_get(q))})

    print("as it is:", flush=True)
    history, opt = [{"minutes": 0, **evaluate(q)}], ([jnp.zeros_like(x) for x in q], [jnp.zeros_like(x) for x in q], jnp.zeros((), jnp.int32))
    lines, ready = Lines(str(mixed), a.batch, P, a.workers, seed=1, chunk=min(256, a.batch), rules=True), queue.Queue(4)

    def feed():
        try:
            for b in lines:
                ready.put(jax.device_put(b, m.spread))
        except Exception as e:                                           # shown by the training loop
            ready.put(e)
    threading.Thread(target=feed, daemon=True).start()
    t0 = last = last_eval = time.time()
    recent, waited, i = [], 0.0, 0
    while True:
        i += 1
        t = time.time()
        b = ready.get()
        if isinstance(b, Exception):
            raise b
        waited += time.time() - t
        done = min(1.0, max(i / a.steps, (time.time() - t0) / (60 * a.minutes)))
        q, opt, v = train(q, opt, m.fz, b, a.lr * min(1.0, i / 300) * 0.5 * (1 + np.cos(np.pi * done)))
        recent.append(v)
        if time.time() - last > 60 or done >= 1:
            v = float(np.mean(jax.device_get(recent)))
            print(f"{(time.time() - t0) / 60:.1f} min: {i:,} steps, {i * a.batch * P / (time.time() - t0):,.0f} boards a second, waiting for data "
                  f"{100 * waited / (time.time() - t0):.0f}%, loss {v:.5f}", flush=True)
            if not np.isfinite(v):
                sys.exit("the loss is not a number")
            recent, last = [], time.time()
        if done >= 1 or time.time() - last_eval > 60 * a.eval_every:
            history.append({"minutes": round((time.time() - t0) / 60, 1), "steps": i, **evaluate(q)})
            save(q)
            (out / "rules.json").write_text(json.dumps(history, indent=1))
            last_eval = time.time()
        if done >= 1:
            break
    lines.close()
    mixed.unlink()
    print(f"done after {i:,} steps -> {out / 'rules.npz'}", flush=True)


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    main()
