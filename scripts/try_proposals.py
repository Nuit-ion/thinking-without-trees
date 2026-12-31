"""Can the network learn to propose the moves it misses? (docs/IMAGINATION.md, "Second thoughts".) An experiment: the network stays as it is; only copies of the layer that scores the moves learn on.

    python scripts/try_proposals.py learn --judge data/runs/school/school.npz --practice data/practice --until 25      on the graphics cards
    python scripts/try_proposals.py value --until 100                                                                 on a free processor: what are the moves worth that they propose?
    python scripts/try_proposals.py read                                                                              here

Half of what the player loses it loses because a dream follows three moves of a board and the best one is not among them. The lesson so far counts every board the same: "say Stockfish's move". But on most
boards it does not matter much which move is missed. So every copy sees the same boards of our own dreams (step 7's practice, pictured) with the same answers, and only how much a board counts differs:

    plain      all the same: does more of the same help?
    doubt      by the square of the network's doubt about who is winning
    surprise   by how much better the board is for the side to move than the network thinks: there must be a move that it does not see
    odds       the same, but measured in doubts, three at most
    optimist   only boards that are more than about one and a half doubts better: as KataGo weighs the lessons of its "optimistic policy"
               (https://github.com/lightvector/KataGo/blob/master/docs/KataGoMethods.md)
    missed     by what it cost that the best move was not among those that the dream had looked at, where that is known (3 of a position's 11 boards)

What counts in the end is what is given away per 100 boards if only a copy's three likeliest moves are looked at, on openings that nobody learned from.
"""
from __future__ import annotations

import argparse
import math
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

from chessr import encoding as enc, paths  # noqa: E402
from chessr.baselearn import BOARDS, FLIP, FLIP_MOVE, GROUPS  # noqa: E402

T0 = time.time()
KINDS = ("plain", "doubt", "surprise", "odds", "optimist", "missed")
FOLLOWED = 6                                                        # so many of a copy's likeliest moves are written down


def say(*x):
    print(f"[{(time.time() - T0) / 60:.1f} min]", *x, flush=True)


def cost_known(moves, value, over):
    """(n, 11): by how much the board is better for the side to move than after the best of the moves that the dream had looked at there; nan: it had not looked at any."""
    n, out = len(value), np.full(value.shape, np.nan, np.float32)
    at = np.stack([np.zeros(n, int), 1 + moves[:, 10], 5 + moves[:, 11]], 1)                                         # the boards whose moves were played
    for k, (i, j) in enumerate(GROUPS):
        after = np.where(np.isfinite(value[:, i:j]), 1 - value[:, i:j], -np.inf).max(1)
        rows = np.arange(n)
        out[rows, at[:, k]] = np.where(np.isfinite(after) & ~over[rows, at[:, k]], np.maximum(value[rows, at[:, k]] - after, 0), np.nan)
    return out


def mirrored(b: dict, flip) -> dict:
    """Left and right swapped where `flip` says so (nobody may castle there)."""
    t, m = b["tokens"], b["moves"].astype(np.int64)
    x = t[:, FLIP].copy()
    x[:, 65] = np.where(x[:, 65] > 0, 9 - x[:, 65], 0)
    m2, best = m.copy(), b["best"].astype(np.int64)
    m2[:, :10] = np.where(m[:, :10] >= 0, FLIP_MOVE[m[:, :10]], -1)
    return b | {"tokens": np.where(flip[:, None], x, t), "moves": np.where(flip[:, None], m2, m).astype(np.int16),
                "best": np.where(flip[:, None], np.where(best >= 0, FLIP_MOVE[best], -1), best).astype(np.int16)}


class Copies:
    """Several copies of the layer that scores the moves, on one network that stays as it is."""

    def __init__(self, a, kinds=KINDS):
        import jax
        import jax.numpy as jnp
        from chessr.dreamlearn import DreamLearner
        from chessr.imagine import room_for
        self.jax, self.kinds = jax, kinds
        self.m = m = DreamLearner(a.base, a.imagination, a.precision, valuer=a.judge, lead=True, rules=a.rules, **room_for(a.judge))
        m.tv = m.ov = None                                              # the first judge is not asked
        layer = m.valuer_net.get_layer("policy_head")
        own, by = {id(v): x for v, x in zip(m.valuer_net.variables, m.fz["valuer"])}, layer.by or layer.d_policy
        self.first = [np.asarray(own[id(v)], np.float32) for d in (layer.q, layer.k, layer.promo) for v in (d.kernel, d.bias)]
        self.p = jax.device_put([np.repeat(x[None], len(kinds), 0) for x in self.first], m.same)
        zeros = jax.device_put([np.zeros((len(kinds), *x.shape), np.float32) for x in self.first], m.same)
        self.opt = (zeros, zeros, jax.device_put(np.zeros((), np.int32), m.same))
        path, slot = np.asarray(enc.MOVE_FROM * 64 + enc.MOVE_TO), np.asarray(enc.MOVE_PROMO_SLOT)
        f32 = jnp.float32

        def seen(fz, tokens, mv):
            """The eleven boards of every position as the dream pictures them: the network's last state, allowed moves, who is winning, its doubt."""
            n, mv = tokens.shape[0], jnp.maximum(mv.astype(jnp.int32), 0)
            row = jnp.arange(n)

            def after(z, v):
                return m.net(fz, "step", [jnp.repeat(z, v.shape[1], 0), v.reshape(-1)]).reshape(n, v.shape[1], *z.shape[1:])
            z0 = m.net(fz, "encode", tokens.astype(jnp.int32))
            z1 = after(z0, mv[:, :4])
            z2 = after(z1[row, mv[:, 10]], mv[:, 4:7])
            z = jnp.concatenate([z0[:, None], z1, z2, after(z2[row, mv[:, 11]], mv[:, 7:10])], 1).reshape(-1, *z0.shape[1:])
            may = m.net(fz, "read", z)["legal"] + m.net(fz, "rules", z)["legal"] > 0
            r = m.net(fz, "valuer", [z, may.astype(f32)])
            p = jax.nn.softmax(r["value"].astype(f32), -1)
            c = (jnp.arange(p.shape[-1]) + 0.5) / p.shape[-1]
            v = p @ c
            return r["feat"][:, :64].astype(f32), may, v, jnp.sqrt((p * (c - v[:, None]) ** 2).sum(-1)), r["policy"].astype(f32)

        def scores(h, x, may):
            """What each copy says about every move: (copies, boards, moves). As model.PolicyHead."""
            q, k, new = (jnp.einsum("nsd,hdp->hnsp", x, h[i]) + h[i + 1][:, None, None] for i in (0, 2, 4))
            ft = jnp.einsum("hnfp,hntp->hnft", q, k).reshape(*q.shape[:2], 64 * 64) / math.sqrt(by)
            new = jnp.concatenate([new.reshape(*q.shape[:2], 64 * 4), jnp.zeros((*q.shape[:2], 1), f32)], -1)
            return jnp.where(may, ft[:, :, path] + new[:, :, slot], -1e9)

        def counts(value, v, d, missed):
            """How much every board counts for every copy (copies, boards)."""
            better = jnp.maximum(value - v, 0)
            by_kind = {"plain": jnp.ones_like(v), "doubt": d ** 2, "surprise": better, "odds": jnp.minimum(better / jnp.maximum(d, 1e-3), 3),
                       "optimist": jax.nn.sigmoid(3 * ((value - v) / jnp.maximum(d, 1e-3) - 1.5)), "missed": jnp.where(jnp.isnan(missed), 0, missed)}
            return jnp.stack([by_kind[k] for k in kinds])

        def total(x):
            return jax.lax.psum(x, "b") if m.n_dev > 1 else x

        def slopes(p, fz, tokens, mv, value, best, missed):
            """This device's boards; sums run over all devices."""
            x, may, v, d, _ = seen(fz, tokens, mv)
            value, best, missed = value.reshape(-1), best.reshape(-1).astype(jnp.int32), missed.reshape(-1)
            at = jnp.maximum(best, 0)[:, None]
            ok = (best >= 0) & jnp.isfinite(value) & jnp.take_along_axis(may, at, 1)[:, 0]
            w = jnp.where(ok, counts(jnp.where(ok, value, 0), v, d, missed), 0)
            w = w / jnp.maximum(total(w.sum(1, keepdims=True)), 1e-9)

            def loss(h):
                lp = jax.nn.log_softmax(scores(h, x, may), -1)
                off = -(w * jnp.take_along_axis(lp, jnp.broadcast_to(at[None], (len(w), *at.shape)), -1)[..., 0]).sum(1)
                return off.sum(), off
            if m.n_dev > 1:                                             # every device has its own copy from here on, or JAX would add up the slopes by itself
                p = jax.tree.map(lambda v: jax.lax.pcast(v, ("b",), to="varying"), p)
            (_, off), g = jax.value_and_grad(loss, has_aux=True)(p)
            return total((g, off))

        def step(p, opt, fz, rate, tokens, mv, value, best, missed):
            g, off = (m.mapped(slopes, 2, 5, whole=True) if m.n_dev > 1 else slopes)(p, fz, tokens, mv, value, best, missed)
            mu, nu, t = opt
            t = t + 1
            mu, nu = [0.9 * u + 0.1 * x for u, x in zip(mu, g)], [0.99 * u + 0.01 * x * x for u, x in zip(nu, g)]
            return [x - rate * u / (1 - 0.9 ** t) / (jnp.sqrt(v / (1 - 0.99 ** t)) + 1e-8) for x, u, v in zip(p, mu, nu)], (mu, nu, t), off

        def likeliest(p, fz, tokens, mv):
            """For each position and board: the likeliest moves of the network and of every copy and their log chances (positions, boards, 1 + copies, moves), who is winning, the doubt."""
            x, may, v, d, says = seen(fz, tokens, mv)
            lp, i = jax.lax.top_k(jax.nn.log_softmax(jnp.concatenate([jnp.where(may, says, -1e9)[None], scores(p, x, may)]), -1), FOLLOWED)
            i = jnp.where(lp > -1e8, i, -1)
            return tuple(y.reshape(len(tokens), BOARDS, *y.shape[1:]) for y in (i.swapaxes(0, 1).astype(jnp.int16), jnp.maximum(lp, -99).swapaxes(0, 1), v, d))
        self._step, self.likeliest = jax.jit(step), m.split(likeliest, 2)

    def learn(self, b: dict, rate: float):
        """One step. -> how far off every copy is on these boards, in its own way of counting."""
        rows = self.jax.device_put([b[k] for k in ("tokens", "moves", "value", "best", "missed")], self.m.spread)
        self.p, self.opt, off = self._step(self.p, self.opt, self.m.fz, np.float32(rate), *rows)
        return off


def rows_of(d: dict, i) -> dict:
    out = {"tokens": d["tokens"][i], "moves": d["moves"][i], "value": np.where(d["over"][i], np.nan, d["value"][i]).astype(np.float32), "best": np.where(d["over"][i], -1, d["line"][i][..., 0]).astype(np.int16)}
    return out | {"missed": cost_known(d["moves"][i], d["value"][i], d["over"][i])}


def learn(a, out):
    from make_practice import held_out
    from train_base import load
    d = load(a.practice)
    d.pop("ahead", None)
    away, rng = held_out(d["opening"]), np.random.default_rng(a.seed)
    train, test = np.flatnonzero(~away), np.random.default_rng(6).permutation(np.flatnonzero(away & np.isfinite(d["value"]).all(1)))[:a.n_test]
    C = Copies(a)
    batch = a.batch * C.m.n_dev
    say(f"{len(train):,} positions to learn from, {len(test):,} to look at; {C.m.n_dev} devices, {batch} positions a step")

    def look():
        got = []
        for s in range(0, len(test), batch):
            i = np.resize(test[s:s + batch], batch)
            got.append([np.asarray(x)[:len(test[s:s + batch])] for x in C.likeliest(C.p, C.m.fz, d["tokens"][i], d["moves"][i])])
        moves, lp, v, doubt = (np.concatenate(x) for x in zip(*got))
        best = np.where(d["over"][test], -1, d["line"][test][..., 0])
        there, among = best >= 0, (moves == best[:, :, None, None])
        for name, k in zip(("the network", *C.kinds), range(1 + len(C.kinds))):
            say(f"  {name:12s} Stockfish's move is the likeliest in {among[:, :, k, 0][there].mean():.1%}, among three in {among[:, :, k, :3].any(-1)[there].mean():.1%}, among six in {among[:, :, k].any(-1)[there].mean():.1%}")
        return {"at": test, "tokens": d["tokens"][test], "moves": d["moves"][test], "opening": d["opening"][test], "value": np.where(d["over"][test], np.nan, d["value"][test]), "best": best, "proposed": moves,
                "lp": lp.astype(np.float16), "v": v, "d": doubt, "kinds": np.array(("the network", *C.kinds))}
    look()
    begun, step, off = time.time(), 0, []
    while (done := max((time.time() - begun) / 60 / a.until, step / a.steps)) < 1:
        i = rng.choice(train, batch, replace=False)
        b = mirrored(rows_of(d, i), (d["tokens"][i][:, 64] == 0) & (rng.random(batch) < 0.5))
        off.append(C.learn(b, a.lr * min(1, (step + 1) / 50) * (1 - done)))
        step += 1
        if step % a.say_every == 0:
            say(f"{step} steps, {step * batch * BOARDS / (time.time() - begun):.0f} boards a second; off by", dict(zip(C.kinds, np.mean(C.jax.device_get(off[-a.say_every:]), 0).round(3).tolist())))
    say(f"{step} steps, {step * batch * BOARDS:,} boards")
    np.savez_compressed(out / "proposed.npz", **look())
    np.savez(out / "copies.npz", kinds=np.array(C.kinds), **{f"a{k}": np.asarray(x) for k, x in enumerate(C.p)})


# ------------------------------------------------------------------ what the moves are worth
def _worth(job):
    """The win chance of the side to move after each of the moves: (number of the position, board) -> {move: win chance}."""
    import make_practice
    k, tokens, path, wanted = job
    out, boards = {}, make_practice.boards_of(tokens, path)
    make_practice.ENGINE.say("ucinewgame")
    for b, ms in wanted.items():
        for m in ms if boards[b] is not None else ():
            mv = enc.index_to_move(int(m), boards[b].turn)
            if mv not in boards[b].legal_moves:                        # the picture allowed what the rules forbid
                continue
            c = boards[b].copy(stack=False)
            c.push(mv)
            out[b, int(m)] = (1.0 if c.is_checkmate() else 0.5) if not any(c.legal_moves) or c.is_insufficient_material() else 1 - make_practice.ask(c.fen(), make_practice.SETTINGS[0])[0]
    return k, out


def value(a, out):
    import make_practice
    with np.load(out / "proposed.npz") as z:
        x = {k: z[k] for k in z.files}
    n = len(x["at"])
    worth = np.full((n, BOARDS, len(x["kinds"]), 3), np.nan, np.float32)
    top, jobs = np.full((n, BOARDS), np.nan, np.float32), []
    for k in range(n):
        wanted = {b: sorted({int(m) for m in x["proposed"][k, b, :, :3].reshape(-1) if m >= 0} | {int(x["best"][k, b])}) for b in range(BOARDS) if x["best"][k, b] >= 0}
        jobs.append((k, x["tokens"][k], x["moves"][k], wanted))
    done, last = np.zeros(n, bool), time.time()

    def keep():
        np.savez_compressed(out / "worth.npz", worth=worth[done], top=top[done], at=x["at"][done], done=done, nodes=a.nodes)
        say(f"{done.sum():,} of {n:,} positions")
    with mp.get_context("spawn").Pool(a.workers, make_practice._start, (a.nodes, 16)) as pool:
        for k, got in pool.imap(_worth, jobs):
            for (b, m), w in got.items():
                worth[k, b][x["proposed"][k, b, :, :3] == m] = w
                top[k, b] = np.nanmax([top[k, b], w])
            done[k] = True
            if time.time() - last > 300:
                last = time.time()
                keep()
            if time.time() - T0 > 60 * a.until:
                break
        pool.terminate()
    keep()


def read(a, out):
    from try_thinking import interval
    with np.load(out / "proposed.npz") as z, np.load(out / "worth.npz") as y:
        done = y["done"]
        x, worth, top = {k: z[k][done] if len(z[k]) == len(done) else z[k] for k in z.files}, y["worth"], y["top"]
    group = np.unique(x["opening"], return_inverse=True)[1]
    kinds = x["kinds"].tolist()

    def lost(w):
        """100 x what is given away if only these moves are looked at (positions, boards)."""
        return 100 * (top - np.nanmax(np.where(np.isfinite(w), w, -1), -1))
    today = lost(worth[:, :, 0])
    first = x["proposed"][:, :, 0, :3]
    print(f"{len(top):,} positions, {np.isfinite(top).sum():,} boards; given away per 100 boards if only three moves are looked at, and less than the network does today")
    for part, (i, j) in {"all boards": (0, BOARDS), "the opponent's (replies)": (1, 5), "ours (answers)": (5, 8)}.items():
        print(f" {part}: the network {np.nanmean(today[:, i:j]):.4f}")

        def line(name, l):
            e = np.where(np.isfinite(today - l), today - l, 0)[:, i:j].sum(1) / max(np.isfinite(today[:, i:j]).sum() / len(today), 1e-9)
            print(f"   {name:34s} {np.nanmean(l[:, i:j]):.4f}   less by {interval(e, group)[0]:+.4f} [{interval(e, group)[1]:+.4f}, {interval(e, group)[2]:+.4f}]")
        for k, name in enumerate(kinds[1:], 1):
            line(name, lost(worth[:, :, k]))
            w = worth[:, :, k].copy()                                # its best one that is not among the network's first two, beside these two
            for r in range(3):
                w[:, :, r][(x["proposed"][:, :, k, r, None] == first[:, :, :2]).any(-1)] = np.nan
            new = np.isfinite(w)
            w[np.cumsum(new, -1) > 1] = np.nan
            line(f"the network's two and one of {name}", lost(np.concatenate([worth[:, :, 0, :2], w], -1)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["learn", "value", "read"])
    ap.add_argument("--judge", default=str(paths.RUNS / "school/school.npz"))
    ap.add_argument("--run", default="proposals")
    ap.add_argument("--base", default=str(paths.RUNS / "rl_long/last.keras"))
    ap.add_argument("--imagination", default=str(paths.RUNS / "imagine_gpu/winner"))
    ap.add_argument("--rules", default=str(paths.RUNS / "fair_rules/rules.npz"))
    ap.add_argument("--practice", default=str(paths.DATA / "practice"), help="where step 7's valued_*.npz are, any depth below")
    ap.add_argument("--precision", default="float32")
    ap.add_argument("--batch", type=int, default=64, help="positions a device learns from in a step, eleven boards each")
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--steps", type=int, default=100_000)
    ap.add_argument("--until", type=float, default=25, help="minutes")
    ap.add_argument("--n-test", type=int, default=4000)
    ap.add_argument("--say-every", type=int, default=200)
    ap.add_argument("--nodes", type=int, default=20_000)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    out = paths.RUNS / a.run
    out.mkdir(parents=True, exist_ok=True)
    {"learn": learn, "value": value, "read": read}[a.what](a, out)


if __name__ == "__main__":
    main()
