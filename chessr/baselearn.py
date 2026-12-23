"""The base practises on the moves that tempt it (docs/IMAGINATION.md, step 7).

Grower names, for a position ("root"), the moves its dream would try: enough of them for the eleven boards that
scripts/make_practice.py has Stockfish value. BaseLearner teaches the whole network on these boards, as the dream pictures them,
all but its first blocks: the imagination works in the state behind those, so they stay as they are. Four lessons:
    value    who is winning, on every board
    between  how the boards of one group compare: 4 candidates, 3 replies to one of them, 3 answers of ours to one of these
    policy   Stockfish's move, on every board
    jump     (if switched on) where Stockfish's best play leads: from the network's last state a small part has to say how the inner state
             (as the frozen first blocks see a board) and the board itself will have changed 2, 4 and 8 half-moves later, without being
             told the moves. Only a lesson: play does not use it.
"""
from __future__ import annotations

import numpy as np

from . import encoding as enc
from .dreamlearn import DreamLearner

BOARDS, LINE, AHEAD = 11, 8, (2, 4, 8)                         # boards of a root, half-moves kept of a line, how far the jump looks
GROUPS = ((1, 5), (5, 8), (8, 11))                             # boards that compete with each other
STATE, BOARD = 50.0, 15.0                                      # the jump's two parts, so that both pull about equally (see BaseLearner)
FLIP = np.r_[np.arange(64) ^ 7, 64:68]                         # left and right swapped
FLIP_MOVE = np.array([enc.MOVE_TO_INDEX[m[0] ^ 7, m[1] ^ 7, m[2]] for m in enc.MOVES] + [-1], np.int32)       # -1 stays -1


class Grower:
    """tokens (n, 68), lots (n, 2) in [0, 1) -> moves (n, 12): 4 candidates, 3 replies to one of them, 3 answers of ours to one
    of these, which candidate, which reply. -1: no such move. Everything in the imagination's pictures, as in play."""

    def __init__(self, base, imagination, rules=None, precision: str = "float32"):
        import jax
        import jax.numpy as jnp
        self._jax = jax
        self.m = m = DreamLearner(base, imagination, precision, rules=rules)

        def likes(tv, fz, z, k):
            """The k moves the judge likes best here (-1 where fewer are allowed), and how many there are."""
            legal = m.net(fz, "read", z)["legal"] + (m.net(fz, "rules", z)["legal"] if "rules" in fz else 0) > 0
            r = m.judge_net.stateless_call(tv, [], [z, legal.astype(jnp.float32)])[0]["policy"]
            top, moves = jax.lax.top_k(jnp.where(legal, r, -jnp.inf), k)
            ok = jnp.isfinite(top)
            return jnp.where(ok, moves, -1), ok.sum(-1)

        def grow(tv, fz, tokens, lots):
            row, out, lot, played = jnp.arange(tokens.shape[0]), [], [], None
            z = m.net(fz, "encode", tokens.astype(jnp.int32))
            for i, k in enumerate((4, 3, 3)):
                moves, n = likes(tv, fz, z, k)
                out.append(moves if i == 0 else jnp.where((played >= 0)[:, None], moves, -1))
                if i < 2:
                    which = jnp.minimum((lots[:, i] * n).astype(jnp.int32), jnp.maximum(n - 1, 0))
                    played = out[-1][row, which]
                    lot.append(which)
                    z = m.net(fz, "step", [z, jnp.maximum(played, 0)])
            return jnp.concatenate([*out, jnp.stack(lot, 1)], 1).astype(jnp.int16)
        self._grow = m.split(grow, 2)

    def __call__(self, tokens, lots):
        return np.asarray(self._jax.device_get(self._grow(self.m.tv, self.m.fz, tokens, lots)))


class BaseLearner:
    """A batch is a dict of rows, one per root, as scripts/make_practice.py wrote them: tokens (n, 68), moves (n, 12), value (n, 11),
    over (n, 11), line (n, 11, 8), ahead (n, 11, 3, 68); and flip (n,): show this root and everything after it with left and right
    swapped (only where nobody may castle). Several devices share every step; n must divide by their number."""

    def __init__(self, base, imagination, rules=None, precision: str = "float32", between: float = 60.0, policy: float = 1.0, jump: float = 0.0,
                 decay: float = 0.01, head_rate: float = 10.0, seed: int = 0):
        """between, policy, jump: how much these lessons count beside the value. Chosen by how hard each one pulls at the network: length of
        its gradient over 192 positions, for today's base and with the jump's own part already taught: value 1.22, policy 1.71, between
        0.0064, the jump's state 0.0062 and board 0.025. With 60 the differences pull a third as hard as the value; with jump = 1 state
        and board pull 0.3 and 0.4, together a quarter as hard as value and policy.
        head_rate: the jump's own part starts from nothing and learns this many times faster."""
        import jax
        import jax.numpy as jnp
        from jax.scipy.special import erf
        self._jax, self.jump = jax, jump
        self.m = m = DreamLearner(base, imagination, precision, rules=rules)
        d, bins, rng = m.judge_net.input[0].shape[-1], m.judge_net.output["value"].shape[-1], np.random.default_rng(seed)
        hidden, n_ahead = 2 * d, len(AHEAD)
        head = [np.ones(d), np.zeros(d), rng.normal(0, d ** -0.5, (d, hidden)), np.zeros(hidden), np.zeros((hidden, n_ahead * d)), np.zeros(n_ahead * d),
                np.zeros((hidden, n_ahead * 13)), np.zeros(n_ahead * 13), np.full(n_ahead, 4.0)] if jump else []
        self.p = (m.tv, jax.device_put([np.asarray(x, np.float32) for x in head], m.same))
        half = precision == "mixed_float16"
        zeros = jax.device_put(jax.tree.map(lambda x: np.zeros(x.shape, np.float32), self.p), m.same)
        self.opt = jax.device_put((zeros, zeros, np.zeros((), np.int32), np.float32(2.0 ** 13 if half else 1.0), np.zeros((), np.int32)), m.same)
        edges, sigma, net = jnp.linspace(0, 1, bins + 1), 0.75 / bins, m.net

        def flipped(b):
            """Left and right swapped where b["flip"] says so."""
            def board(t):
                x = t[..., FLIP]
                x = x.at[..., 65].set(jnp.where(x[..., 65] > 0, 9 - x[..., 65], 0))
                return jnp.where(b["flip"].reshape(-1, *[1] * (t.ndim - 1)), x, t)

            def moves(v):
                return jnp.where(b["flip"].reshape(-1, *[1] * (v.ndim - 1)), jnp.asarray(FLIP_MOVE)[v.astype(jnp.int32)], v)
            return {**b, "tokens": board(b["tokens"]), "ahead": board(b["ahead"]), "line": moves(b["line"]),
                    "moves": jnp.concatenate([moves(b["moves"][:, :10]), b["moves"][:, 10:]], 1)}

        def pictures(fz, b):
            """The eleven boards of every root as the dream pictures them (n 11, 68, d), the moves that seem allowed there, and what stands on
            every square."""
            n, mv = b["tokens"].shape[0], jnp.maximum(b["moves"].astype(jnp.int32), 0)
            row = jnp.arange(n)

            def after(z, v):
                z = net(fz, "step", [jnp.repeat(z, v.shape[1], 0), v.reshape(-1)])
                return z.reshape(n, v.shape[1], *z.shape[1:])
            z0 = net(fz, "encode", b["tokens"].astype(jnp.int32))
            z1 = after(z0, mv[:, :4])
            z2 = after(z1[row, mv[:, 10]], mv[:, 4:7])
            z3 = after(z2[row, mv[:, 11]], mv[:, 7:10])
            z = jnp.concatenate([z0[:, None], z1, z2, z3], 1).reshape(-1, *z0.shape[1:])
            look = net(fz, "read", z)
            return z, look["legal"] + (net(fz, "rules", z)["legal"] if "rules" in fz else 0) > 0, look["board"].argmax(-1)

        def leap(q, feat, z, now):
            """2, 4 and 8 half-moves on: the inner states (n, 3, 68, d) and what stands on every square (n, 3, 64, 13). Both start from the
            board as it is (z, now); the network's last state only has to say what will change."""
            f = feat.astype(jnp.float32)
            mean = f.mean(-1, keepdims=True)
            f = (f - mean) / jnp.sqrt(((f - mean) ** 2).mean(-1, keepdims=True) + 1e-5) * q[0] + q[1]
            h = jax.nn.gelu(f @ q[2] + q[3])
            x, s = h @ q[4] + q[5], h[:, :64] @ q[6] + q[7]
            return (z.astype(jnp.float32)[:, None] + jnp.moveaxis(x.reshape(*x.shape[:-1], n_ahead, d), 2, 1),
                    q[8][:, None, None] * jax.nn.one_hot(now, 13)[:, None] + jnp.moveaxis(s.reshape(*s.shape[:-1], n_ahead, 13), 2, 1))

        def seen(p, fz, b):
            """The network on every board, and what the lessons compare it with."""
            b = flipped(b)
            z, legal, now = jax.lax.stop_gradient(pictures(fz, b))
            out = m.judge_net.stateless_call(p[0], [], [z, legal.astype(jnp.float32)])[0]
            t = b["value"].reshape(-1)
            ok = jnp.isfinite(t) & ~b["over"].reshape(-1)
            best = b["line"][..., 0].reshape(-1).astype(jnp.int32)
            known = ok & (best >= 0) & jnp.take_along_axis(legal, jnp.maximum(best, 0)[:, None], 1)[:, 0]
            return b, z, now, out, jnp.where(ok, t, 0.5), ok, jnp.maximum(best, 0), known

        def ahead(p, fz, b, z, now, feat, ok):
            """The jump's guesses (states, squares), the true states, the true boards, and which of them there are (a line can be shorter)."""
            later = b["ahead"].reshape(-1, 68)
            there = later.any(-1).reshape(-1, n_ahead) & ok[:, None]
            true = jax.lax.stop_gradient(net(fz, "encode", later.astype(jnp.int32))).astype(jnp.float32).reshape(-1, n_ahead, 68, d)
            return *leap(p[1], feat, z, now), true, later.reshape(-1, n_ahead, 68), there

        def lessons(p, fz, b):
            """This device's roots; every mean runs over the boards of all devices."""
            def total(x):
                return jax.lax.psum(x, "b") if m.n_dev > 1 else x

            def mean(x, w):
                return total(jnp.where(w, x, 0.0).sum()) / jnp.maximum(total(w.sum().astype(jnp.float32)), 1)
            b, z, now, out, t, ok, best, known = seen(p, fz, b)
            v = out["value"].astype(jnp.float32)
            cdf = 0.5 * (1 + erf((edges - t[:, None]) / (sigma * np.sqrt(2.0))))
            y = cdf[:, 1:] - cdf[:, :-1]
            ce = -(y / y.sum(-1, keepdims=True) * jax.nn.log_softmax(v, -1)).sum(-1)
            e, w, sq, many = (m.wp(v) - t).reshape(-1, BOARDS), ok.reshape(-1, BOARDS), [], []
            for i, j in GROUPS:                                                                 # without what the boards of a group share
                n = w[:, i:j].sum(1, keepdims=True)
                sq.append((e[:, i:j] - jnp.where(w[:, i:j], e[:, i:j], 0).sum(1, keepdims=True) / jnp.maximum(n, 1)) ** 2)
                many.append(w[:, i:j] & (n > 1))
            lp = jax.nn.log_softmax(out["policy"].astype(jnp.float32), -1)
            x = {"value": mean(ce, ok), "between": mean(jnp.concatenate(sq, 1), jnp.concatenate(many, 1)),
                 "policy": mean(-jnp.take_along_axis(lp, best[:, None], 1)[:, 0], known), "error": jnp.sqrt(mean(e ** 2, w))}
            if jump:
                guess, squares, true, later, there = ahead(p, fz, b, z, now, out["feat"], ok)
                n = jnp.maximum(total(there.sum().astype(jnp.float32)) * 68, 1)
                s1, s2 = (total((x * there[..., None, None]).sum((0, 1, 2))) / n for x in (true, true ** 2))
                spread = (s2 - s1 ** 2).mean() + 1e-6                                           # the true states' own
                ce = -jnp.take_along_axis(jax.nn.log_softmax(squares, -1), later[..., :64, None].astype(jnp.int32), -1)[..., 0].mean(-1)
                x["state"], x["board"] = mean(((guess - true) ** 2).mean((-1, -2)), there) / spread, mean(ce, there)
            return x

        def loss_fn(p, fz, b):
            x = m.mapped(lessons, 2, 1, whole=True)(p, fz, b) if m.n_dev > 1 else lessons(p, fz, b)
            total = x["value"] + between * x["between"] + policy * x["policy"]
            return total + (jump * (STATE * x["state"] + BOARD * x["board"]) if jump else 0.0), x

        def train(p, opt, fz, b, rate):
            mu, nu, t, scale, good = opt

            def scaled(p):
                x, log = loss_fn(p, fz, b)
                return x * scale, log
            (_, log), g = jax.value_and_grad(scaled, has_aux=True)(p)
            g = jax.tree.map(lambda x: x.astype(jnp.float32) / scale, g)
            norm, own = (jnp.sqrt(sum((jnp.vdot(x, x) for x in part), jnp.zeros(()))) for part in g)       # the network, the jump's own part
            ok, t1 = jnp.isfinite(norm + own), t + 1
            g = tuple([x * jnp.minimum(1.0, 1.0 / (n + 1e-9)) for x in part] for part, n in zip(g, (norm, own)))
            mu1 = jax.tree.map(lambda u, x: 0.9 * u + 0.1 * x, mu, g)
            nu1 = jax.tree.map(lambda u, x: 0.99 * u + 0.01 * x * x, nu, g)
            c1, c2 = 1 - 0.9 ** t1, 1 - 0.99 ** t1

            def move(w, u, v, r):
                return w - r * (u / c1 / (jnp.sqrt(v / c2) + 1e-8) + (decay * w if w.ndim > 1 else 0))
            new = tuple([move(w, u, v, rate * k) for w, u, v in zip(*x)] for k, *x in zip((1.0, head_rate), p, mu1, nu1))

            def keep(a, b):
                return jax.tree.map(lambda x, y: jnp.where(ok, x, y), a, b)
            good = jnp.where(ok, good + 1, 0)
            if half:                                                    # small gradients vanish in half precision: the loss is scaled up
                scale = jnp.where(ok, jnp.where(good >= 500, jnp.minimum(scale * 2, 2.0 ** 24), scale), jnp.maximum(scale / 2, 1.0))
            return keep(new, p), (keep(mu1, mu), keep(nu1, nu), jnp.where(ok, t1, t), scale, jnp.where(good >= 500, 0, good)), {**log, "grad": norm}

        def grade(p, fz, b):
            """For every board of every root: win chance of the side to move, how many allowed moves are liked better than Stockfish's (-1: not
            known); with the jump, per board and distance: error of the state, squares it gets wrong, squares wrong as the dream would read the
            guessed state, and error and squares if one says that nothing changes."""
            n = b["tokens"].shape[0]
            b, z, now, out, t, ok, best, known = seen(p, fz, b)
            pol = out["policy"].astype(jnp.float32)
            rank = jnp.where(known, (pol > jnp.take_along_axis(pol, best[:, None], 1)).sum(-1), -1)
            res = {"win": m.wp(out["value"].astype(jnp.float32)).reshape(n, BOARDS), "rank": rank.reshape(n, BOARDS)}
            if jump:
                guess, squares, true, later, there = ahead(p, fz, b, z, now, out["feat"], ok)
                spread, wrong = jnp.var(true, axis=(0, 1, 2)).mean(), lambda x: (x != later[..., :64]).sum(-1)
                look = net(fz, "read", guess.reshape(-1, 68, d))["board"].argmax(-1).reshape(-1, n_ahead, 64)
                still = ((z.astype(jnp.float32)[:, None] - true) ** 2).mean((-1, -2)) / spread
                for k, x in (("state", ((guess - true) ** 2).mean((-1, -2)) / spread), ("off", wrong(squares.argmax(-1))), ("read", wrong(look)),
                             ("still", still), ("moved", wrong(now[:, None]))):
                    res[k] = jnp.where(there, x, -1).reshape(n, BOARDS, n_ahead).astype(jnp.float32)
            return res
        self._train, self._grade, self._seen, self._lessons = jax.jit(train), m.split(grade, 2), seen, lessons

    def update(self, b: dict, rate: float) -> dict:
        """One step. The numbers of the lessons come back as they are on the device: reading them waits for the step to end."""
        if self.m.n_dev > 1:
            b = self._jax.device_put(b, self.m.spread)
        self.p, self.opt, log = self._train(self.p, self.opt, self.m.fz, b, np.float32(rate))
        return log

    def grade(self, b: dict, weights=None) -> dict:
        """weights: another judge of the same shape instead of this one (a list of arrays)."""
        p = self.p if weights is None else ([self._jax.numpy.asarray(x) for x in weights], self.p[1])
        return self._jax.device_get(self._grade(p, self.m.fz, b))

    def apart(self) -> float:
        """The largest difference between the devices' copies of the weights. Has to be 0, or rounding."""
        return max((float(np.abs(np.asarray(c.data) - np.asarray(w.addressable_shards[0].data)).max()) for w in self._jax.tree.leaves(self.p)
                    for c in w.addressable_shards[1:]), default=0.0)

    def make_equal(self):
        """If anything ever makes the copies differ, then not for long."""
        if self.m.n_dev > 1:
            self.p, self.opt = self._jax.device_put(self._jax.device_get((self.p, self.opt)), self.m.same)

    def save(self, folder, name: str):
        """<name>.keras: the whole model as any other checkpoint; <name>.npz: its judge, for DreamLearner(valuer=...); <name>_jump.npz."""
        self.m.tv = self.p[0]
        self.m.save(folder / f"{name}.keras")
        np.savez(folder / f"{name}.npz", **{f"a{i}": np.asarray(x, np.float32) for i, x in enumerate(self._jax.device_get(self.p[0]))})
        if self.jump:
            np.savez(folder / f"{name}_jump.npz", **{f"a{i}": np.asarray(x, np.float32) for i, x in enumerate(self._jax.device_get(self.p[1]))})
