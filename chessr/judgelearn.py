"""A second judge for the dreams (docs/IMAGINATION.md, step 4).

JudgeLearner holds the frozen dream (DreamLearner) and a copy of its judge that learns Stockfish's win chances of the
boards the dream visits, seen as the dream sees them: the real board at the root, the imagination's picture after
1 to 3 half-moves. Only its win chances are used in play; the moves the dream follows stay the old judge's.

Its weights are a list of arrays in the order of DreamLearner.valuer_net.variables (save / DreamLearner(valuer=path)).
"""
from __future__ import annotations

import numpy as np

from . import encoding as enc
from .dreamlearn import N_TWICE, DreamLearner

DEPTH = 3                                          # half-moves a board can be after its root


def legal_ids(boards) -> np.ndarray:
    """(n, 218) vocabulary ids of the legal moves, -1 after them, as the arena hands them to players."""
    from .arena import MAX_LEGAL
    out = np.full((len(boards), MAX_LEGAL), -1, np.int16)
    for i, b in enumerate(boards):
        ids = enc.legal_move_indices(b)
        out[i, :len(ids)] = ids
    return out


def tokens_of(boards) -> np.ndarray:
    return np.stack([enc.encode_board(b, b.is_repetition(2)) for b in boards]).astype(np.uint8)


class JudgeLearner:
    def __init__(self, base, imagination, precision: str = "float32", lr: float = 3e-5, warmup: int = 300, decay: float = 0.01,
                 start=None):
        """start: weights to begin from (a path), or None for a copy of the old judge."""
        import jax
        import jax.numpy as jnp
        from jax.scipy.special import erf
        self._jax = jax
        self.m = m = DreamLearner(base, imagination, precision, valuer=start or "copy")
        self.vp = m.fz["valuer"]
        self.old = {k: v for k, v in m.fz.items() if k != "valuer"}            # the dream as it was
        self.opt = ([jnp.zeros_like(x, jnp.float32) for x in self.vp],) * 2 + (jnp.zeros((), jnp.int32),)
        bins = m.valuer_net.output["value"].shape[-1]
        centers = (jnp.arange(bins) + 0.5) / bins
        edges, sigma = jnp.linspace(0, 1, bins + 1), 0.75 / bins
        net = m.net

        def picture(fz, tokens, path):
            """The root, then up to DEPTH moves in the imagination (-1: no more)."""
            z = net(fz, "encode", tokens.astype(jnp.int32))
            for i in range(DEPTH):
                mv = path[:, i].astype(jnp.int32)
                z = jnp.where((mv >= 0)[:, None, None], net(fz, "step", [z, jnp.maximum(mv, 0)]), z)
            return jax.lax.stop_gradient(z)

        def logits(vp, z):
            return net({"valuer": vp}, "valuer", [z, jnp.zeros((z.shape[0], enc.N_MOVES), jnp.float32)])["value"].astype(jnp.float32)

        def loss_fn(vp, fz, b):
            v = logits(vp, picture(fz, b["tokens"], b["path"]))
            cdf = 0.5 * (1 + erf((edges - b["target"][:, None]) / (sigma * np.sqrt(2.0))))
            t = cdf[:, 1:] - cdf[:, :-1]
            ce = -(t / t.sum(-1, keepdims=True) * jax.nn.log_softmax(v, -1)).sum(-1)
            return ce.mean(), {"ce": ce.mean(), "error": jnp.abs((jax.nn.softmax(v, -1) * centers).sum(-1) - b["target"]).mean()}

        @jax.jit
        def train(vp, opt, fz, b):
            (_, log), g = jax.value_and_grad(loss_fn, has_aux=True)(vp, fz, b)
            g = [x.astype(jnp.float32) for x in g]
            norm = jnp.sqrt(sum(jnp.vdot(x, x) for x in g))
            ok = jnp.isfinite(norm)
            g = [x * jnp.minimum(1.0, 1.0 / (norm + 1e-9)) for x in g]
            mu, nu, t = opt
            t1 = t + 1
            mu1, nu1 = [0.9 * u + 0.1 * x for u, x in zip(mu, g)], [0.99 * u + 0.01 * x * x for u, x in zip(nu, g)]
            c1, c2, rate = 1 - 0.9 ** t1, 1 - 0.99 ** t1, lr * jnp.minimum(1.0, t1 / max(warmup, 1))
            new = [w - rate * (u / c1 / (jnp.sqrt(v / c2) + 1e-8) + (decay * w if w.ndim > 1 else 0)) for w, u, v in zip(vp, mu1, nu1)]
            keep = [jnp.where(ok, a, b) for a, b in zip(new, vp)]
            return keep, ([jnp.where(ok, a, b) for a, b in zip(mu1, mu)], [jnp.where(ok, a, b) for a, b in zip(nu1, nu)],
                          jnp.where(ok, t1, t)), {**log, "grad": norm}

        @jax.jit
        def judge(vp, tv, fz, tokens, path):
            """Win chance for the side to move there: (old judge, this one)."""
            z = picture(fz, tokens, path)
            old = m.judge_net.stateless_call(tv, [], [z, jnp.zeros((z.shape[0], enc.N_MOVES), jnp.float32)])[0]["value"]
            return m.wp(old.astype(jnp.float32)), m.wp(logits(vp, z))

        @jax.jit
        def grow(fz, tokens, legal):
            x = m.tree(m.tv, fz, tokens, legal, jnp.zeros((tokens.shape[0], N_TWICE, 2), jnp.uint32))
            return {k: x[k] for k in ("move", "replies", "best", "ok", "there", "over", "logp", "q", "value")}
        self._train, self._judge, self._grow = train, judge, grow

    def _put(self, x):
        return self._jax.device_put(x, self.m.spread)

    def fz(self, new: bool = True) -> dict:
        """The frozen parts of the dream, scoring with this judge (new) or the old one."""
        return {**self.old, "valuer": self.vp} if new else self.old

    def grow(self, tokens, legal, new: bool = False) -> dict:
        """The dream of every root: candidates (n, L), replies and the best move after each (n, L, R), the rule's
        outcome per candidate q, and so on. Rows must divide by the devices."""
        return self._jax.device_get(self._grow(self.fz(new), self._put(tokens), self._put(legal)))

    def update(self, b: dict) -> dict:
        """One batch: tokens (n, 68) of the root, path (n, DEPTH) moves from it, -1 after them, target (n,)."""
        self.vp, self.opt, log = self._train(self.vp, self.opt, self.old, {k: self._put(v) for k, v in b.items()})
        return log

    def judge(self, tokens, path):
        return self._jax.device_get(self._judge(self.vp, self.m.tv, self.old, self._put(tokens), self._put(path)))

    def weights(self):
        return [np.asarray(x, np.float32) for x in self._jax.device_get(self.vp)]

    def set_weights(self, w):
        self.vp = self._jax.device_put([np.asarray(x) for x in w], self.m.same)

    def save(self, path):
        np.savez(path, **{f"a{i}": x for i, x in enumerate(self.weights())})
