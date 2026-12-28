"""The school: the network learns to judge from about a billion boards (docs/IMAGINATION.md, step 8).

Everything but the first two blocks learns, as in step 7, and every board is seen as the dream pictures it: the position goes through the frozen
blocks, the moves are played by the imagination. What is new: the blocks know how two squares lie to each other (model.RelatedBlock, all zero at the
start), and there are three kinds of rows in every step (chessr/schooldata.py):
    singles    s_tokens (n, 68), s_move (n,), s_value (n,), s_flip (n,)
    families   f_tokens (n, 68), f_legal (n, 235), f_moves (n, 5), f_value (n, 6), f_flip (n,)
    practice   p_tokens (n, 68), p_moves (n, 12), p_value (n, 11), p_over (n, 11), p_best (n, 11), p_flip (n,)
flip: show this row with left and right swapped (only where nobody may castle).
Lessons: value (who is winning, on every board), between (how the boards after the moves of one position compare: families and practice), policy
(Stockfish's move: in the positions of the families, on all boards of the practice).
"""
from __future__ import annotations

import numpy as np

from . import encoding as enc
from .baselearn import BOARDS, FLIP, FLIP_MOVE, GROUPS
from .dreamlearn import DreamLearner
from .imagine import judge_arrays, save_judge
from .schooldata import KIDS


def first_copy(mapped):
    """A program that gives all devices the first one's copy of a state. mapped: DreamLearner.mapped."""
    import jax
    import jax.numpy as jnp

    def agree(state):
        first = jax.lax.axis_index("b") == 0
        return jax.tree.map(lambda x: jax.lax.psum(jnp.where(first, x, jnp.zeros_like(x)), "b"), state)
    return jax.jit(mapped(agree, 1, 0, whole=True))


class SchoolLearner:
    def __init__(self, base, imagination, start, rules, precision: str = "float32", related: bool = True, between: float = 60.0, policy: float = 1.0,
                 decay: float = 0.01, wide: bool = False):
        """start: the judge it begins as (step 7's). between, policy: how much these lessons count beside the value, as in chessr/baselearn.py.
        wide: it is twice as wide (step 9). It begins by saying what `start` says, with a new half drawn by lot, unless `start` is as wide already."""
        import jax
        import jax.numpy as jnp
        from jax.scipy.special import erf
        from jax.sharding import NamedSharding, PartitionSpec
        self._jax = jax
        self.m = m = DreamLearner(base, imagination, precision, rules=rules, related_judge=related, wide_judge=wide)
        m.tv = m.ov = None                                              # it does not learn from dreams here: this would only take up memory
        self.p = jax.device_put(judge_arrays(m.judge_net, start, 9), m.same)
        half, bins, net = precision == "mixed_float16", m.judge_net.output["value"].shape[-1], m.net
        zeros = jax.device_put([np.zeros(x.shape, np.float32) for x in self.p], m.same)
        self.opt = jax.device_put((zeros, zeros, np.zeros((), np.int32), np.float32(2.0 ** 13 if half else 1.0), np.zeros((), np.int32)), m.same)
        edges, sigma, mirror = jnp.linspace(0, 1, bins + 1), 0.75 / bins, jnp.asarray(FLIP_MOVE)

        def board(t, flip):
            """Left and right swapped where `flip` says so."""
            x = t[:, FLIP]
            x = x.at[:, 65].set(jnp.where(x[:, 65] > 0, 9 - x[:, 65], 0))
            return jnp.where(flip[:, None], x, t)

        def moves(v, flip):
            v = v.astype(jnp.int32)
            return jnp.where(flip.reshape(-1, *[1] * (v.ndim - 1)), mirror[v], v)                         # -1 stays -1

        def allowed(bits, flip):
            """np.unpackbits; jnp's own cannot do it with no rows at all."""
            x = (bits[:, :, None] >> jnp.arange(7, -1, -1, dtype=jnp.uint8) & 1).reshape(bits.shape[0], 8 * bits.shape[1])[:, :enc.N_MOVES]
            return jnp.where(flip[:, None], x[:, FLIP_MOVE[:-1]], x)

        def judged(p, z, legal):
            return m.judge_net.stateless_call(p, [], [z, legal.astype(jnp.float32)])[0]

        def seems_allowed(fz, z):
            return net(fz, "read", z)["legal"] + net(fz, "rules", z)["legal"] > 0

        def practice(fz, z0, z1, mv):
            """The eleven boards of every root, from the root's state and the states after its four candidates."""
            n = z0.shape[0]
            row = jnp.arange(n)

            def after(z, v):
                return net(fz, "step", [jnp.repeat(z, v.shape[1], 0), v.reshape(-1)]).reshape(n, v.shape[1], *z.shape[1:])
            z2 = after(z1[row, mv[:, 10]], mv[:, 4:7])
            z3 = after(z2[row, mv[:, 11]], mv[:, 7:10])
            return jnp.concatenate([z0[:, None], z1, z2, z3], 1).reshape(-1, *z0.shape[1:])

        def pictures(fz, b):
            """Every board of a step: the state the network reads, the allowed moves (where a move is asked for), value, is there a value, and the best move
            of the boards where one is asked for with the numbers of these boards."""
            ns, nf, k = (b[c].shape[0] for c in ("s_tokens", "f_tokens", "p_tokens"))
            fm, pm = moves(b["f_moves"], b["f_flip"]), moves(b["p_moves"][:, :10], b["p_flip"])
            pm = jnp.concatenate([jnp.maximum(pm, 0), b["p_moves"][:, 10:].astype(jnp.int32)], 1)
            z0 = net(fz, "encode", jnp.concatenate([board(b[c + "_tokens"], b[c + "_flip"]) for c in "sfp"]).astype(jnp.int32))
            zs, zf, zp = z0[:ns], z0[ns:ns + nf], z0[ns + nf:]
            z1 = net(fz, "step", [jnp.concatenate([zs, jnp.repeat(zf, KIDS, 0), jnp.repeat(zp, 4, 0)]),
                                  jnp.concatenate([moves(b["s_move"], b["s_flip"]), jnp.maximum(fm, 0).reshape(-1), pm[:, :4].reshape(-1)])])
            kids, rest = z1[ns:ns + nf * KIDS].reshape(nf, KIDS, *z0.shape[1:]), z1[ns + nf * KIDS:].reshape(k, 4, *z0.shape[1:])
            family = jnp.concatenate([zf[:, None], kids], 1).reshape(-1, *z0.shape[1:])
            zp = practice(fz, zp, rest, pm)
            first, last = ns + jnp.arange(nf) * (1 + KIDS), ns + nf * (1 + KIDS) + jnp.arange(k * BOARDS)
            may = jnp.concatenate([allowed(b["f_legal"], b["f_flip"]) > 0, seems_allowed(fz, zp)])
            where = jnp.concatenate([first, last])
            legal = jnp.zeros((ns + nf * (1 + KIDS) + k * BOARDS, enc.N_MOVES), jnp.float32).at[where].set(may.astype(jnp.float32))
            t = jnp.concatenate([b["s_value"], b["f_value"].reshape(-1), b["p_value"].reshape(-1)])
            ok = jnp.isfinite(t) & ~jnp.concatenate([jnp.zeros(ns + nf * (1 + KIDS), bool), b["p_over"].reshape(-1)])
            best = jnp.concatenate([fm[:, 0], moves(b["p_best"], b["p_flip"]).reshape(-1)])
            known = (best >= 0) & ok[where] & jnp.take_along_axis(may, jnp.maximum(best, 0)[:, None], 1)[:, 0]
            return jnp.concatenate([z1[:ns], family, zp]), legal, jnp.where(ok, t, 0.5), ok, where, jnp.maximum(best, 0), known

        def lessons(p, fz, b):
            """This device's rows; every mean runs over the boards of all devices."""
            def total(x):
                return jax.lax.psum(x, "b") if m.n_dev > 1 else x

            def mean(x, w):
                return total(jnp.where(w, x, 0.0).sum()) / jnp.maximum(total(w.sum().astype(jnp.float32)), 1)
            z, legal, t, ok, where, best, known = jax.lax.stop_gradient(pictures(fz, b))
            ns, nf = b["s_tokens"].shape[0], b["f_tokens"].shape[0]
            out = judged(p, z, legal)
            v = out["value"].astype(jnp.float32)
            cdf = 0.5 * (1 + erf((edges - t[:, None]) / (sigma * np.sqrt(2.0))))
            y = cdf[:, 1:] - cdf[:, :-1]
            ce = -(y / y.sum(-1, keepdims=True) * jax.nn.log_softmax(v, -1)).sum(-1)
            e, cut = m.wp(v) - t, ns + nf * (1 + KIDS)

            def apart(e, w):
                """Errors without what the boards of a group share, and which of them there are."""
                n = w.sum(1, keepdims=True)
                return (e - jnp.where(w, e, 0).sum(1, keepdims=True) / jnp.maximum(n, 1)).reshape(-1) ** 2, (w & (n > 1)).reshape(-1)
            ef, wf, ep, wp = e[ns:cut].reshape(nf, 1 + KIDS), ok[ns:cut].reshape(nf, 1 + KIDS), e[cut:].reshape(-1, BOARDS), ok[cut:].reshape(-1, BOARDS)
            fam = apart(ef[:, 1:], wf[:, 1:])
            pra = [jnp.concatenate(x) for x in zip(*(apart(ep[:, i:j], wp[:, i:j]) for i, j in GROUPS))]
            lp = -jnp.take_along_axis(jax.nn.log_softmax(out["policy"].astype(jnp.float32)[where], -1), best[:, None], 1)[:, 0]
            x = {"value": mean(ce, ok), "between": mean(jnp.concatenate([fam[0], pra[0]]), jnp.concatenate([fam[1], pra[1]])), "policy": mean(lp, known)}
            look = {f"error {n}": jnp.sqrt(mean(e[i:j] ** 2, ok[i:j])) for n, i, j in (("singles", 0, ns), ("families", ns, cut), ("practice", cut, len(e)))}
            look |= {"between families": jnp.sqrt(mean(*fam)), "between practice": jnp.sqrt(mean(*pra)), "policy practice": mean(lp[nf:], known[nf:])}
            return x | jax.lax.stop_gradient(look)

        def loss_fn(p, fz, b):
            x = m.mapped(lessons, 2, 1, whole=True)(p, fz, b) if m.n_dev > 1 else lessons(p, fz, b)
            return x["value"] + between * x["between"] + policy * x["policy"], x

        def train(p, opt, fz, b, rate):
            mu, nu, t, scale, good = opt

            def scaled(p):
                x, log = loss_fn(p, fz, b)
                return x * scale, log
            (_, log), g = jax.value_and_grad(scaled, has_aux=True)(p)
            g = [x.astype(jnp.float32) / scale for x in g]
            norm = jnp.sqrt(sum(jnp.vdot(x, x) for x in g))
            ok, t1 = jnp.isfinite(norm), t + 1
            g = [x * jnp.minimum(1.0, 1.0 / (norm + 1e-9)) for x in g]
            mu1, nu1 = [0.9 * u + 0.1 * x for u, x in zip(mu, g)], [0.99 * u + 0.01 * x * x for u, x in zip(nu, g)]
            c1, c2 = 1 - 0.9 ** t1, 1 - 0.99 ** t1
            new = [w - rate * (u / c1 / (jnp.sqrt(v / c2) + 1e-8) + (decay * w if w.ndim > 1 else 0)) for w, u, v in zip(p, mu1, nu1)]

            def keep(a, b):
                return [jnp.where(ok, x, y) for x, y in zip(a, b)]
            good = jnp.where(ok, good + 1, 0)
            if half:                                                    # small gradients vanish in half precision: the loss is scaled up
                scale = jnp.where(ok, jnp.where(good >= 500, jnp.minimum(scale * 2, 2.0 ** 24), scale), jnp.maximum(scale / 2, 1.0))
            return keep(new, p), (keep(mu1, mu), keep(nu1, nu), jnp.where(ok, t1, t), scale, jnp.where(good >= 500, 0, good)), {**log, "grad": norm}

        def several(p, opt, fz, b, rates):
            """A step for every rate; b: (steps, rows, ...). One call for all of them: handing over every single step keeps the devices waiting."""
            def one(state, x):
                p, opt, log = train(*state, fz, *x)
                return (p, opt), log
            (p, opt), log = jax.lax.scan(one, (p, opt), (b, rates))
            return p, opt, log

        def grade(p, fz, tokens, mv, best):
            """Held-out practice: win chance of the side to move on each of the eleven boards, how many allowed moves are liked better than the best one
            (-1: not known). As BaseLearner.grade."""
            n, mv = tokens.shape[0], jnp.maximum(mv.astype(jnp.int32), 0)
            z0 = net(fz, "encode", tokens.astype(jnp.int32))
            z1 = net(fz, "step", [jnp.repeat(z0, 4, 0), mv[:, :4].reshape(-1)]).reshape(n, 4, *z0.shape[1:])
            z = practice(fz, z0, z1, mv)
            may = seems_allowed(fz, z)
            out, best = judged(p, z, may), best.reshape(-1).astype(jnp.int32)
            pol, at = out["policy"].astype(jnp.float32), jnp.maximum(best, 0)[:, None]
            known = (best >= 0) & jnp.take_along_axis(may, at, 1)[:, 0]
            rank = jnp.where(known, (pol > jnp.take_along_axis(pol, at, 1)).sum(-1), -1)
            return m.wp(out["value"].astype(jnp.float32)).reshape(n, BOARDS), rank.reshape(n, BOARDS)

        def name(p, fz, tokens, bits, lots):
            """The moves that tempt the network, as chessr/baselearn.py's Grower: (n, 12), here with the true list of allowed moves in the position itself; and
            how good it thinks the position is."""
            n, out, lot, played, chance = tokens.shape[0], [], [], None, None
            row, z = jnp.arange(n), net(fz, "encode", tokens.astype(jnp.int32))
            for i, k in enumerate((4, 3, 3)):
                may = seems_allowed(fz, z) if i else jnp.unpackbits(bits, axis=1)[:, :enc.N_MOVES] > 0
                said = judged(p, z, may)
                chance = m.wp(said["value"].astype(jnp.float32)) if i == 0 else chance
                top, best = jax.lax.top_k(jnp.where(may, said["policy"].astype(jnp.float32), -jnp.inf), k)
                there = jnp.isfinite(top)
                best = jnp.where(there, best, -1)
                out.append(best if i == 0 else jnp.where((played >= 0)[:, None], best, -1))
                if i < 2:
                    some = there.sum(-1)
                    which = jnp.minimum((lots[:, i] * some).astype(jnp.int32), jnp.maximum(some - 1, 0))
                    played = out[-1][row, which]
                    lot.append(which)
                    z = net(fz, "step", [z, jnp.maximum(played, 0)])
            return jnp.concatenate([*out, jnp.stack(lot, 1)], 1).astype(jnp.int16), chance
        self._agree, self.updates = first_copy(m.mapped) if m.n_dev > 1 else None, 0
        self._train, self._several, self._pictures = jax.jit(train), jax.jit(several), pictures
        self.spread_steps = NamedSharding(m.mesh, PartitionSpec(None, "b"))
        self._programs = {"grade": (grade, 3), "name": (name, 3)}
        self._ready = {}

    # ------------------------------------------------------------------ learning
    def spread(self, b: dict, steps: int = 0) -> dict:
        """A batch on the devices, every one its share of the rows. steps: the rows of so many steps, dealt out one by one."""
        if steps:
            return self._jax.device_put({k: v.reshape(-1, steps, *v.shape[1:]).swapaxes(0, 1) for k, v in b.items()}, self.spread_steps)
        return self._jax.device_put(b, self.m.spread)

    def update(self, b: dict, rate) -> dict:
        """One step, or as many as there are rates (`spread` with steps). The numbers of the lessons come back as they are on the device: reading them waits
        for the step to end."""
        if self._agree and self.updates % 100 == 0:                     # graphics cards add up the relations' gradients in any order: the rounding differs, and it would add up
            self.p, self.opt = self._agree((self.p, self.opt))
        self.updates += 1
        self.p, self.opt, log = (self._several if np.ndim(rate) else self._train)(self.p, self.opt, self.m.fz, b, np.float32(rate))
        return log

    # ------------------------------------------------------------------ looking
    def prepare(self, what: str, *rows):
        """Compiles "grade" or "name" for rows like these; may be done in another thread while the network learns (nothing runs on the devices)."""
        f, n = self._programs[what]
        jax, m = self._jax, self.m
        made = jax.jit(m.mapped(f, 2, n) if m.n_dev > 1 else f).lower(self.p, m.fz, *jax.device_put(rows, m.spread)).compile()
        self._ready[what] = made

    def look(self, what: str, rows, size: int) -> list:
        """"grade": (tokens, moves, best) or "name": (tokens, legal, lots), any number of rows, `size` at a time (the size it was prepared for)."""
        n, parts = len(rows[0]), []
        for i in range(0, n, size):
            x = [r[i:i + size] for r in rows]
            x = [np.concatenate([r, np.repeat(r[:1], size - len(r), 0)]) if len(r) < size else r for r in x]
            parts.append(self._ready[what](self.p, self.m.fz, *self._jax.device_put(tuple(x), self.m.spread)))
        return [np.concatenate(x)[:n] for x in zip(*self._jax.device_get(parts))]

    # ------------------------------------------------------------------ keeping
    def apart(self) -> float:
        """The largest difference between the devices' copies of the weights. Has to be 0, or what a hundred steps make of rounding."""
        return max((float(np.abs(np.asarray(c.data) - np.asarray(w.addressable_shards[0].data)).max()) for w in self.p for c in w.addressable_shards[1:]), default=0.0)

    def save(self, path):
        save_judge(self.m.judge_net, self._jax.device_get(self.p), path)
