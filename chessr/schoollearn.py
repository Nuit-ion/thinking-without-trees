"""The school: the network learns to judge from about a billion boards (docs/IMAGINATION.md, step 8).

Everything but the first two blocks learns, as in step 7, and every board is seen as the dream pictures it: the position goes through the frozen
blocks, the moves are played by the imagination. What is new: the blocks know how two squares lie to each other (model.RelatedBlock, all zero at the
start), and there are three kinds of rows in every step (chessr/schooldata.py):
    singles    s_tokens (n, 68), s_move (n,), s_value (n,), s_flip (n,)
    families   f_tokens (n, 68), f_legal (n, 235), f_moves (n, 5), f_value (n, 6), f_flip (n,)
    practice   p_tokens (n, 68), p_moves (n, 12), p_value (n, 11), p_over (n, 11), p_best (n, 11), p_flip (n,)
With a pool there are more rows of families and practice than a step has room for, and it takes those about whose position the network is in doubt.
flip: show this row with left and right swapped (only where nobody may castle).
Lessons: value (who is winning, on every board), between (how the boards after the moves of one position compare: families and practice), policy
(Stockfish's move: in the positions of the families, on all boards of the practice).
"""
from __future__ import annotations

from contextlib import contextmanager
from functools import partial

import numpy as np

from . import encoding as enc
from .baselearn import BOARDS, FLIP, FLIP_MOVE, GROUPS
from .dreamlearn import DreamLearner
from .fastwide import wide_functions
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


def straight(x, xp, times: int = 5):
    """The matrix with the same directions as x in which all of them count about the same (its singular values between 0.7 and 1.2), by Newton and Schulz's iteration: the heart of the optimizer Muon
    (https://kellerjordan.github.io/posts/muon/)."""
    flat = x.shape[0] > x.shape[1]
    x = x.T if flat else x
    x = x / (xp.sqrt((x * x).sum()) + 1e-7)
    for _ in range(times):
        y = x @ x.T
        z = y @ x
        x = 3.4445 * x - 4.7750 * z + 2.0315 * (y @ z)
    return x.T if flat else x


def in_blocks(shapes) -> list:
    """Which of the judge's weights are the matrices inside its blocks: what goes into attention (d, heads, size) and out of it (heads, size, d), and the two of each block's middle part. The way in, the relations
    and the answers' layers are not. -> for each weight the shape as a matrix, or None."""
    d = max(s[0] for s in shapes if len(s) == 3)
    return [(d, s[1] * s[2]) if len(s) == 3 and s[0] == d else (s[0] * s[1], d) if len(s) == 3 else tuple(s) if len(s) == 2 and sorted(s) == [d, 4 * d] else None for s in shapes]


def power(width: float) -> float:
    """In a running average of everything so far, in which what came at step s counts s ** g: the g for which the steps that count are spread over `width` of the way (their standard deviation)."""
    low, high = 0.0, 1e6
    assert 1e-5 < width < 0.28
    for _ in range(100):
        g = (low + high) / 2
        low, high = (g, high) if (g + 1) / ((g + 2) ** 2 * (g + 3)) > width ** 2 else (low, g)
    return g


class Averages:
    """Running averages of the weights, beside the lesson, which knows nothing of them. While the steps are large, the weights jitter about a path, and that alone makes the network judge worse; on the average of the
    last steps it does not. So an average shows how far the lesson has come, long before the steps become small, and may be the better network. Its window grows with the lesson: `widths`, as in `power`
    (Karras and others 2024, https://arxiv.org/abs/2312.02696)."""

    def __init__(self, widths, same=None):
        import jax
        self.widths, self.powers, self.taken, self.all = tuple(widths), [power(w) for w in widths], 0, []

        def take_in(old, p, keep):
            return [[a + (1 - k) * (x - a) for a, x in zip(one, p)] for one, k in zip(old, keep)]
        self._copy, self._take_in = jax.jit(lambda p: [[x + 0 for x in p] for _ in self.widths], out_shardings=same), jax.jit(take_in, donate_argnums=0, out_shardings=same)

    def take(self, p):
        """The weights as they are now count, too. taken = 0: a new average begins with them."""
        self.taken += 1
        self.all = self._copy(p) if self.taken == 1 else self._take_in(self.all, p, np.float32([(1 - 1 / self.taken) ** (g + 1) for g in self.powers]))


class SchoolLearner:
    def __init__(self, base, imagination, start, rules, precision: str = "float32", related: bool = True, between: float = 60.0, policy: float = 1.0,
                 decay: float = 0.01, wide: bool = False, portions: int = 1, pool: int = 1, muon: bool = False):
        """start: the judge it begins as (step 7's). between, policy: how much these lessons count beside the value, as in chessr/baselearn.py.
        wide: it is twice as wide (step 9). It begins by saying what `start` says, with a new half drawn by lot, unless `start` is as wide already.
        portions: a device goes through its rows of a step in so many portions, one after the other, and takes the step with the sum of what they teach. That is the
        same step, but what is calculated in between fits into the fast memory of a TPU. Every kind of rows has to be divisible by it.
        pool: practice and families come with so many times the rows a step has room for, and a number p_lot, f_lot between 0 and 1 for each. A device glances at its positions
        and learns from those the network is in doubt about (`chosen`).
        muon: the matrices inside the blocks take their steps by Muon instead of AdamW: every direction in which the lessons pull counts about the same. As in https://arxiv.org/abs/2502.16982, the steps are as
        large as AdamW's usually are, so that the learning rate stays what it is."""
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
        matrices = in_blocks([x.shape for x in self.p]) if muon else [None] * len(self.p)
        centers = (jnp.arange(bins) + 0.5) / bins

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

        if wide:                                                        # the same net, written for a TPU
            opened, say = wide_functions([x.shape for x in self.p], m.judge_net.get_layer("policy_head").by, getattr(jnp, m.judge_net.get_layer("wide_0").compute_dtype))
        else:
            def opened(p):
                return p

            def say(p, z, legal, n=None):
                """The value's logits of all boards, the policy's of the first n; legal may be of these only."""
                legal = jnp.concatenate([legal.astype(jnp.float32), jnp.zeros((len(z) - len(legal), enc.N_MOVES), jnp.float32)])
                out = m.judge_net.stateless_call(p, [], [z, legal])[0]
                return out["value"].astype(jnp.float32), out["policy"].astype(jnp.float32)[:n]

        def judged(p, z, legal, size=64):
            """Many boards, a portion at a time."""
            w, k = opened(p), len(z) // size * size
            parts = [say(w, z[k:], legal[k:])] if k < len(z) else []
            if k:
                parts.insert(0, [x.reshape(k, -1) for x in jax.lax.map(lambda x: say(w, *x), tuple(x[:k].reshape(-1, size, *x.shape[1:]) for x in (z, legal)))])
            return dict(zip(("value", "policy"), map(jnp.concatenate, zip(*parts))))

        def doubt(w, fz, tokens, size=64):
            """How unsure the network is about who is winning in these positions: how wide its answer is spread. w: the weights, `opened`."""
            z, k = net(fz, "encode", tokens.astype(jnp.int32)), len(tokens) // size * size

            def width(z):
                v = say(w, z, jnp.zeros((1, enc.N_MOVES), jnp.float32), 1)[0].astype(jnp.float32)
                return jnp.sqrt((jax.nn.softmax(v, -1) * (centers - m.wp(v)[:, None]) ** 2).sum(-1))
            parts = [jax.lax.map(width, z[:k].reshape(-1, size, *z.shape[1:])).reshape(-1)] if k else []
            return jnp.concatenate(parts + ([width(z[k:])] if k < len(z) else []))

        def chosen(w, fz, b):
            """Of practice and families one row in `pool`: a row's chance to be among them grows with the square of the doubt about its position. In the most doubtful third of the
            positions lie two thirds of the network's errors, and two thirds of what a lesson teaches (docs/IMAGINATION.md, "Lessons where there is doubt"); to look at one costs a
            thirtieth of learning from its eleven boards. Only the position decides, never what Stockfish says about it: a network that is taught more often where
            it does not know stays honest about how much it does not know. -> the rows of a step, the mean doubt about all positions and about these."""
            n = [b[c + "_tokens"].shape[0] for c in "pf"]
            d = doubt(w, fz, jnp.concatenate([board(b[c + "_tokens"], b[c + "_flip"]) for c in "pf"]))
            lot = jnp.clip(jnp.concatenate([b["p_lot"], b["f_lot"]]), 1e-9, 1 - 1e-7)
            score = 2 * jnp.log(jnp.maximum(d, 1e-4)) - jnp.log(-jnp.log(lot))                   # the largest of these: drawn by lot without putting back, with weights d ** 2
            best = [jax.lax.top_k(x, len(x) // pool)[1] for x in jnp.split(score, [n[0]])]
            rows = {k: v if k[0] == "s" else v[best["pf".index(k[0])]] for k, v in b.items() if k not in ("p_lot", "f_lot")}
            return rows, {"doubt offered": d.mean(), "doubt chosen": d[jnp.concatenate([best[0], n[0] + best[1]])].mean()}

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

        def arranged(fz, b):
            """`pictures`, with those boards first that are asked for a move: the practice, then the families' positions. After them the families' moves, then the
            singles. State, allowed moves (of those first ones), value, is there a value, best move, is it known."""
            z, legal, t, ok, _, best, known = pictures(fz, b)
            ns, nf, k = (b[c + "_tokens"].shape[0] for c in "sfp")
            family = ns + np.arange(nf * (1 + KIDS)).reshape(nf, 1 + KIDS)
            order = np.concatenate([ns + nf * (1 + KIDS) + np.arange(k * BOARDS), family[:, 0], family[:, 1:].reshape(-1), np.arange(ns)]).astype(np.int32)
            first = np.concatenate([nf + np.arange(k * BOARDS), np.arange(nf)]).astype(np.int32)
            return z[order], legal[order[:len(first)]], t[order], ok[order], best[first], known[first]

        def lessons(portions, p, scale, fz, b):
            """This device's rows, a portion at a time; every mean runs over the boards of all devices. The gradients, times `scale`, and the lessons' numbers."""
            def total(x):
                return jax.lax.psum(x, "b") if m.n_dev > 1 else x

            def own(x):
                """Every device has its own of it from here on. Without this JAX would add up the gradients of all devices in every single portion."""
                return jax.tree.map(lambda v: jax.lax.pcast(v, ("b",), to="varying"), x) if m.n_dev > 1 else x
            w, back = jax.vjp(opened, own(p))
            b, glance = chosen(w, fz, b) if pool > 1 else (b, {})
            ns, nf, k = (b[c + "_tokens"].shape[0] // portions for c in "sfp")
            assert all(b[c + "_tokens"].shape[0] == portions * n for c, n in zip("sfp", (ns, nf, k))), "the rows cannot be divided among the portions"
            asked = k * BOARDS + nf                                     # boards that are asked for a move
            kinds = {"practice": slice(0, k * BOARDS), "families": slice(k * BOARDS, asked + nf * KIDS), "singles": slice(asked + nf * KIDS, None)}

            def rivals(x):
                """The boards that compete with each other, a group a row: the families' moves, and those of the practice."""
                return [x[asked:asked + nf * KIDS].reshape(nf, KIDS)], [x[:k * BOARDS].reshape(k, BOARDS)[:, i:j] for i, j in GROUPS]

            def counted(ok, known):
                """Which boards a lesson's mean runs over."""
                fam, pra = (jnp.concatenate([(w & (w.sum(1, keepdims=True) > 1)).reshape(-1) for w in x]) for x in rivals(ok))
                return {"value": ok, "between families": fam, "between practice": pra, "policy": known, "policy practice": known[:k * BOARDS]} | {f"error {n}": ok[i] for n, i in kinds.items()}

            def apart(e, w):
                """Squared errors without what the boards of a group share."""
                return ((e - jnp.where(w, e, 0).sum(1, keepdims=True) / jnp.maximum(w.sum(1, keepdims=True), 1)) ** 2).reshape(-1)

            def wrong(v, lp, t, ok):
                """How wrong the network is, board by board, for each of these means."""
                cdf = 0.5 * (1 + erf((edges - t[:, None]) / (sigma * np.sqrt(2.0))))
                y = cdf[:, 1:] - cdf[:, :-1]
                e = m.wp(v) - t
                fam, pra = (jnp.concatenate([apart(*g) for g in zip(*both)]) for both in zip(rivals(e), rivals(ok)))
                return {"value": -(y / y.sum(-1, keepdims=True) * jax.nn.log_softmax(v, -1)).sum(-1), "between families": fam, "between practice": pra, "policy": lp,
                        "policy practice": lp[:k * BOARDS]} | {f"error {n}": e[i] ** 2 for n, i in kinds.items()}
            seen = jax.lax.map(lambda x: arranged(fz, x), {c: v.reshape(portions, v.shape[0] // portions, *v.shape[1:]) for c, v in b.items()})
            n = total({c: x.sum().astype(jnp.float32) for c, x in jax.vmap(counted)(seen[3], seen[5]).items()})
            many = jnp.maximum(n["between families"] + n["between practice"], 1)
            n = {c: jnp.maximum(x, 1) for c, x in n.items()}
            nothing = own((jax.tree.map(lambda x: jnp.zeros(x.shape, jnp.float32), w), {c: jnp.zeros((), jnp.float32) for c in n}))

            def portion(w, x):
                z, legal, t, ok, best, known = x
                v, pol = say(w, z, legal, asked)
                there, off = counted(ok, known), wrong(v, -jnp.take_along_axis(jax.nn.log_softmax(pol, -1), best[:, None], 1)[:, 0], t, ok)
                x = {c: jnp.where(there[c], off[c], 0.0).sum() for c in there}
                return scale * (x["value"] / n["value"] + between * (x["between families"] + x["between practice"]) / many + policy * x["policy"] / n["policy"]), x

            def one(so_far, x):
                (_, x), g = jax.value_and_grad(portion, has_aux=True)(w, x)
                return jax.tree.map(lambda a, y: a + y.astype(a.dtype), so_far, (g, x)), None
            g, x = jax.lax.scan(one, nothing, seen)[0]
            # added up over the devices once, and last of all: what a device still adds up by itself after that it may round in its own way, and then its copy of the weights
            # goes its own way too (tests/test_schoollearn.py)
            g, x, glance = total((back(jax.tree.map(lambda x, y: x.astype(y.dtype), g, w))[0], x, glance))
            log = {c: x[c] / n[c] for c in ("value", "policy", "policy practice")} | {"between": (x["between families"] + x["between practice"]) / many}
            return g, log | {c: jnp.sqrt(x[c] / n[c]) for c in x if c not in log} | {c: v / m.n_dev for c, v in glance.items()}

        def train(p, opt, fz, b, rate, portions=portions):
            mu, nu, t, scale, good = opt
            f = partial(lessons, portions)
            g, log = (m.mapped(f, 3, 1, whole=True) if m.n_dev > 1 else f)(p, scale, fz, b)
            g = [x / scale for x in g]
            norm = jnp.sqrt(sum(jnp.vdot(x, x) for x in g))
            ok, t1 = jnp.isfinite(norm), t + 1
            g = [x * jnp.minimum(1.0, 1.0 / (norm + 1e-9)) for x in g]
            mu1, nu1 = [0.9 * u + 0.1 * x for u, x in zip(mu, g)], [0.99 * u + 0.01 * x * x for u, x in zip(nu, g)]
            c1, c2 = 1 - 0.9 ** t1, 1 - 0.99 ** t1
            new = [w - rate * (u / c1 / (jnp.sqrt(v / c2) + 1e-8) + (decay * w if w.ndim > 1 else 0)) for w, u, v in zip(p, mu1, nu1)]
            for i, s in enumerate(matrices):
                if s:
                    mu1[i] = 0.95 * mu[i] + g[i]
                    new[i] = p[i] - rate * (0.2 * max(s) ** 0.5 * straight((g[i] + 0.95 * mu1[i]).reshape(s), jnp).reshape(p[i].shape) + decay * p[i])

            def keep(a, b):
                return [jnp.where(ok, x, y) for x, y in zip(a, b)]
            good = jnp.where(ok, good + 1, 0)
            if half:                                                    # small gradients vanish in half precision: the loss is scaled up
                scale = jnp.where(ok, jnp.where(good >= 500, jnp.minimum(scale * 2, 2.0 ** 24), scale), jnp.maximum(scale / 2, 1.0))
            return keep(new, p), (keep(mu1, mu), keep(nu1, nu), jnp.where(ok, t1, t), scale, jnp.where(good >= 500, 0, good)), {**log, "grad": norm}

        def several(p, opt, fz, b, rates, portions=portions):
            """A step for every rate; b: (steps, rows, ...). One call for all of them: handing over every single step keeps the devices waiting."""
            def one(state, x):
                p, opt, log = train(*state, fz, *x, portions)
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

        def glance(p, fz, tokens):
            """The doubt about each position (`doubt`)."""
            return doubt(opened(p), fz, tokens),
        self._agree, self.updates = first_copy(m.mapped) if m.n_dev > 1 else None, 0
        self._train, self._several, self._pictures = jax.jit(train), jax.jit(several), pictures
        self._in_portions = lambda k: jax.jit(partial(several, portions=k), out_shardings=m.same)
        self.ways, self.way = {}, None
        self.spread_steps = NamedSharding(m.mesh, PartitionSpec(None, "b"))
        self._programs = {"grade": (grade, 3), "name": (name, 3), "glance": (glance, 1)}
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
        f = self.ways[self.way] if self.way else self._several if np.ndim(rate) else self._train
        self.p, self.opt, log = f(self.p, self.opt, self.m.fz, b, self._jax.device_put(np.float32(rate), self.m.same))
        return log

    def compile(self, portions: int, b: dict, rates):
        """A program for steps in so many portions, for batches like b (`spread` with steps); may be done in another thread. `update` uses it when self.way is
        set to that number. All of them take the same step; which one is fastest, only the device can tell."""
        rates = self._jax.device_put(np.float32(rates), self.m.same)
        self.ways[portions] = made = self._in_portions(portions).lower(self.p, self.opt, self.m.fz, b, rates).compile()
        return made

    # ------------------------------------------------------------------ looking
    def prepare(self, what: str, *rows):
        """Compiles "grade" or "name" for rows like these; may be done in another thread while the network learns (nothing runs on the devices)."""
        f, n = self._programs[what]
        jax, m = self._jax, self.m
        made = jax.jit(m.mapped(f, 2, n) if m.n_dev > 1 else f).lower(self.p, m.fz, *jax.device_put(rows, m.spread)).compile()
        self._ready[what] = made

    def look(self, what: str, rows, size: int) -> list:
        """"grade": (tokens, moves, best), "name": (tokens, legal, lots) or "glance": (tokens,), any number of rows, `size` at a time (the size it was prepared for)."""
        n, parts = len(rows[0]), []
        for i in range(0, n, size):
            x = [r[i:i + size] for r in rows]
            x = [np.concatenate([r, np.repeat(r[:1], size - len(r), 0)]) if len(r) < size else r for r in x]
            parts.append(self._ready[what](self.p, self.m.fz, *self._jax.device_put(tuple(x), self.m.spread)))
        return [np.concatenate(x)[:n] for x in zip(*self._jax.device_get(parts))]

    @contextmanager
    def being(self, p):
        """with L.being(p): the network looks, and is saved, with these weights."""
        mine, self.p = self.p, p
        try:
            yield
        finally:
            self.p = mine

    # ------------------------------------------------------------------ keeping
    def apart(self) -> float:
        """The largest difference between the devices' copies of the weights. Has to be 0, or what a hundred steps make of rounding."""
        return max((float(np.abs(np.asarray(c.data) - np.asarray(w.addressable_shards[0].data)).max()) for w in self.p for c in w.addressable_shards[1:]), default=0.0)

    def save(self, path):
        save_judge(self.m.judge_net, self._jax.device_get(self.p), path)
