"""A judge that remembers the boards before (docs/IMAGINATION.md, "A judge that remembers the boards before").

The whole judge reads every pictured board from the beginning, with all of its blocks. The short one is only asked about boards that came of a move. It gets the picture of the board,
as the whole one does, and what was understood before: the judge's last state on the board before, when the other side was to move, and on the one before that, when the same side was.
It has a few blocks left to work out what the last moves have changed. Its own last state goes on to the next board of the line, so what was understood is handed along.
`keep` says what else is handed on: what it had before its first block, or after some of them; the whole judge has a state at the same places.
On the table there is no "one before that"; in its place comes the same position with the other side to move, as if we had passed: what would they like to do?

    build_short      the net; it begins as the whole judge's own last blocks, behind a way in (Recall) that is linear and can be calculated (`way_in`)
    RecallLearner    teaches short judges what the whole one says, on the eleven boards of step 7 (chessr/baselearn.py): four moves, three replies to one of them, three
                     answers to one of these. That is a line of three half-moves with rivals at every step, gone through as in play. The whole judge learns nothing here
"""
from __future__ import annotations

from functools import partial

import keras
import numpy as np
from keras import layers, ops

from . import encoding as enc
from .baselearn import BOARDS, FLIP, FLIP_MOVE, GROUPS
from .imagine import MIRROR, is_wide, judge_arrays
from .model import TransformerBlock

_PKG = "chessr"
MARKS, LINE = 7, 8                                             # what is known of a move: from here, to here, and what the pawn became there (5); half-moves of a line in `line`
PROMO = np.where(enc.MOVE_PROMO_SLOT == 256, 4, enc.MOVE_PROMO_SLOT % 4)
LAST = -1                                                      # in `keep`: the last state; k = 0, 1, ...: the one after k of the short judge's blocks
KINDS = {"both": (1, 1, 1), "before": (1, 0, 1), "own": (0, 1, 1), "forgets": (0, 0, 1), "blind": (1, 1, 0)}          # what a short judge is given: what was understood on the board before, on the one before that, the picture
LESSONS = ("like value", "like between", "like policy", "like state", "value", "between", "policy")


@keras.saving.register_keras_serializable(_PKG)
class Recall(layers.Layer):
    """picture (B, 68, d), memory (B, 68, 2 u), moves (B, 2) -> (B, 68, w): about what the whole judge's state is some blocks before its end. Linear: every square has the same
    matrices, for what stands there now and for what was understood there before.
    memory: what was kept of the board before and of the one before that (for each state that is kept w numbers a square, u in all), both as the side saw them that was to move on the board before. moves: the last one, as the side saw
    it that played it, and the one before (-1: there is none)."""

    def __init__(self, width: int, **kw):
        super().__init__(**kw)
        self.width = width
        self.frm, self.to, self.promo = (ops.convert_to_tensor(x, "int32") for x in (enc.MOVE_FROM, enc.MOVE_TO, PROMO))

    def build(self, z_shape, memory_shape=None, moves_shape=None):
        for name, n in (("board", z_shape[-1]), ("memory", memory_shape[-1]), ("moves", 2 * MARKS), ("place", enc.N_TOKENS)):
            setattr(self, "of_" + name, self.add_weight(shape=(n, self.width), initializer="zeros", name="of_" + name))

    def marks(self, moves, dtype):
        """(B, 68, 2 MARKS), on the board as it is now: the last move is seen from the other side, the one before from this one."""
        out = []
        for i, at in enumerate((MIRROR, np.arange(enc.N_TOKENS))):
            move, at = ops.cast(moves[:, i], "int32"), ops.cast(ops.convert_to_tensor(at), "int32")[None, :]
            some, move = ops.cast(move >= 0, dtype)[:, None, None], ops.maximum(move, 0)
            here, there = (some * ops.cast(ops.equal(at, ops.take(t, move, axis=0)[:, None]), dtype)[..., None] for t in (self.frm, self.to))
            became = ops.cast(ops.equal(ops.arange(5)[None, :], ops.take(self.promo, move, axis=0)[:, None]), dtype)[:, None, :]
            out += [here, there, there * became]
        return ops.concatenate(out, -1)

    def seen(self, z, memory, moves):
        """What the layer's matrices, one below the other, are multiplied with; for `way_in`."""
        place = ops.broadcast_to(ops.eye(enc.N_TOKENS, dtype=z.dtype)[None], (ops.shape(z)[0], enc.N_TOKENS, enc.N_TOKENS))
        return ops.concatenate([z, ops.take(memory, ops.convert_to_tensor(MIRROR), axis=1), self.marks(moves, z.dtype), place], -1)

    def call(self, z, memory, moves):
        board, before, mark, place = (ops.cast(w, z.dtype) for w in (self.of_board, self.of_memory, self.of_moves, self.of_place))
        memory = ops.take(ops.cast(memory, z.dtype), ops.convert_to_tensor(MIRROR), axis=1)
        return ops.matmul(z, board) + ops.matmul(memory, before) + ops.matmul(self.marks(moves, z.dtype), mark) + place

    def compute_output_spec(self, z, memory, moves):
        return keras.KerasTensor((z.shape[0], z.shape[1], self.width), dtype=self.compute_dtype)

    def get_config(self):
        return {**super().get_config(), "width": self.width}


def parts_of(judge: keras.Model) -> tuple[list, list]:
    """The blocks of a judge with layers of its own (imagine.split), in their order, and what comes after them."""
    blocks = [l for l in judge.layers if isinstance(l, TransformerBlock)]
    return blocks, [judge.get_layer(n) for n in ("final_ln", "value_head", "policy_head")]


def kept_of(states: list, last, keep):
    """What is handed on. states: after 0, 1, ... of the short judge's blocks; last: the last state."""
    those = [last if k == LAST else states[k] for k in keep]
    return layers.Concatenate(name="kept", dtype=last.dtype)(those) if len(those) > 1 else those[0]


def build_short(judge: keras.Model, blocks: int = 3, keep=(LAST,)) -> keras.Model:
    """A judge with so many blocks that remembers: picture, memory, moves, allowed moves -> what the whole one says: feat (its last state), value, policy; and kept: what the next boards get of this one."""
    old, ends = parts_of(judge)
    d, w = judge.input[0].shape[-1], judge.output["feat"].shape[-1]
    z, legal = keras.Input((enc.N_TOKENS, d), name="z"), keras.Input((enc.N_MOVES,), name="legal")
    memory, moves = keras.Input((enc.N_TOKENS, 2 * w * len(keep)), name="memory"), keras.Input((2,), dtype="int32", name="moves")

    def same(l):
        return type(l).from_config(l.get_config())
    x = Recall(w, name="recall", dtype=old[-1].dtype_policy)(z, memory, moves)
    states = [x]
    for b in old[-blocks:]:
        x = same(b)(x)
        states.append(x)
    norm, value, policy = map(same, ends)
    x = norm(x)
    return keras.Model([z, memory, moves, legal], {"feat": x, "kept": kept_of(states, x, keep), "value": layers.Identity(name="value", dtype="float32")(value(x)),
                                                   "policy": layers.Identity(name="policy", dtype="float32")(policy(x[:, :64], legal))}, name="short")


def remembers(judge: keras.Model, blocks: int = 3, keep=(LAST,)) -> keras.Model:
    """The whole judge, which also says what a short one with so many blocks would have kept of the same board ("kept"). The same layers and weights, in the same order."""
    old, _ = parts_of(judge)
    assert blocks < len(old) or 0 not in keep
    states = [None] * (blocks == len(old)) + [b.output for b in old[-blocks - 1:]]
    whole = keras.Model(judge.input, {**judge.output, "kept": kept_of(states, judge.output["feat"], keep)}, name=judge.name)
    assert [id(v) for v in whole.variables] == [id(v) for v in judge.variables]
    return whole


def first_weights(short: keras.Model, judge: keras.Model, arrays, way: list) -> list[np.ndarray]:
    """The short judge's weights to begin with, in the order of short.variables: the whole one's (`arrays`, in the order of judge.variables) where it has the same
    layer, and way: Recall's four matrices."""
    whole, out = {id(v): np.asarray(x) for v, x in zip(judge.variables, arrays)}, {}
    for l in short.layers:
        if isinstance(l, Recall):
            out.update({id(v): np.asarray(x, np.float32) for v, x in zip((l.of_board, l.of_memory, l.of_moves, l.of_place), way)})
        elif l.variables:
            old = judge.get_layer(l.name).variables
            assert [tuple(v.shape) for v in old] == [tuple(v.shape) for v in l.variables], l.name
            out.update({id(v): whole[id(o)] for v, o in zip(l.variables, old)})
    return [out[id(v)] for v in short.variables]


def way_in(xx, xy, yy: float, use, ridge: float = 1e-3) -> tuple[np.ndarray, float]:
    """Least squares. xx (n, n), xy (n, w), yy: sums over many squares of what `Recall.seen` gives, times itself and times the state it is to become, and of that state's squares.
    use (n,): which of the numbers it may look at. -> the matrices, one below the other (n, w), and the sum of the squares that they miss."""
    xx, xy = np.asarray(xx, np.float64), np.asarray(xy, np.float64)
    w, a = np.zeros(xy.shape), xx[np.ix_(use, use)]
    w[use] = np.linalg.solve(a + np.diag(ridge * np.diag(a) + 1e-6 * np.trace(a) / len(a)), xy[use])
    return w, float((w * (xx @ w)).sum() - 2 * (w * xy).sum() + yy)


def load_short(path, judge: keras.Model) -> tuple[keras.Model, keras.Model]:
    """A short judge from its file (RecallLearner.save), and the whole judge it belongs to, which has to remember for it. What its kind is not given it does not look at: those weights are zero."""
    with np.load(path) as z:
        blocks, keep = int(z["blocks"]), tuple(map(int, z["keep"])) if "keep" in z else (LAST,)
        short = build_short(judge, blocks, keep)
        arrays = [z[f"a{i}"] for i in range(sum(k[0] == "a" for k in z.files))]
    assert [tuple(v.shape) for v in short.variables] == [x.shape for x in arrays], f"{path}: not a short judge for this whole one"
    for v, x in zip(short.variables, arrays):
        v.assign(x)
    return short, remembers(judge, blocks, keep)


def passed(t):
    """Positions as tokens (n, 68), int32 -> the same with the other side to move, as that side sees them: as if the side to move had passed."""
    import jax.numpy as jnp
    x, castling = t[:, MIRROR[:64]], t[:, 64]
    return jnp.concatenate([jnp.where(x > 0, (x + 5) % 12 + 1, 0),
                            jnp.stack([(castling & 3) << 2 | castling >> 2, jnp.zeros_like(castling), jnp.minimum(t[:, 66] + 1, enc.HALFMOVE_CAP), t[:, 67] ^ 1], 1)], 1)


def at_the_table(here, other):
    """What is remembered on the table (n, 68, 2 u): what the whole judge keeps there and on the same position with the other side to move."""
    import jax.numpy as jnp
    return jnp.concatenate([here, other[:, MIRROR]], -1)


def handed_on(kept, memory):
    """What is remembered one half-move later. kept: what the short judge keeps of the new board; memory: what was remembered on the board before."""
    import jax.numpy as jnp
    return jnp.concatenate([kept, memory[:, MIRROR, :kept.shape[-1]].astype(kept.dtype)], -1)


class RecallLearner:
    """A batch is a dict of rows as chessr/schooldata.py keeps them for the practice: tokens (n, 68), moves (n, 12), value (n, 11), over (n, 11), best (n, 11), flip (n,).
    kinds: the short judges that learn from the same rows, side by side (KINDS). What one is not given is zero. "both*2.5": its steps are two and a half times as large as those of the others."""

    def __init__(self, base, imagination, judge, rules, precision: str = "float32", blocks: int = 3, kinds=("both", "forgets"), between: float = 60.0,
                 state: float = 1.0, own: float = 0.1, decay: float = 0.01, keep=(LAST,), fast: bool = False, portions: int = 1):
        """judge: the whole judge's weights (imagine.save_judge). The lessons are the school's (value, between, policy), twice: what the whole judge says about the same board, and, `own` times as
        much, what Stockfish says. state: how much it counts that what is kept is the whole judge's. keep: what is handed on from board to board.
        fast: both judges as they are written for a TPU (chessr/fastwide.py), only for wide ones that hand on their last state. portions: a device learns from its rows of a step in so many portions, one after
        the other, and takes the step with the sum: the same step, in less memory."""
        import jax
        import jax.numpy as jnp
        from jax.scipy.special import erf

        from .dreamlearn import DreamLearner
        from .schoollearn import first_copy
        self._jax, self.kinds, self.blocks, self.keep = jax, tuple(kinds), blocks, tuple(keep)
        self.faster = np.float32([(k.split("*") + [1])[1] for k in kinds])
        assert len(set(kinds)) == len(kinds)
        self.m = m = DreamLearner(base, imagination, precision, rules=rules, related_judge=True, wide_judge=is_wide(judge))
        m.tv = m.ov = None                                              # the whole judge learns nothing here
        self.arrays = judge_arrays(m.judge_net, judge)
        self.whole = jax.device_put(self.arrays, m.same)
        self.short, whole_net = short, _ = build_short(m.judge_net, blocks, keep), remembers(m.judge_net, blocks, keep)
        assert not short.non_trainable_variables and not m.judge_net.non_trainable_variables
        old, self.half, net = parts_of(m.judge_net)[0], precision == "mixed_float16", m.net
        half = self.half
        inner = keras.Model(m.judge_net.input[0], old[-blocks - 1].output)                    # the whole judge up to where the short one comes in
        mine = {id(v): i for i, v in enumerate(m.judge_net.variables)}
        deep = [mine[id(v)] for v in inner.variables]
        d, w, bins = m.judge_net.input[0].shape[-1], m.judge_net.output["feat"].shape[-1], m.judge_net.output["value"].shape[-1]
        u = w * len(keep)
        self.sizes = (d, u, u, 2 * MARKS, enc.N_TOKENS)                                       # what `Recall.seen` is made of
        recall = short.get_layer("recall")
        edges, sigma, mirror = jnp.linspace(0, 1, bins + 1), 0.75 / bins, jnp.asarray(FLIP_MOVE)
        groups = [(i - 1, j - 1) for i, j in GROUPS]                                           # of the ten boards after a move
        self.weights = np.float32([1, between, 1, state, own, own * between, own])            # how much each of the LESSONS counts
        self.p = self.opt = None

        def board(t, flip):
            x = t[:, FLIP]
            x = x.at[:, 65].set(jnp.where(x[:, 65] > 0, 9 - x[:, 65], 0))
            return jnp.where(flip[:, None], x, t)

        def total(x):
            return jax.lax.psum(x, "b") if m.n_dev > 1 else x

        if fast:
            from .fastwide import wide_functions
            assert is_wide(judge) and self.keep == (LAST,)
            dtype, by = getattr(jnp, old[0].compute_dtype), m.judge_net.get_layer("policy_head").by
            (open_whole, say_whole), (ready, say_short) = (wide_functions([v.shape for v in x.variables], by, dtype) for x in (m.judge_net, short))

        def judge_(whole, z, may, size=64):
            """What the whole judge says about many boards."""
            may = may.astype(jnp.float32)
            if not fast:
                return whole_net.stateless_call(whole, [], [z, may])[0]
            w, n = open_whole(whole), len(z) // size * size

            def some(x):
                return dict(zip(("value", "policy", "kept"), say_whole(w, *x, state=True)))
            parts = [jax.tree.map(lambda y: y.reshape(n, *y.shape[2:]), jax.lax.map(some, tuple(x[:n].reshape(-1, size, *x.shape[1:]) for x in (z, may))))] if n else []
            return jax.tree.map(lambda *x: jnp.concatenate(x), *parts, *([some((z[n:], may[n:]))] if n < len(z) else []))

        if not fast:
            def ready(p):
                """The weights of a short judge as `short_` wants them."""
                return p

        def short_(p, kind, z, memory, moves, may):
            """One half-move on. p: `ready`. kind: what is it given?"""
            *given, picture = KINDS[kind.split("*")[0]]
            if not all(given):
                memory = memory * jnp.repeat(jnp.asarray(given, memory.dtype), u)
            if not picture:
                z = jnp.zeros_like(z)
            if fast:
                return dict(zip(("value", "policy", "kept"), say_short(p, (z, memory, moves), may.astype(jnp.float32), state=True)))
            return short.stateless_call(p, [], [z, memory, moves, may.astype(jnp.float32)])[0]

        def allowed(fz, z):
            return net(fz, "read", z)["legal"] + net(fz, "rules", z)["legal"] > 0

        def several(z, k):
            return jnp.repeat(z, k, 0)

        def start(whole, fz, tokens, z):
            """What is remembered on the table, and what the whole judge says there. z: the picture of the position."""
            n = tokens.shape[0]
            there = net(fz, "encode", passed(tokens.astype(jnp.int32)))
            r = judge_(whole, jnp.concatenate([z, there]), jnp.concatenate([allowed(fz, z), jnp.ones((n, enc.N_MOVES), bool)]))
            return at_the_table(r["kept"][:n], r["kept"][n:]), {c: v[:n] for c, v in r.items()}

        def pictures(fz, b):
            """The position and its ten boards as the dream pictures them, what seems allowed there, the moves that led to the ten, and which of these there are."""
            n, flip = b["tokens"].shape[0], b["flip"]
            row, mv, t = jnp.arange(n), b["moves"].astype(jnp.int32), board(b["tokens"], flip).astype(jnp.int32)
            mv, which = jnp.where(flip[:, None], mirror[mv[:, :10]], mv[:, :10]), jnp.maximum(mv[:, 10:], 0)
            go = jnp.maximum(mv, 0)

            def after(z, v):
                return net(fz, "step", [several(z, v.shape[1]), v.reshape(-1)]).reshape(n, v.shape[1], *z.shape[1:])
            z0 = net(fz, "encode", t)
            z1 = after(z0, go[:, :4])
            z2 = after(z1[row, which[:, 0]], go[:, 4:7])
            z3 = after(z2[row, which[:, 1]], go[:, 7:10])
            z = jnp.concatenate([z0[:, None], z1, z2, z3], 1).reshape(-1, *z0.shape[1:])
            return t, z, allowed(fz, z), go, which, (mv >= 0) & ~b["over"][:, 1:]

        def along(ask, z, may, memory, go, which):
            """The ten boards, as in play: from what is remembered on the table along the line, every board on top of what was understood on those before. ask(pictures, memory,
            moves, allowed moves, which of the ten) -> what is said about some boards, with "kept", what is handed on. z, may: of all eleven. -> all that was said, each (n, 10, ...)."""
            n = go.shape[0]
            z, may, row, out, last = z.reshape(n, BOARDS, *z.shape[-2:]), may.reshape(n, BOARDS, -1), jnp.arange(n), [], jnp.full(n, -1)
            for i, (a, e) in enumerate(groups):
                k = e - a
                r = ask(z[:, a + 1:e + 1].reshape(-1, *z.shape[2:]), several(memory, k), jnp.stack([go[:, a:e].reshape(-1), several(last, k)], 1), may[:, a + 1:e + 1].reshape(n * k, -1), slice(a, e))
                out.append({c: v.reshape(n, k, *v.shape[1:]) for c, v in r.items()})
                if i < 2:
                    memory, last = handed_on(out[-1]["kept"][row, which[:, i]], memory), go[row, a + which[:, i]]
            return {c: jnp.concatenate([o[c] for o in out], 1) for c in out[0]}

        def rivals(x, there):
            """Without what the boards of a group share."""
            out = []
            for a, e in groups:
                t = there[:, a:e]
                out.append(x[:, a:e] - jnp.where(t, x[:, a:e], 0).sum(1, keepdims=True) / jnp.maximum(t.sum(1, keepdims=True), 1))
            return jnp.concatenate(out, 1)

        def compete(there):
            return jnp.concatenate([there[:, a:e] & (there[:, a:e].sum(1, keepdims=True) > 1) for a, e in groups], 1)

        def lessons(p, scale, weights, fz, whole, b):
            """This device's rows; every mean runs over the boards of all devices. The gradients, times `scale` (one for each), and the lessons' numbers, for every short judge."""
            t, z, may, go, which, there = pictures(fz, b)
            n = go.shape[0]
            memory, first = start(whole, fz, t, z.reshape(n, BOARDS, *z.shape[1:])[:, 0])
            rest = [x.reshape(n, BOARDS, *x.shape[1:])[:, 1:].reshape(-1, *x.shape[1:]) for x in (z, may)]
            said = judge_(whole, *rest)
            may10 = rest[1].reshape(n, 10, -1)
            there &= may10.any(-1)                                                            # where no move seems allowed the rules decide, not the judge
            want = {c: said[c].astype(jnp.float32).reshape(n, 10, *said[c].shape[1:]) for c in ("kept", "value", "policy")}
            sure, like = jax.nn.log_softmax(want["value"], -1), jax.nn.log_softmax(want["policy"], -1)
            true = b["value"][:, 1:]
            ok = jnp.isfinite(true) & there
            true, best = jnp.where(ok, true, 0.5), b["best"].astype(jnp.int32)[:, 1:]
            best = jnp.where(b["flip"][:, None], mirror[best], best)
            at = jnp.maximum(best, 0)[..., None]
            known = ok & (best >= 0) & jnp.take_along_axis(may10, at, 2)[..., 0]
            cdf = 0.5 * (1 + erf((edges - true[..., None]) / (sigma * np.sqrt(2.0))))
            y = cdf[..., 1:] - cdf[..., :-1]
            y = y / y.sum(-1, keepdims=True)
            masks = dict(zip(LESSONS, (there, compete(there), there, there, ok, compete(ok), known)))
            count = {c: jnp.maximum(x, 1) for c, x in total({c: x.sum().astype(jnp.float32) for c, x in masks.items()}).items()}
            f = jnp.where(there[..., None, None], want["kept"], 0)
            s1, s2 = (x / (68 * count["like state"]) for x in total((f.sum((0, 1, 2)), (f * f).sum((0, 1, 2)))))
            spread = jnp.repeat((s2 - s1 ** 2).reshape(-1, w).mean(-1) + 1e-6, w)               # of each state of the whole judge that is kept, about its mean

            def teach(q, kind, scale, rows):
                z, may, memory, go, which, want, sure, like, may10, at, there, true, ok, y, masks = rows
                q = ready(q)
                out = along(lambda z, memory, moves, may, _: short_(q, kind, z, memory, moves, may), z, may, memory, go, which)
                v, pol = out["value"].astype(jnp.float32), jax.nn.log_softmax(out["policy"].astype(jnp.float32), -1)
                win, lv = m.wp(v), jax.nn.log_softmax(v, -1)
                x = ((jnp.exp(sure) * (sure - lv)).sum(-1), rivals(win - m.wp(want["value"]), there) ** 2, jnp.where(may10, jnp.exp(like) * (like - pol), 0).sum(-1),
                     ((out["kept"].astype(jnp.float32) - want["kept"]) ** 2 / spread).mean((-1, -2)), -(y * lv).sum(-1), rivals(win - true, ok) ** 2, -jnp.take_along_axis(pol, at, 2)[..., 0])
                x = {c: jnp.where(masks[c], v, 0).sum() / count[c] for c, v in zip(LESSONS, x)}
                return scale * sum(weights[i] * x[c] for i, c in enumerate(LESSONS)), x
            def own(x):
                return jax.tree.map(lambda v: jax.lax.pcast(v, ("b",), to="varying"), x) if m.n_dev > 1 else x            # or JAX would add up the devices' gradients by itself
            rows = z.reshape(n, BOARDS, *z.shape[1:]), may.reshape(n, BOARDS, -1), memory, go, which, want, sure, like, may10, at, there, true, ok, y, masks
            p, both = own(p), []
            for i, (q, kind) in enumerate(zip(p, self.kinds)):
                f = jax.value_and_grad(partial(teach, kind=kind, scale=scale[i]), has_aux=True)
                if portions == 1:
                    (_, x), g = f(q, rows=rows)
                else:
                    def one(so_far, some):
                        (_, x), g = f(q, rows=some)
                        return jax.tree.map(jnp.add, so_far, (g, x)), None
                    nothing = own(([jnp.zeros(v.shape, v.dtype) for v in q], {c: jnp.zeros((), jnp.float32) for c in LESSONS}))
                    g, x = jax.lax.scan(one, nothing, jax.tree.map(lambda v: v.reshape(portions, n // portions, *v.shape[1:]), rows))[0]
                both.append((g, x))
            return total(([g for g, _ in both], [x for _, x in both]))
        taught = m.mapped(lessons, 5, 1, whole=True) if m.n_dev > 1 else lessons

        def length(g):
            return [jnp.sqrt(sum(jnp.vdot(x, x) for x in one)) for one in g]

        def one_step(p, g, opt, rate):
            """Of one short judge, which learns on even if another one's numbers run away."""
            mu, nu, t, scale, good = opt
            g = [x.astype(jnp.float32) / scale for x in g]
            norm = length([g])[0]
            ok, t1 = jnp.isfinite(norm), t + 1
            g = [x * jnp.minimum(1.0, 1.0 / (norm + 1e-9)) for x in g]
            mu1, nu1 = [0.9 * u + 0.1 * x for u, x in zip(mu, g)], [0.99 * u + 0.01 * x * x for u, x in zip(nu, g)]
            c1, c2 = 1 - 0.9 ** t1, 1 - 0.99 ** t1
            new = [v - rate * (u / c1 / (jnp.sqrt(x / c2) + 1e-8) + (decay * v if v.ndim > 1 else 0)) for v, u, x in zip(p, mu1, nu1)]

            def keep(a, b):
                return [jnp.where(ok, x, y) for x, y in zip(a, b)]
            good = jnp.where(ok, good + 1, 0)
            if half:                                                    # small gradients vanish in half precision: the loss is scaled up
                scale = jnp.where(ok, jnp.where(good >= 500, jnp.minimum(scale * 2, 2.0 ** 24), scale), jnp.maximum(scale / 2, 1.0))
            return keep(new, p), (keep(mu1, mu), keep(nu1, nu), jnp.where(ok, t1, t), scale, jnp.where(good >= 500, 0, good)), norm

        def train(p, opt, weights, fz, whole, b, rate):
            g, log = taught(p, jnp.stack([o[3] for o in opt]), weights, fz, whole, b)
            p, opt, norm = zip(*(one_step(*x, rate[i]) for i, x in enumerate(zip(p, g, opt))))
            return list(p), list(opt), [{**x, "grad": n} for x, n in zip(log, norm)]

        def sums(fz, whole, b):
            """What `way_in` needs: over all squares of the boards after a move, what the short judge would get there if it had understood everything as the whole one does, and the
            whole one's state where the short one comes in."""
            t, z, may, go, which, there = pictures(fz, b)
            n, zs = go.shape[0], z.reshape(go.shape[0], BOARDS, *z.shape[1:])
            memory, _ = start(whole, fz, t, zs[:, 0])
            kept = judge_(whole, z, may)["kept"].reshape(n, BOARDS, 68, u)[:, 1:]
            x = along(lambda z, memory, moves, may, i: {"kept": kept[:, i].reshape(-1, 68, u), "x": recall.seen(*(v.astype(jnp.float32) for v in (z, memory)), moves)}, z, may, memory, go, which)["x"]
            y = inner.stateless_call([whole[i] for i in deep], [], zs[:, 1:].reshape(-1, 68, d))[0].astype(jnp.float32)
            x, y, k = x.reshape(-1, x.shape[-1]), y.reshape(-1, w), jnp.repeat(there.reshape(-1), 68)[:, None].astype(jnp.float32)
            return total(((x * k).T @ x, (x * k).T @ y, (y * y * k).sum(), (y * k).sum(0), k.sum()))

        def grade(p, whole, fz, tokens, mv, best, over):
            """(n, 1 + len(p), 11): the win chances of the side to move, by the whole judge and by every short one (on the position itself: the whole one's), and how many allowed moves
            each likes better than the best one (-1: not known). p: weights of every kind, and then perhaps others of every kind, and so on."""
            t, z, may, go, which, _ = pictures(fz, {"tokens": tokens, "moves": mv, "over": over, "flip": jnp.zeros(tokens.shape[0], bool)})
            n, said = go.shape[0], judge_(whole, z, may)
            memory, _ = start(whole, fz, t, z.reshape(n, BOARDS, *z.shape[1:])[:, 0])
            may11, best = may.reshape(n, BOARDS, -1), best.astype(jnp.int32)
            at = jnp.maximum(best, 0)[..., None]
            known = (best >= 0) & jnp.take_along_axis(may11, at, 2)[..., 0]

            def rank(pol):
                return jnp.where(known, (pol > jnp.take_along_axis(pol, at, 2)).sum(-1), -1)
            win, pol = m.wp(said["value"].astype(jnp.float32)).reshape(n, BOARDS), said["policy"].astype(jnp.float32).reshape(n, BOARDS, -1)
            wins, ranks = [win], [rank(pol)]
            for q, kind in zip(map(ready, p), self.kinds * (len(p) // len(self.kinds))):
                out = along(lambda z, memory, moves, may, _: short_(q, kind, z, memory, moves, may), z, may, memory, go, which)
                wins.append(jnp.concatenate([win[:, :1], m.wp(out["value"].astype(jnp.float32))], 1))
                ranks.append(rank(jnp.concatenate([pol[:, :1], out["policy"].astype(jnp.float32)], 1)))
            return jnp.stack(wins, 1), jnp.stack(ranks, 1)

        def line(p, whole, fz, tokens, lots):
            """A line of LINE half-moves from every position, always one of the three moves that the whole judge likes best there, by lot (n, LINE). -> (n, LINE, 1 + kinds, 3): the win chances on the boards
            after these three, by the whole judge and by every short one, which has only remembered what it understood itself; and which of them there are."""
            n, t, p = tokens.shape[0], tokens.astype(jnp.int32), [ready(q) for q in p]
            row, z = jnp.arange(n), net(fz, "encode", t)
            memory, r = start(whole, fz, t, z)
            may = allowed(fz, z)

            def further(state, lot):
                z, likes, memory, last, alive = state
                top, mv = jax.lax.top_k(likes, 3)
                there = alive[:, None] & jnp.isfinite(top)
                z3, moves = net(fz, "step", [several(z, 3), mv.reshape(-1)]), jnp.stack([mv.reshape(-1), several(last, 3)], 1)
                may3 = allowed(fz, z3)
                r = judge_(whole, z3, may3)
                at = 3 * row + jnp.minimum((lot * there.sum(1)).astype(jnp.int32), jnp.maximum(there.sum(1) - 1, 0))
                wins, now = [m.wp(r["value"].astype(jnp.float32))], []
                for q, kind, old in zip(p, self.kinds, memory):
                    s = short_(q, kind, z3, several(old, 3), moves, may3)
                    wins.append(m.wp(s["value"].astype(jnp.float32)))
                    now.append(handed_on(s["kept"][at], old))
                there &= may3.any(-1).reshape(n, 3)
                new = (z3[at], jnp.where(may3, r["policy"].astype(jnp.float32), -jnp.inf)[at], now, mv.reshape(-1)[at], there.reshape(-1)[at])
                return new, (jnp.stack([x.reshape(n, 3) for x in wins], 1), there)
            last, alive = jnp.full(n, -1, jnp.int32), jnp.ones(n, bool)
            if m.n_dev > 1:
                last, alive = jax.lax.pcast((last, alive), ("b",), to="varying")
            wins, there = jax.lax.scan(further, (z, jnp.where(may, r["policy"].astype(jnp.float32), -jnp.inf), [memory] * len(p), last, alive), lots.T)[1]
            return wins.swapaxes(0, 1), there.swapaxes(0, 1)

        def pictured(say):
            """What a picture costs in play: the move is played, the board is read, a judge says who is winning and names the likeliest moves."""
            def f(q, whole, fz, z, memory, moves):
                z = net(fz, "step", [z, moves[:, 0]])
                look, rules = net(fz, "read", z), net(fz, "rules", z)
                may = look["legal"] + rules["legal"] > 0
                r = say(q, whole, z, memory, moves, may)
                top, likely = jax.lax.top_k(jnp.where(may, r["policy"], -jnp.inf), 6)
                return z, r["kept"], m.wp(r["value"]), top, likely, net(fz, "check", z)[:, 0] + rules["check"], look["board"].argmax(-1).astype(jnp.int8)
            return f
        self._pictured = {"whole": pictured(lambda q, whole, z, memory, moves, may: judge_(whole, z, may)),
                          "short": pictured(lambda q, whole, z, memory, moves, may: short_(ready(q), self.kinds[0], z, memory, moves, may))}
        self._train, self._sums = jax.jit(train), jax.jit(m.mapped(sums, 2, 1, whole=True) if m.n_dev > 1 else sums)
        self._pull = jax.jit(lambda p, weights, fz, whole, b: length(jax.tree.map(lambda x: x.astype(jnp.float32) / 1024, taught(p, jnp.full(len(p), 1024.0, jnp.float32), weights, fz, whole, b)[0])))
        self._grade, self._line, self._pictures = m.split(grade, 3), m.split(line, 3), pictures
        self._agree, self.updates = first_copy(m.mapped) if m.n_dev > 1 else None, 0

    # ------------------------------------------------------------------ beginning
    def begin(self, batches, ridge: float = 1e-3) -> dict:
        """Calculates the ways in from some batches and lets every short judge begin with the whole one's last blocks. -> for each, the share of the state there that its way in does not meet."""
        add, missed, first, cuts = None, {}, [], np.cumsum(self.sizes)
        for b in batches:
            x = [np.asarray(v, np.float64) for v in self._jax.device_get(self._sums(self.m.fz, self.whole, self.spread(b)))]
            add = x if add is None else [u + v for u, v in zip(add, x)]
        xx, xy, yy, y, n = add
        for kind in self.kinds:
            *given, picture = KINDS[kind.split("*")[0]]
            use = np.repeat(np.array([picture, *given, 1, 1], bool), self.sizes)
            way, off = way_in(xx, xy, float(yy), use, ridge)
            missed[kind] = off / max(float(yy) - (y * y).sum() / max(float(n), 1), 1e-12)
            first.append(first_weights(self.short, self.m.judge_net, self.arrays, [way[:cuts[0]], way[cuts[0]:cuts[2]], way[cuts[2]:cuts[3]], way[cuts[3]:]]))
        self.take(first)
        return missed

    def take(self, weights):
        """weights: for every short judge its arrays. The lesson begins with them."""
        jax = self._jax
        self.p = jax.device_put([[np.asarray(x, np.float32) for x in one] for one in weights], self.m.same)
        zeros = [[np.zeros(x.shape, np.float32) for x in one] for one in weights]
        self.opt = jax.device_put([(z, z, np.zeros((), np.int32), np.float32(2.0 ** 13 if self.half else 1.0), np.zeros((), np.int32)) for z in zeros], self.m.same)

    # ------------------------------------------------------------------ learning
    def spread(self, b: dict) -> dict:
        return self._jax.device_put(b, self.m.spread)

    def update(self, b: dict, rate: float) -> list[dict]:
        """One step; for every short judge the numbers of its lessons, still on the device."""
        if self._agree and self.updates % 100 == 0:                     # graphics cards round in their own ways (chessr/schoollearn.py)
            self.p, self.opt = self._agree((self.p, self.opt))
        self.updates += 1
        self.p, self.opt, log = self._train(self.p, self.opt, self.weights, self.m.fz, self.whole, b, np.float32(rate) * self.faster)
        return log

    def pulls(self, b: dict) -> dict:
        """How hard each lesson pulls at every short judge: the length of its gradient, as much as it counts."""
        return {c: [float(x) for x in self._pull(self.p, np.where(np.arange(len(LESSONS)) == i, self.weights, 0).astype(np.float32), self.m.fz, self.whole, b)] for i, c in enumerate(LESSONS)}

    # ------------------------------------------------------------------ looking
    def _look(self, f, rows, size, p=None):
        n, out = len(rows[0]), []
        for i in range(0, n, size):
            x = [r[i:i + size] for r in rows]
            x = [np.concatenate([r, np.repeat(r[:1], size - len(r), 0)]) if len(r) < size else r for r in x]
            out.append(self._jax.device_get(f(p or self.p, self.whole, self.m.fz, *x)))
        return [np.concatenate(x)[:n] for x in zip(*out)]

    def grade(self, rows: dict, size: int = 64, others: dict | None = None) -> dict:
        """-> {"whole" or a short judge's kind: {"win": (n, 11), "rank": (n, 11)}}, as scripts/train_base.py's `report` wants them. others: a name -> other weights for every kind, "kind, name" in the answer."""
        others = others or {}
        win, rank = self._look(self._grade, [rows[k] for k in ("tokens", "moves", "best", "over")], size, [*self.p, *(q for p in others.values() for q in p)])
        return {name: {"win": win[:, i], "rank": rank[:, i]} for i, name in enumerate(("whole", *self.kinds, *(f"{k}, {o}" for o in others for k in self.kinds)))}

    def line(self, tokens, lots, size: int = 64) -> tuple[np.ndarray, np.ndarray]:
        return tuple(self._look(self._line, (tokens, lots), size))

    def pictured(self, which: str):
        """A compiled program: (z, memory, moves), rows for all devices -> a picture of each by the "whole" judge or by the first of the short ones ("short")."""
        f = self.m.split(self._pictured[which], 3)
        return lambda z, memory, moves: f(self.p[0], self.whole, self.m.fz, z, memory, moves)

    def apart(self) -> float:
        """The largest difference between the devices' copies of the weights: 0, or what a hundred steps make of rounding."""
        return max((float(np.abs(np.asarray(c.data) - np.asarray(w.addressable_shards[0].data)).max()) for one in self.p for w in one for c in w.addressable_shards[1:]), default=0.0)

    def save(self, folder):
        for kind, p in zip(self.kinds, self._jax.device_get(self.p)):
            np.savez(folder / f"{kind.replace('*', '_by_')}.npz", blocks=self.blocks, keep=np.array(self.keep), **{f"a{i}": np.asarray(x, np.float32) for i, x in enumerate(p)})


def drift(wins, there) -> dict:
    """wins (n, LINE, 1 + kinds, 3), there (n, LINE, 3) of `RecallLearner.line` -> for every short judge, half-move by half-move: how far it is from the whole one about how three rivals compare, and
    about a board by itself; and how many lines are that long."""
    off, w = wins[:, :, 1:] - wins[:, :, :1], there[:, :, None]                                  # (n, LINE, kinds, 3)
    among = off - np.where(w, off, 0).sum(-1, keepdims=True) / np.maximum(w.sum(-1, keepdims=True), 1)

    def rms(x, w):
        w = np.broadcast_to(w, x.shape)
        return np.sqrt(np.where(w, x ** 2, 0).sum((0, 3)) / np.maximum(w.sum((0, 3)), 1)).T        # (kinds, LINE)
    return {"between": rms(among, w & (w.sum(-1, keepdims=True) > 1)), "board": rms(off, w), "lines": there.any(-1).sum(0)}
