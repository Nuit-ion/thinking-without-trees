"""Learning from its own dreams (docs/IMAGINATION.md, step 3a).

DreamLearner holds the frozen eye, imagination and readers, and the judge that learns. `act` dreams about a whole
batch of positions in one compiled call (the same look-ahead as chessr/dreamer.py, with no chess rules after the
root) and returns the softened policy the dream arrives at; `update` teaches the judge that policy and the
lambda-return of the games, half of the time from boards it pictured itself.

Memory keeps, per game, how often each board was on the table, so that a pictured third repetition is a draw.
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from . import encoding as enc
from .arena import MAX_LEGAL

N_TWICE = 8                                   # boards seen twice so far that a game can pass along
BACK = 3                                      # a lesson may start up to this many half-moves earlier
_TABLE = np.random.default_rng(68).integers(0, 2 ** 32, (2, 67, 16), dtype=np.uint32)


def board_hash(seen: np.ndarray) -> np.ndarray:
    """(n, 67) squares, castling, en passant, side -> (n, 2) uint32."""
    with np.errstate(over="ignore"):
        return np.stack([t[np.arange(67), seen].sum(-1, dtype=np.uint32) for t in _TABLE], -1)


class Memory:
    """Boards seen per game. In games against Stockfish the model is not asked about the boards after its own
    moves; those are taken from its own picture of them."""

    def __init__(self):
        self.count, self.last = defaultdict(lambda: defaultdict(int)), {}

    def look(self, uid, tokens) -> np.ndarray:
        """Adds the boards on the table; returns the hashes of boards seen twice, (n, N_TWICE, 2), zero-padded."""
        seen = np.concatenate([tokens[:, :66], tokens[:, 67:] & 1], 1)
        h, out = board_hash(seen), np.zeros((len(uid), N_TWICE, 2), np.uint32)
        for i, u in enumerate(uid.tolist()):
            c, side = self.count[u], int(seen[i, 66])
            if u in self.last and self.last[u][0] == side:
                assert self.last[u][1], "asked again without having been told where its last move led (moved)"
                c[self.last[u][1]] += 1
            c[(int(h[i, 0]), int(h[i, 1]))] += 1
            self.last[u] = (side, None)
            twice = [k for k, v in c.items() if v >= 2][-N_TWICE:]
            if twice:
                out[i, :len(twice)] = twice
        return out

    def moved(self, uid, after):
        """The pictured boards after the model's moves (n, 2)."""
        for i, u in enumerate(uid.tolist()):
            self.last[u] = (self.last[u][0], (int(after[i, 0]), int(after[i, 1])))

    def forget(self, uid):
        self.count.pop(uid, None)
        self.last.pop(uid, None)


def chorus(judges: list):
    """Several judges as one: the average of their win chances and of the logarithms of their move chances."""
    import keras
    from keras import layers, ops
    x = judges[0].input
    for i, j in enumerate(judges):
        j.name = f"judge_{i}"                                         # they come with the same one
    said = [j(x) for j in judges]
    chance = layers.Average(dtype="float32")([layers.Softmax(dtype="float32")(s["value"]) for s in said])
    moves = layers.Average(dtype="float32")([s["policy"] for s in said])
    value = layers.Lambda(lambda v: ops.log(ops.maximum(v, 1e-12)), dtype="float32", name="as_logits")(chance)
    return keras.Model(x, {"value": value, "policy": moves, "feat": said[0]["feat"]})


class DreamLearner:
    def __init__(self, base, run, precision: str = "float32", lr: float = 5e-5, warmup: int = 200, value_weight: float = 0.5,
                 imagined: float = 0.5, lines: int = 4, replies: int = 2, plies: int = 3, trust: float = 0.02, seed: int = 0,
                 decay: float = 0.01, valuer=None, answers: int = 1, rules=None, lead: bool | None = None, related: bool | None = None,
                 related_judge: bool = False, wide: bool | None = None, wide_judge: bool = False, think=None, eyes: bool = True, recall=None):
        """valuer: None, or a second judge that gives the win chances in dreams (step 4): "copy" of the old one, or the
        path of its weights (JudgeLearner.save), or several paths: judges that answer with one voice (`chorus`). The moves the
        dream follows and the judge's state stay the old judge's.
        lead: True, the second judge also says which moves the dream follows (step 7); the first one only lends the planner its
        eyes: its last state, and how much the two disagree. False: as without it, but the same compiled dream (`other`).
        answers: how many moves of our own `tree` tries after every reply (step 6); the best of them counts.
        rules: None, or the path of a closer look at what is allowed on a pictured board (step 6b, scripts/train_rules.py).
        related: do the second judge's blocks know how squares lie to each other (step 8)? None: as its file says. True: also if it has no use for
        it, so that it can be exchanged for one that has (`other`). related_judge: the first judge has them, all zero (chessr/schoollearn.py).
        wide, wide_judge: the same for a judge twice as wide (step 9).
        think: None, or (rule, rounds): `tree` thinks on from its last boards so many times (chessr/thinking.py), or also comes back to a board for other moves (chessr/wider.py).
        eyes: False, there is no planner that needs the first judge's eyes, and the second one leads: the first one is not asked at all, `tree` says zero for what it would have seen.
        The rule of `think` may look at more candidates than there are lines: `tree` then says of all of them what they are worth ("ok": of those that may be played).
        recall: None, or the file of a short judge that remembers (chessr/recall.py). Then the second judge only looks at the position on the table, and once at the same one with the other side to
        move; every board after a move is judged by the short one, from what was understood on the boards before. Only for `tree`, with eyes=False."""
        import jax
        import jax.numpy as jnp
        from jax.scipy.special import erf
        from jax.sharding import Mesh, NamedSharding, PartitionSpec

        from . import thinking, wider
        from . import recall as remembering
        from .dreamer import build_check
        from .imagine import build_read, build_step, has_relations, is_wide, judge_arrays, load_rules, split
        from .rl import load_for_rl
        run = Path(run)
        cfg = json.loads((run / "config.json").read_text())
        self.model = load_for_rl(base, precision)
        encode, judge = split(self.model, cfg["cut"], related_judge, wide_judge)
        self.related_judge = related_judge
        d = encode.output.shape[-1]
        step, read, check = build_step(d, 8, cfg["blocks"]), build_read(d), build_check(d)
        for n, net in (("step", step), ("read", read), ("check", check)):
            net.load_weights(run / f"{n}.weights.h5")
        self._jax, self.judge_net, self.lines = jax, judge, lines
        mesh = Mesh(np.array(jax.devices()), ("b",))
        self.spread, same = NamedSharding(mesh, PartitionSpec("b")), NamedSharding(mesh, PartitionSpec())
        self.mesh, self.same, self.n_dev = mesh, same, len(jax.devices())

        def put(vs):
            return jax.device_put([np.asarray(v.value) for v in vs], same)
        self.fz = {n: put(net.variables) for n, net in (("encode", encode), ("step", step), ("read", read), ("check", check))}
        judge.trainable = True
        assert not judge.non_trainable_variables
        self.tv = put(judge.trainable_variables)
        nets = {"encode": encode, "step": step, "read": read, "check": check}
        if valuer is not None:
            judges = []
            for path in valuer if isinstance(valuer, (list, tuple)) else [valuer]:
                judges.append(split(load_for_rl(base, precision), cfg["cut"], path != "copy" and has_relations(path) if related is None else related,
                                    path != "copy" and is_wide(path) if wide is None else wide)[1])
                if path != "copy":
                    for v, x in zip(judges[-1].variables, judge_arrays(judges[-1], path)):
                        v.assign(x)
            nets["valuer"] = self.valuer_net = judges[0] if len(judges) == 1 else chorus(judges)
            self.fz["valuer"] = put(self.valuer_net.variables)
        assert think is None or lead                                                          # only the judge that leads is asked about thoughts
        assert eyes or lead and valuer is not None
        if recall is not None:
            assert not eyes and len(judges) == 1
            nets["short"], nets["valuer"] = remembering.load_short(recall, self.valuer_net)
            self.fz["short"] = put(nets["short"].variables)
        known = getattr(think[0], "candidates", lines) if think else lines                    # moves that the player may choose from
        assert known >= lines
        self.think, self.eyes = think, eyes
        if lead is not None:
            assert valuer is not None
            self.fz["lead"] = jax.device_put(np.bool_(lead), same)
        if rules is not None:
            nets["rules"] = load_rules(rules, d)
            self.fz["rules"] = put(nets["rules"].variables)
        zeros = jax.device_put([np.zeros(v.shape, np.float32) for v in judge.trainable_variables], same)
        half = precision == "mixed_float16"
        self.ov = (zeros, zeros, jnp.zeros((), jnp.int32), jnp.float32(2.0 ** 15 if half else 1.0), jnp.zeros((), jnp.int32))
        self.key = jax.random.PRNGKey(seed)
        bins = judge.output["value"].shape[-1]
        centers = (jnp.arange(bins) + 0.5) / bins
        edges, sigma = jnp.linspace(0, 1, bins + 1), 0.75 / bins
        table = jnp.asarray(_TABLE)

        def net(fz, name, x):
            n = nets[name]
            k = len(n.trainable_variables)
            assert len(n.variables) == k + len(n.non_trainable_variables)
            own = {id(v): a for v, a in zip(n.variables, fz[name])}
            return n.stateless_call([own[id(v)] for v in n.trainable_variables], [own[id(v)] for v in n.non_trainable_variables], x)[0]

        def mask_of(ids):
            n = ids.shape[0]
            ids = ids.astype(jnp.int32)
            m = jnp.zeros((n, enc.N_MOVES + 1), jnp.float32)
            return m.at[jnp.arange(n)[:, None], jnp.where(ids >= 0, ids, enc.N_MOVES)].set(1.0)[:, :-1]

        def judged(tv, z, mask, fz=None, alone=False):
            """Which moves deserve a dream, who is winning; for the planner the first judge's last state, and by how much it likes
            the board better than the second one. alone: only the second judge is asked, and the planner gets nothing."""
            if alone:
                s = net(fz, "valuer", [z, mask])
                return s["policy"], s["value"], None, None
            r = s = judge.stateless_call(tv, [], [z, mask])[0]
            if fz is not None and "valuer" in fz:
                s = net(fz, "valuer", [z, mask])
            policy = jnp.where(fz["lead"], s["policy"], r["policy"]) if fz is not None and "lead" in fz else r["policy"]
            return policy, s["value"], r["feat"], wp(r["value"]) - wp(s["value"])

        def wp(v):
            return (jax.nn.softmax(v, -1) * centers).sum(-1)

        def rulebook(fz, z):
            """What the picture shows, which moves seem allowed there, logit that the side to move is in check."""
            s, c = net(fz, "read", z), net(fz, "check", z)[:, 0]
            if "rules" not in fz:
                return s, s["legal"] > 0, c
            r = net(fz, "rules", z)
            return s, s["legal"] + r["legal"] > 0, c + r["check"]

        def picture(tv, fz, z, mv, twice, alone=False):
            """As Dreamer.picture, plus: is the game over in the picture, and the picture's hash. alone: see `judged`."""
            z = net(fz, "step", [z, mv])
            s, legal, in_check = rulebook(fz, z)
            logits, v, _, _ = judged(tv, z, legal.astype(jnp.float32), fz, alone)
            return z, *outcome(s, legal, in_check, logits, v, twice)

        def remembered(fz, z, mv, twice):
            """The same by the short judge. z: what is handed along a line, {"z": the picture, "memory": what was understood so far, "last": the last move}. And what it says about who is winning."""
            new = net(fz, "step", [z["z"], mv])
            s, legal, in_check = rulebook(fz, new)
            r = net(fz, "short", [new, z["memory"], jnp.stack([mv, z["last"]], 1), legal.astype(jnp.float32)])
            return {"z": new, "memory": remembering.handed_on(r["kept"], z["memory"]), "last": mv}, *outcome(s, legal, in_check, r["policy"], r["value"], twice), r["value"]

        def outcome(s, legal, in_check, logits, v, twice):
            stuck = ~legal.any(-1)
            v = jnp.where(stuck, jnp.where(in_check > 0, 0.0, 0.5), wp(v))
            seen = jnp.concatenate([s["board"].argmax(-1)] + [s[k].argmax(-1)[:, None] for k in ("castling", "ep", "side")], 1)
            h = table[:, jnp.arange(67), seen].sum(-1, dtype=jnp.uint32).T                    # (n, 2)
            third = ((h[:, None] == twice).all(-1) & (twice != 0).any(-1)).any(-1)
            return jnp.where(legal, logits, -jnp.inf), jnp.where(third, 0.5, v), stuck | third, legal.sum(-1), h

        def dream(tv, fz, tokens, legal, twice):
            """candidates (n, L), log policy of the legal moves (n, 218), outcome per candidate, hash after it."""
            n, L, R = tokens.shape[0], lines, replies
            assert answers == 1                                                               # only `tree` tries several
            z = net(fz, "encode", tokens.astype(jnp.int32))
            logits, v0, _, _ = judged(tv, z, mask_of(legal), fz)
            there = legal >= 0
            lp = jnp.where(there, jnp.take_along_axis(logits, jnp.maximum(legal, 0).astype(jnp.int32), 1), -jnp.inf)
            lp = jax.nn.log_softmax(lp, -1)
            top, slot = jax.lax.top_k(lp, L)                                                  # slots in the legal list
            ok = jnp.isfinite(top)                                                            # fewer legal moves than L
            mv = jnp.take_along_axis(legal, slot, 1).astype(jnp.int32)

            def rep(x, k):
                return jnp.repeat(x, k, 0)
            z, lg, v, over, n_legal, h = picture(tv, fz, rep(z, L), jnp.maximum(mv, 0).reshape(-1), rep(twice, L))
            after = h.reshape(n, L, 2)
            value = 1 - v                                                                     # (n L,), for the root's side
            if plies > 1:
                _, r = jax.lax.top_k(lg, R)                                                   # (n L, R)
                real = (jnp.arange(R) < n_legal[:, None]) | (over[:, None] & (jnp.arange(R) == 0))
                value, done, z = rep(value, R), rep(over, R), rep(z, R)
                nxt, tw = r.reshape(-1), rep(rep(twice, L), R)
                for p in range(1, plies):
                    z, lg, v, over, _, _ = picture(tv, fz, z, nxt, tw)
                    value = jnp.where(done, value, v if p % 2 else 1 - v)
                    done, nxt = done | over, lg.argmax(-1)
                value = jnp.where(real.reshape(-1), value, jnp.inf).reshape(n * L, R).min(-1)
            return slot, ok, lp, value.reshape(n, L), after, wp(v0)

        @jax.jit
        def act(tv, fz, key, tokens, legal, twice, greedy):
            slot, ok, lp, q, after, v0 = dream(tv, fz, tokens, legal, twice)
            top = jnp.take_along_axis(lp, slot, 1)
            w = jax.nn.softmax(jnp.where(ok, top, -jnp.inf), -1)
            mean = (w * jnp.where(ok, q, 0.0)).sum(-1, keepdims=True)                         # moves not dreamt about
            row = jnp.arange(len(slot))[:, None]
            gain = jnp.zeros_like(lp).at[row, slot].add(jnp.where(ok, q - mean, 0.0))
            pi = jax.nn.log_softmax(lp + gain / trust, -1)
            best = jnp.where(ok, q + trust * top, -jnp.inf).argmax(-1)
            pick = jnp.where(greedy, jnp.take_along_axis(slot, best[:, None], 1)[:, 0], jax.random.categorical(key, pi, axis=-1))
            at = jnp.take_along_axis(pi, slot, 1)                                             # outcome expected from here
            share = jax.nn.softmax(jnp.where(ok, at, -jnp.inf), -1)
            value = (share * jnp.where(ok, q, 0.0)).sum(-1)
            here = slot == pick[:, None]                                                      # the board after the move
            h = jnp.where(here.any(-1)[:, None], jnp.take_along_axis(after, here.argmax(-1)[:, None, None], 1)[:, 0], 0)
            move = jnp.take_along_axis(legal, pick[:, None], 1)[:, 0].astype(jnp.int16)
            return move, jnp.exp(pi).astype(jnp.float16), value.astype(jnp.float32), v0.astype(jnp.float32), h, q, slot

        def tree(tv, fz, tokens, legal, twice, leaves=False, count=False):
            """The same dream, every board of it: what chessr/planner.py reads. Boards in the order root, after each
            candidate (L), after each reply (L R), after each answer of ours (L R A). A candidate is worth what its worst
            reply leaves us, a reply what our best answer makes of it. line: for every board the log probability of the
            move that led there / 3; how far it is from deciding: the outcome of a reply above the worst one's, of an
            answer below the best one's, of the judge's first look above the candidate's; and by how much the old judge
            likes it better than the second one (where they differ, both are often wrong). leaves=True adds what
            `extend` needs to dream on from each of the L R line endings (step 5). count=True adds how many boards were pictured for each position."""
            n, L, R, A = tokens.shape[0], lines, replies, answers
            glance = getattr(think[0], "glance", 0.0) if think else 0.0                        # does it look at their six likeliest replies before it goes on with three (wider.Rule)?
            assert plies == 3 and (A == 1 or not leaves) and (recall is None or not leaves)

            def rep(x, k):
                return jax.tree.map(lambda y: jnp.repeat(y, k, 0), x)

            def see(z, mv, tw, alone=False):
                if recall is None:
                    z, lg, v, over, k, h = picture(tv, fz, z, mv, tw, alone)
                    _, s, f, doubt = look_again(z, alone)
                else:
                    (z, lg, v, over, k, h, s), f, doubt = remembered(fz, z, mv, tw), None, None
                off = jnp.sqrt((jax.nn.softmax(s, -1) * (centers - wp(s)[:, None]) ** 2).sum(-1))        # how unsure the judge is; 0: the game is over
                return z, lg, v, over, k, h, (f, None if alone else jnp.where(over, 0.0, doubt), jnp.where(over, 0.0, jnp.maximum(off, 1e-3)))

            def look_again(z, alone):                # the judge's last state; the compiler merges it with picture's call
                return judged(tv, z, rulebook(fz, z)[1].astype(jnp.float32), fz, alone)
            root = z = net(fz, "encode", tokens.astype(jnp.int32))
            if recall is None:
                logits, v0, f0, d0 = judged(tv, z, mask_of(legal), fz, not eyes)
            else:
                r = net(fz, "valuer", [jnp.concatenate([z, net(fz, "encode", remembering.passed(tokens.astype(jnp.int32)))]), jnp.concatenate([mask_of(legal), jnp.ones((n, enc.N_MOVES), jnp.float32)])])
                logits, v0 = r["policy"][:n], r["value"][:n]
                root = z = {"z": z, "memory": remembering.at_the_table(r["kept"][:n], r["kept"][n:]), "last": jnp.where(tokens[:, 0] < 0, 0, -1)}        # -1 for every position: no move yet; see chessr/wider.py, _room
            lp = jnp.where(legal >= 0, jnp.take_along_axis(logits, jnp.maximum(legal, 0).astype(jnp.int32), 1), -jnp.inf)
            lp = jax.nn.log_softmax(lp, -1)
            top_all, slot = jax.lax.top_k(lp, known)
            ok_all, mv_all = jnp.isfinite(top_all), jnp.take_along_axis(legal, slot, 1).astype(jnp.int32)
            top, ok, mv = top_all[:, :L], ok_all[:, :L], mv_all[:, :L]
            z, lg, v1, over1, n_legal, h, (f1, d1, e1) = see(rep(z, L), jnp.maximum(mv, 0).reshape(-1), rep(twice, L), not eyes)
            z1, lg1 = z, lg
            Q = 2 * R if glance else R
            _, rr = jax.lax.top_k(jax.nn.log_softmax(lg, -1) if glance else lg, Q)
            p2 = jnp.take_along_axis(jax.nn.log_softmax(lg, -1), rr, 1)
            real = ok.reshape(-1)[:, None] & ~over1[:, None] & (jnp.arange(Q) < n_legal[:, None])
            tw = rep(rep(twice, L), R)
            boards2 = see(rep(z, Q), rr.reshape(-1), rep(rep(twice, L), Q), not eyes)
            if glance:
                order = wider.by_glance(boards2[2].reshape(-1, Q), jnp.where(real, p2, jnp.nan), glance, jnp)
                rr, p2, real = (jnp.take_along_axis(x, order[:, :R], 1) for x in (rr, p2, real))
                three = (Q * jnp.arange(n * L)[:, None] + order[:, :R]).reshape(-1)
                boards2 = jax.tree.map(lambda x: x[three], boards2)
            z, lg, v2, over2, n_own, _, (f2, d2, e2) = boards2
            p2 = p2.reshape(-1)
            _, best = jax.lax.top_k(lg, A)                                                     # (n L R, A)
            p3 = jnp.take_along_axis(jax.nn.log_softmax(lg, -1), best, 1)
            z, lg3, v3, over3, n_last, _, (f3, d3, e3) = see(rep(z, A), best.reshape(-1), rep(tw, A), not eyes)
            if not eyes:
                (f0, d0), (f1, d1), (f2, d2), (f3, d3) = ((jnp.zeros((k, *judge.output["feat"].shape[1:]), jnp.float32), jnp.zeros(k)) for k in (n, n * L, n * L * R, n * L * R * A))
            there2 = real.reshape(-1)
            there3 = (there2 & ~over2)[:, None] & (jnp.arange(A) < n_own[:, None])
            a, b, d = 1 - v1, v2, (1 - v3).reshape(-1, A)                          # for the player
            if think is not None:                                                  # the last boards get the win chances that come of thinking on from them
                assert (L, R, A) == (thinking.C, thinking.R, thinking.A)

                second = isinstance(think[0], wider.Rule)                          # does it also come back to a board, for the next three moves there?
                assert second or known == L and recall is None
                M = 2 * R if second else R

                def likeliest(lg, count, over):
                    p, first = jax.lax.top_k(jax.nn.log_softmax(lg, -1), M)
                    return first, jnp.where((jnp.arange(M) < count[:, None]) & ~over[:, None], p, jnp.nan)

                def look(z, mv, k):                                                # k: so many rows for each position, or each row's position
                    z, lg, v, over, count, _, (_, _, e) = see(z, mv, rep(twice, k) if isinstance(k, int) else twice[k], alone=True)       # the second judge leads; what the first one thinks of a thought nobody asks
                    return z, *likeliest(lg, count, over), v, e

                def level(there, shape, *x):
                    return (jnp.where(there, y.reshape(there.shape), jnp.nan).reshape(n, *shape) for y in x)
                V0, D0 = level(ok, (L,), a, e1)
                V1, D1, P1 = level(there2, (L, R), b, e2, p2)
                V2, D2, P2 = level(there3, (L, R, A), d, e3, p3)
                first, p = likeliest(lg3, n_last, over3 | ~there3.reshape(-1))
                if second:
                    first1, p1 = likeliest(lg1, n_legal, over1 | ~ok.reshape(-1))
                    if glance:
                        first1, p1 = (jnp.take_along_axis(x, order, 1) for x in (first1, p1))
                    _, own = likeliest(lg, n_own, over2 | ~there2)
                    parts, after = [[z1, first1, p1, V0, D0], [z, first, p, V2.reshape(n, -1), D2.reshape(n, -1)]], [h]
                    if known > L:                                                  # a glance at the boards after the other candidates
                        rest, there = known - L, ok_all[:, L:]
                        zx, lgx, vx, overx, n_x, hx, (_, _, ex) = see(rep(root, rest), jnp.maximum(mv_all[:, L:], 0).reshape(-1), rep(twice, rest), alone=True)
                        parts.insert(1, [zx, *likeliest(lgx, n_x, overx | ~there.reshape(-1)), *level(there, (rest,), 1 - vx, ex)])
                        after.append(hx)
                    zs, firsts, ps, vs, ds = zip(*parts)

                    def theirs(x):                                                 # after the candidates, then after our answers
                        return jax.tree.map(lambda *same: jnp.concatenate([y.reshape(n, -1, *y.shape[1:]) for y in same], 1), *x)
                    dreamt = wider.Mind(jnp.concatenate(vs, 1), jnp.concatenate(ds, 1), theirs(ps), jnp.where(jnp.isfinite(p1[:, 0]).reshape(n, L), jnp.arange(L), -1), jnp.zeros((n, L), jnp.int32), V1, D1,
                                        own.reshape(n, L, R, M))
                    chances = jnp.where(ok_all, top_all, -jnp.inf)
                    settled, pictured = wider.go_on(dreamt, chances, theirs(zs), theirs(firsts), look, *think)
                    on = jnp.isfinite(pictured.v[:, known + L * R * A:]).sum(1) + jnp.isfinite(pictured.v1[:, L:]).sum((1, 2)) + ok_all[:, L:].sum(1)
                    if glance:                                                     # where a thought started, the other three were looked at, too
                        others = jnp.isfinite(pictured.p[jnp.arange(n)[:, None], jnp.maximum(pictured.at, 0), R:]).sum(-1)
                        on = on + jnp.where((pictured.at >= 0) & (pictured.way == 0), others, 0).sum(1)
                    thought = thinking.Settled(settled.last[:, :L], settled.last[:, known:], None)
                else:
                    last = {"z": z.reshape(n, L * R * A, *z.shape[1:]), "moves": first.reshape(n, L * R * A, R), "p": p.reshape(n, L * R * A, R)}
                    thought, pictured = thinking.go_on(thinking.Dream(V0, V1, V2, D0, D1, D2, P1, P2), jnp.where(ok, top, -jnp.inf), last, look, *think)
                    on = sum(jnp.isfinite(pictured[k]).reshape(n, -1).sum(1) for k in ("v1", "v2") if pictured)
                d = jnp.where(there3, thought.last[:, :L * R * A].reshape(d.shape), d)
            c = jnp.where(over2, v2, jnp.where(there3, d, -jnp.inf).max(-1))
            end = jnp.where(there2, c, jnp.inf).reshape(n * L, R).min(-1)
            q = jnp.where(over1, a, end).reshape(n, L)
            if think is not None:
                q = jnp.where(ok, thought.worth, q)
            gap = (jnp.where(ok, a.reshape(n, L) - q, 0.0), jnp.where(there2, c - rep(end, R), 0.0), jnp.where(there3, d - c[:, None], 0.0))
            chance = (jnp.where(ok, top, 0.0), jnp.where(there2, p2, 0.0), jnp.where(there3, p3, 0.0))
            doubt = (d0, jnp.where(ok, -d1.reshape(n, L), 0.0), jnp.where(there2, d2, 0.0), jnp.where(there3, -d3.reshape(-1, A), 0.0))

            def row(*x):
                return jnp.concatenate([y.reshape(n, -1) for y in x], 1)
            feat = jnp.concatenate([f.reshape(n, -1, *f.shape[1:]) for f in (f0, f1, f2, f3)], 1)
            more = {} if not leaves else {"leaf_z": z.reshape(n, L * R, *z.shape[1:]), "leaf_lg": lg3.reshape(n, L * R, -1),
                                          "leaf_tw": tw.reshape(n, L * R, *tw.shape[1:]), "leaf_out": jnp.where(there2, c, jnp.inf).reshape(n, L * R),
                                          "leaf_alive": (there3 & ~over3).reshape(n, L * R)}
            chosen = {"logp": jnp.where(ok, top, 0.0), "q": jnp.where(ok, q, 0.0), "ok": ok, "move": jnp.where(ok, mv, -1), "after": h.reshape(n, L, 2)}
            if known > L:
                may = jnp.isfinite(wider.choice(pictured, settled, chances, think[0], jnp))
                chosen = {"logp": jnp.where(may, top_all, 0.0), "q": jnp.where(may, settled.last[:, :known], 0.0), "ok": may, "move": jnp.where(may, mv_all, -1), "after": theirs(after)}
            if count:
                more["boards"] = row(jnp.ones(n, bool), ok, there2, there3).sum(1) + (0 if think is None else on)
            return more | chosen | {"feat": feat, "value": row(wp(v0), a, b, d), "there": row(jnp.ones(n, bool), ok, there2, there3), "over": row(jnp.zeros(n, bool), over1, over2, over3),
                    "line": jnp.stack([row(jnp.zeros(n), *chance) / 3, row(jnp.zeros(n), *gap), row(*doubt)], -1),
                    "replies": rr.reshape(n, L, R).astype(jnp.int32),
                    "best": best.reshape(n, L, R, *((A,) if A > 1 else ())).astype(jnp.int32)}

        def loss_fn(tv, fz, b):
            z = net(fz, "encode", b["tokens"].astype(jnp.int32))                              # up to BACK half-moves earlier
            for i in range(BACK):
                mv = b["before"][:, i].astype(jnp.int32)
                z = jnp.where((mv >= 0)[:, None, None], net(fz, "step", [z, jnp.maximum(mv, 0)]), z)
            logits, v, _, _ = judged(tv, jax.lax.stop_gradient(z), mask_of(b["legal"]))
            there = b["legal"] >= 0
            lp = jnp.where(there, jnp.take_along_axis(logits, jnp.maximum(b["legal"], 0).astype(jnp.int32), 1), -1e9)
            lp = jax.nn.log_softmax(lp, -1)
            pi = b["pi"].astype(jnp.float32)
            pi = pi / pi.sum(-1, keepdims=True)
            kl = jnp.where(pi > 0, pi * (jnp.log(jnp.maximum(pi, 1e-12)) - lp), 0.0).sum(-1)
            cdf = 0.5 * (1 + erf((edges - b["ret"][:, None]) / (sigma * np.sqrt(2.0))))
            t = cdf[:, 1:] - cdf[:, :-1]
            vl = -(t / t.sum(-1, keepdims=True) * jax.nn.log_softmax(v, -1)).sum(-1)
            im = (b["before"] >= 0).any(-1)
            same = lp.argmax(-1) == pi.argmax(-1)

            def mean(x, w):
                return (x * w).sum() / jnp.maximum(w.sum(), 1)
            return kl.mean() + value_weight * vl.mean(), {
                "kl_real": mean(kl, ~im), "kl_pictured": mean(kl, im), "value": vl.mean(), "same_move": same.mean(),
                "forecast_error": jnp.sqrt(((wp(v) - b["ret"]) ** 2).mean())}

        @jax.jit
        def train(tv, ov, fz, b):
            mu, nu, t, scale, good = ov

            def scaled(p):
                x, m = loss_fn(p, fz, b)
                return x * scale, m
            (_, m), g = jax.value_and_grad(scaled, has_aux=True)(tv)
            g = [x.astype(jnp.float32) / scale for x in g]
            norm = jnp.sqrt(sum(jnp.vdot(x, x) for x in g))
            ok, t1 = jnp.isfinite(norm), t + 1
            g = [x * jnp.minimum(1.0, 1.0 / (norm + 1e-9)) for x in g]
            mu1 = [0.9 * u + 0.1 * x for u, x in zip(mu, g)]
            nu1 = [0.98 * u + 0.02 * x * x for u, x in zip(nu, g)]
            c1, c2 = 1 - 0.9 ** t1, 1 - 0.98 ** t1
            rate = lr * jnp.minimum(1.0, t1 / max(warmup, 1))
            new = [w - rate * (u / c1 / (jnp.sqrt(v / c2) + 1e-8) + (decay * w if w.ndim > 1 else 0)) for w, u, v in zip(tv, mu1, nu1)]
            tv, mu, nu = ([jnp.where(ok, a, b) for a, b in zip(x, y)] for x, y in ((new, tv), (mu1, mu), (nu1, nu)))
            good = jnp.where(ok, good + 1, 0)
            if half:
                scale = jnp.where(ok, jnp.where(good >= 500, jnp.minimum(scale * 2, 2.0 ** 24), scale), jnp.maximum(scale / 2, 1.0))
            return tv, (mu, nu, jnp.where(ok, t1, t), scale, jnp.where(good >= 500, 0, good)), {**m, "grad": norm}
        def see_(tv, fz, z, mv, tw):
            """As tree's see: the picture after a move, and the judge's last state on it."""
            z, lg, v, over, k, h = picture(tv, fz, z, mv, tw)
            legal = rulebook(fz, z)[1].astype(jnp.float32)
            return z, lg, v, over, k, h, judge.stateless_call(tv, [], [z, legal])[0]["feat"]

        def extend(tv, fz, z, lg, tw):
            """Dream on from line endings (step 5): z, lg, tw of one ending per row, the opponent to move. The R most
            likely replies and our best move after each: boards (m, R) after the reply and after our move, their win
            chances for the player, the outcome of each reply for the player (inf where there is no such reply), and
            the new endings."""
            m, R = z.shape[0], replies
            _, rr = jax.lax.top_k(lg, R)
            there = jnp.arange(R)[None] < jnp.isfinite(lg).sum(-1)[:, None]
            tw = jnp.repeat(tw, R, 0)
            z4, lg4, v4, over4, _, _, f4 = see_(tv, fz, jnp.repeat(z, R, 0), rr.reshape(-1), tw)
            z5, lg5, v5, over5, _, _, f5 = see_(tv, fz, z4, lg4.argmax(-1), tw)
            r = lambda x: x.reshape(m, R, *x.shape[1:])
            over4, over5, v4, v5 = r(over4), r(over5), r(v4), r(v5)
            p = jnp.where(there, jnp.take_along_axis(jax.nn.softmax(lg, -1), rr, 1), 0.0)     # chance of each reply
            return {"feat": jnp.concatenate([r(f4), r(f5)], 1), "value": jnp.concatenate([v4, 1 - v5], 1),
                    "prob": p / jnp.maximum(p.sum(-1, keepdims=True), 1e-9),
                    "there": jnp.concatenate([there, there & ~over4], 1), "over": jnp.concatenate([over4, over5], 1),
                    "out": jnp.where(there, jnp.where(over4, v4, 1 - v5), jnp.inf), "alive": there & ~over4 & ~over5,
                    "z": r(z5), "lg": r(lg5), "tw": r(tw)}
        self._act, self._train, self.imagined, self.tree, self.extend = act, train, imagined, tree, extend
        self.net, self.mask_of, self.wp, self.picture = net, mask_of, wp, picture

    def other(self, valuer, lead: bool) -> dict:
        """The frozen parts with another second judge (its weights' path): the same compiled dream serves both. Needs `lead`."""
        from .imagine import judge_arrays
        w = judge_arrays(self.valuer_net, valuer)
        assert "lead" in self.fz and [x.shape for x in w] == [x.shape for x in self.fz["valuer"]] and (lead or self.think is None)
        return {**self.fz, "valuer": self._jax.device_put(w, self.same), "lead": self._jax.device_put(np.bool_(lead), self.same)}

    def split(self, f, same: int):
        """f(`same` arguments that every device gets whole, then arrays of rows) -> arrays of rows. Compiled; each device
        works on its own share of the rows, which must divide by the number of devices."""
        import inspect
        jax = self._jax
        if self.n_dev == 1:
            return jax.jit(f)
        g = jax.jit(self.mapped(f, same, len(inspect.signature(f).parameters) - same))
        return lambda *a: g(*a[:same], *jax.device_put(a[same:], self.spread))

    def mapped(self, f, same: int, rows: int, whole: bool = False):
        """f run by every device on its own share of the last `rows` arguments. Its results are rows again, or, with whole=True,
        already the same on all devices (summed over the axis "b")."""
        from jax.sharding import PartitionSpec as P
        try:
            from jax import shard_map
        except ImportError:
            from jax.experimental.shard_map import shard_map
        return shard_map(f, mesh=self.mesh, in_specs=(P(),) * same + (P("b"),) * rows, out_specs=P() if whole else P("b"))

    # ------------------------------------------------------------------ playing
    def act(self, tokens, legal, twice=None, greedy: bool = False):
        """Dream about every position: move, softened policy over the legal list, outcome, first look's forecast,
        hash of the board after the move, outcome and slot of each candidate. Rows must divide by the devices."""
        self.key, sub = self._jax.random.split(self.key)
        twice = np.zeros((len(tokens), N_TWICE, 2), np.uint32) if twice is None else twice
        put = self._jax.device_put
        return self._jax.device_get(self._act(self.tv, self.fz, sub, put(tokens, self.spread), put(legal, self.spread),
                                              put(twice, self.spread), greedy))

    # ------------------------------------------------------------------ learning
    def update(self, s: dict, batch: int, steps: int, rng: np.random.Generator) -> dict:
        """`steps` batches drawn from the samples of DreamRecorder.samples."""
        log, put = [], self._jax.device_put
        for _ in range(steps):
            i = rng.integers(0, len(s["ret"]), batch)
            back = np.where(rng.random(batch) < self.imagined, rng.integers(1, BACK + 1, batch), 0)
            back = np.minimum(back, s["chain"][i])
            j = i - back                                              # the samples of a chain stand one after another
            before = np.full((batch, BACK), -1, np.int16)
            for p in range(BACK):
                w = p < back
                before[w, p] = s["action"][j[w] + p]
            b = {"tokens": s["tokens"][j], "before": before, "legal": s["legal"][i], "pi": s["pi"][i], "ret": s["ret"][i]}
            self.tv, self.ov, m = self._train(self.tv, self.ov, self.fz, {k: put(v, self.spread) for k, v in b.items()})
            log.append(m)
        log = self._jax.device_get(log)
        out = {k: float(np.mean([x[k] for x in log])) for k in log[0] if k != "grad"}
        return {**out, "grad": float(np.median([x["grad"] for x in log])), "skipped": int(sum(not np.isfinite(x["grad"]) for x in log)),
                "updates": len(log)}

    def save(self, path):
        """An ordinary checkpoint of the whole model, as every other tool expects."""
        from .rl import save_model
        assert not self.related_judge, "the whole model has no place for relations: save_judge"
        for v, x in zip(self.judge_net.trainable_variables, self._jax.device_get(self.tv)):
            v.assign(x)
        save_model(self.model, path)


class DreamRecorder:
    """Keeps every dreamt move until its game is over, then hands out lessons."""

    KEYS = ("tokens", "legal", "action", "pi", "value", "first")

    def __init__(self):
        self.parts, self.results = [], {}

    def on_batch(self, uid, tokens, legal, action, pi, value, first):
        self.parts.append(dict(uid=uid.copy(), tokens=tokens.copy(), legal=legal.copy(), action=action, pi=pi, value=value, first=first))

    def on_game(self, r):
        self.results[r["uid"]] = r

    def samples(self, lam: float) -> dict:
        """Lessons of all finished games, in order of play; `ret` is the lambda-return of the mover, `chain` how
        many samples directly before this one are the half-moves directly before it (self-play only)."""
        from .rl import gae
        d = {k: np.concatenate([p[k] for p in self.parts]) for k in ("uid",) + self.KEYS}
        done = np.isin(d["uid"], np.fromiter(self.results, np.int64, len(self.results)))
        self.parts = [{k: v[~done] for k, v in d.items()}]
        d = {k: v[done] for k, v in d.items()}
        order = np.argsort(d["uid"], kind="stable")
        d = {k: v[order] for k, v in d.items()}
        side, ret, chain = d["tokens"][:, 67] & 1, np.empty(len(order), np.float32), np.zeros(len(order), np.int32)
        cuts = np.flatnonzero(np.diff(d["uid"])) + 1
        for a, b in zip(np.r_[0, cuts], np.r_[cuts, len(order)]):
            if a == b:
                continue
            r = self.results[int(d["uid"][a])]
            white = r["score"] if r["nodes"] == 0 or r["white"] else 1 - r["score"]
            for s in (0, 1):
                i = a + np.flatnonzero(side[a:b] == s)
                if len(i):
                    ret[i] = d["value"][i] + gae(d["value"][i], white if s == 0 else 1 - white, lam)
            if r["nodes"] == 0:
                chain[a:b] = np.arange(b - a)
        self.results = {}
        return {**{k: d[k] for k in self.KEYS}, "ret": np.clip(ret, 0.0, 1.0), "chain": np.minimum(chain, BACK)}
