"""A planner that dreams in loops and learns from winning (docs/IMAGINATION.md, step 5; chessr/looper.py).

LoopLearner holds the frozen dream and imagination and one or more planners ("arms"): planner A's network (chessr/planner.py,
its reading frozen) plus a loop module (chessr/looper.py). An arm's weights are one npz: a<i> and critic as planner A's,
b<i> the loop module's; a file without b<i> (planner A) gets a fresh loop module, whose outputs start at zero.

`act(..., k)` runs k loops: each time the arm chooses a line ending, the dream continues it, and the arm reads again; then it
chooses a move. What it read is stored, so learning (PPO, as in step 3c) needs no new dreams; the action is the whole of its
choices: where it looked each loop, and the move.
"""
from __future__ import annotations

import numpy as np

from .dreamlearn import DreamLearner
from .looper import B0, E0, L, R, Loop, cand_facts, make
from .planner import Plan
from .rl import gae

KEYS = ("seen", "value", "there", "over", "logp", "q", "ok")                      # the dream (loop 0), as planner A reads it
LOGS = ("pg", "critic", "kl", "clipped", "critic_error")
LOOPED = ("n_value", "n_there", "n_over", "n_cand", "n_pooled", "e_out", "e_alive", "e_cand", "parent", "done", "k")


class LoopLearner:
    def __init__(self, base, imagination, arms: dict, precision: str = "float32", temperature: float = 0.25, look_temperature: float = 1.0,
                 lr: float = 1e-4, clip: float = 0.2, critic_weight: float = 0.25, warmup: int = 100, seed: int = 0, K: int = 8,
                 micro: int = 4, rule: str = "min"):
        """arms: name -> path of its npz. micro: windows learned from at once (memory: about 0.06 GB per move on a GPU)."""
        import jax
        import jax.numpy as jnp
        self._jax, self.names, self.K, self.micro = jax, list(arms), K, micro
        self.m = m = DreamLearner(base, imagination, precision, seed=seed)
        self.key = jax.random.PRNGKey(seed + 1)
        S, backup, q_of, state, claims = make(jnp, K, rule)           # rule "likely": for tests only (learning keeps no chances)
        self.S = S
        self.nets, self.params, self.opt, self.learns = {}, {}, {}, {}
        for n, path in arms.items():
            plan, loop = Plan(0, name=f"plan_{n}"), Loop(K, name=f"loop_{n}")
            plan.build()
            loop.build()
            z = np.load(path)
            a = [jnp.asarray(z[f"a{i}"], jnp.float32) for i in range(len(plan.trainable_variables))]
            assert [x.shape for x in a] == [tuple(v.shape) for v in plan.trainable_variables]
            a += [jnp.asarray(z["critic"], jnp.float32) if "critic" in z else jnp.zeros(plan.d_model + 1, jnp.float32)]
            if "b0" in z.files:
                b = [jnp.asarray(z[f"b{i}"], jnp.float32) for i in range(len(loop.trainable_variables))]
                assert [x.shape for x in b] == [tuple(v.shape) for v in loop.trainable_variables]
            else:
                b = [jnp.asarray(np.asarray(v.value), jnp.float32) for v in loop.trainable_variables]
            own = {id(v) for l in (plan.ln_board, plan.look, plan.tell) for v in l.trainable_variables} | {id(plan.e_slot), id(plan.e_read)}
            self.learns[n] = [id(v) not in own for v in plan.trainable_variables] + [True] * (1 + len(b))
            self.nets[n], self.params[n] = (plan, loop), a + b
            zeros = [jnp.zeros_like(x) for x in self.params[n]]
            self.opt[n] = (zeros, zeros, jnp.zeros((), jnp.int32))
        self.n_plan = {n: len(self.nets[n][0].trainable_variables) for n in arms}

        def split(n, p):
            k = self.n_plan[n]
            return p[:k], p[k], p[k + 1:]                       # planner A's, critic, loop module's

        def read(n, p, feat):
            import keras
            plan = self.nets[n][0]
            with keras.StatelessScope(state_mapping=list(zip(plan.trainable_variables, split(n, p)[0]))):
                return plan.read(feat)

        def decide(n, p, x, new, ends, parent, done, i):
            """Before loop i (or, at i = k, the end): log policy over the moves, log policy over where to look next,
            is there anywhere to look, the critic's forecast."""
            plan, loop = self.nets[n]
            pa, critic, pb = split(n, p)
            st = state(x, new, ends, parent, done, i)
            y = {**{k: x[k] for k in KEYS}, "q": st["q"]}
            base, _, h = plan.stateless_call(pa, [], y, None, whole=True)[0]
            pooled = jnp.concatenate([x["seen"].astype(jnp.float32).mean(2), new["pooled"].astype(jnp.float32)], 1)
            (corr, look), _ = loop.stateless_call(pb, [], pooled, st["facts"], S["depth"], st["cand"], S["loop"], st["exists"],
                                                   cand_facts(jnp, x, st["q"], base))
            score = jnp.where(x["ok"], base + corr, -jnp.inf)
            lp = jax.nn.log_softmax(score / temperature, -1)
            free = st["open"].any(-1)
            prior_w = pb[[v.name for v in loop.trainable_variables].index("prior")]
            g = claims(st, jax.lax.stop_gradient(jnp.exp(lp)), look, ends, prior_w)
            g = jnp.where(free[:, None], g, jnp.where(jnp.arange(S["ne"])[None] == 0, 0.0, -jnp.inf))
            lq = jax.nn.log_softmax(g / look_temperature, -1)
            qb = jnp.where(x["ok"], st["q"], -1.0).max(-1)
            logit = jnp.log(jnp.clip(qb, 0.01, 0.99)) - jnp.log1p(-jnp.clip(qb, 0.01, 0.99))
            return lp, lq, free, logit + 5.0 * (h @ critic[:-1] + critic[-1])

        def blank(x):
            n = x["value"].shape[0]
            K4, KR = 2 * R * K, R * K
            new = {"value": jnp.zeros((n, K4)), "there": jnp.zeros((n, K4), bool), "over": jnp.zeros((n, K4), bool),
                   "cand": jnp.full((n, K4), L, jnp.int32), "pooled": jnp.zeros((n, K4, x["seen"].shape[-1]), jnp.float16)}
            ends = {"out": jnp.concatenate([x["leaf_out"], jnp.full((n, KR), jnp.inf)], 1),
                    "alive": jnp.concatenate([x["leaf_alive"], jnp.zeros((n, KR), bool)], 1),
                    "cand": jnp.concatenate([jnp.broadcast_to(jnp.repeat(jnp.arange(L), R), (n, E0)), jnp.zeros((n, KR), jnp.int32)], 1),
                    "p": jnp.zeros((n, E0 + KR))}
            return new, ends, jnp.zeros((n, K), jnp.int32), jnp.zeros((n, K), bool)

        def act(n, k, ps, tv, fz, key, tokens, legal, twice, greedy):
            p = ps[n]
            x = m.tree(tv, fz, tokens, legal, twice, leaves=True)
            x["seen"] = read(n, p, x.pop("feat")).astype(jnp.float16)
            rows = len(tokens)
            row = jnp.arange(rows)
            new, ends, parent, done = blank(x)
            lz, llg, ltw = x["leaf_z"], x["leaf_lg"], x["leaf_tw"]
            look_lp = jnp.zeros(rows)
            for i in range(k):
                _, lq, free, _ = decide(n, p, x, new, ends, parent, done, i)
                key, sub = jax.random.split(key)
                e = jnp.where(greedy, lq.argmax(-1), jax.random.categorical(sub, lq, axis=-1))
                look_lp = look_lp + jnp.where(free, lq[row, e], 0.0)
                d = m.extend(tv, fz, lz[row, e], llg[row, e], ltw[row, e])
                seen = read(n, p, d["feat"]).astype(jnp.float32).mean(2)
                c = ends["cand"][row, e]
                s4, s2 = slice(2 * R * i, 2 * R * (i + 1)), slice(E0 + R * i, E0 + R * (i + 1))
                new = {"value": new["value"].at[:, s4].set(d["value"]), "there": new["there"].at[:, s4].set(d["there"] & free[:, None]),
                       "over": new["over"].at[:, s4].set(d["over"]), "cand": new["cand"].at[:, s4].set(jnp.broadcast_to(c[:, None], (rows, 2 * R))),
                       "pooled": new["pooled"].at[:, s4].set(seen.astype(jnp.float16))}
                ends = {"out": ends["out"].at[:, s2].set(jnp.where(free[:, None], d["out"], jnp.inf)),
                        "alive": ends["alive"].at[:, s2].set(d["alive"] & free[:, None]),
                        "cand": ends["cand"].at[:, s2].set(jnp.broadcast_to(c[:, None], (rows, R))),
                        "p": ends["p"].at[:, s2].set(d["prob"])}
                parent, done = parent.at[:, i].set(e), done.at[:, i].set(free)
                if i < k - 1:
                    lz, llg, ltw = (jnp.concatenate([a, b], 1) for a, b in ((lz, d["z"]), (llg, d["lg"]), (ltw, d["tw"])))
            lp, _, _, c = decide(n, p, x, new, ends, parent, done, k)
            key, sub = jax.random.split(key)
            j = jnp.where(greedy, lp.argmax(-1), jax.random.categorical(sub, lp, axis=-1))
            ent = -(jnp.where(x["ok"], jnp.exp(lp) * lp, 0.0)).sum(-1)
            rec = {"seen": x["seen"].astype(jnp.float16), **{k_: x[k_] for k_ in KEYS if k_ != "seen"},
                   "n_value": new["value"], "n_there": new["there"], "n_over": new["over"], "n_cand": new["cand"].astype(jnp.int8),
                   "n_pooled": new["pooled"], "e_out": ends["out"], "e_alive": ends["alive"], "e_cand": ends["cand"].astype(jnp.int8),
                   "parent": parent.astype(jnp.int8), "done": done, "k": jnp.full(rows, k, jnp.int8)}
            return (x["move"][row, j].astype(jnp.int16), j.astype(jnp.int32), lp[row, j] + look_lp, jax.nn.sigmoid(c), ent,
                    x["after"][row, j], rec)
        self._act = jax.jit(act, static_argnums=(0, 1))

        def unpack(b):
            x = {k_: b[k_] for k_ in KEYS}
            x["seen"] = x["seen"].astype(jnp.float32)
            new = {"value": b["n_value"], "there": b["n_there"], "over": b["n_over"], "cand": b["n_cand"].astype(jnp.int32),
                   "pooled": b["n_pooled"]}
            ends = {"out": b["e_out"], "alive": b["e_alive"], "cand": b["e_cand"].astype(jnp.int32)}
            return x, new, ends, b["parent"].astype(jnp.int32), b["done"]

        def joint(n, p, b):
            """log probability of everything it chose (n moves), and the critic's forecast."""
            x, new, ends, parent, done = unpack(b)
            row, k = jnp.arange(len(b["k"])), b["k"].astype(jnp.int32)
            total, crit = jnp.zeros(len(k)), jnp.zeros(len(k))
            step = jax.checkpoint(lambda p, i: decide(n, p, x, new, ends, parent, done, i), static_argnums=(1,))
            for i in range(K + 1):
                lp, lq, free, c = step(p, i)
                if i < K:
                    total = total + jnp.where((i < k) & free, lq[row, parent[:, i]], 0.0)
                at = i == k
                total = total + jnp.where(at, lp[row, b["act"]], 0.0)
                crit = jnp.where(at, c, crit)
            return total, crit
        self._joint = jax.jit(joint, static_argnums=0)

        def loss_fn(p, n, b):
            flat = {k_: v.reshape(-1, *v.shape[2:]) for k_, v in b.items()}
            new, c = joint(n, p, flat)
            w = flat["real"].astype(jnp.float32)
            old = jnp.where(flat["real"], flat["lp"], 0.0)
            new = jnp.where(flat["real"], new, 0.0)

            def mean(v):
                return (v * w).sum() / w.sum()
            ratio = jnp.exp(new - old)
            pg = -mean(jnp.minimum(ratio * flat["adv"], jnp.clip(ratio, 1 - clip, 1 + clip) * flat["adv"]))
            bce = mean(jnp.maximum(c, 0) - c * flat["ret"] + jnp.log1p(jnp.exp(-jnp.abs(c))))
            return pg + critic_weight * bce, {"pg": pg, "critic": bce, "kl": mean(ratio - 1 - (new - old)),
                                              "clipped": mean((jnp.abs(ratio - 1) > clip).astype(jnp.float32)),
                                              "critic_error": jnp.sqrt(mean((jax.nn.sigmoid(c) - flat["ret"]) ** 2))}

        def train(p, opt, n, b, micro):
            # Each lesson is read K + 1 times, so a whole batch at once does not fit on a GPU: learn from pieces of at most
            # `micro` windows and add up what each piece says, weighted by its moves (the same step as the whole batch).
            W = b["real"].shape[0]
            size = max(d for d in range(1, min(micro, W) + 1) if W % d == 0)
            pieces = {k_: v.reshape(W // size, size, *v.shape[1:]) for k_, v in b.items()}
            total = jnp.maximum(b["real"].sum(), 1).astype(jnp.float32)

            def piece(acc, bc):
                (_, log), g = jax.value_and_grad(loss_fn, has_aux=True)(p, n, bc)
                w = bc["real"].sum().astype(jnp.float32) / total
                return jax.tree.map(lambda a, x: a + w * x.astype(jnp.float32), acc, (g, log)), None
            zero = ([jnp.zeros_like(x, jnp.float32) for x in p], {k_: jnp.zeros((), jnp.float32) for k_ in LOGS})
            (g, log), _ = jax.lax.scan(piece, zero, pieces)
            g = [x if own else jnp.zeros_like(x) for x, own in zip(g, self.learns[n])]
            norm = jnp.sqrt(sum(jnp.vdot(x, x) for x in g))
            g = [x * jnp.minimum(1.0, 1.0 / (norm + 1e-9)) for x in g]
            mu, nu, t = opt
            t = t + 1
            mu, nu = [0.9 * u + 0.1 * x for u, x in zip(mu, g)], [0.99 * u + 0.01 * x * x for u, x in zip(nu, g)]
            c1, c2, rate = 1 - 0.9 ** t, 1 - 0.99 ** t, lr * jnp.minimum(1.0, t / max(warmup, 1))
            p = [x - rate * u / c1 / (jnp.sqrt(v / c2) + 1e-8) if own else x for x, u, v, own in zip(p, mu, nu, self.learns[n])]
            return p, (mu, nu, t), {**log, "grad": norm}
        self._train = jax.jit(train, static_argnums=(2, 4))

    def act(self, n: str, k: int, tokens, legal, twice, greedy=False):
        """Arm n with k loops on every row: move, slot, log probability of all its choices, forecast, entropy, hash after
        the move, what it read (to learn from)."""
        self.key, sub = self._jax.random.split(self.key)
        return self._jax.device_get(self._act(n, k, self.params, self.m.tv, self.m.fz, sub, tokens, legal, twice, greedy))

    def update(self, n: str, s: dict, batch: int, epochs: int, rng, max_kl: float = 0.02) -> dict:
        """s: LoopRecorder.windows. batch counts windows."""
        w = s["real"]
        mean, sd = s["adv"][w].mean(), max(s["adv"][w].std(), 0.02)
        data, log, stop = {**s, "adv": ((s["adv"] - mean) / sd).astype(np.float32)}, [], False
        for _ in range(epochs):
            order = rng.permutation(len(w))
            for i in range(0, len(order) - batch + 1, batch):
                b = {k: v[order[i:i + batch]] for k, v in data.items()}
                self.params[n], self.opt[n], m = self._train(self.params[n], self.opt[n], n, b, self.micro)
                log.append({k: float(v) for k, v in m.items()})
                if len(log) >= 10 and np.mean([x["kl"] for x in log[-10:]]) > max_kl:
                    stop = True
                    break
            if stop:
                break
        return {**{k: float(np.mean([x[k] for x in log])) for k in log[0]}, "updates": len(log), "stopped_early": stop}

    def save(self, n, path):
        p = self._jax.device_get(self.params[n])
        k = self.n_plan[n]
        np.savez(path, **{f"a{i}": x for i, x in enumerate(p[:k])}, critic=p[k], **{f"b{i}": x for i, x in enumerate(p[k + 1:])})


class LoopRecorder:
    """Every move of every arm until its game is over; then windows of T moves of one side."""

    FIELDS = KEYS + LOOPED + ("act", "lp", "v")

    def __init__(self, T: int = 8):
        self.T, self.moves, self.done = T, {}, []

    def add(self, uid, side, arm, rows: dict):
        for i, (u, s, a) in enumerate(zip(uid.tolist(), side.tolist(), arm.tolist())):
            self.moves.setdefault((u, s), (a, []))[1].append({k: v[i].copy() for k, v in rows.items()})

    def game_over(self, r):
        """r: the arena's result; its score is White's in games without Stockfish."""
        white = r["score"] if r["nodes"] == 0 or r["white"] else 1 - r["score"]
        for s in (0, 1):
            if (r["uid"], s) in self.moves:
                a, g = self.moves.pop((r["uid"], s))
                self.done.append((a, g, white if s == 0 else 1 - white))

    def windows(self, arm: int, lam: float) -> dict | None:
        out, rest = [], []
        for a, g, z in self.done:
            if a != arm:
                rest.append((a, g, z))
                continue
            v = np.array([x["v"] for x in g], np.float32)
            adv = gae(v, z, lam)
            ret = np.clip(v + adv, 0, 1)
            for i in range(0, len(g), self.T):
                w = g[i:i + self.T]
                k = len(w)
                w = w + [w[-1]] * (self.T - k)
                out.append({**{f: np.stack([x[f] for x in w]) for f in self.FIELDS}, "real": np.arange(self.T) < k,
                            "adv": np.r_[adv[i:i + k], np.zeros(self.T - k)].astype(np.float32),
                            "ret": np.r_[ret[i:i + k], np.zeros(self.T - k)].astype(np.float32)})
        self.done = rest
        return {k: np.stack([x[k] for x in out]) for k in out[0]} if out else None
