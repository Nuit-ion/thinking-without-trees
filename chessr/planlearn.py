"""Planners that learn from winning (docs/IMAGINATION.md, step 3c).

PlanLearner holds one frozen dream (DreamLearner.tree) and several planners ("arms"). `act` dreams once per position
and lets the planner whose move it is choose one of its candidates; `update` runs PPO on finished games. A planner's
reading of the boards is frozen too, so what it read is stored with each move and learning needs no new dreams.

Lessons come in windows of T consecutive own moves, with the notes the planner had at the first one.

With several graphics cards or TPU cores every batch is shared out among them (rows must divide by their number). Each holds a
copy of the planners, and the copies have to stay the same: until 2026-12-22 every card did all of each learning step on its
own, the copies drifted apart, and half of the games were played by another planner than the one that learned from them.
"""
from __future__ import annotations

import numpy as np

from .dreamlearn import DreamLearner
from .planner import Plan, plain, widen
from .rl import gae

KEYS = ("seen", "value", "there", "over", "logp", "q", "ok")         # what a planner reads (with several answers also "line")


class PlanLearner:
    def __init__(self, base, imagination, arms: dict, precision: str = "float32", temperature: float = 0.25, lr: float = 1e-4,
                 clip: float = 0.2, critic_weight: float = 0.25, warmup: int = 100, seed: int = 0, valuer=None, replies: int = 2,
                 answers: int = 1, rules=None, share: bool = True, lead: bool | None = None, related: bool | None = None, wide: bool | None = None, think=None, recall=None):
        """arms: name -> (number of notes, kept?, path of its weights; "rule:0.0042": no planner, the dream's own rule with that trust in the first impression). replies, answers: the shape of the dream; rules: its
        closer look at what is allowed (step 6b); lead: does the second judge name the moves too (step 7)? related: does it know how squares lie to
        each other (step 8; None: as its file says), is it twice as wide (step 9)? think: does the dream go on (DreamLearner)? recall: does a short judge remember the boards before (DreamLearner)? share=False: every device does all of a learning step on its own, only to
        show what that does (scripts/check_copies.py)."""
        import jax
        import jax.numpy as jnp
        import keras
        self._jax, self.arms, self.names = jax, arms, list(arms)
        plain_rules = all(str(path).startswith("rule:") for _, _, path in arms.values())                   # then nobody needs the first judge's eyes, if the second one leads
        self.m = m = DreamLearner(base, imagination, precision, seed=seed, valuer=valuer, replies=replies, answers=answers, rules=rules, lead=lead, related=related, wide=wide, think=think,
                                  eyes=not (plain_rules and lead and valuer is not None), recall=recall)
        if precision != "float32":                                    # only the dream: learning in half precision loses small gradients
            keras.config.set_dtype_policy("float32")
        keys = KEYS + (("line",) if answers > 1 else ())
        self.key, self.share = jax.random.PRNGKey(seed + 1), share and m.n_dev > 1
        self.nets, self.params, self.opt, self.learns = {}, {}, {}, {}
        for n, (notes, kept, path) in arms.items():
            net = Plan(notes, replies=replies, answers=answers, name=f"plan_{n}")
            net.build()
            z = {} if str(path).startswith("rule:") else np.load(path)
            w = [z[f"a{i}"] for i in range(sum(k[0] == "a" for k in z.files))] if z else plain(net, float(path.split(":")[1]))
            if len(w) != len(net.trainable_variables):                # a planner of today's dream, put on a wider one (step 6)
                was = Plan(notes)
                was.build()
                w = widen(w, was, net)
            p = [jnp.asarray(x, jnp.float32) for x in w]
            assert [x.shape for x in p] == [tuple(v.shape) for v in net.trainable_variables]
            d = net.d_model
            p += [jnp.asarray(z["critic"], jnp.float32) if "critic" in z else jnp.zeros(d + 1, jnp.float32)]          # the critic
            own = {id(v) for l in (net.ln_board, net.look, net.tell) for v in l.trainable_variables} | {id(net.e_slot), id(net.e_read)}
            self.learns[n] = [id(v) not in own for v in net.trainable_variables] + [True]
            assert sum(not x for x in self.learns[n]) == len(own)
            self.nets[n], self.params[n] = net, p
            zeros = [jnp.zeros_like(x) for x in p]
            self.opt[n] = (zeros, zeros, jnp.zeros((), jnp.int32))
            if m.n_dev > 1:
                self.params[n], self.opt[n] = jax.device_put((self.params[n], self.opt[n]), m.same)
        self.n_notes = max(a[0] for a in arms.values())
        self.blank = np.zeros((self.n_notes, self.nets[self.names[0]].d_model), np.float32)
        for n, (notes, kept, _) in arms.items():
            if notes:
                i = [v.name for v in self.nets[n].trainable_variables].index("blank")
                self.blank = np.asarray(self.params[n][i], np.float32)
        self.start = {n: self._start(n) for n in arms}

        def think(n, p, x, notes):
            """log policy (n, L) at the playing temperature, the next notes, the critic's forecast of the result."""
            net, (k, _, _) = self.nets[n], arms[n]
            score, new, h = net.stateless_call(p[:-1], [], x, notes if k else None, whole=True)[0]
            lp = jax.nn.log_softmax(jnp.where(x["ok"], score / temperature, -jnp.inf), -1)
            q = jnp.where(x["ok"], x["q"], -1.0).max(-1)                                # the dream's own forecast, corrected
            logit = jnp.log(jnp.clip(q, 0.01, 0.99)) - jnp.log1p(-jnp.clip(q, 0.01, 0.99))
            c = logit + 5.0 * (h @ p[-1][:-1] + p[-1][-1])
            return lp, (new if k else notes), c
        self.think = think

        def act(ps, tv, fz, key, greedy, tokens, legal, twice, notes, arm):
            if m.n_dev > 1:                                                             # every device draws its own numbers
                key = jax.random.fold_in(key, jax.lax.axis_index("b"))
            x = m.tree(tv, fz, tokens, legal, twice)
            feat, res = x.pop("feat"), []
            x.pop("replies"), x.pop("best")
            row = jnp.arange(len(tokens))
            if self.m.eyes:
                for n in self.names:
                    y = {**{k: x[k] for k in keys if k != "seen"}, "seen": self._read(n, ps[n], feat)}
                    lp, new, c = think(n, ps[n], y, notes)
                    res.append((lp, new, c, y["seen"]))
                lp, new, c, seen = (v[0] if len(v) == 1 else jnp.stack(v)[arm, row] for v in zip(*res))
            else:                                                                       # nobody plans: the rule by itself, as `plain` planners would choose, but from as many moves as it looks at
                trust = jnp.asarray([float(str(path).split(":")[1]) for _, _, path in arms.values()])[arm][:, None]
                lp = jax.nn.log_softmax(jnp.where(x["ok"], (x["q"] + trust * x["logp"]) / 0.02 / temperature, -jnp.inf), -1)
                new, c, seen = notes, jnp.zeros(len(tokens)), jnp.zeros((len(tokens), 0))
            k = jnp.where(greedy, lp.argmax(-1), jax.random.categorical(key, lp, axis=-1))
            out = {"seen": seen.astype(jnp.float16), "value": x["value"], "there": x["there"], "over": x["over"],
                   "logp": x["logp"], "q": x["q"], "ok": x["ok"]}
            if answers > 1:
                out["line"] = x["line"].astype(jnp.float16)
            ent = -(jnp.where(x["ok"], jnp.exp(lp) * lp, 0.0)).sum(-1)
            return x["move"][row, k].astype(jnp.int16), k.astype(jnp.int32), lp[row, k], jax.nn.sigmoid(c), new, ent, x["after"][row, k], out

        def parts(p, n, b):
            """What the loss is made of. b: windows first, then moves. Shared: from this device's windows, summed over all."""
            def total(v):
                return jax.lax.psum(v, "b") if self.share else v
            T = b["act"].shape[1]
            x = {k: jnp.moveaxis(b[k].astype(jnp.float32) if b[k].dtype == jnp.float16 else b[k], 1, 0) for k in keys}

            @jax.checkpoint
            def move(notes, x):
                lp, notes, c = think(n, p, x, notes)
                return notes, (lp, c)
            if arms[n][1]:
                _, (lp, c) = jax.lax.scan(move, b["notes"].astype(jnp.float32), x)
            else:
                flat = {k: v.reshape(-1, *v.shape[2:]) for k, v in x.items()}
                lp, _, c = think(n, p, flat, jnp.zeros((len(flat["ok"]), self.n_notes, self.blank.shape[-1])))
                lp, c = lp.reshape(T, -1, lp.shape[-1]), c.reshape(T, -1)
            lp, c, w = jnp.moveaxis(lp, 0, 1), c.T, b["real"].astype(jnp.float32)
            new = jnp.take_along_axis(lp, b["act"][..., None].astype(jnp.int32), -1)[..., 0]
            new = jnp.where(b["real"], new, 0.0)
            old = jnp.where(b["real"], b["lp"], 0.0)

            real = total(w.sum())

            def mean(v):
                return total((v * w).sum()) / real
            ratio = jnp.exp(new - old)
            pg = -mean(jnp.minimum(ratio * b["adv"], jnp.clip(ratio, 1 - clip, 1 + clip) * b["adv"]))
            bce = mean(jnp.maximum(c, 0) - c * b["ret"] + jnp.log1p(jnp.exp(-jnp.abs(c))))
            return {"pg": pg, "critic": bce, "kl": mean(ratio - 1 - (new - old)), "clipped": mean((jnp.abs(ratio - 1) > clip).astype(jnp.float32)),
                    "critic_error": jnp.sqrt(mean((jax.nn.sigmoid(c) - b["ret"]) ** 2))}

        def loss_fn(p, n, b):
            x = m.mapped(lambda p, b: parts(p, n, b), 1, 1, whole=True)(p, b) if self.share else parts(p, n, b)
            return x["pg"] + critic_weight * x["critic"], x

        def train(p, opt, n, b):
            (_, log), g = jax.value_and_grad(loss_fn, has_aux=True)(p, n, b)
            g = [x.astype(jnp.float32) if own else jnp.zeros_like(x, jnp.float32) for x, own in zip(g, self.learns[n])]
            norm = jnp.sqrt(sum(jnp.vdot(x, x) for x in g))
            g = [x * jnp.minimum(1.0, 1.0 / (norm + 1e-9)) for x in g]
            mu, nu, t = opt
            t = t + 1
            mu, nu = [0.9 * u + 0.1 * x for u, x in zip(mu, g)], [0.99 * u + 0.01 * x * x for u, x in zip(nu, g)]
            c1, c2, rate = 1 - 0.9 ** t, 1 - 0.99 ** t, lr * jnp.minimum(1.0, t / max(warmup, 1))
            p = [x - rate * u / c1 / (jnp.sqrt(v / c2) + 1e-8) if own else x for x, u, v, own in zip(p, mu, nu, self.learns[n])]
            return p, (mu, nu, t), {**log, "grad": norm}
        self._act, self._train = m.split(act, 5), jax.jit(train, static_argnums=2)

    def _read(self, n, p, feat):
        import keras
        net = self.nets[n]
        with keras.StatelessScope(state_mapping=list(zip(net.trainable_variables, p[:-1]))):
            return net.read(feat)

    def _start(self, n):
        """Notes at the first move of a game: this arm's blank ones."""
        net = self.nets[n]
        if not self.arms[n][0]:
            return np.zeros_like(self.blank)
        return np.asarray(self.params[n][[v.name for v in net.trainable_variables].index("blank")], np.float32)

    def act(self, tokens, legal, twice, notes, arm, greedy=False, fz=None):
        """move, slot, log policy, forecast, next notes, entropy, hash of the board after the move, what it read. arm: whose move it is, per row.
        fz: other frozen parts than its own (for example without or with another second judge)."""
        self.key, sub = self._jax.random.split(self.key)
        return self._jax.device_get(self._act(self.params, self.m.tv, self.m.fz if fz is None else fz, sub, greedy, tokens, legal, twice, notes, arm))

    def update(self, n: str, s: dict, batch: int, epochs: int, rng, max_kl: float = 0.02) -> dict:
        """s: Recorder.windows of this arm. batch counts windows."""
        w = s["real"]
        mean, sd = s["adv"][w].mean(), max(s["adv"][w].std(), 0.02)
        data, log, stop = {**s, "adv": ((s["adv"] - mean) / sd).astype(np.float32)}, [], False
        batch = max(batch // self.m.n_dev, 1) * self.m.n_dev
        for _ in range(epochs):
            order = np.resize(rng.permutation(len(w)), max(len(w), batch))
            for i in range(0, len(order) - batch + 1, batch):
                b = {k: v[order[i:i + batch]] for k, v in data.items()}
                if self.m.n_dev > 1:
                    b = self._jax.device_put(b, self.m.spread)
                self.params[n], self.opt[n], m = self._train(self.params[n], self.opt[n], n, b)
                log.append({k: float(v) for k, v in m.items()})
                if len(log) >= 10 and np.mean([x["kl"] for x in log[-10:]]) > max_kl:
                    stop = True
                    break
            if stop:
                break
        apart = self.apart(n)
        if self.share:                                                # and if anything ever makes them differ, not for longer than a round
            self.params[n], self.opt[n] = self._jax.device_put(self._jax.device_get((self.params[n], self.opt[n])), self.m.same)
        self.start[n] = self._start(n)
        return {**{k: float(np.mean([x[k] for x in log])) for k in log[0]}, "updates": len(log), "stopped_early": stop, "apart": apart}

    def apart(self, n) -> float:
        """The largest difference between the devices' copies of a planner. Has to be 0."""
        return max((float(np.abs(np.asarray(c.data) - np.asarray(w.addressable_shards[0].data)).max()) for w in self.params[n] for c in w.addressable_shards[1:]),
                   default=0.0)

    def save(self, n, path):
        p = self._jax.device_get(self.params[n])
        np.savez(path, **{f"a{i}": x for i, x in enumerate(p[:-1])}, critic=p[-1])


class PlanRecorder:
    """Every move of every arm until its game is over; then windows of T moves of one side."""

    def __init__(self, T: int = 8):
        self.T, self.moves, self.done = T, {}, []

    def add(self, uid, side, arm, rows: dict):
        """rows: what was read, act, lp, v and notes, one row per position. Notes are kept for the first move of each window only."""
        for i, (u, s, a) in enumerate(zip(uid.tolist(), side.tolist(), arm.tolist())):
            g = self.moves.setdefault((u, s), (a, []))[1]
            g.append({k: v[i].copy() for k, v in rows.items() if k != "notes" or len(g) % self.T == 0})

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
                w = w + [w[-1]] * (self.T - k)                        # padding, marked as not real
                out.append({**{f: np.stack([x[f] for x in w]) for f in w[0] if f != "notes"}, "notes": w[0]["notes"],
                            "real": np.arange(self.T) < k, "adv": np.r_[adv[i:i + k], np.zeros(self.T - k)].astype(np.float32),
                            "ret": np.r_[ret[i:i + k], np.zeros(self.T - k)].astype(np.float32)})
        self.done = rest
        return {k: np.stack([x[k] for x in out]) for k in out[0]} if out else None
