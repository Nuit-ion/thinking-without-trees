"""Learning from wins: policy gradient (PPO) on finished games, nothing else.

    reward     the result of the game: 1 win, 0.5 draw, 0 loss. Games end by the rules only.
    advantage  how much better things went than the model's own value head expected, summed over
               the rest of the game with weight lam per move (GAE; lam = 1 is the bare result)
    policy     moves that went better than expected become more likely, the others less; the change
               per round is limited by PPO's clip and by stopping early when the policy has moved
               more than max_kl
    value      learns to predict what actually happened

There is no Stockfish label, no pull toward the starting policy and no loss on the scratchpad.
Moves are drawn from softmax(logits / temperature); the same softened policy is the one trained.
A model with loops plays and trains at one loop count per round, with gradient through every loop.
"""
from __future__ import annotations

import json
import zipfile
from pathlib import Path

import keras
import numpy as np

from . import encoding as enc


# --------------------------------------------------------------------------- from games to samples
def gae(values: np.ndarray, z: float, lam: float) -> np.ndarray:
    """Advantages of one side's moves in one game: values (T,) before each move, result z."""
    v = np.append(values, z)
    delta, adv, a = v[1:] - v[:-1], np.empty(len(values), np.float32), 0.0
    for t in range(len(values) - 1, -1, -1):
        a = delta[t] + lam * a
        adv[t] = a
    return adv


class Recorder:
    """Keeps every move until its game is over, then hands out training samples. In self-play both
    sides' moves are used, each with the result from its own side."""

    KEYS = ("tokens", "legal", "action", "logp", "value")

    def __init__(self):
        self.parts, self.results = [], {}

    def on_batch(self, uid, tokens, legal, action, logp, value):
        self.parts.append(dict(uid=uid.copy(), tokens=tokens.copy(), legal=legal.copy(), action=action,
                               logp=logp, value=value))

    def on_game(self, r):
        self.results[r["uid"]] = r

    def samples(self, lam: float) -> dict:
        """Samples from all finished games; moves of unfinished ones stay for the next call."""
        d = {k: np.concatenate([p[k] for p in self.parts]) for k in ("uid",) + self.KEYS}
        done = np.isin(d["uid"], np.fromiter(self.results, np.int64, len(self.results)))
        self.parts = [{k: v[~done] for k, v in d.items()}]
        d = {k: v[done] for k, v in d.items()}
        side = d["tokens"][:, 67] & 1                                   # 0: White to move
        order = np.lexsort((np.arange(len(side)), side, d["uid"]))      # stable: keeps the order of play
        d, side = {k: v[order] for k, v in d.items()}, side[order]
        key = d["uid"].astype(np.int64) * 2 + side
        cuts = np.flatnonzero(np.diff(key)) + 1
        adv = np.empty(len(key), np.float32)
        for a, b in zip(np.r_[0, cuts], np.r_[cuts, len(key)]):
            if a == b:
                continue
            r = self.results[int(d["uid"][a])]
            white_score = r["score"] if r["nodes"] == 0 or r["white"] else 1 - r["score"]
            adv[a:b] = gae(d["value"][a:b], white_score if side[a] == 0 else 1 - white_score, lam)
        self.results = {}
        return {**{k: d[k] for k in self.KEYS}, "adv": adv, "ret": np.clip(d["value"] + adv, 0.0, 1.0)}


# --------------------------------------------------------------------------- the model
def load_for_rl(path: str | Path, precision: str = "float32") -> keras.Model:
    """A k-input retrofit checkpoint (model config "max_loops") with repetition input added.
    precision: float32, or mixed_bfloat16 on a GPU (no loss scaling needed)."""
    from . import retrofit
    with zipfile.ZipFile(path) as z:
        cfg = z.read("config.json").decode()
    for old in ("mixed_float16", "mixed_bfloat16"):
        cfg = cfg.replace(f'"{old}"', f'"{precision}"')
    # before building: the layers inside a block or the loop core follow the global policy
    keras.config.set_dtype_policy(precision)
    m = keras.saving.deserialize_keras_object(json.loads(cfg))
    m.load_weights(str(path))
    if "k" not in m.input:
        raise ValueError("needs a model with a loop-count input (retrofit config with max_loops)")
    return retrofit.add_repetition_input(m)


def save_model(model: keras.Model, path: str | Path):
    """Save, naming the precision the other loaders know (they rebuild in float32 on a CPU)."""
    tmp = Path(path).with_suffix(".tmp.keras")
    model.save(tmp)
    with zipfile.ZipFile(tmp) as z, zipfile.ZipFile(path, "w") as out:
        for item in z.namelist():
            data = z.read(item)
            out.writestr(item, data.replace(b'"mixed_bfloat16"', b'"mixed_float16"') if item == "config.json" else data)
    tmp.unlink()


class Learner:
    def __init__(self, model: keras.Model, lr: float, temperature: float = 0.5, clip: float = 0.2,
                 value_weight: float = 0.5, entropy_weight: float = 0.0, warmup: int = 100, clipnorm: float = 1.0,
                 seed: int = 0, micro: int = 1):
        """micro: compute each batch's gradient in this many parts, to save memory."""
        import jax
        import jax.numpy as jnp
        from jax.scipy.special import erf
        self.model, self.key = model, jax.random.PRNGKey(seed)
        sched = keras.optimizers.schedules.PolynomialDecay(0.0, max(warmup, 1), end_learning_rate=lr)
        self.opt = keras.optimizers.Adam(sched, beta_2=0.98, clipnorm=clipnorm)
        self.opt.build(model.trainable_variables)
        self.tv = [v.value for v in model.trainable_variables]
        self.ntv = [v.value for v in model.non_trainable_variables]
        self.ov = [v.value for v in self.opt.variables]
        in_value_head = [v.path.startswith("value_head/") for v in model.trainable_variables]
        assert any(in_value_head)
        bins = model.output["value"].shape[-1]
        centers = (jnp.arange(bins) + 0.5) / bins
        edges, sigma = jnp.linspace(0, 1, bins + 1), 0.75 / bins

        def forward(tv, tokens, legal, k, training):
            n = tokens.shape[0]
            ids = legal.astype(jnp.int32)
            mask = jnp.zeros((n, enc.N_MOVES + 1), jnp.float32)
            mask = mask.at[jnp.arange(n)[:, None], jnp.where(ids >= 0, ids, enc.N_MOVES)].set(1.0)[:, :-1]
            x = {"tokens": tokens.astype(jnp.int32), "legal": mask, "k": jnp.full((n, 1), k, jnp.int32)}
            out, _ = model.stateless_call(tv, self.ntv, x, training=training)
            return jax.nn.log_softmax(out["policy"] / temperature, axis=-1), out["value"], mask

        @jax.jit
        def act(tv, key, tokens, legal, k):
            logp, v, _ = forward(tv, tokens, legal, k, False)
            a = jax.random.categorical(key, logp, axis=-1)
            return (a.astype(jnp.int16), jnp.take_along_axis(logp, a[:, None], 1)[:, 0],
                    (jax.nn.softmax(v, axis=-1) * centers).sum(-1))

        def loss_fn(tv, b, k, policy_on):
            logp, v, mask = forward(tv, b["tokens"], b["legal"], k, True)
            lp = jnp.take_along_axis(logp, b["action"].astype(jnp.int32)[:, None], 1)[:, 0]
            ratio = jnp.exp(lp - b["logp"])
            pg = -jnp.minimum(ratio * b["adv"], jnp.clip(ratio, 1 - clip, 1 + clip) * b["adv"]).mean()
            cdf = 0.5 * (1 + erf((edges - b["ret"][:, None]) / (sigma * np.sqrt(2.0))))
            t = cdf[:, 1:] - cdf[:, :-1]
            t = t / t.sum(-1, keepdims=True)
            vl = -(t * jax.nn.log_softmax(v, axis=-1)).sum(-1).mean()
            ent = -(jnp.exp(logp) * logp * mask).sum(-1).mean()
            kl = ((ratio - 1) - (lp - b["logp"])).mean()
            return policy_on * (pg - entropy_weight * ent) + value_weight * vl, {
                "pg": pg, "value": vl, "entropy": ent, "kl": kl, "clipped": (jnp.abs(ratio - 1) > clip).mean()}

        @jax.jit
        def train_step(tv, ov, b, k, policy_on):
            def part(x):
                (_, m), g = jax.value_and_grad(loss_fn, has_aux=True)(tv, x, k, policy_on)
                return m, g
            if micro == 1:
                m, g = part(b)
            else:
                parts = {q: v.reshape(micro, v.shape[0] // micro, *v.shape[1:]) for q, v in b.items()}
                total, _ = jax.lax.scan(lambda acc, x: (jax.tree.map(jnp.add, acc, part(x)), None),
                                        jax.tree.map(lambda a: jnp.zeros(a.shape, a.dtype), jax.eval_shape(part, jax.tree.map(lambda v: v[0], parts))), parts)
                m, g = jax.tree.map(lambda a: a / micro, total)
            # forecast-only rounds move the value head alone: through the shared layers they
            # would change the policy with nothing to hold it
            g = [x if own else x * policy_on for x, own in zip(g, in_value_head)]
            tv, ov = self.opt.stateless_apply(ov, g, tv)
            return tv, ov, m
        self._act, self._train, self._jax = act, train_step, jax

    def picker(self, k: int):
        def pick(tokens, legal):
            self.key, sub = self._jax.random.split(self.key)
            return self._act(self.tv, sub, tokens, legal, k)
        return pick

    def update(self, s: dict, k: int, batch: int, rng: np.random.Generator, epochs: int = 1,
               max_kl: float = 0.02, policy_on: bool = True) -> dict:
        """One round of updates on the samples of Recorder.samples."""
        n = len(s["adv"]) // batch * batch
        if not n:
            raise ValueError(f"{len(s['adv'])} moves are not enough for one batch of {batch}")
        adv = (s["adv"] - s["adv"].mean()) / max(s["adv"].std(), 0.1)   # floor: when every
        # game ends alike there is little to learn, and noise must not be blown up into a signal
        data, log, stop = {**{q: s[q] for q in ("tokens", "legal", "action", "logp", "ret")}, "adv": adv}, [], False
        for _ in range(epochs):
            order = rng.permutation(len(adv))[:n]
            recent = []
            for i in range(0, n, batch):
                idx = order[i:i + batch]
                self.tv, self.ov, m = self._train(self.tv, self.ov, {q: v[idx] for q, v in data.items()}, k,
                                                  1.0 if policy_on else 0.0)
                log.append({q: float(v) for q, v in m.items()})
                recent = (recent + [log[-1]["kl"]])[-10:]
                if policy_on and len(recent) == 10 and np.mean(recent) > max_kl:
                    stop = True
                    break
            if stop:
                break
        out = {q: float(np.mean([r[q] for r in log])) for q in log[0]}
        return {**out, "updates": len(log), "stopped_early": stop}

    def save(self, path: str | Path):
        for v, x in zip(self.model.trainable_variables, self.tv):
            v.assign(x)
        save_model(self.model, path)
