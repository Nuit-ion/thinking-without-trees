"""Step 1: teach a small module to picture the board after a move (chessr/imagine.py, docs/IMAGINATION.md).

    python scripts/train_imagination.py --base data/runs/rl_long/last.keras --data data/imagine \
        --out data/runs/imagine_c4 --cut 4 --blocks 4 --minutes 60

Runs on whatever JAX finds (all TPU chips or GPUs, or the CPU). The frozen model supplies the states to
aim at; the module is always fed its own previous picture. Every --eval-every steps it is graded on the
held-out lines; the result goes to log.jsonl, the weights to step.keras and read.keras.
"""
from __future__ import annotations

import argparse
import json
import os
import queue
import sys
import threading
import time
from pathlib import Path

os.environ["KERAS_BACKEND"] = "jax"
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cut", type=int, default=4, help="blocks of the frozen model before the state")
    ap.add_argument("--blocks", type=int, default=4, help="blocks in the new module")
    ap.add_argument("--plies", type=int, default=4)
    ap.add_argument("--batch", type=int, default=2048, help="lines per step, over all devices")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--steps", type=int, default=1_000_000)
    ap.add_argument("--minutes", type=float, default=60, help="the learning rate falls to zero by then")
    ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--n-eval", type=int, default=8192)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 4))
    ap.add_argument("--precision", default="float32", help="mixed_bfloat16 on a TPU, mixed_float16 on a T4 (with loss scaling)")
    ap.add_argument("--judge-every-ply", type=int, default=1, help="0: compare judgements at one half-move per step, taking turns (faster)")
    ap.add_argument("--bench", type=int, default=0, help="time this many steps and stop")
    a = ap.parse_args()

    import jax
    import jax.numpy as jnp
    import keras
    from jax.sharding import Mesh, NamedSharding, PartitionSpec

    from chessr import encoding as enc
    from chessr.imagine import SLOTS, build_read, build_step, split
    from chessr.imagine_data import Lines
    from chessr.rl import load_for_rl
    print("devices:", jax.devices(), "| CPU cores:", os.cpu_count(), flush=True)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(vars(a), indent=2))

    keras.utils.set_random_seed(0)
    encode, judge = split(load_for_rl(a.base, a.precision), a.cut)
    d = encode.output.shape[-1]
    step, read = build_step(d, 8, a.blocks), build_read(d)
    print(f"cut after {a.cut} blocks; new module {step.count_params():,} parameters, readout {read.count_params():,}", flush=True)
    mesh = Mesh(np.array(jax.devices()), ("b",))
    spread, same = NamedSharding(mesh, PartitionSpec("b")), NamedSharding(mesh, PartitionSpec())

    def values(vs):
        return jax.device_put([np.asarray(v.value) for v in vs], same)
    frozen = (values(encode.variables), values(judge.variables))
    params = {"step": values(step.trainable_variables), "read": values(read.trainable_variables)}
    fixed = (values(step.non_trainable_variables), values(read.non_trainable_variables))

    def run_encode(fz, t):
        return jax.lax.stop_gradient(encode.stateless_call([], fz[0], t.astype(jnp.int32))[0])

    def run_judge(fz, z, legal=None):
        legal = jnp.ones((z.shape[0], enc.N_MOVES)) if legal is None else legal
        return judge.stateless_call([], fz[1], [z, legal])[0]

    def unbits(x):
        return jnp.unpackbits(x, axis=-1)[..., :enc.N_MOVES]

    def nmse(x, y):
        """Squared error as a share of the target's own spread."""
        x, y = x.astype(jnp.float32), y.astype(jnp.float32)
        return jnp.mean((x - y) ** 2) / (jnp.var(y, axis=(0, 1)).mean() + 1e-6)

    def xent(logits, y):
        return -jnp.take_along_axis(jax.nn.log_softmax(logits, -1), y[..., None].astype(jnp.int32), -1).mean()

    def read_loss(p, z, boards, legal):
        r = read.stateless_call(p["read"], fixed[1], z)[0]
        ce = 10 * xent(r["board"], boards[:, :64]) + sum(xent(r[n], boards[:, s]) for n, (s, _) in SLOTS.items()) / 4
        bce = optax_bce(r["legal"], unbits(legal)).sum(-1).mean() / 35
        return ce, bce

    def optax_bce(x, y):
        return jnp.maximum(x, 0) - x * y + jnp.log1p(jnp.exp(-jnp.abs(x)))

    def loss_fn(p, fz, b, turn):
        n, plies = b["moves"].shape
        z = run_encode(fz, b["boards"][:, 0])
        ce, bce = read_loss(p, z, b["boards"][:, 0], b["legal"][:, 0])
        m = {"see_now": ce, "state": 0.0, "read": 0.0, "legal": 0.0, "judge": 0.0}
        total = ce + bce
        # recomputed on the way back instead of kept: one half-move's memory, not all of them
        advance = jax.checkpoint(lambda ps, z, mv: step.stateless_call(ps, fixed[0], [z, mv.astype(jnp.int32)])[0])
        think = jax.checkpoint(lambda fz, z: {k: run_judge(fz, z)[k] for k in ("feat", "value")})
        def compare(z, true):
            mine, real = think(fz, z), jax.lax.stop_gradient(run_judge(fz, true))
            return nmse(mine["feat"], real["feat"]) - (jax.nn.softmax(real["value"]) * (
                jax.nn.log_softmax(mine["value"]) - jax.nn.log_softmax(real["value"]))).sum(-1).mean()
        pairs = []
        for i in range(plies):
            z = advance(p["step"], z, b["moves"][:, i])
            true = run_encode(fz, b["boards"][:, i + 1])
            ce, bce = read_loss(p, z, b["boards"][:, i + 1], b["legal"][:, i + 1])
            st = nmse(z, true)
            pairs.append((z, true))
            jd = compare(z, true) if a.judge_every_ply else 0.0
            total = total + (ce + bce + st + jd) / plies
            for k, v in (("state", st), ("read", ce), ("legal", bce), ("judge", jd)):
                m[k] += v / plies
        if not a.judge_every_ply:      # the same loss on average, for a quarter of the work
            m["judge"] = compare(*(jnp.stack(x)[turn % plies] for x in zip(*pairs)))
            total = total + m["judge"]
        return total, m

    # AdamW with gradient clipping. In float16 small gradients vanish, so the loss is scaled up first;
    # a step that overflows is skipped and the scale halved, and after 500 good steps it doubles.
    half = a.precision == "mixed_float16"
    zeros = jax.tree.map(jnp.zeros_like, params)
    opt = (zeros, zeros, jnp.zeros((), jnp.int32), jnp.float32(2.0 ** 15 if half else 1.0), jnp.zeros((), jnp.int32))

    @jax.jit
    def train(p, o, fz, b, lr):
        mu, nu, t, scale, good = o

        def scaled(p):
            total, m = loss_fn(p, fz, b, t)
            return total * scale, (total, m)
        (_, (total, m)), g = jax.value_and_grad(scaled, has_aux=True)(p)
        g = jax.tree.map(lambda x: x.astype(jnp.float32) / scale, g)
        norm = jnp.sqrt(sum(jnp.vdot(x, x) for x in jax.tree.leaves(g)))
        g = jax.tree.map(lambda x: x * jnp.minimum(1.0, 1.0 / (norm + 1e-9)), g)
        old, t = (p, mu, nu), t + 1
        mu = jax.tree.map(lambda u, x: 0.9 * u + 0.1 * x, mu, g)
        nu = jax.tree.map(lambda u, x: 0.98 * u + 0.02 * x * x, nu, g)
        c1, c2 = 1 - 0.9 ** t, 1 - 0.98 ** t
        p = jax.tree.map(lambda w, u, v: w - lr * (u / c1 / (jnp.sqrt(v / c2) + 1e-8) + (1e-2 * w if w.ndim > 1 else 0)), p, mu, nu)
        if half:
            ok = jnp.isfinite(norm)
            p, mu, nu = jax.tree.map(lambda new, was: jnp.where(ok, new, was), (p, mu, nu), old)
            t = jnp.where(ok, t, t - 1)
            good = jnp.where(ok, good + 1, 0)
            scale = jnp.where(ok, jnp.where(good >= 500, jnp.minimum(scale * 2, 2.0 ** 24), scale), jnp.maximum(scale / 2, 1.0))
            good = jnp.where(good >= 500, 0, good)
            m = {**m, "scale": scale}
        return p, (mu, nu, t, scale, good), {**m, "loss": total, "grad": norm}

    @jax.jit
    def grade(p, fz, b):
        """Right or wrong for every line and half-move, imagining from its own pictures."""
        z, rows = run_encode(fz, b["boards"][:, 0]), []
        for i in range(b["moves"].shape[1] + 1):
            if i:
                z = step.stateless_call(p["step"], fixed[0], [z, b["moves"][:, i - 1].astype(jnp.int32)])[0]
            bd, legal = b["boards"][:, i].astype(jnp.int32), unbits(b["legal"][:, i])
            r = read.stateless_call(p["read"], fixed[1], z)[0]
            sq = (r["board"].argmax(-1) == bd[:, :64])
            rest = {n: r[n].argmax(-1) == bd[:, s] for n, (s, _) in SLOTS.items()}
            mine, real = (run_judge(fz, x, legal.astype(jnp.float32)) for x in (z, run_encode(fz, b["boards"][:, i])))
            cen = (jnp.arange(mine["value"].shape[-1]) + 0.5) / mine["value"].shape[-1]
            wp = [(jax.nn.softmax(x["value"]) * cen).sum(-1) for x in (mine, real)]
            guess = r["legal"] > 0
            rows.append({"board": sq.all(-1), "squares": sq.mean(-1), **rest,
                         "all_but_clock": sq.all(-1) & rest["castling"] & rest["ep"] & rest["side"],
                         "legal_set": (guess == (legal > 0)).all(-1), "legal_wrong": (guess != (legal > 0)).sum(-1),
                         "wp_error": jnp.abs(wp[0] - wp[1]), "same_move": mine["policy"].argmax(-1) == real["policy"].argmax(-1)})
        return jax.tree.map(lambda *x: jnp.stack([y.astype(jnp.float32) for y in x], 1), *rows)

    tests = {n: np.load(Path(a.data) / f"test_{n}.npz") for n in ("random", "model")}
    tests = {n: {k: z[k][:a.n_eval] for k in z.files} for n, z in tests.items()}

    def evaluate(p):
        res, n = {}, min(1024, a.n_eval) // len(jax.devices()) * len(jax.devices())
        for name, t in tests.items():
            parts = [jax.device_get(grade(p, frozen, jax.device_put({k: v[i:i + n] for k, v in t.items()}, spread)))
                     for i in range(0, len(t["moves"]) - n + 1, n)]
            res[name] = {k: [round(float(x), 5) for x in np.concatenate([q[k] for q in parts]).mean(0)] for k in parts[0]}
        return res

    def save(p):
        for name, net in (("step", step), ("read", read)):
            for v, x in zip(net.trainable_variables, jax.device_get(p[name])):
                v.assign(x)
            net.save_weights(out / f"{name}.weights.h5")

    lines, ready = Lines(str(Path(a.data) / "train_fens.txt"), a.batch, a.plies, a.workers), queue.Queue(4)

    def feed():
        try:
            for b in lines:
                ready.put(jax.device_put(b, spread))
        except Exception as e:                  # shown by the training loop
            ready.put(e)
    threading.Thread(target=feed, daemon=True).start()

    def show(res):
        for name, r in res.items():
            print(f"   {name:6s} board right after 0, 1, 2 ... half-moves: " + " ".join(f"{100*x:.2f}" for x in r["board"])
                  + "  | win chance off by " + " ".join(f"{100*x:.1f}" for x in r["wp_error"])
                  + "  | same best move " + " ".join(f"{100*x:.0f}" for x in r["same_move"])
                  + "  | legal moves all right " + " ".join(f"{100*x:.0f}" for x in r["legal_set"]), flush=True)

    t0 = t = time.time()
    waited, last, res = 0.0, 0, {}
    for i in range(1, a.steps + 1):
        tw = time.time()
        b = ready.get()
        if isinstance(b, Exception):
            raise b
        waited += time.time() - tw
        frac = min(1.0, max(i / a.steps, (time.time() - t0) / (60 * a.minutes)))
        lr = a.lr * min(1.0, i / 300) * (0.5 + 0.5 * np.cos(np.pi * frac))
        params, opt, m = train(params, opt, frozen, b, lr)
        done = frac >= 1.0 or i == a.steps or (a.bench and i == a.bench)
        if i == 5:                                  # compiled: start the clock
            jax.block_until_ready(params)
            print(f"first 5 steps (compiling) {time.time() - t0:.0f}s", flush=True)
            t, waited, last = time.time(), 0.0, i
        if i % (a.eval_every // 10 or 1) == 0 or done:
            m = {k: float(v) for k, v in m.items()}
            s = time.time() - t
            rate = (i - last) * a.batch / max(s, 1e-9)
            print(f"step {i:,}  {(time.time() - t0) / 60:.1f} min  " + "  ".join(f"{k} {v:.4f}" for k, v in m.items())
                  + f"  | {rate:,.0f} lines/s, {rate * a.plies:,.0f} imagined boards/s, waiting for data {100 * waited / max(s, 1e-9):.0f}%", flush=True)
            if not np.isfinite(m["loss"]):
                sys.exit("the loss is not a number")
            t, waited, last = time.time(), 0.0, i
        if i % a.eval_every == 0 or done:
            res = evaluate(params)
            show(res)
            with open(out / "log.jsonl", "a") as f:
                f.write(json.dumps({"step": i, "minutes": (time.time() - t0) / 60, **m, "eval": res}) + "\n")
            save(params)
            t, waited, last = time.time(), 0.0, i
        if done:
            break
    lines.close()
    verdict = {n: r["board"][1] >= 0.99 and r["board"][3] >= 0.95 for n, r in res.items()}
    print(f"finished at step {i:,} after {(time.time() - t0) / 60:.1f} min; pass marks: {verdict}", flush=True)


if __name__ == "__main__":
    main()
