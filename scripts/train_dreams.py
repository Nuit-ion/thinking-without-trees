"""Learning from its own dreams: play dreamt games, learn from the dreams and the results, repeat
(chessr/dreamlearn.py; docs/IMAGINATION.md, step 3a).

    python scripts/train_dreams.py --config configs/dreams.json --run dreams

Writes data/runs/<run>/: log.csv, state.json, last.keras, optimizer.npz and round_<n>.keras every `keep_every`
rounds. --resume continues (the lessons of earlier rounds are not kept). --bench N: play N games, time playing and
50 updates, stop. `fresh_same_move`: how often the first look already agreed with the dream on lessons it had not
trained on yet.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

os.environ["KERAS_BACKEND"] = "jax"
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

from chessr import paths  # noqa: E402

DEFAULTS = dict(init="rl_long/last.keras", imagination="imagine_gpu/winner", rounds=1000, games=2048, keep=3, reuse=1.5, batch=1024,
                lr=5e-5, warmup=200, value_weight=0.5, imagined=0.5, lines=4, replies=2, plies=3, trust=0.02, lam=0.95,
                selfplay=0.5, tactics=0.25, starts="rl/starts_tactics.epd", sf_nodes=[100, 300, 1000, 3000, 10000],
                sf_scores={"100": 0.85, "300": 0.7, "1000": 0.4, "3000": 0.15, "10000": 0.04}, keep_every=5, seed=0)


def main():
    from chessr.arena import Arena
    from chessr.dreamlearn import DreamLearner, DreamRecorder, Memory
    from train_rl import Opponents
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--group", type=int, default=32, help="games per group; each worker runs two groups")
    ap.add_argument("--max-groups", type=int, default=8)
    ap.add_argument("--precision", default="float32", help="mixed_bfloat16 on a newer GPU or a TPU, mixed_float16 on a T4")
    ap.add_argument("--max-hours", type=float)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--bench", type=int, default=0)
    a = ap.parse_args()
    t0 = time.time()
    cfg = {**DEFAULTS, **json.loads(Path(a.config).read_text())}
    run = paths.RUNS / a.run
    run.mkdir(parents=True, exist_ok=True)
    state, path = {"round": 0, "games": 0, "scores": {}}, paths.RUNS / cfg["init"]
    if a.resume and (run / "state.json").exists():
        state, path = json.loads((run / "state.json").read_text()), run / "last.keras"
    elif (run / "log.csv").exists():
        sys.exit(f"{run} already holds a run: use --resume or another name")
    (run / "config.json").write_text(json.dumps(cfg, indent=2))
    rng = np.random.default_rng([cfg["seed"], state["round"]])
    rows = (paths.DATA / cfg["starts"]).read_text().splitlines()
    starts = [[" ".join(x.split()[:4]) for x in rows if f'"{kind}"' in x] for kind in ("opening", "position", "tactic")]
    assert all(starts)
    opponents = Opponents(cfg, starts, rng, state["scores"])
    m = DreamLearner(path, paths.RUNS / cfg["imagination"], a.precision, cfg["lr"], cfg["warmup"], cfg["value_weight"],
                     cfg["imagined"], cfg["lines"], cfg["replies"], cfg["plies"], cfg["trust"], seed=cfg["seed"] + state["round"])
    if a.resume and (run / "optimizer.npz").exists():
        z = np.load(run / "optimizer.npz")
        flat, tree = m._jax.tree.flatten(m.ov)
        m.ov = m._jax.tree.unflatten(tree, m._jax.device_put([z[f"a{i}"] for i in range(len(flat))], m.same))
    print(f"{path}: round {state['round']}, devices {m._jax.devices()}, {a.workers} workers x 2 x {a.group} games, "
          f"{sum(x.size for x in m.tv):,} numbers learn", flush=True)

    memory, rec = Memory(), DreamRecorder()

    def pick(tokens, legal, uid):
        live = np.flatnonzero((uid >= 0) & (legal[:, 0] >= 0))
        twice = np.zeros((len(uid), 8, 2), np.uint32)
        twice[live] = memory.look(uid[live], tokens[live])
        move, pi, value, first, after, _, _ = m.act(tokens, legal, twice)
        memory.moved(uid[live], after[live])
        return move, pi, value, first
    pick.by_game = True
    arena = Arena(opponents, str(paths.stockfish_path()), a.workers, a.group, a.max_groups, rep=True)
    buffer, longest = [], 0.0
    try:
        for r in range(state["round"] + 1, cfg["rounds"] + 1):
            t1, games = time.time(), []

            def on_game(g):
                rec.on_game(g)
                opponents.seen(g)
                memory.forget(g["uid"])
                games.append(g)
            if a.bench:                                        # leave the compiling out of the timing
                arena.run(pick, 1, rec.on_batch, on_game)
                t1 = time.time()
            st = arena.run(pick, a.bench or cfg["games"], rec.on_batch, on_game)
            t2 = time.time()
            s = rec.samples(cfg["lam"])
            buffer = (buffer + [s])[-cfg["keep"]:]
            pool = {k: np.concatenate([x[k] for x in buffer]) for k in s}
            steps = max(1, int(cfg["reuse"] * len(s["ret"]) / cfg["batch"]))
            if a.bench:
                m.update(pool, cfg["batch"], 2, rng)
                t3 = time.time()
                m.update(pool, cfg["batch"], 50, rng)
                print(f"BENCH playing {st['positions'] / (t2 - t1):,.0f} dreamt moves/s ({st['positions']:,} moves, {len(games)} games); "
                      f"training {50 * cfg['batch'] / (time.time() - t3):,.0f} lessons/s", flush=True)
                break
            fresh = m.update(s, cfg["batch"], min(4, steps), rng)
            up = m.update(pool, cfg["batch"], steps, rng)
            t3 = time.time()
            by = defaultdict(list)
            for g in games:
                if not g["tactic"]:
                    by[g["nodes"]].append(g["score"])
            why = Counter(g["reason"] for g in games)
            p = s["pi"].astype(np.float32)
            row = {"round": r, "games": len(games), "lessons": len(s["ret"]),
                   **{f"sf{n}": round(float(np.mean(by[n])), 4) if by[n] else "" for n in cfg["sf_nodes"]},
                   **{f"sf{n}_games": len(by[n]) for n in cfg["sf_nodes"]},
                   "self_draws": round(float(np.mean([x == 0.5 for x in by[0]])), 4) if by[0] else "",
                   "repetitions": round(why["repetition"] / len(games), 4),
                   "plies": round(float(np.mean([g["plies"] for g in games])), 1),
                   "entropy": round(float(-(p * np.log(np.maximum(p, 1e-9))).sum(-1).mean()), 4),
                   "dream_forecast_error": round(float(np.sqrt(np.mean((s["value"] - s["ret"]) ** 2))), 4),
                   "first_forecast_error": round(float(np.sqrt(np.mean((s["first"] - s["ret"]) ** 2))), 4),
                   "fresh_same_move": round(fresh["same_move"], 4), "fresh_kl": round(fresh["kl_real"], 4),
                   **{k: round(v, 5) if isinstance(v, float) else v for k, v in up.items()},
                   "play_s": round(t2 - t1, 1), "train_s": round(t3 - t2, 1), "moves_per_s": round(st["positions"] / (t2 - t1))}
            new = not (run / "log.csv").exists()
            with open(run / "log.csv", "a", newline="") as f:
                w = csv.DictWriter(f, list(row))
                if new:
                    w.writeheader()
                w.writerow(row)
            m.save(run / "last.keras")
            np.savez(run / "optimizer.npz", **{f"a{i}": np.asarray(v) for i, v in enumerate(m._jax.tree.leaves(m.ov))})
            if r % cfg["keep_every"] == 0:
                (run / f"round_{r:03d}.keras").write_bytes((run / "last.keras").read_bytes())
            state = {"round": r, "games": state["games"] + len(games), "scores": opponents.score}
            (run / "state.json").write_text(json.dumps(state))
            print(f"ROUND {r}  " + "  ".join(f"sf{n} {100 * np.mean(by[n]):.0f}% ({len(by[n])})" for n in cfg["sf_nodes"] if by[n])
                  + f"  self draws {row['self_draws']}  lessons {row['lessons']:,}  first look agrees with the dream {100 * fresh['same_move']:.1f}%  "
                  f"kl {up['kl_real']:.3f} pictured {up['kl_pictured']:.3f}  forecast error {row['first_forecast_error']:.3f}  entropy {row['entropy']:.2f}"
                  f"  skipped {up['skipped']}  {row['moves_per_s']} moves/s  play {t2 - t1:.0f}s train {t3 - t2:.0f}s", flush=True)
            longest = max(longest, time.time() - t1)
            if a.max_hours and time.time() - t0 + 1.15 * longest > a.max_hours * 3600:
                print("time budget: stopping; --resume continues", flush=True)
                break
    finally:
        arena.close()
    print(f"done after {(time.time() - t0) / 60:.1f} min, {state['games']:,} games -> {run}", flush=True)


if __name__ == "__main__":
    main()
