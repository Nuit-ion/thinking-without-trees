"""The planner learns from winning while dreaming in loops (chessr/looplearn.py; docs/IMAGINATION.md, step 5).

    python scripts/train_plan_loops.py --config configs/plan_loops.json --run plan_loops --precision mixed_bfloat16 --max-hours 5

Games against Stockfish at matched strength and against itself, as in step 3c (scripts/train_plan_wins.py). The number of
loops is drawn per batch of moves from the config's "ks". Writes data/runs/<run>/: log.csv, state.json, L.npz (planner A's
weights a<i>, critic, the loop module's b<i>), optimizer.npz. --resume continues. --bench: one short round, timed.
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
from train_plan_wins import practice_elo  # noqa: E402

DEFAULTS = dict(start="plan_wins/A.npz", ks=[2, 4, 8], max_loops=8, rounds=1000, lessons=40_000, window=8, batch=64, micro=4, epochs=2,
                lr=3e-5, temperature=0.15, look_temperature=1.0, lam=0.97, clip=0.2, max_kl=0.02, critic_weight=0.25, critic_rounds=1,
                duels=0.5, starts="rl/starts_tactics.epd", sf_scores={"300": 0.75, "1000": 0.5, "3000": 0.2, "10000": 0.08},
                base="rl_long/last.keras", imagination="imagine_gpu/winner", seed=0)


class Table:
    """The next game: against itself, or against Stockfish at a strength where it scores about half."""

    def __init__(self, cfg, starts, rng, scores):
        self.cfg, self.starts, self.rng, self.n = cfg, starts, rng, 0
        self.score = {int(k): v for k, v in (scores or cfg["sf_scores"]).items()}

    def __call__(self):
        kind = self.starts[self.rng.integers(len(self.starts))]
        self.n += 1
        fen, flip = kind[self.rng.integers(len(kind))], bool(self.rng.integers(2))
        if self.rng.random() < self.cfg["duels"]:
            return {"fen": fen, "white": True, "nodes": 0}
        levels = sorted(self.score)
        w = np.exp(-0.5 * ((np.array([self.score[n] for n in levels]) - 0.5) / 0.15) ** 2) + 0.02
        return {"fen": fen, "white": flip, "nodes": int(self.rng.choice(levels, p=w / w.sum()))}

    def seen(self, r):
        if r["nodes"]:
            self.score[r["nodes"]] += 0.005 * (r["score"] - self.score[r["nodes"]])


def main():
    from chessr.arena import Arena
    from chessr.dreamlearn import N_TWICE, Memory
    from chessr.looplearn import LoopLearner, LoopRecorder
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--group", type=int, default=32)
    ap.add_argument("--max-groups", type=int, default=8)
    ap.add_argument("--precision", default="float32")
    ap.add_argument("--max-hours", type=float)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--bench", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    cfg = {**DEFAULTS, **json.loads(Path(a.config).read_text())}
    run = paths.RUNS / a.run
    run.mkdir(parents=True, exist_ok=True)
    state, weights = {"round": 0, "games": 0, "scores": {}, "lessons": 0}, paths.RUNS / cfg["start"]
    if a.resume and (run / "state.json").exists():
        state, weights = json.loads((run / "state.json").read_text()), run / "L.npz"
    elif (run / "log.csv").exists():
        sys.exit(f"{run} already holds a run: use --resume or another name")
    (run / "config.json").write_text(json.dumps(cfg, indent=2))
    rng = np.random.default_rng([cfg["seed"], state["round"]])
    rows = (paths.DATA / cfg["starts"]).read_text().splitlines()
    starts = [[" ".join(x.split()[:4]) for x in rows if f'"{kind}"' in x] for kind in ("opening", "position")]
    assert all(starts)
    table = Table(cfg, starts, rng, state["scores"])
    Lr = LoopLearner(paths.RUNS / cfg["base"], paths.RUNS / cfg["imagination"], {"L": weights}, a.precision, cfg["temperature"],
                     cfg["look_temperature"], cfg["lr"], cfg["clip"], cfg["critic_weight"], seed=cfg["seed"] + state["round"], K=cfg["max_loops"], micro=cfg["micro"])
    tree = Lr._jax.tree
    if a.resume and (run / "optimizer.npz").exists():
        z, (flat, shape) = np.load(run / "optimizer.npz"), tree.flatten(Lr.opt["L"])
        Lr.opt["L"] = tree.unflatten(shape, [Lr._jax.numpy.asarray(z[f"a{i}"]) for i in range(len(flat))])
    print(f"round {state['round']}, {Lr._jax.devices()}, {a.workers} workers x 2 x {a.group} games, loops {cfg['ks']}; learning "
          f"{sum(x.size for x, own in zip(Lr.params['L'], Lr.learns['L']) if own):,}", flush=True)
    memory, rec, entropy, looks = Memory(), LoopRecorder(cfg["window"]), [], Counter()

    def pick(tokens, legal, uid):
        live = np.flatnonzero((uid >= 0) & (legal[:, 0] >= 0))
        side = tokens[:, 67] & 1
        twice = np.zeros((len(uid), N_TWICE, 2), np.uint32)
        twice[live] = memory.look(uid[live], tokens[live])
        k = int(rng.choice(cfg["ks"]))
        looks[k] += len(live)
        move, slot, lp, v, ent, after, read = Lr.act("L", k, tokens, legal, twice)
        memory.moved(uid[live], after[live])
        entropy.extend(ent[live].tolist())
        rec.add(uid[live], side[live], np.zeros(len(live), np.int32), {**{key: x[live] for key, x in read.items()}, "act": slot[live],
                                                                       "lp": lp[live], "v": v[live]})
        return (move,)
    pick.by_game = True
    arena, longest = Arena(table, str(paths.stockfish_path()), a.workers, a.group, a.max_groups, rep=True), 0.0
    try:
        for r in range(state["round"] + 1, cfg["rounds"] + 1):
            t1, games, positions = time.time(), [], 0

            def on_game(g):
                rec.game_over(g)
                table.seen(g)
                memory.forget(g["uid"])
                games.append(g)
            want, warm = (3000 if a.bench else cfg["lessons"]), None
            while sum(len(g) for _, g, _ in rec.done) < want:
                positions += arena.run(pick, 8, on_game=on_game)["positions"]
                if warm is None and sum(len(g) for _, g, _ in rec.done) >= 1000:
                    warm = (time.time(), positions)                         # every number of loops compiled by now
            t2 = time.time()
            s = rec.windows(0, cfg["lam"])
            w = s["real"]
            base = float(np.sqrt(np.mean((s["v"][w] - s["ret"][w]) ** 2)))
            if r <= cfg["critic_rounds"]:                                       # forecast first: no judging of choices yet
                s["adv"] = np.zeros_like(s["adv"])
            up = {**Lr.update("L", s, min(cfg["batch"], len(w)), cfg["epochs"], rng, cfg["max_kl"]), "forecast_error": base,
                  "lessons": int(w.sum())}
            del s
            t3 = time.time()
            if a.bench:
                after = (positions - warm[1]) / max(t2 - warm[0], 1e-9) if warm else float("nan")
                mem = (Lr._jax.devices()[0].memory_stats() or {}).get("peak_bytes_in_use", 0) / 2**30
                print(f"BENCH playing {positions / (t2 - t1):.0f} moves/s with compiling, {after:.1f} moves/s after; learning "
                      f"{up['lessons'] * cfg['epochs'] / (t3 - t2):.0f} lessons/s with compiling ({up['updates']} updates); "
                      f"peak memory {mem:.1f} GiB", flush=True)
                break
            sf = [(g["nodes"], g["score"]) for g in games if g["nodes"]]
            why = Counter(g["reason"] for g in games)
            row = {"round": r, "games": len(games), "elo": round(practice_elo(sf), 1), "sf_games": len(sf),
                   "entropy": round(float(np.mean(entropy)), 4), **{f"k{k}": looks[k] for k in cfg["ks"]},
                   **{k: (round(up[k], 5) if isinstance(up.get(k), float) else up.get(k, "")) for k in
                      ("lessons", "forecast_error", "critic_error", "kl", "clipped", "grad", "updates")},
                   "repetitions": round(why["repetition"] / len(games), 4), "plies": round(float(np.mean([g["plies"] for g in games])), 1),
                   "play_s": round(t2 - t1, 1), "train_s": round(t3 - t2, 1), "moves_per_s": round(positions / (t2 - t1))}
            entropy.clear()
            looks.clear()
            new = not (run / "log.csv").exists()
            with open(run / "log.csv", "a", newline="") as f:
                wr = csv.DictWriter(f, list(row))
                if new:
                    wr.writeheader()
                wr.writerow(row)
            Lr.save("L", run / "L.npz")
            np.savez(run / "optimizer.npz", **{f"a{i}": np.asarray(v) for i, v in enumerate(tree.leaves(Lr.opt["L"]))})
            state = {"round": r, "games": state["games"] + len(games), "scores": table.score, "lessons": state["lessons"] + row["lessons"]}
            (run / "state.json").write_text(json.dumps(state))
            print(f"ROUND {r}  practice Elo {row['elo']:.0f} ({len(sf)})  entropy {row['entropy']:.2f}  kl {up['kl']:.4f}  forecast "
                  f"{base:.3f}  repetitions {row['repetitions']:.2f}  {row['moves_per_s']} moves/s  play {t2 - t1:.0f}s train {t3 - t2:.0f}s",
                  flush=True)
            longest = max(longest, time.time() - t1)
            if a.max_hours and time.time() - t0 + 1.1 * longest > a.max_hours * 3600:
                print("time budget: stopping; --resume continues", flush=True)
                break
    finally:
        arena.close()
    print(f"done after {(time.time() - t0) / 60:.1f} min, {state['games']:,} games, {state['lessons']:,} lessons -> {run}", flush=True)


if __name__ == "__main__":
    main()
