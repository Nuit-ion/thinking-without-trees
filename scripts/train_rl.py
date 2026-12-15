"""Learning from wins: play games, learn from the results, repeat (chessr/rl.py).

    python scripts/train_rl.py --config configs/rl_loops.json --run rl_loops

Each round plays `games` more games with the current model (moves drawn at `temperature`), then
trains once on every move of the games that finished. A share `selfplay` of the games is against
itself; the rest are against Stockfish 19 at fixed nodes, mostly at the rungs where the score is
closest to even. The first `value_rounds` rounds train only the value head's forecast, so that
the policy is judged against realistic expectations. Writes data/runs/<run>/: log.csv,
state.json, last.keras and round_<n>.keras every `keep_every` rounds. --resume continues.

A share `tactics` of the games starts where there is a tactic to find (scripts/make_tactic_starts.py),
with the model to move. They are counted apart: they say nothing about which opponent is an even match.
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

import numpy as np  # noqa: E402

from chessr import paths  # noqa: E402

# value_weight is small on purpose: measured on real games, the forecast's gradient in the shared
# layers is 8 times the policy's, so at 0.25 it, not winning, decided how the play changed. The
# value head itself still learns at full speed (Adam ignores the scale of its own loss).
DEFAULTS = dict(k=1, rounds=36, games=2048, batch=1024, lr=1e-5, warmup=200, temperature=0.5, lam=0.95, clip=0.2,
                max_kl=0.02, epochs=1, value_weight=0.02, entropy_weight=0.0, value_rounds=2, selfplay=0.5,
                sf_nodes=[30, 100, 300, 1000, 3000], starts="rl/starts.epd", keep_every=6, seed=0, micro=1,
                tactics=0.0, sf_scores={})


class Opponents:
    """Draws the next game: start position, colour, opponent. Keeps a running score per rung."""

    def __init__(self, cfg, starts, rng, scores=None):
        self.cfg, self.starts, self.rng, self.n = cfg, starts, rng, 0
        self.score = {int(n): 0.5 for n in cfg["sf_nodes"]}
        self.score.update({int(k): v for k, v in (scores or cfg["sf_scores"]).items()})

    def weights(self):
        s = np.array([self.score[n] for n in self.cfg["sf_nodes"]])
        w = np.exp(-0.5 * ((s - 0.5) / 0.12) ** 2) + 0.03
        return w / w.sum()

    def __call__(self):
        self.n += 1
        tactic = self.rng.random() < self.cfg["tactics"]
        kind = self.starts[2 if tactic else self.rng.integers(2)]
        nodes = 0 if self.rng.random() < self.cfg["selfplay"] else int(self.rng.choice(self.cfg["sf_nodes"], p=self.weights()))
        fen = kind[self.rng.integers(len(kind))]
        return {"fen": fen, "white": fen.split()[1] == "w" if tactic else bool(self.n % 2), "nodes": nodes, "tactic": tactic}

    def seen(self, r):
        if r["nodes"] and not r["tactic"]:
            self.score[r["nodes"]] += 0.005 * (r["score"] - self.score[r["nodes"]])


def main():
    from chessr.arena import Arena
    from chessr.rl import Learner, Recorder, load_for_rl
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--group", type=int, default=48, help="games per group; each worker runs two groups")
    ap.add_argument("--precision", default="float32", help="mixed_bfloat16 on a GPU")
    ap.add_argument("--max-hours", type=float)
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    cfg = {**DEFAULTS, **json.loads(Path(a.config).read_text())}
    run = paths.RUNS / a.run
    run.mkdir(parents=True, exist_ok=True)
    (run / "config.json").write_text(json.dumps(cfg, indent=2))
    state = {"round": 0, "games": 0, "scores": {}}
    path = paths.RUNS / cfg["init"]
    if a.resume and (run / "state.json").exists():
        state, path = json.loads((run / "state.json").read_text()), run / "last.keras"
    elif (run / "log.csv").exists():
        sys.exit(f"{run} already holds a run: use --resume or another name")
    rng = np.random.default_rng([cfg["seed"], state["round"]])

    lines = (paths.DATA / cfg["starts"]).read_text().splitlines()
    starts = [[" ".join(x.split()[:4]) for x in lines if f'"{kind}"' in x] for kind in ("opening", "position", "tactic")]
    if not all(starts[:3 if cfg["tactics"] else 2]):
        sys.exit("the start file needs openings and positions (scripts/make_rl_starts.py), and tactics if the "
                 "config asks for them (scripts/make_tactic_starts.py)")
    opponents = Opponents(cfg, starts, rng, state["scores"])
    model = load_for_rl(path, a.precision)
    model.get_layer("core").max_loops = cfg["k"]       # memory for the loops used, not the most it ever had
    learner = Learner(model, cfg["lr"], cfg["temperature"], cfg["clip"], cfg["value_weight"],
                      cfg["entropy_weight"], cfg["warmup"], seed=cfg["seed"] + state["round"], micro=cfg["micro"])
    if a.resume and (run / "optimizer.npz").exists():
        z = np.load(run / "optimizer.npz")
        learner.ov = [learner._jax.numpy.asarray(z[f"a{i}"]) for i in range(len(learner.ov))]
    print(f"{path}: {learner.model.count_params():,} parameters, k = {cfg['k']}, round {state['round']} of "
          f"{cfg['rounds']}; {len(starts[0]):,} openings, {len(starts[1]):,} positions, {len(starts[2]):,} tactics", flush=True)

    arena = Arena(opponents, str(paths.stockfish_path()), a.workers, a.group, rep=True)
    rec, longest = Recorder(), 0.0
    try:
        for r in range(state["round"] + 1, cfg["rounds"] + 1):
            t1 = time.time()
            games = []

            def on_game(g):
                rec.on_game(g)
                opponents.seen(g)
                games.append(g)
            st = arena.run(learner.picker(cfg["k"]), cfg["games"], rec.on_batch, on_game)
            t2 = time.time()
            s = rec.samples(cfg["lam"])
            up = learner.update(s, cfg["k"], cfg["batch"], rng, cfg["epochs"], cfg["max_kl"], r > cfg["value_rounds"])
            t3 = time.time()
            by = defaultdict(list)
            for g in games:
                if not g["tactic"]:
                    by[g["nodes"]].append(g["score"])
            own = [g for g in games if g["nodes"] == 0]
            sharp = [g["score"] for g in games if g["nodes"] and g["tactic"]]
            why = Counter(g["reason"] for g in games)
            row = {"round": r, "games": len(games), "moves": len(s["adv"]),
                   **{f"sf{n}": round(float(np.mean(by[n])), 4) if by[n] else "" for n in cfg["sf_nodes"]},
                   **{f"sf{n}_games": len(by[n]) for n in cfg["sf_nodes"]},
                   "tactics": round(float(np.mean(sharp)), 4) if sharp else "", "tactics_games": len(sharp),
                   "self_draws": round(float(np.mean([g["score"] == 0.5 for g in own])), 4) if own else "",
                   "repetitions": round(why["repetition"] / len(games), 4),
                   "plies": round(float(np.mean([g["plies"] for g in games])), 1),
                   "forecast_error": round(float(np.sqrt(np.mean(s["adv"] ** 2))), 4),
                   **{k: round(v, 5) if isinstance(v, float) else v for k, v in up.items()},
                   "play_s": round(t2 - t1, 1), "train_s": round(t3 - t2, 1), "moves_per_s": round(st["positions"] / (t2 - t1))}
            new = not (run / "log.csv").exists()
            with open(run / "log.csv", "a", newline="") as f:
                w = csv.DictWriter(f, list(row))
                if new:
                    w.writeheader()
                w.writerow(row)
            learner.save(run / "last.keras")
            np.savez(run / "optimizer.npz", **{f"a{i}": np.asarray(v) for i, v in enumerate(learner.ov)})
            if r % cfg["keep_every"] == 0:
                (run / f"round_{r:03d}.keras").write_bytes((run / "last.keras").read_bytes())
            state = {"round": r, "games": state["games"] + len(games), "scores": opponents.score}
            (run / "state.json").write_text(json.dumps(state))
            print(f"ROUND {r}/{cfg['rounds']}  " + "  ".join(f"sf{n} {100*np.mean(by[n]):.1f}% ({len(by[n])})" for n in cfg["sf_nodes"] if by[n])
                  + (f"  tactics {100*np.mean(sharp):.1f}% ({len(sharp)})" if sharp else "")
                  + f"  self draws {row['self_draws']}  entropy {up['entropy']:.3f}  kl {up['kl']:.4f}  clipped {up['clipped']:.3f}"
                  f"  updates {up['updates']}  play {t2-t1:.0f}s train {t3-t2:.0f}s", flush=True)
            longest = max(longest, time.time() - t1)
            if a.max_hours and time.time() - t0 + 1.2 * longest > a.max_hours * 3600:
                print("time budget: stopping; --resume continues", flush=True)
                break
    finally:
        arena.close()
    print(f"done after {(time.time() - t0) / 60:.1f} min, {state['games']:,} games -> {run}")


if __name__ == "__main__":
    main()
