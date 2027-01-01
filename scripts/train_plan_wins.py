"""Two planners learn from winning, side by side (chessr/planlearn.py; docs/IMAGINATION.md, step 3c).

    python scripts/train_plan_wins.py --config configs/plan_wins.json --run plan_wins --precision mixed_bfloat16 --max-hours 1

Writes data/runs/<run>/: log.csv, state.json, A.npz, C.npz (as scripts/duel_planners.py reads them), optimizer.npz. --resume
continues. "practice Elo": the rating on our Stockfish ladder (100 nodes = 0) that explains an arm's practice results
against Stockfish that round; its moves are drawn, not always the best, so it understates the arm. --bench: one short round, timed.

Step 6: "replies" and "answers" in the config set the shape of the dream (configs/fair_wins.json); one planner alone plays itself.
best.npz: with two planners the one that is ahead in their games against each other over the last 6 rounds.
Step 7: "valuer" is the network that practised, and with "lead" it also names the moves the dream follows (configs/practised_wins.json).
Step 10: "think" is a rule for thinking on (think.json, beside the config): the dream goes on where it matters.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

os.environ["KERAS_BACKEND"] = "jax"
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402

from chessr import paths  # noqa: E402

LADDER = {100: 0, 300: 151, 1000: 476, 3000: 906, 10000: 1200, 30000: 1419}
DEFAULTS = dict(arms={"A": [0, False, "planner/none.npz"], "C": [8, True, "planner/kept.npz"]}, rounds=1000, lessons=60_000, window=8,
                batch=64, epochs=2, lr=1e-4, temperature=0.25, lam=0.97, clip=0.2, max_kl=0.02, critic_weight=0.25, critic_rounds=1,
                duels=0.5, starts="rl/starts_tactics.epd", sf_scores={"300": 0.75, "1000": 0.5, "3000": 0.2, "10000": 0.08},
                base="rl_long/last.keras", imagination="imagine_gpu/winner", seed=0, valuer=None, lead=None, replies=2, answers=1, rules=None, think=None)


class Table:
    """The next game: A against C, or one of them against Stockfish. Remembers who sits where."""

    def __init__(self, cfg, starts, rng, scores):
        self.cfg, self.starts, self.rng, self.n, self.who = cfg, starts, rng, 0, {}
        self.score = {int(k): v for k, v in (scores or cfg["sf_scores"]).items()}

    def __call__(self):
        i, kind = self.n, self.starts[self.rng.integers(len(self.starts))]
        self.n += 1
        fen, flip = kind[self.rng.integers(len(kind))], bool(self.rng.integers(2))
        if self.rng.random() < self.cfg["duels"]:
            self.who[i] = (int(flip), int(not flip)) if len(self.cfg["arms"]) > 1 else (0, 0)   # arm of White, arm of Black; one arm: itself
            return {"fen": fen, "white": True, "nodes": 0}
        arm, levels = int(self.rng.integers(len(self.cfg["arms"]))), sorted(self.score)
        w = np.exp(-0.5 * ((np.array([self.score[n] for n in levels]) - 0.5) / 0.15) ** 2) + 0.02
        self.who[i] = (arm, arm)
        return {"fen": fen, "white": flip, "nodes": int(self.rng.choice(levels, p=w / w.sum()))}

    def seen(self, r):
        if r["nodes"]:
            self.score[r["nodes"]] += 0.005 * (r["score"] - self.score[r["nodes"]])


def practice_elo(results):
    """[(nodes, score)] -> rating with the same expected total."""
    if not results:
        return float("nan")
    lv, total = np.array([LADDER[n] for n, _ in results], float), sum(s for _, s in results)
    lo, hi = -1000.0, 2500.0
    for _ in range(40):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if (1 / (1 + 10 ** ((lv - mid) / 400))).sum() < total else (lo, mid)
    return lo


def main():
    from chessr.arena import Arena
    from chessr.dreamlearn import N_TWICE, Memory
    from chessr.planlearn import PlanLearner, PlanRecorder
    from chessr.thinking import read_rule
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--group", type=int, default=32)
    ap.add_argument("--max-groups", type=int, default=8)
    ap.add_argument("--fixed", action="store_true", help="always dream about max-groups at once: one batch size to compile")
    ap.add_argument("--precision", default="float32")
    ap.add_argument("--lessons", type=int, help="per round, instead of the config's")
    ap.add_argument("--rules", help="step 6b: a closer look at what is allowed on a pictured board")
    ap.add_argument("--batch", type=int, help="windows per lesson step, instead of the config's")
    ap.add_argument("--think", help="the rule for thinking on, a file beside the config, instead of the config's")
    ap.add_argument("--max-plies", type=int, default=600, help="games longer than this are drawn (short ones for a trial)")
    ap.add_argument("--max-hours", type=float)
    ap.add_argument("--keep-every", type=int, default=0, help="also keep the planners of every so many rounds (round20_A.npz)")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--bench", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    cfg = {**DEFAULTS, **json.loads(Path(a.config).read_text()), **{k: getattr(a, k) for k in ("lessons", "batch", "think") if getattr(a, k)}}
    run = paths.RUNS / a.run
    run.mkdir(parents=True, exist_ok=True)
    state, names = {"round": 0, "games": 0, "scores": {}, "lessons": 0}, list(cfg["arms"])
    weights = {n: paths.RUNS / cfg["arms"][n][2] for n in names}
    if a.resume and (run / "state.json").exists():
        state, weights = json.loads((run / "state.json").read_text()), {n: run / f"{n}.npz" for n in names}
    elif (run / "log.csv").exists():
        sys.exit(f"{run} already holds a run: use --resume or another name")
    (run / "config.json").write_text(json.dumps(cfg, indent=2))
    if not (run / "best.npz").exists():
        shutil.copy(weights[names[0]], run / "best.npz")                  # so that a match can be played even if no round is finished
    rng = np.random.default_rng([cfg["seed"], state["round"]])
    rows = (paths.DATA / cfg["starts"]).read_text().splitlines()
    starts = [[" ".join(x.split()[:4]) for x in rows if f'"{kind}"' in x] for kind in ("opening", "position")]
    assert all(starts)
    table = Table(cfg, starts, rng, state["scores"])
    L = PlanLearner(paths.RUNS / cfg["base"], paths.RUNS / cfg["imagination"], {n: (*cfg["arms"][n][:2], weights[n]) for n in names},
                    a.precision, cfg["temperature"], cfg["lr"], cfg["clip"], cfg["critic_weight"], seed=cfg["seed"] + state["round"],
                    valuer=cfg["valuer"] and str(paths.DATA / cfg["valuer"]), replies=cfg["replies"], answers=cfg["answers"],
                    rules=a.rules or cfg["rules"] and str(paths.RUNS / cfg["rules"]), lead=cfg["lead"], think=cfg["think"] and read_rule(Path(a.config).parent / cfg["think"]))
    tree = L._jax.tree
    if a.resume and (run / "optimizer.npz").exists():
        z, (flat, shape) = np.load(run / "optimizer.npz"), tree.flatten(L.opt)
        L.opt = tree.unflatten(shape, [L._jax.numpy.asarray(z[f"a{i}"]) for i in range(len(flat))])
    print(f"round {state['round']}, {L._jax.devices()}, {a.workers} workers x 2 x {a.group} games; learning: "
          + ", ".join(f"{n} {sum(x.size for x, own in zip(L.params[n], L.learns[n]) if own):,}" for n in names), flush=True)
    memory, rec, notes, entropy = Memory(), PlanRecorder(cfg["window"]), {}, [[], []]

    def pick(tokens, legal, uid):
        live = np.flatnonzero((uid >= 0) & (legal[:, 0] >= 0))
        side, twice = tokens[:, 67] & 1, np.zeros((len(uid), N_TWICE, 2), np.uint32)
        twice[live] = memory.look(uid[live], tokens[live])
        arm, mine = np.zeros(len(uid), np.int32), np.zeros((len(uid), *L.blank.shape), np.float32)
        for i in live:
            arm[i] = table.who[int(uid[i])][side[i]]
            mine[i] = notes.get((int(uid[i]), int(side[i])), L.start[names[arm[i]]])
        move, slot, lp, v, new, ent, after, read = L.act(tokens, legal, twice, mine, arm)
        memory.moved(uid[live], after[live])
        for i in live:
            notes[int(uid[i]), int(side[i])] = new[i]
            entropy[arm[i]].append(ent[i])
        rec.add(uid[live], side[live], arm[live], {**{k: x[live] for k, x in read.items()}, "act": slot[live], "lp": lp[live], "v": v[live],
                                                   "notes": mine[live].astype(np.float16)})
        return (move,)
    pick.by_game = True
    arena, longest = Arena(table, str(paths.stockfish_path()), a.workers, a.group, a.max_groups, max_plies=a.max_plies, rep=True, fixed=a.fixed), 0.0
    try:
        for r in range(state["round"] + 1, cfg["rounds"] + 1):
            t1, games, positions = time.time(), [], 0

            def on_game(g):
                rec.game_over(g)
                table.seen(g)
                memory.forget(g["uid"])
                g["arms"] = table.who.pop(g["uid"])
                for s in (0, 1):
                    notes.pop((g["uid"], s), None)
                games.append(g)
            want = 2000 if a.bench else cfg["lessons"]
            while sum(len(g) for _, g, _ in rec.done) < want:
                positions += arena.run(pick, 8, on_game=on_game)["positions"]
            t2, up, n_less = time.time(), {}, 0
            for i, n in enumerate(names):
                s = rec.windows(i, cfg["lam"])
                if s is None:
                    continue
                w = s["real"]
                n_less += int(w.sum())
                base = float(np.sqrt(np.mean((s["v"][w] - s["ret"][w]) ** 2)))
                small = min(cfg["batch"], len(w))
                if r <= cfg["critic_rounds"]:                           # forecast first: no judging of moves yet
                    s["adv"] = np.zeros_like(s["adv"])
                up[n] = {**L.update(n, s, small, cfg["epochs"], rng, cfg["max_kl"]), "forecast_error": base, "lessons": int(w.sum())}
                del s
            t3 = time.time()
            if a.bench:
                print(f"BENCH playing {positions / (t2 - t1):.0f} moves/s with compiling; learning {n_less * cfg['epochs'] / (t3 - t2):.0f} lessons/s with compiling", flush=True)
                break
            sf = defaultdict(list)
            for g in games:
                if g["nodes"]:
                    sf[g["arms"][0]].append((g["nodes"], g["score"]))
            duel = [g["score"] if g["arms"][0] == 1 else 1 - g["score"] for g in games if not g["nodes"]]
            why = Counter(g["reason"] for g in games)
            row = {"round": r, "games": len(games), "C_vs_A": round(float(np.mean(duel)), 4) if duel else "", "duels": len(duel)}
            for i, n in enumerate(names):
                u = up.get(n, {})
                row.update({f"{n}_elo": round(practice_elo(sf[i]), 1), f"{n}_sf_games": len(sf[i]), f"{n}_entropy": round(float(np.mean(entropy[i])), 4),
                            **{f"{n}_{k}": (round(u[k], 5) if isinstance(u.get(k), float) else u.get(k, "")) for k in
                               ("lessons", "forecast_error", "critic_error", "kl", "clipped", "grad", "updates", "apart")}})
            entropy[0].clear()
            entropy[1].clear()
            row.update(repetitions=round(why["repetition"] / len(games), 4), plies=round(float(np.mean([g["plies"] for g in games])), 1),
                       play_s=round(t2 - t1, 1), train_s=round(t3 - t2, 1), moves_per_s=round(positions / (t2 - t1)))
            new = not (run / "log.csv").exists()
            with open(run / "log.csv", "a", newline="") as f:
                w = csv.DictWriter(f, list(row))
                if new:
                    w.writeheader()
                w.writerow(row)
            for n in names:
                L.save(n, run / f"{n}.npz")
                if a.keep_every and r % a.keep_every == 0:
                    shutil.copy(run / f"{n}.npz", run / f"round{r}_{n}.npz")
            np.savez(run / "optimizer.npz", **{f"a{i}": np.asarray(v) for i, v in enumerate(tree.leaves(L.opt))})
            met = (state.get("met", []) + [[len(duel), float(np.sum(duel))]])[-6:]                # games against each other, points of the second
            total, points = np.sum(met, 0) if len(names) > 1 else (0, 0.0)
            best = names[int(points > total / 2)]
            shutil.copy(run / f"{best}.npz", run / "best.npz")
            if "A" not in names:                                      # the job waiting for the TPU asks for it by this name
                shutil.copy(run / "best.npz", run / "A.npz")
            state = {"round": r, "games": state["games"] + len(games), "scores": table.score, "lessons": state["lessons"] + n_less, "met": met, "best": best}
            (run / "state.json").write_text(json.dumps(state))
            print(f"ROUND {r}  " + (f"{names[1]} scores {row['C_vs_A']} against {names[0]} ({len(duel)}), ahead: {best}  " if len(names) > 1 else "") + "  ".join(
                f"{n}: practice Elo {row[f'{n}_elo']:.0f} ({row[f'{n}_sf_games']}) entropy {row[f'{n}_entropy']:.2f} kl {up[n]['kl']:.4f} "
                f"forecast {up[n]['forecast_error']:.3f} steps {up[n]['updates']}" + (f" COPIES APART BY {up[n]['apart']:.1e}" if up[n]["apart"] else "")
                for n in names if n in up)
                + f"  repetitions {row['repetitions']:.2f}  {row['moves_per_s']} moves/s  play {t2 - t1:.0f}s train {t3 - t2:.0f}s", flush=True)
            longest = max(longest, time.time() - t1)
            if a.max_hours and time.time() - t0 + 1.1 * longest > a.max_hours * 3600:
                print("time budget: stopping; --resume continues", flush=True)
                break
    finally:
        arena.close()
    print(f"done after {(time.time() - t0) / 60:.1f} min, {state['games']:,} games, {state['lessons']:,} lessons -> {run}", flush=True)


if __name__ == "__main__":
    main()
