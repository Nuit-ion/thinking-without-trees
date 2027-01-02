"""A short judge that remembers the boards before learns what the whole judge says (docs/IMAGINATION.md, "A judge that remembers the boards before"; chessr/recall.py).

    python scripts/learn_recall.py --judge data/runs/school/school.npz --earlier <tempted_*.npz of earlier lessons> --practice <step 7's valued_*.npz> --run recall --until 185
    python scripts/learn_recall.py ... --kinds both,before,own,forgets --steps 0        which memory helps, before anything is learned?
    python scripts/learn_recall.py ... --kinds both*0.5,both,both*2.5 --lines 0 --run rates        which steps does it learn fastest with? Then the lesson itself with --rates-from data/runs/rates/lesson.json

The rows are those of earlier lessons, as scripts/school.py keeps them; the positions that the school is graded on only serve to measure here, too.
Writes data/runs/<run>/: a file of weights for every short judge (RecallLearner.save) and lesson.json.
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
from types import SimpleNamespace

os.environ.setdefault("KERAS_BACKEND", "jax")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

from chessr import paths  # noqa: E402
from school import T0, Library, report, say, size, told  # noqa: E402

GROUPS = ("candidates", "replies", "answers")


def library(a) -> Library:
    """scripts/school.py's, for a lesson with nothing but the new boards of earlier ones."""
    folder = Path(a.folder)
    folder.mkdir(parents=True, exist_ok=True)
    return Library(SimpleNamespace(practice=a.practice, earlier=a.earlier, only_earlier=True, n_earlier=a.n_earlier, shape="1,0,0", shards="none", shard_files="none", n_shards=0, gigabytes=0,
                                   largest=0, n_files=0, room=1, room_old=a.room, room_new=1, often=1, ahead=1, folder=folder, readers=a.readers, part=1, root_share=0, own_roots=0, workers=0),
                   np.zeros(0, np.uint64))


def more(got: dict, kind: str) -> float:
    """By how much a short judge is more wrong about how rivals compare than the whole one, on average over candidates, replies and answers."""
    return float(np.mean([got[kind][f"between {g}"] / got["whole"][f"between {g}"] for g in GROUPS])) - 1


def surplus(r: dict, kind: str, best: bool = False) -> float:
    """The same for the running average of its weights, if there is one: it shows how far the lesson has come while the steps are still large. best: the better of the two."""
    return min([more(r, k) for k in (f"{kind}, average", kind) if k in r][:None if best else 1])


def verdict(log: list[dict], kinds, between) -> list[str]:
    """The rule that was written down before anything was learned. log: the reports, each with "done"; between: drift()["between"] of the first short judge."""
    out, last, first = [], log[-1], kinds[0]
    x = surplus(last, first, best=True)
    early, late = (surplus(min(log, key=lambda r: abs(r["done"] - d)), first) for d in (0.375, 0.75))
    tpu = x * (late / early) ** 4                                 # two hours on the TPU are sixteen of these lessons: doubled four times
    out.append(f"{first}: {100 * x:+.1f}% more wrong than the whole judge; on the average of its weights {100 * early:+.1f}% after three eighths of the lesson, {100 * late:+.1f}% after six; "
               f"four times twice as much of it would make that {100 * tpu:+.1f}%: " +
               ("PASSED, it goes into the player" if x <= 0.04 else " and ".join(["the player itself has to say"] * (x <= 0.12) + ["PASSED for hours on the TPU"] * (tpu <= 0.04)) or "NOT GOOD ENOUGH"))
    if "forgets" in kinds and first != "forgets":
        y = surplus(last, "forgets", best=True)
        out.append(f"without memory {100 * y:+.1f}%: " + ("memory is what helps" if (1 + y) / (1 + x) - 1 >= 0.01 else "the memory is NOT what helps"))
    if "blind" in kinds and first != "blind":
        out.append(f"without the picture of the board, only with memory and the move: {100 * surplus(last, 'blind', best=True):+.1f}%")
    out.append(f"along a line the two differ between three rivals by {between[2]:.4f} at the third board and {between[-1]:.4f} at the last, {between[-1] / max(between[2], 1e-9):.2f} times as much: " +
               ("it does not drift away" if between[-1] <= 1.5 * between[2] else "IT DRIFTS AWAY"))
    return out


def learn(a):
    import jax

    from chessr.recall import RecallLearner, drift
    from chessr.schoollearn import Averages
    out, kinds = paths.RUNS / a.run, a.kinds.split(",")
    out.mkdir(parents=True, exist_ok=True)
    if a.rates_from:
        tried = json.loads(Path(a.rates_from).read_text())
        last = tried["log"][-1]
        rates = {tried["settings"]["lr"] * float((k.split("*") + [1])[1]): surplus(last, k, best=True) for k in tried["settings"]["kinds"].split(",") if k.split("*")[0] == kinds[0]}
        a.lr = min(rates, key=rates.get)
        say("the steps that were tried: " + ", ".join(f"{r:.1e} {100 * x:+.1f}%" for r, x in rates.items()) + f"; this lesson goes on with {a.lr:.1e}")
    lib, rng = library(a), np.random.default_rng(1)
    L = RecallLearner(a.base, a.imagination, a.judge, a.rules, a.precision, blocks=a.blocks, kinds=kinds, between=a.between, state=a.state, own=a.own,
                      keep=tuple(map(int, a.keep.split(","))), fast=a.fast, portions=a.portions)
    devices, n = len(jax.devices()), a.rows * len(jax.devices())
    say(f"{jax.devices()}: {n} positions a step, {sum(int(np.prod(v.shape)) for v in L.short.variables) / 1e6:.2f} million weights in a short judge, "
        f"{sum(x.size for x in L.arrays) / 1e6:.2f} in the whole one")
    while lib.wait.get("practice") or lib.old.n < min(a.fit + 8 * n, a.room) and lib.wait.get("earlier"):
        time.sleep(1)

    def some():
        x = lib.old.draw(n)
        return {**x, "flip": (rng.random(n) < 0.5) & (x["tokens"][:, 64] == 0)}
    t = time.time()
    missed = L.begin(some() for _ in range(max(1, a.fit // n)))
    say(f"the ways in are calculated, {time.time() - t:.0f}s; the share of the whole judge's state that they do not meet: " + ", ".join(f"{k} {v:.4f}" for k, v in missed.items()))
    rows = {k: np.concatenate([x[k] for x in lib.held]) for k in lib.held[0]}
    order = np.random.default_rng(3).permutation(np.unique(rows["index"], return_index=True)[1])[:a.n_valid]            # the ones the school is graded on
    check, log, look = {k: v[order] for k, v in rows.items()}, [], a.look // devices * devices

    averages = [Averages([a.average], L.m.same) for _ in kinds] if a.average else []

    def measure(done, i):
        t = time.time()
        others = {"average": [x.all[0] for x in averages]} if averages and averages[0].taken > 1 else {}
        got = {name: report(check, x["win"], x["rank"]) for name, x in L.grade(check, look, others).items()}
        log.append({"step": i, "boards": i * n * 10, "minutes": round((time.time() - T0) / 60, 1), "done": done, "apart": L.apart(), **got})
        for name, r in got.items():
            say(f"== held out, {len(order):,} positions, after {i:,} steps, {name}: {told(r)}" + (f" | {100 * more(got, name):+.1f}%" if name != "whole" else f" | {time.time() - t:.0f}s"))
        if a.steps != 0:
            L.save(out)
        (out / "lesson.json").write_text(json.dumps({"settings": vars(a), "missed": missed, "log": log}, indent=1))
    measure(0.0, 0)
    b = L.spread(some())
    say("how hard the lessons pull, " + "; ".join(f"{k}: " + ", ".join(f"{c} {v[i]:.3f}" for c, v in L.pulls(b).items()) for i, k in enumerate(kinds)))
    if a.steps == 0:
        os._exit(0)

    ready, over = queue.Queue(8), threading.Event()

    def feed():
        while not over.is_set():
            ready.put(L.spread(some()))
    threading.Thread(target=feed, daemon=True).start()
    end, t, i, said, steps_said, recent, checks = T0 + 60 * a.until, None, 0, time.time(), 0, [], 1
    while True:
        now = time.time()
        done = 0.0 if t is None else min(1.0, max(i / a.steps if a.steps > 0 else 0, (now - t) / max(end - t, 1)))
        if done >= checks / a.checks:
            jax.block_until_ready(L.p)
            s = time.time()
            measure(done, i)
            checks, said = int(done * a.checks) + 1, said + time.time() - s
        if done >= 1:
            break
        recent.append(L.update(ready.get(), a.lr * min(1.0, (i + 1) / a.warmup) * size(done, a.hold)))
        i += 1
        for x, p in zip(averages, L.p):
            x.take(p)
        if t is None:
            jax.block_until_ready(recent[-1])
            t = said = time.time()
            steps_said = i
            use = jax.local_devices()[0].memory_stats() or {}
            say(f"the first step is done; memory of a device: {use.get('peak_bytes_in_use', 0) / 1e9:.1f} of {use.get('bytes_limit', 0) / 1e9:.1f} GB")
        if len(recent) > 2:                                       # never more than two steps ahead of the devices
            jax.block_until_ready(recent[-3])
        if time.time() - said > 60 * a.say_every:
            part = jax.device_get(recent[len(recent) % 5::5] or recent)
            speed = (i - steps_said) * n / (time.time() - said)
            for k, kind in enumerate(kinds):
                say(f"step {i:,}, {speed:,.0f} positions a second, {kind}: " + ", ".join(f"{c} {np.mean([x[k][c] for x in part]):.4f}" for c in part[0][k]) + f" | {lib.old.shown:,} of {lib.old.n:,}")
            if not np.isfinite(part[-1][0]["like value"]):
                sys.exit("the lesson is not a number any more")
            recent, said, steps_said = [], time.time(), i
    over.set()
    for k, kind in enumerate(kinds):
        if averages and more(log[-1], f"{kind}, average") < more(log[-1], kind):
            L.p[k] = averages[k].all[0]
            say(f"{kind}: the average of its weights is the better judge and is kept")
    L.save(out)
    if not a.lines:
        os._exit(0)
    # along longer lines than it has learned from
    k = min(a.lines, len(order)) // look * look or look
    wins, there = L.line(check["tokens"][np.arange(k) % len(order)], np.random.default_rng(4).random((k, 8), np.float32), look)
    d = drift(wins, there)
    for j, kind in enumerate(kinds):
        say(f"along a line of {wins.shape[1]} half-moves, {kind} and the whole judge differ between three rivals by " + " ".join(f"{x:.4f}" for x in d["between"][j]) + "; about a board by " +
            " ".join(f"{x:.4f}" for x in d["board"][j]) + f" ({d['lines'][0]} to {d['lines'][-1]} lines)")
    # what a picture costs
    m, times = a.pace * devices, {}
    z = np.asarray(jax.device_get(L.m.net(L.m.fz, "encode", check["tokens"][np.arange(m) % len(order)].astype(np.int32))))
    memory = np.zeros((m, 68, sum(L.sizes[1:3])), z.dtype)
    moves = np.stack([np.maximum(check["moves"][np.arange(m) % len(order), c], 0) for c in (0, 1)], 1).astype(np.int32)
    x = jax.device_put((z, memory, moves), L.m.spread)
    for which in ("whole", "short"):
        f, took = L.pictured(which), []
        for _ in range(a.times + 1):
            s = time.time()
            jax.block_until_ready(f(*x))
            took.append(time.time() - s)
        times[which] = 1e6 * float(np.median(took[1:])) / m
    say(f"a picture takes {times['whole']:.0f} millionths of a second with the whole judge and {times['short']:.0f} with the short one, {m} at once on {devices} devices: {times['whole'] / times['short']:.2f} times as fast")
    said = verdict(log, kinds, d["between"][0])
    for s in said:
        say("->", s)
    (out / "lesson.json").write_text(json.dumps({"settings": vars(a), "missed": missed, "log": log, "line": {k: np.asarray(v).tolist() for k, v in d.items()}, "times": times, "said": said}, indent=1))
    for p in lib.readers:
        p.terminate()
    os._exit(0)                                                   # readers and threads have nothing left to do


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="recall")
    ap.add_argument("--base", default=str(paths.RUNS / "rl_long/last.keras"))
    ap.add_argument("--imagination", default=str(paths.RUNS / "imagine_gpu/winner"))
    ap.add_argument("--rules", default=str(paths.RUNS / "fair_rules/rules.npz"))
    ap.add_argument("--judge", default=str(paths.RUNS / "school/school.npz"), help="the whole judge; it stays as it is")
    ap.add_argument("--kinds", default="both,forgets", help="short judges that learn side by side (chessr/recall.py, KINDS); the first one is the one in question")
    ap.add_argument("--blocks", type=int, default=3)
    ap.add_argument("--keep", default="-1", help="what is handed on from board to board: -1 the last state, 0 what it had before its first block, 1 after its first block, ...; several: --keep=-1,0")
    ap.add_argument("--fast", action="store_true", help="both judges as they are written for a TPU (chessr/fastwide.py); only for a wide one")
    ap.add_argument("--portions", type=int, default=1, help="a device learns from its rows of a step in so many portions, one after the other")
    ap.add_argument("--earlier", default="", help="where the tempted_*.npz of earlier lessons are, any depth below; several: a,b")
    ap.add_argument("--n-earlier", type=int, default=0, help="only so many of those files, of each folder (0: all)")
    ap.add_argument("--practice", default=str(paths.DATA / "kaggle"), help="where step 7's valued_*.npz are, any depth below; several: a,b")
    ap.add_argument("--room", type=int, default=6_000_000, help="rows, at most")
    ap.add_argument("--folder", default=str(paths.DATA / "practice_recall"), help="an empty one, which scripts/school.py's library wants to look into")
    ap.add_argument("--readers", type=int, default=3)
    ap.add_argument("--precision", default="float32")
    ap.add_argument("--fit", type=int, default=4096, help="rows from which the ways in are calculated")
    ap.add_argument("--rows", type=int, default=64, help="per device and step; ten boards each")
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--rates-from", help="the lesson.json of a short one in which several sizes of step were tried: with the best of them")
    ap.add_argument("--hold", type=float, default=0.75, help="the steps stay as large as they are until so much of the lesson is done, and then become smaller in a straight line")
    ap.add_argument("--average", type=float, default=0.1, help="a running average of the weights beside the lesson, over such a share of the way so far (chessr/schoollearn.py); 0: none")
    ap.add_argument("--warmup", type=int, default=300)
    ap.add_argument("--between", type=float, default=60.0)
    ap.add_argument("--state", type=float, default=1.0)
    ap.add_argument("--own", type=float, default=0.1, help="how much Stockfish's word counts beside the whole judge's")
    ap.add_argument("--until", type=float, default=185, help="minutes after the job began; the steps become smaller until then")
    ap.add_argument("--steps", type=int, default=-1, help="end after so many steps, if that is sooner (0: only begin, and measure)")
    ap.add_argument("--checks", type=int, default=8)
    ap.add_argument("--n-valid", type=int, default=12288)
    ap.add_argument("--look", type=int, default=128, help="positions at a time, all devices together, when it is graded")
    ap.add_argument("--lines", type=int, default=4096, help="positions from which lines of eight half-moves are gone through at the end (0: neither that nor the time of a picture)")
    ap.add_argument("--pace", type=int, default=768, help="pictures at once on a device when they are timed")
    ap.add_argument("--times", type=int, default=12)
    ap.add_argument("--say-every", type=float, default=5)
    a = ap.parse_args()
    learn(a)


if __name__ == "__main__":
    main()
