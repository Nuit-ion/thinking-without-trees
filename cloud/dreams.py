"""Learning from its own dreams on a Lightning AI Studio (docs/IMAGINATION.md, step 3a). Standard library only.

    python cloud/dreams.py bundle out.zip            on the computer that has the models
    python cloud/dreams.py setup ~/dreams.zip        on the free CPU machine, after cloud/lightning.py's setup: unpack, tiny round
    python cloud/dreams.py bench                     on a GPU: how many dreamt moves and lessons per second
    python cloud/dreams.py run --hours 8             train, play the deciding match, pack dreams_results.zip, switch off

    python cloud/dreams.py planner --minutes 110     step 3b: train the three planners on data/plan, pack planner_results.zip

    python cloud/dreams.py match                     step 3b: the planner against the rule, 600 games

    python cloud/dreams.py relearn                   step 4b: planner A relearns with the new judge; test, then the match
    python cloud/dreams.py judge                     step 4: a second judge for the dreams; test, then the match

    python cloud/dreams.py wins                      step 3c: both planners learn from winning; check, go on or stop, final matches

run, bench, planner, match, wins, judge and relearn switch the machine off when finished, after an error, or after their time limit.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shutil
import threading
import time
import zipfile
from pathlib import Path

spec = importlib.util.spec_from_file_location("studio_tools", Path(__file__).with_name("lightning.py"))
tools = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tools)
DATA, PY, ROOT, say, sh = tools.DATA, tools.PY, tools.ROOT, tools.say, tools.sh
FILES = [f"runs/imagine_gpu/winner/{n}" for n in ("config.json", "step.weights.h5", "read.weights.h5", "check.weights.h5")] + \
    ["runs/rl_long/last.keras", "rl/starts_tactics.epd", "eval/book_10ply.epd"]


def train(name, *extra, minutes):
    return sh([PY, "scripts/train_dreams.py", "--run", name, *extra], minutes)


def duel(name, new, n, workers, precision, minutes):
    return sh([PY, "scripts/duel_dreamers.py", "--name", name, "--new", new, "--old", DATA / "runs/rl_long/last.keras",
               "--n-openings", n, "--workers", workers, "--precision", precision], minutes)


def clean(name):
    for d in ("runs", "matches"):
        shutil.rmtree(DATA / d / name, ignore_errors=True)


def setup(path):
    with zipfile.ZipFile(Path(path).expanduser()) as z:
        z.extractall(DATA)
    clean("dcheck")
    (DATA / "dcheck.json").write_text(json.dumps({"games": 4, "batch": 16, "rounds": 1, "keep_every": 1, "lines": 2, "replies": 1, "plies": 2}))
    ok = train("dcheck", "--config", DATA / "dcheck.json", "--workers", 2, "--group", 2, minutes=25)
    ok = ok and duel("dcheck", DATA / "runs/dcheck/last.keras", 1, 1, "float32", 15)
    clean("dcheck")
    say("SETUP", "OK" if ok else "FAILED")


def on_machine(max_minutes, keep_on, work):
    t0 = time.time()

    def finish(why):
        say(f"{why}; {(time.time() - t0) / 60:.0f} minutes in all")
        if not keep_on:
            tools.stop_machine()
    limit = threading.Timer(60 * max_minutes, lambda: (finish("TIME LIMIT"), os._exit(1)))
    limit.daemon = True
    limit.start()
    ok = False
    try:
        ok = sh([PY, "-c", "import jax; d = jax.devices(); print(d); assert d[0].platform == 'gpu'"], 5) and work()
    finally:
        finish("ALL DONE" if ok else "ENDED WITH PROBLEMS, see above")


WORKERS = max(2, (os.cpu_count() or 4) - 1)
GPU = ["--config", "configs/dreams.json", "--precision", "mixed_bfloat16", "--workers", WORKERS]


def bench(group):
    ok = False
    for g in group:
        clean("dbench")
        ok = train("dbench", *GPU, "--group", g, "--bench", 60, minutes=12) or ok
    clean("dbench")
    return ok


def run(hours, group):
    end, ok = time.time() + 3600 * hours, False
    for _ in range(3):                         # goes on from the last saved round if it breaks
        left = (end - time.time()) / 3600
        if ok or left < 0.1:
            break
        ok = train("dreams", *GPU, "--group", group, "--resume", "--max-hours", round(left, 3), minutes=60 * left + 10)
    new = DATA / "runs/dreams/last.keras"
    ok = new.exists() and duel("dreams_vs_rl_long", new, 200, 2, "mixed_bfloat16", 30) and ok
    out = ROOT / "dreams_results.zip"
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for d in (DATA / "runs/dreams", DATA / "matches/dreams_vs_rl_long"):
            for f in d.glob("*") if d.exists() else []:
                z.write(f, f.relative_to(DATA))
    say(f"saved {out} ({out.stat().st_size / 1e6:.0f} MB)")
    return ok


def planner(minutes, batch):
    ok = sh([PY, "scripts/train_planner.py", "--precision", "mixed_bfloat16", "--minutes", minutes, "--batch", batch], minutes + 22)
    out = ROOT / "planner_results.zip"
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for f in (DATA / "runs/planner").glob("*"):
            z.write(f, f.relative_to(DATA))
    say(f"saved {out} ({out.stat().st_size / 1e6:.0f} MB)")
    return ok


def match(version):
    name = f"planner_{version}_vs_rule"
    ok = sh([PY, "scripts/duel_planner.py", "--name", name, "--version", version, "--n-openings", 300, "--workers", WORKERS, "--group", 32,
             "--max-groups", 8, "--precision", "mixed_bfloat16"], 25)
    out = ROOT / "match_results.zip"
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for f in (DATA / "matches" / name).glob("*"):
            z.write(f, f.relative_to(DATA))
    return ok


def wins(first, second, check_openings, final_openings):
    """Step 3c: learn for `first` hours, check both planners against the one they started from, go on only if one is ahead."""
    runs, start = DATA / "runs", f"none={DATA / 'runs/planner/none.npz'}"

    def learn(hours):
        end = time.time() + 3600 * hours
        for _ in range(3):                     # goes on from the last saved round if it breaks
            left = (end - time.time()) / 3600
            if left < 0.08:
                return False
            if sh([PY, "scripts/train_plan_wins.py", "--config", "configs/plan_wins.json", "--run", "plan_wins", "--resume", "--precision",
                   "mixed_bfloat16", "--workers", WORKERS, "--max-hours", round(left, 3)], 60 * left + 8):
                return True
        return False

    def meet(name, new, old, n, mark=0):
        ok = sh([PY, "scripts/duel_planners.py", "--name", name, "--new", new, "--old", old, "--n-openings", n, "--mark", mark, "--workers",
                 WORKERS, "--max-groups", 8, "--precision", "mixed_bfloat16"], 30)
        f = DATA / "matches" / name / "verdict.json"
        return json.loads(f.read_text()) if ok and f.exists() else None
    arm = {n: f"{v}={runs / 'plan_wins' / (n + '.npz')}" for n, v in (("A", "none"), ("C", "kept"))}
    results, ok = {}, False
    try:
        if not learn(first):
            return False
        for n in arm:
            shutil.copy(runs / "plan_wins" / f"{n}.npz", runs / "plan_wins" / f"{n}_check.npz")
            results[f"check_{n}"] = meet(f"wins_check_{n}", arm[n], start, check_openings)
        say("CHECK", json.dumps(results))
        if not any(v and v["elo"] > 0 for v in results.values()):
            say("neither planner is ahead: stopping here")
            return True
        if not learn(second):
            say("the second part broke; the last saved round is graded")
        results["A_vs_start"] = meet("wins_A_vs_start", arm["A"], start, final_openings, 20)
        results["C_vs_start"] = meet("wins_C_vs_start", arm["C"], start, final_openings, 20)
        results["C_vs_A"] = meet("wins_C_vs_A", arm["C"], arm["A"], final_openings)
        say("FINAL", json.dumps(results))
        ok = all(results.values())
        return ok
    finally:
        (runs / "plan_wins").mkdir(exist_ok=True)
        (runs / "plan_wins" / "results.json").write_text(json.dumps(results, indent=1))
        out = ROOT / "wins_results.zip"
        with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
            for d in [runs / "plan_wins", *(DATA / "matches").glob("wins_*")]:
                for f in d.glob("*"):
                    if f.name != "optimizer.npz":
                        z.write(f, f.relative_to(DATA))
        say(f"saved {out} ({out.stat().st_size / 1e6:.0f} MB)")


def judge(roots, nodes, grow, label, train, games):
    """Step 4: grow dreams, Stockfish values their boards, train the second judge, test it (mark 1), and if it passes, the match (mark 2)."""
    out = DATA / "judge"
    tj = [PY, "scripts/train_judge.py"]
    common = ["--out", out, "--precision", "mixed_bfloat16"]
    try:
        ok = sh([*tj, "grow", *common, "--roots", roots, "--grow-minutes", grow], grow + 15)
        ok = ok and sh([*tj, "label", *common, "--minutes", label, "--nodes", nodes, "--workers", WORKERS], label + 15)
        ok = ok and sh([*tj, "train", *common, "--minutes", train], train + 20)
        ok = ok and sh([*tj, "test", *common], 40)
        t = out / "test.json"
        passed = ok and t.exists() and json.loads(t.read_text())["passed"]
        say("MARK 1", "passed" if passed else "failed or not reached")
        if passed and games:
            a = f"none={DATA / 'runs/plan_wins/A.npz'}"
            ok = sh([PY, "scripts/duel_planners.py", "--name", "judge_match", "--new", a, "--old", a, "--valuer", out / "judge.npz",
                     "--n-openings", games // 2, "--mark", 20, "--workers", WORKERS, "--group", 32, "--max-groups", 8,
                     "--precision", "mixed_bfloat16"], 75)
        return ok
    finally:
        z_out = ROOT / "judge_results.zip"
        with zipfile.ZipFile(z_out, "w", zipfile.ZIP_DEFLATED) as z:
            for f in [*(out / n for n in ("judge.npz", "log.jsonl", "test.json", "labels.npy")), *(DATA / "matches/judge_match").glob("*")]:
                if f.exists():
                    z.write(f, f.relative_to(DATA))
        say(f"saved {z_out} ({z_out.stat().st_size / 1e6:.0f} MB)")


def relearn(hours, games):
    """Step 4b: planner A learns from winning with the new judge, then mark 1 and, if it passes, the match (mark 2)."""
    runs, judge = DATA / "runs", DATA / "judge/judge.npz"
    new, old = runs / "plan_judge/A.npz", runs / "plan_wins/A.npz"
    ok = False
    try:
        end = time.time() + 3600 * hours
        for _ in range(3):                     # goes on from the last saved round if it breaks
            left = (end - time.time()) / 3600
            if left < 0.08:
                break
            if sh([PY, "scripts/train_plan_wins.py", "--config", "configs/plan_judge.json", "--run", "plan_judge", "--resume", "--precision",
                   "mixed_bfloat16", "--workers", WORKERS, "--max-hours", round(left, 3)], 60 * left + 8):
                break
        if not new.exists():
            return False
        ok = sh([PY, "scripts/train_judge.py", "test", "--out", runs / "plan_judge", "--planner", old, "--planner-new", new, "--judge", judge,
                 "--precision", "mixed_bfloat16"], 40)
        t = runs / "plan_judge/test.json"
        passed = ok and t.exists() and json.loads(t.read_text())["passed"]
        say("MARK 1", "passed" if passed else "failed or not reached")
        if passed and games:
            ok = sh([PY, "scripts/duel_planners.py", "--name", "relearn_match", "--new", f"none={new}", "--old", f"none={old}", "--valuer", judge,
                     "--n-openings", games // 2, "--mark", 20, "--workers", WORKERS, "--group", 32, "--max-groups", 8,
                     "--precision", "mixed_bfloat16"], 75)
        return ok
    finally:
        out = ROOT / "relearn_results.zip"
        with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
            for d in (runs / "plan_judge", DATA / "matches/relearn_match"):
                for f in d.glob("*") if d.exists() else []:
                    if f.name != "optimizer.npz":
                        z.write(f, f.relative_to(DATA))
        say(f"saved {out} ({out.stat().st_size / 1e6:.0f} MB)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="what", required=True)
    for n in ("bundle", "setup"):
        sub.add_parser(n).add_argument("path")
    b = sub.add_parser("bench")
    b.add_argument("--group", type=int, nargs="+", default=[16, 48])
    b.add_argument("--max-minutes", type=float, default=25)
    r = sub.add_parser("run")
    r.add_argument("--group", type=int, default=32)
    r.add_argument("--hours", type=float, required=True)
    r.add_argument("--max-minutes", type=float, required=True)
    p = sub.add_parser("planner")
    p.add_argument("--minutes", type=float, default=110)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--max-minutes", type=float, default=138)
    t = sub.add_parser("match")
    t.add_argument("--version", default="none")
    t.add_argument("--max-minutes", type=float, default=32)
    v = sub.add_parser("wins")
    v.add_argument("--first", type=float, default=1.0)
    v.add_argument("--second", type=float, default=2.6)
    v.add_argument("--check-openings", type=int, default=300)
    v.add_argument("--final-openings", type=int, default=500)
    v.add_argument("--max-minutes", type=float, default=296)
    j = sub.add_parser("judge")
    j.add_argument("--roots", type=int, default=100000)
    j.add_argument("--nodes", type=int, default=30000)
    j.add_argument("--grow", type=float, default=30)
    j.add_argument("--label", type=float, default=95)
    j.add_argument("--train", type=float, default=100)
    j.add_argument("--games", type=int, default=1000)
    j.add_argument("--max-minutes", type=float, default=320)
    e = sub.add_parser("relearn")
    e.add_argument("--hours", type=float, default=1.5)
    e.add_argument("--games", type=int, default=1000)
    e.add_argument("--max-minutes", type=float, default=200)
    for q in (b, r, p, t, v, j, e):
        q.add_argument("--keep-on", action="store_true")
    a = ap.parse_args()
    if a.what == "bundle":
        with zipfile.ZipFile(a.path, "w") as z:
            for f in FILES:
                z.write(DATA / f, f)
        say(f"{a.path}: {Path(a.path).stat().st_size / 1e6:.0f} MB")
    elif a.what == "setup":
        setup(a.path)
    elif a.what == "bench":
        on_machine(a.max_minutes, a.keep_on, lambda: bench(a.group))
    elif a.what == "wins":
        on_machine(a.max_minutes, a.keep_on, lambda: wins(a.first, a.second, a.check_openings, a.final_openings))
    elif a.what == "judge":
        on_machine(a.max_minutes, a.keep_on, lambda: judge(a.roots, a.nodes, a.grow, a.label, a.train, a.games))
    elif a.what == "relearn":
        on_machine(a.max_minutes, a.keep_on, lambda: relearn(a.hours, a.games))
    elif a.what == "match":
        on_machine(a.max_minutes, a.keep_on, lambda: match(a.version))
    elif a.what == "planner":
        on_machine(a.max_minutes, a.keep_on, lambda: planner(a.minutes, a.batch))
    else:
        on_machine(a.max_minutes, a.keep_on, lambda: run(a.hours, a.group))
