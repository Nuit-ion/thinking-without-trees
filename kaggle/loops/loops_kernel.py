"""Kaggle script: the planner learns to dream in loops (docs/IMAGINATION.md, step 5).

Input: yousifion/chessr-loops (code archive, rl_long, imagination, planner A, practice starts, match openings).
Learns from winning for PLAN["hours"], then the two deciding matches:
  1. looped planner at 4 loops against planner A (mark +20 Elo);
  2. looped planner at 8 loops against itself at 2 (mark +20 Elo).
Output: /kaggle/working/data/runs/plan_loops/, data/matches/{loops_vs_A, loops_8_vs_2}/
"""
import glob
import os
import shutil
import subprocess
import sys
import tarfile
import time

PLAN = {}   # filled in by kaggle/push_loops.py
T0 = time.time()


def say(*a):
    print(time.strftime("[%H:%M:%S]"), f"{(time.time() - T0) / 60:.0f} min:", *a, flush=True)


say("cores", os.cpu_count(), PLAN)
src = os.path.dirname(glob.glob("/kaggle/input/**/A.npz", recursive=True)[0])
packed = glob.glob("/kaggle/input/**/chessr_code.tar.gz", recursive=True)
if packed:
    with tarfile.open(packed[0]) as t:
        t.extractall("/kaggle/working/code")
else:                                       # Kaggle unpacks archives itself: copy, so the code can be run from a writable place
    shutil.copytree(os.path.dirname(os.path.dirname(glob.glob("/kaggle/input/**/chessr/looplearn.py", recursive=True)[0])),
                    "/kaggle/working/code")
root, data = "/kaggle/working/code", "/kaggle/working/data"
for f, to in [("last.keras", "runs/rl_long"), ("A.npz", "runs/plan_wins"), ("starts_tactics.epd", "rl"), ("book_10ply.epd", "eval"),
              *[(f, "runs/imagine_gpu/winner") for f in ("config.json", "step.weights.h5", "read.weights.h5", "check.weights.h5")]]:
    os.makedirs(f"{data}/{to}", exist_ok=True)
    shutil.copy(f"{src}/{f}", f"{data}/{to}/{f}")
if PLAN.get("trained"):                     # a planner already trained (L.npz in the dataset): matches only
    os.makedirs(f"{data}/runs/plan_loops", exist_ok=True)
    shutil.copy(f"{src}/L.npz", f"{data}/runs/plan_loops/L.npz")
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "chess", "keras==3.16.0"], check=True)
sf = "/kaggle/working/sf"
subprocess.run(f"mkdir -p {sf} && cd {sf} && wget -q https://github.com/official-stockfish/Stockfish/releases/download/sf_19/"
               "stockfish-linux-x86-64-universal.tar.gz -O sf.tgz && tar xzf sf.tgz && rm sf.tgz", shell=True, check=True)
engine = [p for p in glob.glob(f"{sf}/**/stockfish*", recursive=True) if os.path.isfile(p) and os.path.getsize(p) > 1e6][0]
os.chmod(engine, 0o755)
env = {**os.environ, "KERAS_BACKEND": "jax", "TF_CPP_MIN_LOG_LEVEL": "3", "STOCKFISH": engine, "CHESSR_DATA": data,
       "XLA_PYTHON_CLIENT_MEM_FRACTION": "0.9"}
r = subprocess.run([sys.executable, "-c", "import jax, keras; print('jax', jax.__version__, 'keras', keras.__version__, jax.devices())"],
                   env=env, capture_output=True, text=True)
say(r.stdout.strip()[-500:], r.stderr.strip()[-800:])
W = str(PLAN["workers"])


def run(script, args, minutes):
    say("==", script, " ".join(map(str, args)))
    try:
        rc = subprocess.run([sys.executable, "-u", f"{root}/scripts/{script}", *map(str, args)], env=env, cwd=root,
                            timeout=60 * minutes).returncode
    except subprocess.TimeoutExpired:
        rc = "stopped: out of time"
    say("exit", rc)
    return rc


if PLAN.get("bench"):                       # speed and one full-size learning step on this machine, then stop
    run("train_plan_loops.py", ["--config", f"{root}/configs/plan_loops.json", "--run", "plan_loops_bench", "--bench",
                                "--precision", PLAN["precision"], "--workers", W], 50)
    for d in ("code", "sf", "data"):
        shutil.rmtree(f"/kaggle/working/{d}", ignore_errors=True)
    say("done")
    sys.exit(0)
if PLAN.get("test"):                        # the looped planner on the step 3d check, worst vs likely reply (CPU)
    os.makedirs(f"{data}/eval/longer", exist_ok=True)
    for f in ("positions.json", "labels.json"):
        shutil.copy(f"{src}/{f}", f"{data}/eval/longer/{f}")
    env["JAX_PLATFORMS"] = "cpu"
    run("test_loops.py", [], 580)
    for d in ("code", "sf"):
        shutil.rmtree(f"/kaggle/working/{d}", ignore_errors=True)
    shutil.rmtree(f"{data}/runs", ignore_errors=True)
    say("done")
    sys.exit(0)
if PLAN.get("search"):                      # is it the judge or the way of thinking? (docs/REVIEW.md; both graphics cards)
    for f, to in (("positions.json", "eval/longer"), ("labels.json", "eval/longer"), ("judge.npz", "judge_l4/judge")):
        os.makedirs(f"{data}/{to}", exist_ok=True)
        shutil.copy(f"{src}/{f}", f"{data}/{to}/{f}")
    n = PLAN["search"]
    jobs = [subprocess.Popen([sys.executable, "-u", f"{root}/scripts/check_search.py", PLAN["does"][0], "--part", str(i), "--of", str(n)], cwd=root,
                             env={**env, "CUDA_VISIBLE_DEVICES": str(i % 2), "XLA_PYTHON_CLIENT_MEM_FRACTION": "0.42"}) for i in range(n)]
    say(PLAN["does"][0], "exits", [j.wait() for j in jobs])
    if "missing" in PLAN["does"]:
        run("check_search.py", ["missing", "--workers", W], 20)
    run("check_search.py", ["report"], 5)
    for d in ("code", "sf"):
        shutil.rmtree(f"/kaggle/working/{d}", ignore_errors=True)
    for d in ("runs", "judge_l4"):
        shutil.rmtree(f"{data}/{d}", ignore_errors=True)
    say("done")
    sys.exit(0)
end = T0 + 3600 * PLAN["hours"]
for _ in range(3):                        # goes on from the last saved round if it breaks
    left = (end - time.time()) / 3600
    if left < 0.1 or run("train_plan_loops.py", ["--config", f"{root}/configs/plan_loops.json", "--run", "plan_loops", "--resume",
                                                 "--precision", PLAN["precision"], "--workers", W, "--group", PLAN.get("group", 32), "--max-hours", round(left, 3)],
                         60 * left + 15) == 0:
        break
new, a = f"{data}/runs/plan_loops/L.npz", f"{data}/runs/plan_wins/A.npz"
common = ["--openings", f"{data}/eval/book_10ply.epd", "--n-openings", PLAN["games"] // 2, "--mark", 20, "--workers", W,
          "--group", 32, "--max-groups", PLAN["groups"], "--precision", PLAN["precision"]]
if os.path.exists(new) and PLAN["games"]:
    matches = {"loops_vs_A": (f"{new}:4", f"{a}:0"), "loops_8_vs_2": (f"{new}:8", f"{new}:2")}
    for name in PLAN.get("matches", list(matches)):
        run("duel_loops.py", ["--name", name, "--new", matches[name][0], "--old", matches[name][1], *common], PLAN["match_minutes"])
for d in ("code", "sf"):
    shutil.rmtree(f"/kaggle/working/{d}", ignore_errors=True)
os.remove(f"{data}/runs/plan_loops/optimizer.npz") if os.path.exists(f"{data}/runs/plan_loops/optimizer.npz") else None
for d in ("rl_long", "imagine_gpu"):
    shutil.rmtree(f"{data}/runs/{d}", ignore_errors=True)
say("done")
