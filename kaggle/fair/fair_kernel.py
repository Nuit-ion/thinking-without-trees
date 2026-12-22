"""Kaggle script: the fair dream (docs/IMAGINATION.md, step 6).

Input: yousifion/chessr-fair (code archive, rl_long, imagination, planner A, step 4's judge, the 2,000 positions of step 3d,
the positions of step 3b's lesson, practice starts, match openings).
Runs PLAN["steps"] (kaggle/push_fair.py) one after another. A step with "after" runs only if that mark was passed; a step
with "until" gets the hours that are left until then; "if": (mark, more arguments if it was passed); "skip_if": (result, field): not
run if that result is there and says so (a check that never finished stops nothing: that cost us the first TPU job).
Output: /kaggle/working/data/runs/fair*/, data/matches/
"""
import glob
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time

PLAN = {}   # filled in by kaggle/push_fair.py
T0 = time.time()


def say(*a):
    print(time.strftime("[%H:%M:%S]"), f"{(time.time() - T0) / 60:.0f} min:", *a, flush=True)


say("cores", os.cpu_count(), "memory", os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") // 2 ** 30, "GB")
src = os.path.dirname(glob.glob("/kaggle/input/**/judge.npz", recursive=True)[0])
lines = [os.path.dirname(f) for f in glob.glob("/kaggle/input/**/train_fens.txt", recursive=True)]       # yousifion/chessr-imagine, step 6b only
packed = glob.glob("/kaggle/input/**/chessr_code.tar.gz", recursive=True)
if packed:
    with tarfile.open(packed[0]) as t:
        t.extractall("/kaggle/working/code")
else:                                       # Kaggle unpacks archives itself: copy, so the code can be run from a writable place
    shutil.copytree(os.path.dirname(os.path.dirname(glob.glob("/kaggle/input/**/chessr/planlearn.py", recursive=True)[0])),
                    "/kaggle/working/code")
root, data = "/kaggle/working/code", "/kaggle/working/data"
places = {"runs/rl_long": ["last.keras"], "runs/plan_wins": ["A.npz"], "judge_l4/judge": ["judge.npz"], "eval/longer": ["positions.json", "labels.json"],
          "rl": ["starts_tactics.epd"], "eval": ["book_10ply.epd"], "runs/imagine_gpu/winner": ["config.json", "step.weights.h5", "read.weights.h5", "check.weights.h5"],
          "plan": sorted(os.path.basename(f) for f in glob.glob(f"{src}/train_*.npz")) + ["test.npz"]}
for to, files in places.items():
    os.makedirs(f"{data}/{to}", exist_ok=True)
    for f in files:
        shutil.copy(f"{src}/{f}", f"{data}/{to}/{f}")
for f in glob.glob("/kaggle/input/**/runs/fair*", recursive=True):       # what an earlier job made
    shutil.copytree(f, f"{data}/runs/{os.path.basename(f)}", dirs_exist_ok=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "chess", "keras==3.16.0"], check=True)
sf = "/kaggle/working/sf"
for _ in range(6):                          # the TPU's queue takes days: a hiccup of the download must not end the job
    if not subprocess.run(f"mkdir -p {sf} && cd {sf} && wget -q https://github.com/official-stockfish/Stockfish/releases/download/sf_19/"
                          "stockfish-linux-x86-64-universal.tar.gz -O sf.tgz && tar xzf sf.tgz && rm sf.tgz", shell=True).returncode:
        break
    time.sleep(30)
engine = [p for p in glob.glob(f"{sf}/**/stockfish*", recursive=True) if os.path.isfile(p) and os.path.getsize(p) > 1e6][0]
os.chmod(engine, 0o755)
env = {**os.environ, "KERAS_BACKEND": "jax", "TF_CPP_MIN_LOG_LEVEL": "3", "STOCKFISH": engine, "CHESSR_DATA": data,
       "XLA_PYTHON_CLIENT_MEM_FRACTION": "0.9", "JAX_COMPILATION_CACHE_DIR": "/tmp/jax_cache", **PLAN.get("env", {})}   # the TPU compiles a dream for 14 minutes
r = subprocess.run([sys.executable, "-c", "import jax, keras; print('jax', jax.__version__, 'keras', keras.__version__, jax.devices())"],
                   env=env, capture_output=True, text=True)
say(r.stdout.strip()[:120], "...", r.stdout.strip()[-60:], r.stderr.strip()[-300:])
if PLAN.get("needs", "") not in r.stdout:
    sys.exit(f"no {PLAN['needs']} here: stopping, so that no free hours are wasted")


def passed(mark):
    f = f"{data}/{mark}"
    return os.path.exists(f) and bool(json.load(open(f)).get("passed"))


for s in PLAN["steps"]:
    more = s["if"][1] if "if" in s and passed(s["if"][0]) else []
    name, args = s["script"], [str(x).replace("{data}", data).replace("{root}", root).replace("{lines}", (lines or [""])[0]) for x in [*s["args"], *more]]
    if "after" in s and not passed(s["after"]):
        say("not run, its mark was not passed:", name, " ".join(args))
        continue
    if "skip_if" in s and os.path.exists(f"{data}/{s['skip_if'][0]}") and json.load(open(f"{data}/{s['skip_if'][0]}"))[s["skip_if"][1]]:
        say("not run,", s["skip_if"], ":", name, " ".join(args))
        continue
    minutes = s.get("minutes", 60)
    if "until" in s:
        hours = s["until"] - (time.time() - T0) / 3600
        if hours < 0.2:
            say("not run, no time left:", name, " ".join(args))
            continue
        args, minutes = args + ["--max-hours", f"{hours:.3f}"], 60 * hours + 15
    say("==", name, " ".join(args))
    try:
        rc = subprocess.run([sys.executable, "-u", f"{root}/scripts/{name}", *args], env={**env, **s.get("env", {})}, cwd=root, timeout=60 * minutes).returncode
    except subprocess.TimeoutExpired:
        rc = "stopped: out of time"
    say("exit", rc)
    if rc and s.get("must"):
        say("stopping here")
        break
for d in ("code", "sf"):
    shutil.rmtree(f"/kaggle/working/{d}", ignore_errors=True)
for d in ("runs/rl_long", "runs/plan_wins", "runs/imagine_gpu", "judge_l4", "eval", "rl", "plan"):
    shutil.rmtree(f"{data}/{d}", ignore_errors=True)
say("done")
