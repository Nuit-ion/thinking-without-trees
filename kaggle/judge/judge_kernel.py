"""Kaggle script: a second judge for the dreams (docs/IMAGINATION.md, step 4).

Input: yousifion/chessr-judge (code archive, rl_long, imagination, planner A, games, step 3d's test, openings).
Grows the dreams, has Stockfish value their boards, trains, tests (mark 1) and, if that passes, plays the match (mark 2).
Output: /kaggle/working/data/judge/{judge.npz, labels.npy, boards.npz, log.jsonl, test.json}, data/matches/judge_match/
"""
import glob
import gzip
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time

PLAN = {}   # filled in by kaggle/push_judge.py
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
    shutil.copytree(os.path.dirname(os.path.dirname(glob.glob("/kaggle/input/**/chessr/judgelearn.py", recursive=True)[0])),
                    "/kaggle/working/code")
root, work = "/kaggle/working/code", "/kaggle/working/data"
say("code", sorted(os.listdir(root)), "inputs", sorted(os.listdir(src))[:20])
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "chess", "keras==3.16.0"], check=True)
sf = "/kaggle/working/sf"
subprocess.run(f"mkdir -p {sf} && cd {sf} && wget -q https://github.com/official-stockfish/Stockfish/releases/download/sf_19/"
               "stockfish-linux-x86-64-universal.tar.gz -O sf.tgz && tar xzf sf.tgz && rm sf.tgz", shell=True, check=True)
engine = [p for p in glob.glob(f"{sf}/**/stockfish*", recursive=True) if os.path.isfile(p) and os.path.getsize(p) > 1e6][0]
os.chmod(engine, 0o755)
env = {**os.environ, "KERAS_BACKEND": "jax", "TF_CPP_MIN_LOG_LEVEL": "3", "STOCKFISH": engine, "CHESSR_DATA": work,
       "XLA_PYTHON_CLIENT_MEM_FRACTION": "0.9"}
r = subprocess.run([sys.executable, "-c", "import jax, keras; print('jax', jax.__version__, 'keras', keras.__version__, jax.devices())"],
                   env=env, capture_output=True, text=True)
say(r.stdout.strip()[-500:], r.stderr.strip()[-800:])
out = f"{work}/judge"
os.makedirs(out, exist_ok=True)
shutil.copy(f"{src}/keep_apart.txt", out)
games = [p for p in glob.glob(f"{src}/games.jsonl*") + glob.glob(f"{src}/games.jsonl*/*") if os.path.isfile(p)][0]
with (gzip.open if games.endswith(".gz") else open)(games, "rb") as f, gzip.open(f"{out}/games.jsonl.gz", "wb") as g:
    shutil.copyfileobj(f, g)                # Kaggle unpacks this one too
common = ["--out", out, "--base", f"{src}/last.keras", "--imagination", src, "--planner", f"{src}/A.npz",
          "--check", src, "--precision", PLAN["precision"]]


def run(script, args, minutes):
    say("==", script, " ".join(args))
    try:
        rc = subprocess.run([sys.executable, "-u", f"{root}/scripts/{script}", *args], env=env, cwd=root, timeout=60 * minutes).returncode
    except subprocess.TimeoutExpired:
        rc = "stopped: out of time"
    say("exit", rc)
    return rc


ok = run("train_judge.py", ["grow", *common, "--roots", str(PLAN["roots"])], 60) == 0
ok = ok and run("train_judge.py", ["label", *common, "--minutes", str(PLAN["label"]), "--nodes", str(PLAN["nodes"])], PLAN["label"] + 15) == 0
ok = ok and run("train_judge.py", ["train", *common, "--minutes", str(PLAN["train"]), *PLAN.get("train_args", [])], PLAN["train"] + 20) == 0
ok = ok and run("train_judge.py", ["test", *common, *PLAN.get("test_args", [])], 40) == 0
passed = ok and json.load(open(f"{out}/test.json"))["passed"]
if passed and PLAN.get("games"):
    run("duel_planners.py", ["--name", "judge_match", "--new", f"none={src}/A.npz", "--old", f"none={src}/A.npz", "--valuer", f"{out}/judge.npz",
                             "--base", f"{src}/last.keras", "--imagination", src, "--openings", f"{src}/book_10ply.epd",
                             "--n-openings", str(PLAN["games"] // 2), "--mark", "20", "--workers", str(PLAN["workers"]), "--group", "32",
                             "--max-groups", "8", "--precision", PLAN["precision"]], 150)
else:
    say("no match:", "mark 1 failed" if ok else "a stage failed")
shutil.rmtree(root, ignore_errors=True)
shutil.rmtree(sf, ignore_errors=True)
say("done")
