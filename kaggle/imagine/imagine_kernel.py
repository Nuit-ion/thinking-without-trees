"""Kaggle TPU script: train the imagination module (docs/IMAGINATION.md, step 1).

Input: yousifion/chessr-imagine (code archive, rl_long/last.keras, practice and test data).
Short trials of where to cut the frozen model, then the winner for the rest of the time.
Output: /kaggle/working/<run>/{config.json, log.jsonl, step.weights.h5, read.weights.h5}
"""
import glob
import json
import os
import subprocess
import sys
import tarfile

STAGES = []   # filled in by kaggle/push_imagine.py: [name, minutes, extra arguments]

print("cores", os.cpu_count(), flush=True)
for root, dirs, files in os.walk("/kaggle/input"):
    print("input:", root, sorted(files)[:8], flush=True)
src = os.path.dirname(glob.glob("/kaggle/input/**/train_fens.txt*", recursive=True)[0])
code = glob.glob("/kaggle/input/**/chessr_code.tar.gz", recursive=True)
if code:
    with tarfile.open(code[0]) as t:
        t.extractall("/kaggle/working/code")
    root = "/kaggle/working/code"
else:
    root = os.path.dirname(os.path.dirname(glob.glob("/kaggle/input/**/chessr/imagine.py", recursive=True)[0]))
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "chess"], check=True)
probe = "import jax, keras; print('jax', jax.__version__, 'keras', keras.__version__, jax.devices())"
env = {**os.environ, "KERAS_BACKEND": "jax", "TF_CPP_MIN_LOG_LEVEL": "3", "XLA_PYTHON_CLIENT_MEM_FRACTION": "0.92"}
r = subprocess.run([sys.executable, "-c", probe], env=env, capture_output=True, text=True)
print(r.stdout[-600:], r.stderr[-1500:], flush=True)
if r.returncode:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "keras>=3.10"], check=False)
    subprocess.run([sys.executable, "-c", probe], env=env, check=True)
base = glob.glob("/kaggle/input/**/last.keras", recursive=True)[0]


def train(name, minutes, extra):
    out = f"/kaggle/working/{name}"
    cmd = [sys.executable, "-u", f"{root}/scripts/train_imagination.py", "--base", base, "--data", src, "--out", out,
           "--precision", "mixed_bfloat16", "--minutes", str(minutes), *extra]
    print("==", name, " ".join(cmd[2:]), flush=True)
    try:
        rc = subprocess.run(cmd, env=env, cwd=root, timeout=60 * (minutes + 12)).returncode
    except subprocess.TimeoutExpired:   # what it saved so far still counts
        rc = "stopped: out of time"
    print("exit", rc, flush=True)
    return rc


def score(name):
    """Board right after 3 half-moves, the worse of the two test sets; single squares right only break ties."""
    try:
        last = json.loads(open(f"/kaggle/working/{name}/log.jsonl").read().splitlines()[-1])["eval"]
        return min(r["board"][3] + 1e-3 * r["squares"][3] for r in last.values())
    except Exception as e:
        print(name, "has no result:", e)
        return -1.0


trials, batch = {}, []
for name, minutes, extra in STAGES:
    if name == "check":   # does everything work here, and at what batch size? If not, stop and keep the free hours.
        for b in ("2048", "1024", "512"):
            batch = ["--batch", b]
            if train(name, minutes, extra + batch) == 0 and score(name) >= 0:
                break
        else:
            sys.exit("the check failed at every batch size")
        continue
    if name == "winner":
        best = max(trials, key=score)
        print("winner:", best, {k: score(k) for k in trials}, flush=True)
        extra = trials[best] + extra
    else:
        trials[name] = extra
    train(name, minutes, extra + batch)
subprocess.run(["rm", "-rf", "/kaggle/working/code"], check=False)
