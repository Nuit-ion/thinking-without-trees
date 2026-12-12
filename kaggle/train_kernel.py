"""Kaggle GPU script: train the Phase 0 baseline from the uploaded shards.

Inputs (attached as Kaggle data sources):
  * yousifion/chessr-code        -> chessr_code.tar.gz (chessr/, scripts/, configs/)
  * yousifion/chessr-shards-v0   -> train-*/valid-*.tfrecord.gz
  * (sessions 2+) the previous session's notebook output, or the run dataset
    yousifion/chessr-run-baseline-v0 written by cloud/run_session.py, to resume from.
Outputs: /kaggle/working/data/runs/<RUN>/{last.keras, best.keras, log.csv, state.json}
BACKEND "jax" trains data-parallel on every visible GPU (both T4s); "tensorflow" uses one.
Follow-on sessions are created by kaggle/push_session.py, which sets BACKEND.
"""
import glob
import json
import os
import subprocess
import sys
import tarfile

RUN = "baseline_v0"
CONFIG = "configs/baseline_10m.json"
MAX_HOURS = 11.0  # Kaggle stops sessions at 12h; leave time to write outputs
EPOCH_STEPS = 1000  # checkpoint interval; short, so the time budget wastes little at the end
BACKEND = "tensorflow"

subprocess.run(["nvidia-smi"], check=False)

# --- code
hits = glob.glob("/kaggle/input/**/chessr/encoding.py", recursive=True)
if hits:
    code_dir = os.path.dirname(os.path.dirname(hits[0]))
else:
    tar = glob.glob("/kaggle/input/**/chessr_code.tar.gz", recursive=True)[0]
    code_dir = "/kaggle/working/code"
    with tarfile.open(tar) as t:
        t.extractall(code_dir)
print("code:", code_dir)

try:
    import chess  # noqa: F401
except ImportError:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "chess"], check=True)

if BACKEND == "jax":
    def jax_gpus() -> int:
        r = subprocess.run([sys.executable, "-c", "import jax; print(len(jax.devices('gpu')))"],
                           capture_output=True, text=True)
        return int(r.stdout.strip()) if r.returncode == 0 and r.stdout.strip().isdigit() else 0

    if jax_gpus() < 2:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "jax[cuda12]"], check=False)
    print("jax GPUs:", jax_gpus(), flush=True)

# --- data (Kaggle may store the .gz shards decompressed, so accept either name)
for root, dirs, files in os.walk("/kaggle/input"):
    if len(files) < 20:
        print("input:", root, sorted(files)[:6])
shard0 = glob.glob("/kaggle/input/**/train-evals_0000.tfrecord*", recursive=True)
assert shard0, "shards dataset not attached"
shards = os.path.dirname(shard0[0])
print("shards:", shards, len(glob.glob(f"{shards}/train-*.tfrecord*")), "train files")

os.environ["CHESSR_DATA"] = "/kaggle/working/data"
os.environ["KERAS_BACKEND"] = BACKEND
cmd = [sys.executable, "-u", f"{code_dir}/scripts/train_baseline.py", "--config", f"{code_dir}/{CONFIG}",
       "--run", RUN, "--shards", shards, "--mixed", "--max-hours", str(MAX_HOURS),
       "--epoch-steps", str(EPOCH_STEPS)]

# --- resume from the newest checkpoint among the attached inputs: previous session outputs
# (runs/<RUN>/state.json) or the run dataset (flat state.json); each needs last.keras beside it
prev = []
for p in glob.glob("/kaggle/input/**/state.json", recursive=True):
    d = os.path.dirname(p)
    if "/runs/" in p and os.path.basename(d) != RUN or not os.path.exists(f"{d}/last.keras"):
        continue
    prev.append((json.load(open(p)), d))
if prev:
    state, d = max(prev, key=lambda x: x[0].get("step", 0))
    print("resuming from", d, state)
    if state.get("finished"):
        sys.exit("previous session already finished training")
    cmd += ["--resume-from", d]

print(f"backend {BACKEND}:", " ".join(cmd), flush=True)
subprocess.run(cmd, check=True, cwd=code_dir)
