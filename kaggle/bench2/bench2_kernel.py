"""Benchmark round 2 on Kaggle T4 x2: TF vs JAX backend, 1 vs 2 GPUs at large per-GPU batches,
68 -> 72 token padding, tanh GELU. Each configuration runs in its own process (bench_worker.py,
shipped in the code dataset). Results: BENCH lines plus a SCALING summary (2-GPU samples/s
divided by 2x the 1-GPU samples/s at the same per-GPU batch and variant)."""
import glob
import json
import os
import subprocess
import sys

code_dir = os.path.dirname(os.path.dirname(glob.glob("/kaggle/input/**/chessr/encoding.py", recursive=True)[0]))
worker = f"{code_dir}/kaggle/bench2/bench_worker.py"
subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"], check=False)

for pkg in ("chess",):
    try:
        __import__(pkg)
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", pkg], check=True)


def jax_gpus() -> int:
    r = subprocess.run([sys.executable, "-c", "import jax; print(len(jax.devices('gpu')))"],
                       capture_output=True, text=True)
    return int(r.stdout.strip()) if r.returncode == 0 and r.stdout.strip().isdigit() else 0


if jax_gpus() < 2:
    print("installing jax[cuda12] ...", flush=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "jax[cuda12]"], check=False)
print("jax GPUs:", jax_gpus(), flush=True)
r = subprocess.run([sys.executable, "-c", "import tensorflow as tf, jax, keras; print('tf', tf.__version__, 'jax', jax.__version__, 'keras', keras.__version__)"],
                   capture_output=True, text=True)
print("versions:", r.stdout.strip() or r.stderr[-800:], flush=True)

ROUND = os.environ.get("BENCH_ROUND", "4")
CONFIGS_R2 = [
    # backend, gpus, per-GPU batch, extra flags
    ("tensorflow", 1, 1024, []),
    ("tensorflow", 1, 1024, ["--pad"]),
    ("tensorflow", 1, 1024, ["--tanh"]),
    ("tensorflow", 1, 1024, ["--pad", "--tanh"]),
    ("jax", 1, 1024, []),
    ("jax", 1, 1024, ["--pad", "--tanh"]),
    ("jax", 1, 2048, ["--pad", "--tanh"]),
    ("jax", 2, 1024, ["--pad", "--tanh"]),
    ("jax", 2, 2048, ["--pad", "--tanh"]),
    ("jax", 2, 1024, []),
    ("jax", 2, 2048, ["--pad", "--tanh", "--real"]),
]
# round 3: plain model only, synced timing and step counts, larger per-GPU batches, real pipeline
CONFIGS_R3 = [
    ("jax", 1, 1024, []),
    ("jax", 1, 2048, []),
    ("jax", 2, 1024, []),
    ("jax", 2, 2048, []),
    ("jax", 2, 1024, ["--real"]),
    ("jax", 2, 2048, ["--real"]),
]
# round 4: the resume setting -- global batch 1024 split as 512 per GPU
CONFIGS_R4 = [
    ("jax", 1, 512, []),
    ("jax", 2, 512, []),
    ("jax", 2, 512, ["--real"]),
]
CONFIGS = {"2": CONFIGS_R2, "3": CONFIGS_R3, "4": CONFIGS_R4}[ROUND]

results = []
for backend, gpus, pgb, extra in CONFIGS:
    cmd = [sys.executable, "-u", worker, "--backend", backend, "--gpus", str(gpus), "--per-gpu-batch", str(pgb)] + extra
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=",".join(str(i) for i in range(gpus)))
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=900, env=env, cwd=code_dir)
        lines = [l for l in p.stdout.splitlines() if l.startswith("BENCH ")]
        warn = sorted({w for w in ("ran out of data", "RESOURCE_EXHAUSTED", "Out of memory", "nan")
                       if w in (p.stderr or "")})
        if lines:
            r = json.loads(lines[-1][6:])
            r["stderr_flags"] = warn
            print("BENCH " + json.dumps(r), flush=True)
            results.append(r)
        else:
            err = [l for l in (p.stderr or "").splitlines() if l.strip()][-6:]
            print("BENCH " + json.dumps({"cmd": " ".join(cmd[2:]), "error": " | ".join(err)[-900:]}), flush=True)
    except subprocess.TimeoutExpired:
        print("BENCH " + json.dumps({"cmd": " ".join(cmd[2:]), "error": "timeout 900s"}), flush=True)

for r in results:
    if r["gpus"] > 1 and not r["real_pipeline"] and r.get("valid", True):
        base = [s for s in results if s["gpus"] == 1 and s["backend"] == r["backend"] and not s["real_pipeline"]
                and s.get("valid", True)
                and s["per_gpu_batch"] == r["per_gpu_batch"] and s["pad72"] == r["pad72"] and s["tanh_gelu"] == r["tanh_gelu"]]
        if base:
            eff = r["samples_per_s"] / (r["gpus"] * base[0]["samples_per_s"])
            print("SCALING " + json.dumps({"name": r["name"], "vs": base[0]["name"], "efficiency": round(eff, 3)}), flush=True)
print("BENCH " + json.dumps({"name": "done"}), flush=True)
