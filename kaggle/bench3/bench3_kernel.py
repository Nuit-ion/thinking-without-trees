"""Thinker speed benchmark on Kaggle T4 x2 (JAX, mixed precision), before the Phase 1 pilot.

Runs kaggle/bench3/thinker_bench_worker.py once per configuration, each in its own process.
Reference (baseline_v0, round 4, same method): 2 T4 x 512 per GPU, 3,253 samples/s on a
cached batch and 2,801 samples/s on the real pipeline.
Output: BENCH lines, then a SUMMARY line with hours per 1k steps for the random-k pilot mix.
"""
import glob
import json
import os
import subprocess
import sys

code_dir = os.path.dirname(os.path.dirname(glob.glob("/kaggle/input/**/chessr/encoding.py", recursive=True)[0]))
worker = f"{code_dir}/kaggle/bench3/thinker_bench_worker.py"
subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"], check=False)

try:
    import chess  # noqa: F401
except ImportError:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "chess"], check=True)


def jax_gpus() -> int:
    r = subprocess.run([sys.executable, "-c", "import jax; print(len(jax.devices('gpu')))"],
                       capture_output=True, text=True)
    return int(r.stdout.strip()) if r.returncode == 0 and r.stdout.strip().isdigit() else 0


if jax_gpus() < 2:
    print("installing jax[cuda12] ...", flush=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "jax[cuda12]"], check=False)
print("jax GPUs:", jax_gpus(), flush=True)

CONFIGS = [
    # gpus, per-GPU batch, k, extra flags
    (1, 512, "8", []),                     # one GPU: memory and the scaling reference
    (2, 512, "4", []),
    (2, 512, "8", []),
    (2, 512, "16", []),
    (2, 512, "32", ["--steps", "15"]),
    (2, 512, "8", ["--no-distill"]),       # what the teacher costs
    (2, 512, "rand", ["--real", "--steps", "60"]),   # the pilot's actual setting
    (2, 256, "8", []),                     # fallback if 512 per GPU runs out of memory
]

results = []
for gpus, pgb, k, extra in CONFIGS:
    cmd = [sys.executable, "-u", worker, "--gpus", str(gpus), "--per-gpu-batch", str(pgb), "--k", k] + extra
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=",".join(str(i) for i in range(gpus)))
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=1200, env=env, cwd=code_dir)
        lines = [l for l in p.stdout.splitlines() if l.startswith("BENCH ")]
        warn = sorted({w for w in ("ran out of data", "RESOURCE_EXHAUSTED", "Out of memory", "nan")
                       if w in (p.stderr or "")})
        if lines:
            r = json.loads(lines[-1][6:])
            r["stderr_flags"] = warn
            results.append(r)
            print("BENCH " + json.dumps(r), flush=True)
        else:
            err = [l for l in (p.stderr or "").splitlines() if l.strip()][-8:]
            print("BENCH " + json.dumps({"cmd": " ".join(cmd[2:]), "error": " | ".join(err)[-1200:]}), flush=True)
    except subprocess.TimeoutExpired:
        print("BENCH " + json.dumps({"cmd": " ".join(cmd[2:]), "error": "timeout 1200s"}), flush=True)

one = [r for r in results if r["gpus"] == 1 and r["k"] == "8"]
two = [r for r in results if r["gpus"] == 2 and r["k"] == "8" and r["distill"] and r["per_gpu_batch"] == 512
       and not r["real_pipeline"]]
if one and two:
    print("SCALING " + json.dumps({"efficiency": round(two[0]["samples_per_s"] / (2 * one[0]["samples_per_s"]), 3)}))
pilot = [r for r in results if r["k"] == "rand" and r["real_pipeline"]]
if pilot:
    ms = pilot[0]["ms_per_step"]
    print("SUMMARY " + json.dumps({"pilot_ms_per_step": ms, "hours_per_1k_steps": round(ms / 3600, 3),
                                    "hours_40k": round(40 * ms / 3600, 1), "hours_200k": round(200 * ms / 3600, 1),
                                    "vs_baseline_real": round(2801 / pilot[0]["samples_per_s"], 2)}), flush=True)
print("BENCH " + json.dumps({"name": "done"}), flush=True)
