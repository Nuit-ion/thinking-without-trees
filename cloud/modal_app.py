"""Train and benchmark on Modal GPUs, with data and checkpoints on a Modal volume.

Run these from PowerShell. In Git Bash, set MSYS_NO_PATHCONV=1 first: otherwise Git Bash turns
the remote path /shards into C:/Program Files/Git/shards and the files land there.

One-time setup (from the repo root):
    .venv\\Scripts\\modal.exe setup                                   # log in (opens a browser)
    .venv\\Scripts\\modal.exe volume create chessr-data
    .venv\\Scripts\\modal.exe volume put chessr-data D:/chess_research_data/shards /shards
    .venv\\Scripts\\modal.exe volume put chessr-data D:/chess_research_data/shards_v1 /shards_v1

Benchmark the Thinker on one GPU type (a few minutes):
    .venv\\Scripts\\modal.exe run cloud/modal_app.py --gpu a100 --mode bench

Train (resumes from the volume's runs/<run>/ if a checkpoint is there; --detach keeps it
running after this terminal closes):
    .venv\\Scripts\\modal.exe run --detach cloud/modal_app.py --gpu a100 --mode train \\
        --run thinker_pilot --config configs/thinker_pilot.json --max-hours 20

Fetch results:
    .venv\\Scripts\\modal.exe volume get chessr-data /runs/thinker_pilot data/runs/
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time

import modal

app = modal.App("chessr")
vol = modal.Volume.from_name("chessr-data", create_if_missing=True)
CODE = "/root/code"

image = (
    modal.Image.debian_slim(python_version="3.12")
    # the tested local combination; TF only feeds data (tf.data), JAX trains
    .pip_install("tensorflow-cpu==2.22.0", "keras==3.16.0", "jax[cuda12]==0.12.1", "chess", "numpy")
    .add_local_dir("chessr", f"{CODE}/chessr")
    .add_local_dir("scripts", f"{CODE}/scripts")
    .add_local_dir("configs", f"{CODE}/configs")
    .add_local_dir("kaggle/bench3", f"{CODE}/kaggle/bench3")
)
ENV = {"KERAS_BACKEND": "jax", "CHESSR_DATA": "/data", "TF_CPP_MIN_LOG_LEVEL": "2",
       "XLA_PYTHON_CLIENT_MEM_FRACTION": "0.9", "PYTHONUNBUFFERED": "1"}
SHARDS = "/data/shards,/data/shards_v1"   # training reads all; validation reads the first
OPTS = dict(image=image, volumes={"/data": vol}, timeout=24 * 3600, cpu=8, memory=32768)


def _stream(cmd: list[str], env: dict, commit_every: float = 600) -> int:
    """Run a command, echoing its output, committing the volume every few minutes."""
    stop = threading.Event()

    def committer():
        while not stop.wait(commit_every):
            try:
                vol.commit()
            except Exception as e:  # a failed commit must not kill training
                print("volume commit failed:", e, flush=True)
    t = threading.Thread(target=committer, daemon=True)
    t.start()
    p = subprocess.Popen(cmd, cwd=CODE, env={**os.environ, **env}, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True)
    for line in p.stdout:
        print(line, end="", flush=True)
    rc = p.wait()
    stop.set()
    vol.commit()
    return rc


def _job(gpu: str, mode: str, run: str, config: str, max_hours: float, shards: str) -> dict:
    subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"], check=False)
    n_gpus = int(subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout.count("GPU "))
    if mode == "bench":
        worker = f"{CODE}/kaggle/bench3/thinker_bench_worker.py"
        env = {**ENV, "CHESSR_CODE_DIR": CODE, "CHESSR_SHARDS": "/data/shards"}
        results = []
        for extra in (["--k", "8"], ["--k", "rand", "--real", "--steps", "60"]):
            cmd = [sys.executable, "-u", worker, "--gpus", str(n_gpus),
                   "--per-gpu-batch", str(1024 // n_gpus)] + extra
            out = subprocess.run(cmd, cwd=CODE, env={**os.environ, **env}, capture_output=True, text=True)
            lines = [l for l in out.stdout.splitlines() if l.startswith("BENCH ")]
            r = json.loads(lines[-1][6:]) if lines else {"cmd": " ".join(extra), "error": out.stderr[-1500:]}
            r["gpu_type"] = gpu
            print("BENCH " + json.dumps(r), flush=True)
            results.append(r)
        return {"results": results}
    if mode == "train":
        cmd = [sys.executable, "-u", "scripts/train_baseline.py", "--config", config, "--run", run,
               "--shards", shards, "--mixed", "--resume",
               "--epoch-steps", "1000", "--max-hours", str(max_hours)]
        rc = _stream(cmd, ENV)
        state = f"/data/runs/{run}/state.json"
        return {"returncode": rc, "state": json.load(open(state)) if os.path.exists(state) else None}
    raise ValueError(mode)


@app.function(gpu="T4:2", **OPTS)
def job_t4x2(mode: str, run: str = "", config: str = "", max_hours: float = 20.0,
             shards: str = SHARDS) -> dict:
    return _job("t4x2", mode, run, config, max_hours, shards)


@app.function(gpu="A100-40GB", **OPTS)
def job_a100(mode: str, run: str = "", config: str = "", max_hours: float = 20.0,
             shards: str = SHARDS) -> dict:
    return _job("a100", mode, run, config, max_hours, shards)


@app.function(gpu="H100", **OPTS)
def job_h100(mode: str, run: str = "", config: str = "", max_hours: float = 20.0,
             shards: str = SHARDS) -> dict:
    return _job("h100", mode, run, config, max_hours, shards)


@app.local_entrypoint()
def main(gpu: str = "a100", mode: str = "bench", run: str = "", config: str = "", max_hours: float = 20.0,
         shards: str = SHARDS):
    fn = {"t4x2": job_t4x2, "a100": job_a100, "h100": job_h100}[gpu]
    if mode == "train" and not (run and config):
        sys.exit("--mode train needs --run and --config")
    t0 = time.time()
    res = fn.remote(mode, run, config, max_hours, shards)
    print(json.dumps(res, indent=2))
    print(f"wall time {time.time() - t0:.0f}s")
