"""Run one training session of a run on any GPU host: Google Colab, SageMaker Studio Lab,
Lightning AI, Kaggle or a local machine.

1. Finds the newest checkpoint of the run among: this machine's persistent storage, the
   outputs of the Kaggle session notebooks (chessr-baseline-v0, -s2, -s3, ...) and the run's
   private Kaggle dataset (<user>/chessr-run-<run>, written by step 5).
2. Refuses to start while a Kaggle session notebook is still queued or running (two sessions
   training from the same checkpoint would fork the run).
3. Installs what is missing and downloads the shards (once per machine where storage persists).
4. Trains until the time budget is nearly used, saving every --epoch-steps steps to
   persistent storage (Google Drive on Colab), so a disconnect loses at most one epoch.
5. Uploads the run directory to the private Kaggle dataset, so the next session can continue
   on any platform.

    python cloud/run_session.py                # defaults for the detected platform
    python cloud/run_session.py --hours 3.5    # e.g. a short Studio Lab GPU session
    python cloud/run_session.py --dry-run      # show what it would do; train nothing

It needs Kaggle API credentials: ~/.kaggle/kaggle.json, ~/.kaggle/access_token, or the
KAGGLE_API_TOKEN (or KAGGLE_USERNAME + KAGGLE_KEY) environment variables. See cloud/README.md.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path

CODE = Path(__file__).resolve().parent.parent
USER = "yousifion"
SHARDS_DS = f"{USER}/chessr-shards-v0"
KERNEL_BASE = f"{USER}/chessr-baseline-v0"   # Kaggle session notebooks: base, base-s2, base-s3, ...
CKPT_FILES = ("last.keras", "best.keras", "state.json", "log.csv", "config.json")

# persistent work dir (checkpoints), scratch dir (shards: re-downloadable), default hours.
PLATFORMS = {
    "colab": ("/content/drive/MyDrive/chessr", "/content/chessr_scratch", 11.0),
    "studiolab": ("~/chessr", "~/chessr", 3.5),
    "lightning": ("/teamspace/studios/this_studio/chessr", "/teamspace/studios/this_studio/chessr", 11.0),
    "kaggle": ("/kaggle/working/chessr", "/kaggle/tmp/chessr", 11.0),
    "local": ("./chessr_cloud", "./chessr_cloud", None),
}


def log(*a):
    print("[run_session]", *a, flush=True)


def detect_platform() -> str:
    if os.environ.get("KAGGLE_KERNEL_RUN_TYPE"):
        return "kaggle"
    try:
        if "COLAB_RELEASE_TAG" in os.environ or importlib.util.find_spec("google.colab"):
            return "colab"
    except ModuleNotFoundError:
        pass
    if Path("/home/studio-lab-user").exists():
        return "studiolab"
    if Path("/teamspace/studios").exists() or os.environ.get("LIGHTNING_CLOUD_SPACE_ID"):
        return "lightning"
    return "local"


# ---------------------------------------------------------------- Kaggle CLI

def kaggle_exe() -> str:
    exe = shutil.which("kaggle")
    if exe:
        return exe
    cand = Path(sys.executable).with_name("kaggle.exe" if sys.platform == "win32" else "kaggle")
    if cand.exists():
        return str(cand)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "kaggle"], check=True)
    return shutil.which("kaggle") or str(cand)


def has_kaggle_credentials() -> bool:
    home = Path.home() / ".kaggle"
    return bool(os.environ.get("KAGGLE_API_TOKEN")
                or (os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY"))
                or (home / "kaggle.json").exists() or (home / "access_token").exists())


def kg(*args: str, check: bool = True) -> str:
    r = subprocess.run([KAGGLE, *args], capture_output=True, text=True)
    out = (r.stdout or "") + (r.stderr or "")
    if check and r.returncode:
        raise RuntimeError(f"kaggle {' '.join(args)} failed:\n{out}")
    return out


def unzip_all(d: Path):
    for z in list(d.rglob("*.zip")):
        with zipfile.ZipFile(z) as f:
            f.extractall(z.parent)
        z.unlink()


def state_in(d: Path, run: str) -> tuple[dict, Path] | None:
    """The newest state.json under d that belongs to `run` (or sits flat, as in the run
    dataset) and has a last.keras next to it, unless only states were downloaded."""
    best = None
    for p in d.rglob("state.json"):
        rel = p.relative_to(d).parts
        if "runs" in rel and p.parent.name != run:   # another run's checkpoint
            continue
        try:
            s = json.loads(p.read_text())
        except (OSError, ValueError):
            continue
        if best is None or s.get("step", 0) > best[0].get("step", 0):
            best = (s, p.parent)
    return best


# ---------------------------------------------------------------- resume sources

def find_sources(run: str, run_ds: str, local_run: Path, probe_dir: Path, kernels: bool):
    """[(step, kind, ref)] for every place that holds a checkpoint of `run`; plus busy kernels."""
    found, busy = [], []
    if (local_run / "state.json").exists() and (local_run / "last.keras").exists():
        s = json.loads((local_run / "state.json").read_text())
        found.append((int(s.get("step", 0)), "local", str(local_run), s))

    if kernels:
        for n in range(1, 30):
            kid = KERNEL_BASE if n == 1 else f"{KERNEL_BASE}-s{n}"
            status = kg("kernels", "status", kid, check=False)
            if "has status" not in status:
                break
            if "COMPLETE" not in status:
                if any(w in status for w in ("RUNNING", "QUEUED")):
                    busy.append(kid)
                continue
            d = probe_dir / kid.replace("/", "_")
            kg("kernels", "output", kid, "-p", str(d), "--file-pattern", r"state\.json$", check=False)
            hit = state_in(d, run)
            if hit:
                found.append((int(hit[0].get("step", 0)), "kernel", kid, hit[0]))

    d = probe_dir / "run_dataset"
    kg("datasets", "download", run_ds, "-f", "state.json", "-p", str(d), check=False)
    unzip_all(d)
    hit = state_in(d, run)
    if hit:
        found.append((int(hit[0].get("step", 0)), "dataset", run_ds, hit[0]))
    return found, busy


def fetch(kind: str, ref: str, run: str, dest: Path) -> Path:
    """Download a checkpoint to dest; return the directory holding state.json + last.keras."""
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    if kind == "kernel":
        kg("kernels", "output", ref, "-p", str(dest), "--file-pattern",
           r"(last|best)\.keras$|state\.json$|log\.csv$|config\.json$")
    else:
        kg("datasets", "download", ref, "-p", str(dest), "--unzip")
        unzip_all(dest)
    hit = state_in(dest, run)
    if not hit or not (hit[1] / "last.keras").exists():
        sys.exit(f"downloaded {kind} {ref} but found no state.json + last.keras in it")
    return hit[1]


# ---------------------------------------------------------------- environment

def gpu_count() -> int:
    try:
        r = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True)
        return sum(1 for line in r.stdout.splitlines() if line.startswith("GPU "))
    except FileNotFoundError:
        return 0


def py_count(code: str) -> int:
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    out = r.stdout.strip().splitlines()
    return int(out[-1]) if r.returncode == 0 and out and out[-1].isdigit() else -1


def pip(*pkgs: str):
    log("pip install", *pkgs)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", *pkgs], check=True)


def ensure_packages(backend: str, need_gpu: bool):
    from importlib.metadata import PackageNotFoundError, version

    def ver(name):
        try:
            return tuple(int(x) for x in version(name).split(".")[:2])
        except (PackageNotFoundError, ValueError):
            return None

    missing = []
    if ver("chess") is None:
        missing.append("chess")
    if (ver("keras") or (0, 0)) < (3, 13):   # checkpoints were written by Keras 3.13
        missing.append("keras>=3.13")
    if ver("tensorflow") is None:            # tf.data feeds every backend
        missing.append("tensorflow[and-cuda]" if need_gpu and backend == "tensorflow" else "tensorflow")
    if missing:
        pip(*missing)

    if not need_gpu:
        return
    if backend == "tensorflow":
        tf_gpus = "import os; os.environ['TF_CPP_MIN_LOG_LEVEL']='3'; import tensorflow as tf; " \
                  "print(len(tf.config.list_physical_devices('GPU')))"
        if py_count(tf_gpus) < 1:
            pip("tensorflow[and-cuda]")
            if py_count(tf_gpus) < 1:
                sys.exit("TensorFlow cannot see the GPU; check the CUDA setup of this machine")
    else:
        jax_gpus = "import jax; print(len(jax.devices('gpu')))"
        if py_count(jax_gpus) < 1:
            pip("jax[cuda12]")
            if py_count(jax_gpus) < 1:
                sys.exit("JAX cannot see the GPUs; check the CUDA setup of this machine")


def ensure_shards(shards: Path):
    marker = shards / "DOWNLOAD_COMPLETE"
    if marker.exists():
        log("shards: already here,", shards)
        return
    shards.mkdir(parents=True, exist_ok=True)
    log(f"shards: downloading {SHARDS_DS} (~2 GB) to {shards}")
    kg("datasets", "download", SHARDS_DS, "-p", str(shards), "--unzip")
    unzip_all(shards)
    n_train = len(list(shards.glob("train-*.tfrecord*")))
    n_valid = len(list(shards.glob("valid-*.tfrecord*")))
    if not n_train or not n_valid:
        sys.exit(f"shard download incomplete: {n_train} train, {n_valid} valid files in {shards}")
    marker.write_text(json.dumps({"train": n_train, "valid": n_valid}))
    log(f"shards: {n_train} train + {n_valid} valid files")


# ---------------------------------------------------------------- upload

def upload(run_dir: Path, run: str, run_ds: str, stage: Path):
    if stage.exists():
        shutil.rmtree(stage)
    stage.mkdir(parents=True)
    for name in CKPT_FILES:
        if (run_dir / name).exists():
            shutil.copy(run_dir / name, stage / name)
    step = json.loads((run_dir / "state.json").read_text()).get("step")
    (stage / "dataset-metadata.json").write_text(json.dumps(
        {"title": f"chessr run {run.replace('_', ' ')}", "id": run_ds, "licenses": [{"name": "CC0-1.0"}]}))
    exists = "state.json" in kg("datasets", "files", run_ds, check=False)
    try:
        if exists:
            out = kg("datasets", "version", "-p", str(stage), "-m", f"step {step}")
        else:
            out = kg("datasets", "create", "-p", str(stage))   # private by default
    except RuntimeError as e:
        log(f"upload to {run_ds} FAILED (the checkpoint is still in {run_dir}):", e)
        return False
    log(f"upload to {run_ds} at step {step}:", out.strip().splitlines()[-1] if out.strip() else "ok")
    return True


# ---------------------------------------------------------------- main

def main():
    t0 = time.time()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--platform", choices=list(PLATFORMS), help="default: detected")
    ap.add_argument("--hours", type=float, help="session budget in hours, counted from now")
    ap.add_argument("--run", default="baseline_v0")
    ap.add_argument("--config", default="configs/baseline_10m.json")
    ap.add_argument("--epoch-steps", type=int, default=1000,
                    help="steps between checkpoints (1000 = ~15 min on one T4)")
    ap.add_argument("--backend", choices=["auto", "jax", "tensorflow"], default="auto",
                    help="auto: JAX data-parallel on 2+ GPUs, TensorFlow on one")
    ap.add_argument("--work", help="persistent directory for checkpoints (default: per platform)")
    ap.add_argument("--shards", help="use shards already on this machine instead of downloading")
    ap.add_argument("--no-upload", action="store_true", help="do not upload the run to Kaggle afterwards")
    ap.add_argument("--no-kernels", action="store_true", help="ignore the Kaggle session notebooks")
    ap.add_argument("--ignore-running", action="store_true",
                    help="start even if a Kaggle session notebook is queued or running")
    ap.add_argument("--allow-cpu", action="store_true", help="for tests: run on the CPU; skips the GPU checks and installs")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    platform = a.platform or detect_platform()
    work_d, scratch_d, hours_d = PLATFORMS[platform]
    if platform == "colab" and not a.work and not Path("/content/drive/MyDrive").exists():
        log("WARNING: Google Drive is not mounted; checkpoints will be lost if the runtime resets "
            "(the upload at the end still saves them)")
        work_d = "/content/chessr"
    work = Path(os.path.expanduser(a.work or work_d)).resolve()
    scratch = Path(os.path.expanduser(scratch_d if not a.work else a.work)).resolve()
    hours = a.hours if a.hours is not None else hours_d
    if hours is None:
        sys.exit("--hours is required on this platform")
    run_ds = f"{USER}/chessr-run-{a.run.replace('_', '-')}"
    local_run = work / "data" / "runs" / a.run

    n_gpu = gpu_count()
    backend = a.backend if a.backend != "auto" else ("jax" if n_gpu >= 2 else "tensorflow")
    log(f"platform {platform}, {n_gpu} GPU(s), backend {backend}, budget {hours} h")
    log(f"checkpoints: {local_run}")
    if n_gpu == 0 and not a.allow_cpu:
        sys.exit("no GPU visible (nvidia-smi); switch the runtime to a GPU one")
    if not has_kaggle_credentials():
        sys.exit("no Kaggle credentials: set KAGGLE_API_TOKEN or put kaggle.json in ~/.kaggle/")

    global KAGGLE
    KAGGLE = kaggle_exe()

    with tempfile.TemporaryDirectory() as probe:
        sources, busy = find_sources(a.run, run_ds, local_run, Path(probe), not a.no_kernels)
    for step, kind, ref, s in sorted(sources, key=lambda x: x[0]):
        log(f"checkpoint: step {step:>7,} in {kind} {ref}{'  (finished)' if s.get('finished') else ''}")
    if busy:
        log("Kaggle session still queued or running:", ", ".join(busy))
        if not a.ignore_running:
            sys.exit("wait for it to finish (its checkpoint is newer), or pass --ignore-running")
    if not sources:
        log("no checkpoint found: starting the run from step 0")
    newest = max(sources, key=lambda x: (x[0], x[1] == "local")) if sources else None
    if newest and newest[3].get("finished"):
        log("the run has already finished training")
        return

    shards = Path(a.shards).resolve() if a.shards else scratch / "shards"
    config = Path(a.config) if Path(a.config).is_absolute() else CODE / a.config
    cmd = [sys.executable, "-u", str(CODE / "scripts" / "train_baseline.py"), "--config", str(config),
           "--run", a.run, "--shards", str(shards), "--max-hours", "{hours_left}",
           "--epoch-steps", str(a.epoch_steps)]
    cmd.append("--mixed")   # the run's checkpoints hold a mixed-precision (loss-scaled) optimizer
    resume_note = "from scratch"
    if newest and newest[1] == "local":
        cmd.append("--resume")
        resume_note = f"resume in place at step {newest[0]:,}"
    elif newest:
        resume_note = f"download {newest[1]} {newest[2]} and resume at step {newest[0]:,}"
    log("plan:", resume_note)
    if a.dry_run:
        log("dry run: command would be", " ".join(cmd))
        return

    ensure_packages(backend, need_gpu=n_gpu > 0 and not a.allow_cpu)
    if not a.shards:
        ensure_shards(shards)
    if newest and newest[1] != "local":
        src = fetch(newest[1], newest[2], a.run, scratch / "resume_from")
        cmd += ["--resume-from", str(src)]

    hours_left = max(hours - (time.time() - t0) / 3600, 0.01)
    cmd[cmd.index("{hours_left}")] = f"{hours_left:.3f}"
    env = {**os.environ, "CHESSR_DATA": str(work / "data"), "KERAS_BACKEND": backend}
    log("train:", " ".join(cmd))
    r = subprocess.run(cmd, cwd=CODE, env=env)
    log(f"training exited with code {r.returncode}")

    if (local_run / "state.json").exists():
        s = json.loads((local_run / "state.json").read_text())
        log(f"run is at step {s.get('step'):,} of {s.get('total_steps'):,}"
            + ("  (finished)" if s.get("finished") else ""))
        if not a.no_upload:
            upload(local_run, a.run, run_ds, scratch / "upload")
    sys.exit(r.returncode)


KAGGLE = "kaggle"

if __name__ == "__main__":
    main()
