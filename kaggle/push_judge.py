"""Upload what the second judge needs, and start it on Kaggle (docs/IMAGINATION.md, step 4).

    python kaggle/push_judge.py data          # (new version of) the private dataset
    python kaggle/push_judge.py run tpu|gpu|rehearse
"""
import json
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
KAGGLE = str(Path(sys.executable).with_name("kaggle.exe" if sys.platform == "win32" else "kaggle"))
SET = "yousifion/chessr-judge"
D = ROOT / "data"
PLANS = {   # what the job does, and its hard limit in minutes
    "tpu": (dict(precision="mixed_bfloat16", roots=200000, nodes=30000, label=110, train=150, games=1000, workers=12), 480),
    "gpu": (dict(precision="float32", roots=60000, nodes=30000, label=100, train=170, games=1000, workers=3), 540),
    "rehearse": (dict(precision="float32", roots=128, nodes=3000, label=2, train=3, games=0, workers=2,
                      train_args=["--every", "20", "--batch", "64", "--n-valid", "512"], test_args=["--n-test", "128"]), 60),
}


def kaggle(*args):
    r = subprocess.run([KAGGLE, *args], capture_output=True, text=True, encoding="utf-8", errors="replace")
    print((r.stdout + r.stderr).strip(), flush=True)
    return r.returncode


def data():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        with tarfile.open(tmp / "chessr_code.tar.gz", "w:gz") as t:
            for d in ("chessr", "scripts"):
                t.add(ROOT / d, d, filter=lambda x: None if "__pycache__" in x.name or "play" in x.name else x)
        shutil.copy(D / "runs/rl_long/last.keras", tmp)
        for f in ("config.json", "step.weights.h5", "read.weights.h5", "check.weights.h5"):     # the imagination; every file at the top
            shutil.copy(D / "runs/imagine_gpu/winner" / f, tmp)
        shutil.copy(D / "runs/plan_wins/A.npz", tmp)
        for f in ("games.jsonl.gz", "keep_apart.txt"):
            shutil.copy(D / "judge" / f, tmp)
        for f in ("positions.json", "labels.json"):
            shutil.copy(D / "eval/longer" / f, tmp)
        shutil.copy(D / "eval/book_10ply.epd", tmp)
        (tmp / "dataset-metadata.json").write_text(json.dumps({"title": "chessr judge", "id": SET, "licenses": [{"name": "CC0-1.0"}]}))
        exists = subprocess.run([KAGGLE, "datasets", "files", SET], capture_output=True, text=True).returncode == 0
        kaggle(*(["datasets", "version", "-p", str(tmp), "-m", "update"] if exists else ["datasets", "create", "-p", str(tmp)]))


def run(plan):
    """The TPU job reuses the old TPU notebook's place in the queue: Kaggle lets one TPU job wait at a time."""
    p, limit = PLANS[plan]
    tpu, gpu = plan == "tpu", plan == "gpu"
    title = "chessr imagination" if tpu else f"chessr judge {plan}"
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        code = (ROOT / "kaggle/judge/judge_kernel.py").read_text()
        assert code.count("PLAN = {}") == 1
        (tmp / "judge_kernel.py").write_text(code.replace("PLAN = {}", f"PLAN = {json.dumps(p)}"))
        (tmp / "kernel-metadata.json").write_text(json.dumps({
            "id": "yousifion/" + title.replace(" ", "-"), "title": title, "code_file": "judge_kernel.py", "language": "python",
            "kernel_type": "script", "is_private": "true", "enable_gpu": str(gpu).lower(), "enable_tpu": str(tpu).lower(),
            "enable_internet": "true", "dataset_sources": [SET], "competition_sources": [], "kernel_sources": [], "model_sources": []}))
        kaggle("kernels", "push", "-p", str(tmp), *(["--accelerator", "TpuV5E8"] if tpu else ["--accelerator", "NvidiaTeslaT4"] if gpu else []),
               "--timeout", str(60 * limit))


if __name__ == "__main__":
    data() if sys.argv[1] == "data" else run(sys.argv[2])
