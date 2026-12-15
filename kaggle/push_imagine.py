"""Upload the code, model and data for the imagination run, and start it on a Kaggle TPU.

    python kaggle/push_imagine.py data                 # (new version of) the private dataset
    python kaggle/push_imagine.py run smoke|full       # start the private notebook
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
SET, NOTEBOOK = "yousifion/chessr-imagine", "yousifion/chessr-imagination"
PLANS = {   # stages, and the hard limit in minutes
    "smoke": ([["smoke", 5, ["--cut", "4", "--blocks", "4", "--eval-every", "500"]]], 30),
    "full": ([["cut4", 10, ["--cut", "4", "--blocks", "4"]], ["cut2", 10, ["--cut", "2", "--blocks", "4"]],
              ["cut0", 10, ["--cut", "0", "--blocks", "4"]], ["winner", 100, []]], 180),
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
        shutil.copy(ROOT / "data/runs/rl_long/last.keras", tmp / "last.keras")
        for f in ("train_fens.txt", "test_random.npz", "test_model.npz"):
            shutil.copy(ROOT / "data/imagine" / f, tmp / f)
        (tmp / "dataset-metadata.json").write_text(json.dumps(
            {"title": "chessr imagine", "id": SET, "licenses": [{"name": "CC0-1.0"}]}))
        exists = subprocess.run([KAGGLE, "datasets", "files", SET], capture_output=True, text=True).returncode == 0
        kaggle(*(["datasets", "version", "-p", str(tmp), "-m", "update"] if exists else ["datasets", "create", "-p", str(tmp)]))


def run(plan):
    stages, limit = PLANS[plan]
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        code = (ROOT / "kaggle/imagine/imagine_kernel.py").read_text()
        assert code.count("STAGES = []") == 1
        (tmp / "imagine_kernel.py").write_text(code.replace("STAGES = []", f"STAGES = {json.dumps(stages)}"))
        (tmp / "kernel-metadata.json").write_text(json.dumps({
            "id": NOTEBOOK, "title": "chessr imagination", "code_file": "imagine_kernel.py", "language": "python",
            "kernel_type": "script", "is_private": "true", "enable_gpu": "false", "enable_tpu": "true", "enable_internet": "true",
            "dataset_sources": [SET], "competition_sources": [], "kernel_sources": [], "model_sources": []}))
        kaggle("kernels", "push", "-p", str(tmp), "--accelerator", "TpuV5E8", "--timeout", str(60 * limit))


if __name__ == "__main__":
    data() if sys.argv[1] == "data" else run(sys.argv[2])
