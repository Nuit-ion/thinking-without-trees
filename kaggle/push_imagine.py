"""Upload the code, model and data for the imagination run, and start it on a Kaggle TPU.

    python kaggle/push_imagine.py data                 # (new version of) the private dataset
    python kaggle/push_imagine.py run smoke|rehearse|full       # start the private notebook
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
SET = "yousifion/chessr-imagine"
PLANS = {   # stages, and the hard limit in minutes
    "smoke": ([["smoke", 5, ["--cut", "4", "--blocks", "4", "--eval-every", "500"]]], 30),
    "rehearse": ([["cut4", 4, ["--cut", "4", "--blocks", "1", "--batch", "32", "--n-eval", "64", "--eval-every", "20", "--steps", "20"]],
                  ["winner", 4, []]], 40),   # on a free CPU machine: do the paths, packages and saving work?
    "full": ([["check", 3, ["--cut", "4", "--blocks", "4", "--eval-every", "500"]],
              ["cut4", 10, ["--cut", "4", "--blocks", "4"]], ["cut2", 10, ["--cut", "2", "--blocks", "4"]],
              ["cut0", 10, ["--cut", "0", "--blocks", "4"]], ["winner", 100, []]], 240),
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
    """The rehearsal has its own notebook. Kaggle lets one TPU job wait at a time, so the TPU plans share theirs."""
    stages, limit = PLANS[plan]
    tpu = plan != "rehearse"
    title = "chessr imagination" + ("" if tpu else f" {plan}")
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        code = (ROOT / "kaggle/imagine/imagine_kernel.py").read_text()
        assert code.count("STAGES = []") == 1
        (tmp / "imagine_kernel.py").write_text(code.replace("STAGES = []", f"STAGES = {json.dumps(stages)}"))
        (tmp / "kernel-metadata.json").write_text(json.dumps({
            "id": "yousifion/" + title.replace(" ", "-"), "title": title, "code_file": "imagine_kernel.py", "language": "python",
            "kernel_type": "script", "is_private": "true", "enable_gpu": "false", "enable_tpu": str(tpu).lower(), "enable_internet": "true",
            "dataset_sources": [SET], "competition_sources": [], "kernel_sources": [], "model_sources": []}))
        kaggle("kernels", "push", "-p", str(tmp), *(["--accelerator", "TpuV5E8"] if tpu else []), "--timeout", str(60 * limit))


if __name__ == "__main__":
    data() if sys.argv[1] == "data" else run(sys.argv[2])
