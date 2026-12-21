"""Upload what the dream loops need, and start them on Kaggle (docs/IMAGINATION.md, step 5).

    python kaggle/push_loops.py data          # (new version of) the private dataset
    python kaggle/push_loops.py run gpu|bench|match|test|search|answers|rehearse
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
SET = "yousifion/chessr-loops"
D = ROOT / "data"
PLANS = {   # what the job does, and its hard limit in minutes
    "gpu": (dict(precision="float32", hours=6.0, games=1000, groups=4, workers=3, match_minutes=150, group=64), 720),
    "bench": (dict(precision="float32", hours=0, games=0, groups=4, workers=3, match_minutes=0, bench=True), 60),
    "match": (dict(precision="float32", hours=0, games=1000, groups=4, workers=3, match_minutes=330, trained=True,
                   matches=["loops_8_vs_2"]), 360),
    "test": (dict(precision="float32", hours=0, games=0, groups=1, workers=2, match_minutes=0, trained=True, test=True), 600),
    "search": (dict(precision="float32", workers=4, search=4, does=["search", "missing"]), 60),    # scripts/check_search.py
    "answers": (dict(precision="float32", workers=4, search=4, does=["answers"]), 60),
    "rehearse": (dict(precision="float32", hours=0.05, games=0, groups=1, workers=2, match_minutes=20), 60),
}


def kaggle(*args):
    r = subprocess.run([KAGGLE, *args], capture_output=True, text=True, encoding="utf-8", errors="replace")
    print((r.stdout + r.stderr).strip(), flush=True)
    return r.returncode


def data():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        with tarfile.open(tmp / "chessr_code.tar.gz", "w:gz") as t:
            for d in ("chessr", "scripts", "configs"):
                t.add(ROOT / d, d, filter=lambda x: None if "__pycache__" in x.name or "play" in x.name else x)
        shutil.copy(D / "runs/rl_long/last.keras", tmp)
        for f in ("config.json", "step.weights.h5", "read.weights.h5", "check.weights.h5"):     # the imagination; every file at the top
            shutil.copy(D / "runs/imagine_gpu/winner" / f, tmp)
        shutil.copy(D / "runs/plan_wins/A.npz", tmp)
        if (D / "runs/plan_loops/L.npz").exists():                   # the trained looped planner, for matches only
            shutil.copy(D / "runs/plan_loops/L.npz", tmp)
        for f in ("positions.json", "labels.json"):                  # the step 3d check, for the loops test
            shutil.copy(D / "eval/longer" / f, tmp)
        shutil.copy(D / "judge_l4/judge/judge.npz", tmp)              # step 4's judge, for the search check
        shutil.copy(D / "rl/starts_tactics.epd", tmp)
        shutil.copy(D / "eval/book_10ply.epd", tmp)
        (tmp / "dataset-metadata.json").write_text(json.dumps({"title": "chessr loops", "id": SET, "licenses": [{"name": "CC0-1.0"}]}))
        exists = subprocess.run([KAGGLE, "datasets", "files", SET], capture_output=True, text=True).returncode == 0
        kaggle(*(["datasets", "version", "-p", str(tmp), "-m", "update"] if exists else ["datasets", "create", "-p", str(tmp)]))


def run(plan):
    p, limit = PLANS[plan]
    gpu = plan in ("gpu", "bench", "match", "search", "answers")
    title = f"chessr loops {plan}"
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        code = (ROOT / "kaggle/loops/loops_kernel.py").read_text()
        assert code.count("PLAN = {}") == 1
        (tmp / "loops_kernel.py").write_text(code.replace("PLAN = {}", f"PLAN = {p!r}"))
        (tmp / "kernel-metadata.json").write_text(json.dumps({
            "id": "yousifion/" + title.replace(" ", "-"), "title": title, "code_file": "loops_kernel.py", "language": "python",
            "kernel_type": "script", "is_private": "true", "enable_gpu": str(gpu).lower(), "enable_tpu": "false",
            "enable_internet": "true", "dataset_sources": [SET], "competition_sources": [], "kernel_sources": [], "model_sources": []}))
        kaggle("kernels", "push", "-p", str(tmp), *(["--accelerator", "NvidiaTeslaT4"] if gpu else []), "--timeout", str(60 * limit))


if __name__ == "__main__":
    data() if sys.argv[1] == "data" else run(sys.argv[2])
