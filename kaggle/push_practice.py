"""Upload what step 7 needs, and start its jobs on Kaggle (docs/IMAGINATION.md, step 7).

    python kaggle/push_practice.py data                        (new version of) the private dataset
    python kaggle/push_practice.py run grow|label-0-5|...      see PLANS
"""
import json
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
KAGGLE = str(Path(sys.executable).with_name("kaggle.exe" if sys.platform == "win32" else "kaggle"))
SET, ME = "yousifion/chessr-practice", "yousifion/chessr-practice-"
D = ROOT / "data"
FILES = ["runs/rl_long/last.keras", *(f"runs/imagine_gpu/winner/{f}" for f in ("config.json", "step.weights.h5", "read.weights.h5", "check.weights.h5")),
         "judge_l4/judge/judge.npz", "runs/fair_rules/rules.npz", "eval/longer/positions.json", "eval/longer/labels.json", "practice/roots.npz"]


def step(script, *args, **more):
    return dict(script=script, args=list(args), **more)


NAMED = 880640                                                 # so many roots got their moves in the graphics cards' ten minutes ("grow")
VALUED = [ME + f"{w}-{k}-5" for w in ("label", "more") for k in range(5)]                                 # their output is what the lessons learn from
HALF = {"gpu": "mixed_float16", "tpu": "mixed_bfloat16"}


def learn(machine, versions, minutes):
    return step("train_base.py", "--practice", "{made}", "--versions", versions, "--precision", HALF[machine], "--minutes", minutes, minutes=2 * minutes + 60, must=True)


def mark(machine, *more):
    return step("test_base.py", "--practice", "{made}", "--precision", HALF[machine], *more, minutes=150)


PLANS = {   # machine, hard limit in minutes, what it does
    # the last ten minutes of the week's GPU hours: the dream names the moves it likes in as many positions as it can
    "grow": ("gpu", 10, {"needs": "Cuda", "stockfish": False, "steps": [
        step("make_practice.py", "grow", "--minutes", 6.8, "--precision", "mixed_float16", "--batch", 4096, minutes=8.2)]}),
    # Stockfish values their boards, on five free processors at once; then the same for the roots whose moves the free Lightning machine named
    **{f"label-{k}-5": ("cpu", 720, {"from": [ME + "grow"], "steps": [
        step("make_practice.py", "label", "--grown", "{made}", "--roots", NAMED, "--part", f"{k}/5", "--minutes", 690, minutes=712)]}) for k in range(5)},
    **{f"more-{k}-5": ("cpu", 720, {"steps": [
        step("make_practice.py", "label", "--grown", "{data}/practice/grown", "--first", NAMED, "--part", f"{k}/5", "--minutes", 690, minutes=712)]}) for k in range(5)},
    # both lessons and marks 1 and 2: on the graphics cards one job for each version (both at once), then one for the marks; on the TPU machine one for all
    "learn-plain": ("gpu", 480, {"needs": "Cuda", "stockfish": False, "from": VALUED, "steps": [learn("gpu", "plain=0", 400)]}),
    "learn-jump": ("gpu", 480, {"needs": "Cuda", "stockfish": False, "from": VALUED, "steps": [learn("gpu", "jump=1", 400)]}),
    "mark": ("gpu", 150, {"needs": "Cuda", "from": VALUED + [ME + "learn-plain", ME + "learn-jump"], "steps": [mark("gpu", "--weights", "{made}")]}),
    "tpu": ("tpu", 530, {"needs": "TpuDevice", "from": VALUED, "steps": [learn("tpu", "plain=0,jump=1", 150), mark("tpu")]}),
}


def kaggle(*args):
    r = subprocess.run([KAGGLE, *args], capture_output=True, text=True, encoding="utf-8", errors="replace")
    print((r.stdout + r.stderr).strip(), flush=True)
    return r.returncode


def data():
    with tempfile.TemporaryDirectory() as tmp:
        files = FILES + [f.relative_to(D).as_posix() for f in sorted((D / "practice/grown").glob("grown_*.npz"))]
        tmp, places = Path(tmp), {Path(f).name: f for f in files}
        assert len(places) == len(files)
        with tarfile.open(tmp / "chessr_code.tar.gz", "w:gz") as t:
            for d in ("chessr", "scripts", "configs"):
                t.add(ROOT / d, d, filter=lambda x: None if "__pycache__" in x.name or "/play" in x.name else x)
        for name, f in places.items():
            shutil.copy(D / f, tmp / name)
        (tmp / "places.json").write_text(json.dumps(places))
        (tmp / "dataset-metadata.json").write_text(json.dumps({"title": "chessr practice", "id": SET, "licenses": [{"name": "CC0-1.0"}]}))
        exists = subprocess.run([KAGGLE, "datasets", "files", SET], capture_output=True, text=True).returncode == 0
        t0 = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
        kaggle(*(["datasets", "version", "-p", str(tmp), "-m", "update"] if exists else ["datasets", "create", "-p", str(tmp)]))
    for _ in range(120):                                              # a job started too early gets the version before
        r = subprocess.run([KAGGLE, "datasets", "files", SET], capture_output=True, text=True, encoding="utf-8", errors="replace").stdout
        if max(re.findall(r"20\d\d-\d\d-\d\d \d\d:\d\d:\d\d", r), default="") >= t0:
            print("the new version is ready", flush=True)
            return
        time.sleep(5)
    sys.exit("the new version did not appear within 10 minutes")


def exists(kernel):
    r = subprocess.run([KAGGLE, "kernels", "status", kernel], capture_output=True, text=True, encoding="utf-8", errors="replace")
    return "KernelWorkerStatus" in r.stdout + r.stderr


def run(plan):
    machine, limit, p = PLANS[plan]
    title = f"chessr practice {plan}"
    p = {**p, "from": [k for k in p.get("from", []) if exists(k)]}                                       # a round that was not played is not asked for
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        code = (ROOT / "kaggle/practice/practice_kernel.py").read_text(encoding="utf-8")
        assert code.count("PLAN = {}") == 1
        (tmp / "practice_kernel.py").write_text(code.replace("PLAN = {}", f"PLAN = {p!r}"), encoding="utf-8")
        (tmp / "kernel-metadata.json").write_text(json.dumps({
            "id": "yousifion/" + title.replace(" ", "-"), "title": title, "code_file": "practice_kernel.py", "language": "python",
            "kernel_type": "script", "is_private": "true", "enable_gpu": str(machine == "gpu").lower(), "enable_tpu": str(machine == "tpu").lower(),
            "enable_internet": "true", "dataset_sources": [SET, *p.get("sets", [])], "competition_sources": [], "kernel_sources": p.get("from", []), "model_sources": []}))
        return kaggle("kernels", "push", "-p", str(tmp), *{"gpu": ["--accelerator", "NvidiaTeslaT4"], "tpu": ["--accelerator", "TpuV5E8"], "cpu": []}[machine],
                      "--timeout", str(60 * limit))


if __name__ == "__main__":
    data() if sys.argv[1] == "data" else sys.exit(run(sys.argv[2]))
