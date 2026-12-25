"""Upload what step 7 needs, and start its jobs on Kaggle (docs/IMAGINATION.md, step 7).

    python kaggle/push_practice.py data                        (new version of) the private dataset
    python kaggle/push_practice.py run grow|label-0-5|...      see PLANS
    python kaggle/push_practice.py run <plan> small            the same in miniature, on a free processor (see in_small)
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
BEST = "runs/fair_wins3/best.npz"                             # the planner of today's best player: it goes on, and it is the one to beat
FILES = [BEST, "rl/starts_tactics.epd", "eval/book_10ply.epd", "runs/rl_long/last.keras", *(f"runs/imagine_gpu/winner/{f}" for f in ("config.json", "step.weights.h5", "read.weights.h5", "check.weights.h5")),
         "judge_l4/judge/judge.npz", "runs/fair_rules/rules.npz", "eval/longer/positions.json", "eval/longer/labels.json", "practice/roots.npz"]


def step(script, *args, **more):
    return dict(script=script, args=list(args), **more)


NAMED = 880640                                                 # so many roots got their moves in the graphics cards' ten minutes ("grow")
VALUED = [ME + f"{w}-{k}-5" for w in ("label", "more") for k in range(5)]                                 # their output is what the lessons learn from
HALF = {"gpu": "mixed_float16", "tpu": "mixed_bfloat16"}


def learn(machine, versions, minutes, practice="{made}", passes=3):
    return step("train_base.py", "--practice", practice, "--versions", versions, "--precision", HALF[machine], "--minutes", minutes, "--passes", passes,
                minutes=2 * minutes + 60, must=True)


def mark(machine, *more, practice="{made}"):
    return step("test_base.py", "--practice", practice, "--precision", HALF[machine], *more, minutes=150)


def play(machine, until, wins, match, run="practised_wins", minutes=75, **when):
    """Mark 3: the planner of today's best player gets the new network and learns from wins, then 1,000 games against that player. If it did
    not get to learn, it plays as it is. The run fair_wins4 is the same with today's network: the best player just learns on."""
    dream = ["--rules", "{data}/runs/fair_rules/rules.npz", "--fixed", "--precision", HALF[machine]]
    judge = ["--new-judge", "{data}/runs/practised/winner.npz"] if run == "practised_wins" else []
    return [step("train_plan_wins.py", "--config", f"{{root}}/configs/{run}.json", "--run", run, *dream, *wins, **when, until=until),
            step("duel_planners.py", "--name", f"{run.replace('_wins', '')}_vs_best", "--new", f"none={{data}}/runs/{run}/best.npz", "--old", "none={data}/" + BEST,
                 "--dream", "3,3", "--same-dream", "--valuer", "{data}/judge_l4/judge/judge.npz", *judge, *dream, *match, **when, minutes=minutes)]


BOTH = "{made},{data}/practice"                               # what was valued before, and what this job values itself
MARK, MISS = {"after": "runs/practised/mark.json"}, {"unless": "runs/practised/mark.json"}
CARDS = ["--workers", 4, "--group", 32, "--max-groups", 4]
CHIPS = [["--group", 8, "--max-groups", 64, "--workers", 64, "--lessons", 100000, "--batch", 64, "--keep-every", 20], ["--group", 8, "--max-groups", 32, "--workers", 48]]
SAY = {"JAX_LOG_COMPILES": "1", "JAX_EXPLAIN_CACHE_MISSES": "1"}      # how long the TPU compiles (16 to 27 minutes for a dream), and whether it finds a program again


PLANS = {   # machine, hard limit in minutes, what it does
    # the last ten minutes of the week's GPU hours: the dream names the moves it likes in as many positions as it can
    "grow": ("gpu", 10, {"needs": "Cuda", "stockfish": False, "steps": [
        step("make_practice.py", "grow", "--minutes", 6.8, "--precision", "mixed_float16", "--batch", 4096, minutes=8.2)]}),
    # the free Lightning machine names the moves of the others; a free processor here takes the last six files, so that both are ready sooner
    "grow-last": ("cpu", 300, {"stockfish": False, "steps": [
        step("make_practice.py", "grow", "--first", 70 * 20480, "--minutes", 270, minutes=290)]}),
    # Stockfish values their boards, on five free processors at once; then the same for the roots whose moves the free Lightning machine named
    **{f"label-{k}-5": ("cpu", 720, {"from": [ME + "grow"], "steps": [
        step("make_practice.py", "label", "--grown", "{made}", "--roots", NAMED, "--part", f"{k}/5", "--minutes", 690, minutes=712)]}) for k in range(5)},
    **{f"more-{k}-5": ("cpu", 720, {"steps": [
        step("make_practice.py", "label", "--grown", "{data}/practice/grown", "--first", NAMED, "--part", f"{k}/5", "--minutes", 690, minutes=712)]}) for k in range(5)},
    # both lessons and the marks: on the graphics cards one job for each version (both at once), then the marks, then planner and match. On the TPU
    # machine, whose queue takes a day, one job for all; with its 224 processors it also values, in half an hour, what is not valued yet. If the
    # new network misses mark 1, the hours that are left go to the best player, which learns on from wins as it is. (Three passes should take the
    # cards 4.5 hours, with the jump 5.6. The clock must not end a lesson: then one version would have learned for longer than the other)
    "learn-plain": ("gpu", 540, {"needs": "Cuda", "stockfish": False, "from": VALUED, "steps": [learn("gpu", "plain=0", 460)]}),
    "learn-jump": ("gpu", 540, {"needs": "Cuda", "stockfish": False, "from": VALUED, "steps": [learn("gpu", "jump=1", 460)]}),
    "mark": ("gpu", 150, {"needs": "Cuda", "from": VALUED + [ME + "learn-plain", ME + "learn-jump"], "steps": [mark("gpu", "--weights", "{made}")]}),
    "wins": ("gpu", 400, {"needs": "Cuda", "from": [ME + "mark"], "steps": play("gpu", 5.2, CARDS, CARDS, **MARK)}),
    "tpu": ("tpu", 530, {"needs": "TpuDevice", "env": SAY, "from": [ME + "grow", *VALUED], "steps": [
        step("make_practice.py", "label", "--grown", "{made}", "--known", "{made}", "--minutes", 50, minutes=60),
        learn("tpu", "jump=1,plain=0", 65, BOTH, passes=5), mark("tpu", "--batch", 256, practice=BOTH),
        *play("tpu", 7.9, *CHIPS, minutes=45, **MARK), *play("tpu", 7.9, *CHIPS, run="fair_wins4", minutes=45, **MISS)]}),
    # before step 8, nothing is trained: which shape of dream gets the most out of the new network?
    "shapes": ("gpu", 150, {"needs": "Cuda", "from": VALUED + [ME + "tpu"], "steps": [
        step("test_shapes.py", "--practice", "{made}", "--precision", HALF["gpu"], minutes=140)]}),
}
TINY = ["--workers", 2, "--group", 2, "--max-groups", 4, "--max-plies", 8]
SMALL = {"make_practice.py": ["--minutes", 2], "train_base.py": ["--minutes", 4, "--batch", 16, "--checks", 2, "--n-valid", 64],
         "test_base.py": ["--n", 16, "--n-held-out", 32, "--batch", 16], "test_shapes.py": ["--n", 16, "--n-held-out", 32, "--batch", 16],
         "train_plan_wins.py": [*TINY, "--lessons", 30, "--batch", 8, "--keep-every", 1],
         "duel_planners.py": [*TINY, "--n-openings", 4]}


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


def in_small(plan):
    """A plan as it is, with everything handed over as in earnest, but so little to do that a free processor gets through it. It pretends to have the
    two cards or eight chips. The marks say nothing here, so nothing waits for them."""
    machine, _, p = PLANS[plan]
    devices, until = {"gpu": (2, 1.0), "tpu": (8, 2.2), "cpu": (1, 1.0)}[machine]
    steps = [{k: v for k, v in s.items() if k != "after"} for s in p["steps"] if "unless" not in s]
    steps = [{**s, "args": [*s["args"], *SMALL[s["script"]], "--precision", "mixed_bfloat16"], **({"until": until} if "until" in s else {})} for s in steps]
    return "cpu", 240, {**p, "needs": None, "env": {"JAX_PLATFORMS": "cpu", "XLA_FLAGS": f"--xla_force_host_platform_device_count={devices}"}, "steps": steps,
                        "from": [k + "-small" if exists(k + "-small") else k for k in p.get("from", [])]}


def run(plan, small=False):
    machine, limit, p = in_small(plan) if small else PLANS[plan]
    title = f"chessr practice {plan}" + " small" * small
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
    data() if sys.argv[1] == "data" else sys.exit(run(sys.argv[2], "small" in sys.argv[3:]))
