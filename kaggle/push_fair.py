"""Upload what the fair dream needs, and start its jobs on Kaggle (docs/IMAGINATION.md, step 6).

    python kaggle/push_fair.py data                        # (new version of) the private dataset
    python kaggle/push_fair.py run rehearse|mark1|...      # see PLANS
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
SET = "yousifion/chessr-fair"
D = ROOT / "data"
EIGHT = {"XLA_FLAGS": "--xla_force_host_platform_device_count=8", "JAX_PLATFORMS": "cpu"}    # like the TPU machine's eight chips
TWO = {"XLA_FLAGS": "--xla_force_host_platform_device_count=2", "JAX_PLATFORMS": "cpu"}      # the rehearsal: two make-believe graphics cards


def step(script, *args, **more):
    return dict(script=script, args=list(args), **more)


MATCH = ["--name", "fair_vs_A", "--old", "none={data}/runs/plan_wins/A.npz", "--dream", "3,3", "--valuer", "{data}/judge_l4/judge/judge.npz", "--mark", 40, "--fixed"]
WINS = ["--config", "{root}/configs/fair_wins.json", "--run", "fair_wins", "--fixed"]
RULES = ["--rules", "{data}/runs/fair_rules/rules.npz"]
WINS2 = ["--config", "{root}/configs/fair_wins2.json", "--run", "fair_wins2", "--fixed", *RULES]
MATCH2 = ["--name", "fair2_vs_fair", "--old", "none={data}/runs/fair_wins/straight.npz", "--new", "none={data}/runs/fair_wins2/best.npz", "--dream", "3,3",
          "--same-dream", "--valuer", "{data}/judge_l4/judge/judge.npz", *RULES, "--fixed"]
WINS3 = ["--config", "{root}/configs/fair_wins3.json", "--run", "fair_wins3", "--fixed", *RULES, "--precision", "mixed_bfloat16"]
MATCH3 = ["--dream", "3,3", "--same-dream", "--valuer", "{data}/judge_l4/judge/judge.npz", *RULES, "--fixed", "--precision", "mixed_bfloat16"]
FIRST = ["--name", "tpu_first", "--old", "none={data}/runs/fair_wins/straight.npz", "--new", "none={data}/runs/fair_wins2/best.npz", *MATCH3]
LAST = ["--name", "fair3_vs_fair2", "--old", "none={data}/runs/fair_wins2/best.npz", "--new", "none={data}/runs/fair_wins3/best.npz", *MATCH3]
IF_AHEAD = {"skip_if": ("matches/tpu_first/verdict.json", "behind")}
LINES = ["--fens", "{lines}/train_fens.txt", "--tests", "{lines}"]                              # step 6b
PICTURES = ["--dream", "--rules", "{data}/runs/fair_rules/rules.npz", "--out", "{data}/runs/fair_pictures_new", "--mark", 7, 40, 1.505]
IF_RULES = {"if": ("runs/fair_pictures_new/report.json", ["--rules", "{data}/runs/fair_rules/rules.npz"])}      # only if mark 6b was passed
PLANS = {   # machine, hard limit in minutes, what it does
    "rehearse": ("cpu", 90, dict(env=TWO, steps=[
        step("test_fair.py", "--mark", 1, "--n", 64, "--batch", 32),
        step("train_fair.py", "--dream", 32, "--batch", 32, "--dreams", 256, "--first", 64, "--keep", 128, "--n-valid", 64, "--minutes", 30, must=True),
        step("test_fair.py", "--mark", 2, "--n", 64, "--batch", 32, "--new", "{data}/runs/fair/lesson.npz")])),
    "rehearse-games": ("cpu", 90, dict(env=TWO, steps=[
        step("train_fair.py", "--files", 1, "--dream", 16, "--batch", 16, "--dreams", 48, "--first", 16, "--keep", 32, "--n-valid", 16, "--eval-every", 0.05, must=True),
        # short games and small steps: a step with 512 positions needs 17 GB, which killed the first rehearsal
        step("train_plan_wins.py", "--config", "{root}/configs/fair_wins.json", "--run", "fair_wins", "--lessons", 40, "--batch", 4, "--max-plies", 16,
             "--max-hours", 0.01, "--fixed", "--workers", 2, "--group", 2, "--max-groups", 4, must=True),
        step("duel_planners.py", *MATCH, "--new", "none={data}/runs/fair_wins/A.npz", "--n-openings", 4, "--max-plies", 16, "--workers", 2, "--group", 2,
             "--max-groups", 4)])),
    "mark1": ("gpu", 45, dict(steps=[
        step("test_fair.py", "--mark", 1),
        step("test_fair.py", "--speed", 8),
        step("test_fair.py", "--speed", 8, "--batch", 64, env={"CUDA_VISIBLE_DEVICES": "0"})])),
    "pictures": ("cpu", 90, dict(steps=[step("check_pictures.py", "--dream", minutes=80)])),
    # the first try (kernel chessr-fair-lesson) crashed after 40 minutes; this one goes on from its weights at 20 minutes.
    # 47 dreams a second with the lessons, so about half of the 800,000 positions
    "lesson2": ("gpu", 230, {"from": ["yousifion/chessr-fair-lesson"], "steps": [
        step("train_fair.py", "--start", "{data}/runs/fair/slow.npz", "--precision", "mixed_float16", "--minutes", 150, "--reuse", 3, minutes=180, must=True),
        step("test_fair.py", "--mark", 2, "--new", "{data}/runs/fair/lesson.npz"),
        step("test_fair.py", "--mark", 2, "--new", "{data}/runs/fair/lesson.npz", "--precision", "mixed_float16", "--out", "{data}/runs/fair_half")]}),
    # step 6b, next to the lesson: a closer look at what is allowed on a pictured board, then the dreams of the 2,000 positions with it
    "rules": ("gpu", 80, {"sets": ["yousifion/chessr-imagine"], "steps": [
        step("train_rules.py", *LINES, "--precision", "mixed_float16", "--minutes", 40, "--workers", 4, minutes=60, must=True),
        step("check_pictures.py", *PICTURES)]}),
    # it missed mark 6b by 5 forbidden moves; the second round: every promotion gets a correction of its own, more pawns about to promote
    "rules2": ("gpu", 100, {"from": ["yousifion/chessr-fair-rules"], "sets": ["yousifion/chessr-imagine"], "steps": [
        step("train_rules.py", *LINES, "--start", "{data}/runs/fair_rules/rules.npz", "--pawns", 0.2, "--precision", "mixed_float16", "--minutes", 55,
             "--workers", 4, minutes=75, must=True),
        step("check_pictures.py", *PICTURES)]}),
    # after mark 2 was missed by a hair: the same players on eight times as many positions, and with step 6b's closer look
    "compare": ("gpu", 45, {"from": ["yousifion/chessr-fair-lesson2", "yousifion/chessr-fair-rules2"], "steps": [
        step("compare_players.py", "--new", "{data}/runs/fair/lesson.npz", "--rules", "{data}/runs/fair_rules/rules.npz", "--precision", "mixed_float16",
             minutes=40)]}),
    # mark 2 was missed by a hair, so this waits for the author's yes (docs/IMAGINATION.md). Two planners learn side by side: the one after
    # the lesson and planner A put straight on the fair dream; the one that is ahead plays the match
    "wins": ("gpu", 400, {"from": ["yousifion/chessr-fair-lesson2", "yousifion/chessr-fair-rules2"], "steps": [
        step("train_plan_wins.py", *WINS, "--precision", "mixed_float16", "--workers", 4, "--group", 32, "--max-groups", 4, **IF_RULES, until=4.8),
        step("duel_planners.py", *MATCH, "--new", "none={data}/runs/fair_wins/best.npz", "--n-openings", 500, "--precision", "mixed_float16", "--workers", 4,
             "--group", 32, "--max-groups", 4, **IF_RULES, minutes=80)]}),
    "rehearse-wins": ("cpu", 90, {"env": TWO, "from": ["yousifion/chessr-fair-lesson2", "yousifion/chessr-fair-rules2"], "steps": [
        step("train_plan_wins.py", *WINS, "--lessons", 80, "--batch", 4, "--max-plies", 16, "--max-hours", 0.01, "--workers", 2, "--group", 2, "--max-groups", 4,
             **IF_RULES, must=True),
        step("duel_planners.py", *MATCH, "--new", "none={data}/runs/fair_wins/best.npz", "--n-openings", 4, "--max-plies", 16, "--workers", 2, "--group", 2,
             "--max-groups", 4, **IF_RULES)]}),
    # the best player learns on, now that the cards share each step (docs/IMAGINATION.md, step 6); then it plays the one it started as
    "wins2": ("gpu", 170, {"from": ["yousifion/chessr-fair-wins"], "steps": [
        step("train_plan_wins.py", *WINS2, "--precision", "mixed_float16", "--workers", 4, "--group", 32, "--max-groups", 4, until=2.4)]}),
    "match2": ("gpu", 80, {"from": ["yousifion/chessr-fair-wins", "yousifion/chessr-fair-wins2"], "steps": [
        step("duel_planners.py", *MATCH2, "--n-openings", 500, "--precision", "mixed_float16", "--workers", 4, "--group", 32, "--max-groups", 4, minutes=70)]}),
    # the same match without GPU hours: a free CPU makes 0.5 moves a second, a tenth of the match takes it 7 hours (--part, scripts/join_match.py)
    **{f"match2-{k}-{n}": ("cpu", 700, {"from": ["yousifion/chessr-fair-wins", "yousifion/chessr-fair-wins2"], "steps": [
        step("duel_planners.py", *MATCH2[:-1], "--part", f"{k}/{n}", "--exact", "--workers", 4, "--group", 1, "--max-groups", 4, minutes=690)]})
       for n in (10, 20) for k in range(n)},
    # a quarter of it in the last 20 minutes of the week's GPU hours
    "match2-gpu": ("gpu", 20, {"from": ["yousifion/chessr-fair-wins", "yousifion/chessr-fair-wins2"], "steps": [
        step("duel_planners.py", *MATCH2, "--part", "15,16,17,18,19/20", "--precision", "mixed_float16", "--workers", 4, "--group", 8, "--max-groups", 4,
             minutes=17)]}),
    # the TPU machine: 13 times as many moves a second as the two graphics cards, but 14 minutes until the first one. The planner of wins2 against the
    # one it started as; if it is not behind, it learns on for hours, then plays the one it was.
    "tpu2": ("tpu", 530, {"needs": "TpuDevice", "from": ["yousifion/chessr-fair-wins", "yousifion/chessr-fair-wins2"], "steps": [
        step("duel_planners.py", *FIRST, "--n-openings", 500, "--workers", 48, "--group", 8, "--max-groups", 32, minutes=60),
        step("train_plan_wins.py", *WINS3, "--workers", 64, "--group", 8, "--max-groups", 64, "--keep-every", 20, **IF_AHEAD, until=7.6),
        step("duel_planners.py", *LAST, "--n-openings", 500, "--workers", 48, "--group", 8, "--max-groups", 32, **IF_AHEAD, minutes=60)]}),
    "rehearse-tpu2": ("cpu", 60, {"env": EIGHT, "from": ["yousifion/chessr-fair-wins", "yousifion/chessr-fair-wins2"], "steps": [
        step("duel_planners.py", *FIRST, "--n-openings", 4, "--max-plies", 4, "--workers", 2, "--group", 2, "--max-groups", 4),
        step("train_plan_wins.py", *WINS3, "--lessons", 30, "--batch", 8, "--max-plies", 8, "--workers", 2, "--group", 2, "--max-groups", 4, "--keep-every", 1,
             **IF_AHEAD, until=0.8),
        step("duel_planners.py", *LAST, "--n-openings", 4, "--max-plies", 4, "--workers", 2, "--group", 2, "--max-groups", 4, **IF_AHEAD)]}),
    "rehearse-wins2": ("cpu", 90, {"env": TWO, "from": ["yousifion/chessr-fair-wins"], "steps": [
        step("train_plan_wins.py", *WINS2, "--lessons", 60, "--batch", 4, "--max-plies", 16, "--max-hours", 0.01, "--workers", 2, "--group", 2, "--max-groups", 4,
             must=True),
        step("duel_planners.py", *MATCH2, "--n-openings", 4, "--max-plies", 16, "--workers", 2, "--group", 2, "--max-groups", 4)]}),
    # do the two cards' copies of a planner stay the same while it learns? (they did not until 2026-12-22)
    "copies": ("gpu", 30, {"from": ["yousifion/chessr-fair-rules2"], "steps": [
        step("check_copies.py", "--precision", "mixed_float16", "--rules", "{data}/runs/fair_rules/rules.npz", minutes=25)]}),
    # the same recipe with much more practice, in one go, when the TPU machine's queue (two days last time) lets it. Tight limits, so
    # that a step that hangs costs little
    "tpu": ("tpu", 530, {"needs": "TpuDevice", "sets": ["yousifion/chessr-imagine"], "steps": [
        step("test_fair.py", "--mark", 1, "--batch", 256, minutes=25),
        step("test_fair.py", "--speed", 8, "--batch", 512, "--precisions", "mixed_bfloat16", minutes=15),
        step("train_rules.py", *LINES, "--precision", "mixed_bfloat16", "--batch", 6144, "--lr", 1e-3, "--minutes", 25, "--workers", 100, minutes=45),
        step("check_pictures.py", *PICTURES, "--batch", 128, minutes=20),
        step("train_fair.py", "--precision", "mixed_bfloat16", "--dream", 512, "--minutes", 90, "--dreams", 1_600_000, "--reuse", 3, "--keep", 300_000,
             "--first", 20_000, "--eval-every", 10, **IF_RULES, minutes=125, after="runs/fair/mark1.json", must=True),
        step("test_fair.py", "--mark", 2, "--batch", 256, "--new", "{data}/runs/fair/lesson.npz", **IF_RULES, minutes=25),
        step("train_plan_wins.py", *WINS, "--precision", "mixed_bfloat16", "--workers", 48, "--group", 8, "--max-groups", 64, "--lessons", 60_000,
             "--batch", 64, **IF_RULES, after="runs/fair/mark2.json", until=7.0),
        step("duel_planners.py", *MATCH, "--new", "none={data}/runs/fair_wins/A.npz", "--n-openings", 500, "--precision", "mixed_bfloat16", "--workers", 48,
             "--group", 8, "--max-groups", 32, **IF_RULES, after="runs/fair/mark2.json", minutes=80)]}),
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
                t.add(ROOT / d, d, filter=lambda x: None if "__pycache__" in x.name or "/play" in x.name else x)
        for f in (D / "runs/rl_long/last.keras", D / "runs/plan_wins/A.npz", D / "judge_l4/judge/judge.npz", D / "rl/starts_tactics.epd", D / "eval/book_10ply.epd",
                  *(D / "eval/longer" / f for f in ("positions.json", "labels.json")), *sorted((D / "plan").glob("*.npz")),
                  *(D / "runs/imagine_gpu/winner" / f for f in ("config.json", "step.weights.h5", "read.weights.h5", "check.weights.h5"))):
            shutil.copy(f, tmp)                                       # every file at the top
        (tmp / "dataset-metadata.json").write_text(json.dumps({"title": "chessr fair", "id": SET, "licenses": [{"name": "CC0-1.0"}]}))
        exists = subprocess.run([KAGGLE, "datasets", "files", SET], capture_output=True, text=True).returncode == 0
        t0 = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
        kaggle(*(["datasets", "version", "-p", str(tmp), "-m", "update"] if exists else ["datasets", "create", "-p", str(tmp)]))
    for _ in range(60):                                               # a job started too early gets the version before
        r = subprocess.run([KAGGLE, "datasets", "files", SET], capture_output=True, text=True, encoding="utf-8", errors="replace").stdout
        if max(re.findall(r"20\d\d-\d\d-\d\d \d\d:\d\d:\d\d", r), default="") >= t0:
            print("the new version is ready", flush=True)
            return
        time.sleep(5)
    sys.exit("the new version did not appear within 5 minutes")


def run(plan):
    """A TPU job takes the old TPU notebook's place in the queue: Kaggle lets one TPU job wait at a time."""
    machine, limit, p = PLANS[plan]
    title = "chessr imagination" if machine == "tpu" else f"chessr fair {plan}"
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        code = (ROOT / "kaggle/fair/fair_kernel.py").read_text()
        assert code.count("PLAN = {}") == 1
        (tmp / "fair_kernel.py").write_text(code.replace("PLAN = {}", f"PLAN = {p!r}"))
        (tmp / "kernel-metadata.json").write_text(json.dumps({
            "id": "yousifion/" + title.replace(" ", "-"), "title": title, "code_file": "fair_kernel.py", "language": "python",
            "kernel_type": "script", "is_private": "true", "enable_gpu": str(machine == "gpu").lower(), "enable_tpu": str(machine == "tpu").lower(),
            "enable_internet": "true", "dataset_sources": [SET, *p.get("sets", [])], "competition_sources": [], "kernel_sources": p.get("from", []), "model_sources": []}))
        kaggle("kernels", "push", "-p", str(tmp), *{"gpu": ["--accelerator", "NvidiaTeslaT4"], "tpu": ["--accelerator", "TpuV5E8"], "cpu": []}[machine],
               "--timeout", str(60 * limit))


if __name__ == "__main__":
    data() if sys.argv[1] == "data" else run(sys.argv[2])
