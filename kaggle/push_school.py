"""Start the jobs of steps 8 and 9 on Kaggle (docs/IMAGINATION.md).

    python kaggle/push_school.py run <plan>            see PLANS; the job brings today's code along
    python kaggle/push_school.py early <plan>          handed in before the code is ready: it takes the branch kaggle-ready when it starts
    python kaggle/push_school.py ready                 the code of the last commit is what a waiting job shall take

Plans for a machine of our own ("own") are not handed in here: kaggle/links.py lists their input, kaggle/elsewhere.py runs them.
"""
import base64
import io
import json
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
KAGGLE = str(Path(sys.executable).with_name("kaggle.exe" if sys.platform == "win32" else "kaggle"))
ME, OLD = "yousifion/chessr-school-", "yousifion/chessr-practice"
VALUED = [f"{OLD}-{w}-{k}-5" for w in ("label", "more") for k in range(5)] + [f"{OLD}-tpu"]             # step 7's material and its networks
SHARDS = ["yousifion/chessr-shards-v0", "yousifion/chessr-shards-v1"]                                   # our own 99 million positions

WAITING = {"sets": [OLD], "from": [f"{OLD}-tpu", ME + "lesson"]}                                        # what the job "wins" was given that waits for the TPU since 28 December

MORE = {"sets": [OLD, *SHARDS], "from": VALUED + [ME + "lesson", ME + "wins"]}                          # everything there is: for the second night of step 9

KINDS, LONG = ("", "-four", "-glance", "-long", "-both"), ("-long", "-both")                            # the new ways of thinking, and those that look at twice as many boards

PLANS = {   # machine, hard limit in minutes, what it reads; its steps are in kaggle/school/job.py, so that they can still change while it waits
    "lesson": ("tpu", 535, {"sets": [OLD, *SHARDS], "from": VALUED}),
    "data": ("cpu", 40, {"sets": [OLD, SHARDS[1]]}),
    **{p: ("cpu", 75, {"sets": [OLD, *SHARDS], "from": VALUED}) for p in ("small", "small-again", "small-stuck")},
    **{f"trial-{name}": ("gpu", 250, {"sets": [OLD, *SHARDS], "from": VALUED}) for name in ("related", "plain", "muon")},
    "labels": ("cpu", 35, {"sets": [OLD], "from": VALUED}),
    **{f"teacher-{k}": ("cpu", 715, {"sets": [OLD], "from": [ME + "wins"]}) for k in range(5)},
    **{f"pupil-{name}": ("gpu", 190, {"sets": [OLD, *SHARDS], "from": VALUED + [ME + "lesson"] + [ME + f"teacher-{k}" for k in range(5)]}) for name in ("short", "long")},
    "pupils-mark": ("gpu", 35, {"sets": [OLD], "from": [ME + x for x in ("lesson", "pupil-short", "pupil-long", "eight", "eight-labels-0", "eight-labels-1", "finer-0", "finer-1")]}),
    "recall-rates": ("gpu", 48, {"sets": [OLD], "from": VALUED + [ME + "lesson", ME + "wins"]}), "recall": ("gpu", 245, {"sets": [OLD], "from": VALUED + [ME + "lesson", ME + "wins"]}), **{p: ("cpu", 120, {"sets": [OLD], "from": VALUED + [ME + "lesson", ME + "wins"]}) for p in ("recall-small", "recall-wide-small", "recall-wide-fast-small")},
    **{f"recall-mark{small}": (m, limit, {"sets": [OLD], "from": VALUED + [ME + "lesson", ME + "wins-cards", ME + f"recall{small}"]}) for small, m, limit in (("", "gpu", 160), ("-small", "cpu", 120))},
    "what-to-remember": ("cpu", 235, {"sets": [OLD], "from": VALUED + [ME + "lesson", ME + "wins"]}), "what-to-remember-fast": ("cpu", 235, {"sets": [OLD], "from": VALUED + [ME + "lesson", ME + "wins"]}),
    **{p: ("cpu", 60, {"sets": [OLD], "from": [ME + "lesson"]}) for p in ("tests-recall", "tests-recall-fast")},
    "probe": ("cpu", 90, {"sets": [OLD], "from": [ME + "lesson", ME + "eight"]}),
    "teacher-small": ("cpu", 110, {"sets": [OLD, *SHARDS], "from": VALUED + [ME + x for x in ("lesson", "wins", "eight-small", "finer-0", "finer-1")]}),
    "trial-mark": ("gpu", 160, {"sets": [OLD], "from": VALUED + [ME + "trial-related", ME + "trial-plain"]}),
    "mark": ("gpu", 160, {"sets": [OLD], "from": VALUED + [ME + "lesson"]}),
    "stockfish": ("gpu", 160, {"sets": [OLD], "from": [f"{OLD}-tpu", ME + "lesson", ME + "wins-cards"]}),
    "shapes": ("gpu", 110, {"sets": [OLD], "from": VALUED + [ME + "lesson"]}),
    "shapes-small": ("cpu", 60, {"sets": [OLD], "from": VALUED + [ME + "lesson"]}),
    "wins": ("tpu", 535, WAITING),
    **{p: ("cpu", 110, WAITING) for p in ("wide-small", "wide-small-again")},
    **{p: ("cpu", 110, {"sets": [OLD], "from": [f"{OLD}-tpu", ME + "lesson", ME + "wins", ME + "wins-cards"]}) for p in ("tests", "tests-dreams", "tests-pictures", "tests-uneven", "tests-eight", "tests-doubt")},
    **{p: (m, limit, {"sets": [OLD], "from": [f"{OLD}-tpu", ME + "lesson", ME + "wins"]}) for p, m, limit in (("where", "gpu", 28), ("where-small", "cpu", 65), ("kernels", "gpu", 24), ("kernels-small", "cpu", 65))},
    **{p: (m, limit, {"sets": [OLD], "from": [f"{OLD}-tpu", ME + "lesson", ME + "wide-more"]}) for p, m, limit in (("how-fast", "gpu", 44), ("how-fast-small", "cpu", 65))},
    "wide-more": ("tpu", 535, MORE),
    "wide-more-small": ("cpu", 110, MORE),
    "wide-third": ("tpu", 535, {**MORE, "from": [*MORE["from"], ME + "wide-more"]}),
    "wide-third-small": ("cpu", 110, MORE),
    "exam": ("cpu", 110, {"sets": [OLD], "from": [f"{OLD}-tpu", ME + "lesson", ME + "wins", ME + "wide-more"]}), "leela": ("cpu", 240, {"sets": [OLD], "from": []}),
    **{f"deepmind-{x}": ("cpu", 320, {"sets": [OLD], "from": []}) for x in ("136M", "270M")},
    **{f"exam-ruler-{k}": ("cpu", 100, {"sets": [OLD], "from": []}) for k in range(3)},
    "own-first": ("own", 60, {**MORE, "from": [*MORE["from"], ME + "wide-more"]}),
    "own-small": ("own", 70, {"sets": [OLD], "from": [f"{OLD}-tpu", ME + "lesson", ME + "wide-more"]}),
    "wide-mark": ("gpu", 240, {"sets": [OLD], "from": VALUED + [ME + "lesson", ME + "wins-cards", ME + "wins"]}),
    **{p: (m, limit, {"sets": [OLD], "from": VALUED + [ME + "lesson", ME + "wins"]}) for p, m, limit in (("deeper", "gpu", 270), ("deeper-small", "cpu", 110), ("thoughts", "gpu", 245), ("thoughts-small", "cpu", 90), ("drift", "cpu", 110))},
    **{f"lab-{k}": ("cpu", 80, {"sets": [OLD], "from": [ME + "thoughts"]}) for k in range(4)}, **{f"second-lab-{k}": ("cpu", 110, {"sets": [OLD], "from": [ME + "wider-narrow"]}) for k in range(4)},
    **{f"uneven-lab-{k}": ("cpu", 80, {"sets": [OLD], "from": [ME + "wider-narrow", *(ME + f"second-lab-{i}" for i in range(3))]}) for k in range(2)},
    "wide-wins": ("gpu", 538, {"sets": [OLD], "from": [f"{OLD}-tpu", ME + "lesson", ME + "wins-cards", ME + "wins"]}),
    "more-mark": ("gpu", 240, {"sets": [OLD], "from": VALUED + [ME + "lesson", ME + "wins-cards", ME + "wide-more"]}),                    # the same after the second night
    **{f"more-{what}{k}{small}": ("cpu" if small else "gpu", 120 if small else limit[k in LONG], {"sets": [OLD], "from": VALUED + [ME + "lesson", ME + "wins-cards", ME + ("wins" if small else "wide-more")]})
       for what, limit in (("mark", (160, 240)), ("match", (240, 515)), ("stockfish", (180, 335))) for k in ("-second", *KINDS[1:]) for small in ("", "-small")},      # by the rule that has won
    **{f"third-{what}{small}": ("cpu" if small else "gpu", 120 if small else limit, {"sets": [OLD], "from": VALUED + [ME + "lesson", ME + "wins-cards", ME + ("wins" if small else "wide-third")]})
       for what, limit in (("mark", 240), ("match", 515), ("match-0", 300), ("match-1", 300), ("stockfish", 335)) for small in ("", "-small") if not (small and what[-1].isdigit())},      # after the third night, by the long rule
    "more-wins": ("gpu", 538, {"sets": [OLD], "from": [f"{OLD}-tpu", ME + "lesson", ME + "wins-cards", ME + "wide-more"]}),
    **{f"second-wins{k}{small}": ("cpu" if small else "gpu", 190 if small else 538, {"sets": [OLD], "from": [f"{OLD}-tpu", ME + "lesson", ME + "wins-cards"]}) for k in KINDS for small in ("", "-small")},
    **{p: (m, limit, {"sets": [OLD], "from": VALUED + [ME + "lesson", ME + "wins-cards"]}) for p, m, limit in (("think-mark", "gpu", 160), ("think-match", "gpu", 240), ("think-stockfish", "gpu", 120), ("think-small", "cpu", 120),
                                                                                                                                ("second-mark", "gpu", 120), ("second-mark-four", "gpu", 120), ("second-mark-glance", "gpu", 120), ("second-mark-long", "gpu", 180), ("second-mark-both", "gpu", 210), ("second-both-small", "cpu", 110), ("second-small", "cpu", 110), ("second-long-small", "cpu", 110), 
                                                                                                                                *((f"second-{game}{k}{small}", "cpu" if small else "gpu", 120 if small else limit[k in LONG]) for game, limit in (("match", (240, 515)), ("planner", (240, 515)), ("stockfish", (180, 335)))
                                                                                                                                  for k in KINDS for small in ("", "-small")),
                                                                                                                                *((f"second-planner{k}-{part}", "gpu", 285 if k in LONG else 140) for k in KINDS for part in (0, 1)),
                                                                                                                                ("think-plain", "gpu", 240), ("think-plain-small", "cpu", 110), ("think-plain-0", "gpu", 140), ("think-plain-1", "gpu", 140))},
    **{p: ("cpu", 110, {"sets": [OLD], "from": [ME + "lesson", ME + "thoughts"]}) for p in ("mistakes", "mistakes-400", "mistakes-800")},
    **{p: ("cpu", 185, {"sets": [OLD], "from": [ME + "lesson", ME + "thoughts"]}) for p in ("finer-0", "finer-1")},
    **{p: (m, limit, {"sets": [OLD], "from": VALUED + [ME + "lesson"]}) for p, m, limit in (("proposals", "gpu", 50), ("proposals-small", "cpu", 100))}, "proposals-value": ("cpu", 185, {"sets": [OLD], "from": [ME + "proposals"]}),
    "proposals-mark": ("gpu", 120, {"sets": [OLD], "from": VALUED + [ME + "lesson", ME + "wins-cards", ME + "proposals"]}),
    "proposals-mark-small": ("cpu", 110, {"sets": [OLD], "from": VALUED + [ME + "lesson", ME + "wins-cards", ME + "proposals-small"]}),
    "proposals-match": ("gpu", 240, {"sets": [OLD], "from": VALUED + [ME + "lesson", ME + "wins-cards", ME + "proposals"]}),
    "proposals-match-small": ("cpu", 120, {"sets": [OLD], "from": VALUED + [ME + "lesson", ME + "wins-cards", ME + "proposals-small"]}),
    **{f"wider-cpu-{k}": ("cpu", 460, {"sets": [OLD], "from": [ME + "lesson", ME + "thoughts"]}) for k in range(5)},
    **{f"wider-{p}": ("gpu", limit, {"sets": [OLD], "from": [ME + "lesson", ME + "thoughts", ME + "wins"]}) for p, limit in (("narrow", 70), ("wide", 85))},
    "eight": ("gpu", 40, {"sets": [OLD], "from": [ME + "lesson", ME + "thoughts"]}), "eight-small": ("cpu", 60, {"sets": [OLD], "from": [ME + "lesson", ME + "thoughts"]}),
    **{f"eight-labels-{k}": ("cpu", 170, {"sets": [OLD], "from": [ME + "eight"]}) for k in range(2)},
    **{f"eight-why-{k}": ("cpu", 110, {"sets": [OLD], "from": [ME + x for x in ("lesson", "eight", "eight-labels-0", "eight-labels-1")]}) for k in range(2)},
    **{p: (m, limit, {"sets": [OLD], "from": [ME + x for x in ("lesson", "eight", "eight-why-0", "eight-why-1")]}) for p, m, limit in (("echoes", "gpu", 15), ("echoes-slow", "cpu", 120))},
    **{f"decisive-{k}": ("cpu", 120, {"sets": [OLD], "from": [ME + "lesson", ME + "eight"]}) for k in range(2)},
    **{f"longer-{k}": ("cpu", 710, {"sets": [OLD], "from": [ME + "lesson", ME + "eight"]}) for k in range(4)},
    **{f"wide-thinks-{k}": ("cpu", 710, {"sets": [OLD], "from": [ME + "wins", ME + "eight"]}) for k in range(4)},                     # "wins": the job that the first wide night ran in
    **{p: (m, limit, {"sets": [OLD], "from": [ME + net, ME + "eight"]}) for p, net, m, limit in (("wide-longer", "wins", "gpu", 65), ("wide-longer-small", "wins", "cpu", 90),
                                                                                                ("more-longer", "wide-more", "gpu", 65), ("more-longer-small", "wide-more", "cpu", 90),
                                                                                                ("third-longer", "wide-third", "gpu", 65), ("third-longer-small", "wide-third", "cpu", 90))},
    "glance": ("gpu", 50, {"sets": [OLD], "from": [ME + "lesson", ME + "eight"]}), **{f"glance-{k}": ("cpu", 600, {"sets": [OLD], "from": [ME + "lesson", ME + "eight"]}) for k in range(2)},
    **{f"longer-why-{k}": ("cpu", 310, {"sets": [OLD], "from": [ME + x for x in ("lesson", "eight", "eight-labels-0", "eight-labels-1", "longer-2", "longer-3")]}) for k in range(2)},          # two quarters are enough
    **{f"eight-lab-{k}": ("cpu", 80, {"sets": [OLD], "from": [ME + x for x in ("eight", "eight-labels-0", "eight-labels-1", "uneven-lab-0", "uneven-lab-1")]}) for k in range(4)},
    "wide-later-small": ("cpu", 240, {"sets": [OLD], "from": VALUED + [ME + "lesson", ME + "wins-cards", ME + "wide-small"]}),
    "wins-cards": ("gpu", 538, {"sets": [OLD], "from": [f"{OLD}-tpu", ME + "lesson"]}),
    "later-small": ("cpu", 200, {"sets": [OLD], "from": VALUED + [ME + "small"]}),
}


def packed() -> str:
    """The code as it is here now."""
    f = io.BytesIO()
    with tarfile.open(fileobj=f, mode="w:gz") as t:
        for d in ("chessr", "scripts", "configs", "tests", "kaggle/school", "kaggle/push_school.py"):
            t.add(ROOT / d, "code/" + d, filter=lambda x: None if "__pycache__" in x.name or "/play" in x.name else x)
    return base64.b85encode(f.getvalue()).decode()


def run(plan, early=False):
    machine, limit, p = PLANS[plan]
    if machine == "own":
        sys.exit("this plan is for a machine of our own: kaggle/links.py, kaggle/elsewhere.py")
    title = f"chessr school {plan}"
    text = (ROOT / "kaggle/school/school_kernel.py").read_text(encoding="utf-8")
    line = 'PLAN, PACKED, READY, WAIT = "", "",'
    assert text.count(line) == 1
    text = text.replace(line, f'PLAN, PACKED, READY, WAIT = {plan!r}, {"" if early else packed()!r},')
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        (tmp / "school_kernel.py").write_text(text, encoding="utf-8")
        (tmp / "kernel-metadata.json").write_text(json.dumps({
            "id": "yousifion/" + title.replace(" ", "-"), "title": title, "code_file": "school_kernel.py", "language": "python", "kernel_type": "script",
            "is_private": "true", "enable_gpu": str(machine == "gpu").lower(), "enable_tpu": str(machine == "tpu").lower(), "enable_internet": "true",
            "dataset_sources": p.get("sets", []), "competition_sources": [], "kernel_sources": p.get("from", []), "model_sources": []}))
        print(f"{plan}: {len(text) / 1e3:.0f} KB, {machine}, at most {limit} minutes", flush=True)
        r = subprocess.run([KAGGLE, "kernels", "push", "-p", str(tmp), *{"gpu": ["--accelerator", "NvidiaTeslaT4"], "tpu": ["--accelerator", "TpuV5E8"], "cpu": []}[machine],
                            "--timeout", str(60 * limit)], capture_output=True, text=True, encoding="utf-8", errors="replace")
    print((r.stdout + r.stderr).strip(), flush=True)
    return r.returncode


if __name__ == "__main__":
    what = sys.argv[1]
    if what == "ready":
        sys.exit(subprocess.run(["git", "push", "origin", "HEAD:refs/heads/kaggle-ready"], cwd=ROOT).returncode)
    sys.exit(run(sys.argv[2], early=what == "early"))
