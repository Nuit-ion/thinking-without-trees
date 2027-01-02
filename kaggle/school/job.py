"""Steps 8 and 9 on Kaggle (docs/IMAGINATION.md): sets the machine up and runs one of the PLANS. Started by kaggle/school/school_kernel.py, from the code it found.

Input: yousifion/chessr-practice (networks and test positions; places.json says where each file belongs), our own positions, and what step 7's jobs made.
Output: /kaggle/working/data/runs/, data/practice8/ (new boards with Stockfish's values), data/matches/
"""
import glob
import json
import os
import shutil
import subprocess
import sys
import time

STEP = 9                                                                   # the TPU job in the queue waits for this line
T0 = float(os.environ.setdefault("SCHOOL_T0", str(time.time())))
root, data, given = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "/kaggle/working/data", "/kaggle/input"
CORES = os.cpu_count() or 1


def say(*a):
    print(time.strftime("[%H:%M:%S]"), f"{(time.time() - T0) / 60:.1f} min:", *a, flush=True)


def learn(*args, minutes, **more):
    return dict(script="school.py", args=["learn", "--practice", given, "--shards", given, "--folder", f"{data}/practice8", *map(str, args)], minutes=minutes, **more)


def step(script, *args, minutes, **more):
    return dict(script=script, args=list(map(str, args)), minutes=minutes, **more)


NEW, BEST = f"{data}/runs/school/school.npz", f"{data}/runs/practised/winner.npz"            # the network of step 8, and the one of today's best player
PLANNER = f"{data}/runs/practised_wins/best.npz"
DREAM = ["--rules", f"{data}/runs/fair_rules/rules.npz", "--fixed"]


WIDE = f"{data}/runs/wide/school.npz"                                                       # the network of step 9


def play(precision, until, wins, match, games=60, name="school", new=NEW, best=BEST, planner=PLANNER):
    """Mark 2: today's planner gets the new network and learns from wins, then 1,000 games against today's best player."""
    return [step("train_plan_wins.py", "--config", f"{root}/configs/{name}_wins.json", "--run", f"{name}_wins", *DREAM, "--precision", precision, *wins, minutes=until + 15, hours_until=until / 60),
            step("duel_planners.py", "--name", f"{name}_vs_best", "--new", f"none={data}/runs/{name}_wins/best.npz", "--old", f"none={planner}", "--dream", "3,3", "--same-dream",
                 "--valuer", best, "--old-leads", "--new-judge", new, *DREAM, "--precision", precision, *match, minutes=until + games)]


SHAPES = ["--run", "school_shapes", "--network", NEW, "--second", "none", "--practice", given]
CARDS = ["--workers", 4, "--group", 32, "--max-groups", 4]
TINY = ["--workers", 2, "--group", 2, "--max-groups", 4, "--max-plies", 8]


def games(cards, tiny=()):
    """For scripts/duel_planners.py: as many positions at once as `cards` says, but all of them in step, so that every batch is one side's, and full (docs/IMAGINATION.md, "What the cards do with their time")."""
    return ["--workers", 4, "--group", cards[3] * cards[5] // 4, "--lockstep"] if not tiny else [*tiny, "--lockstep"]


FEW = ["--readers", 3, "--n-shards", 12, "--largest", 130, "--n-files", 24, "--gigabytes", 1.3, "--room", 3_000_000, "--ahead", 1.2e7, "--part", 400_000, "--root-share", 0, "--look", 512, "--checks", 8]
EIGHT, FOUR = ({"env": {"JAX_PLATFORMS": "cpu", "XLA_FLAGS": f"--xla_force_host_platform_device_count={n}"}} for n in (8, 4))
LITTLE = ["--precision", "mixed_bfloat16", "--until", 45, "--workers", 2, "--shape", "1,1,2", "--readers", 2, "--n-shards", 3, "--largest", 70, "--n-files", 2, "--room", 600_000, "--room-new", 5000,
          "--part", 100_000, "--root-share", 0.002, "--look", 16, "--n-valid", 64, "--checks", 3, "--name", 256, "--shard", 64, "--say-every", 1, "--warmup", 5]
# step 9: a network twice as wide, grown from step 8's. It is taught with what the job that was already waiting for the TPU had been given: DeepMind's files, the new boards
# of step 8's lesson, those of step 7's TPU job, and what it finds tempting itself. Our own positions are not among it
GROW = ["--run", "wide", "--wide", "--start", NEW, "--earlier", given, "--often", 1]
SMALLER = [*GROW, "--steps", 16, "--at-once", 2, *LITTLE, "--until", 70, "--shape", "1,0,2", "--n-earlier", 6, "--name", 128, "--n-files", 1]
# its second night: from where the first one ended, with everything there is. Of the new boards of step 8's lesson the first night had shown half, in an order drawn by lot:
# those come first now. If the TPU is free before Saturday 2 January, 00:00 UTC, when the week's hours are new, the last week's 2.8 may be all there is, and nobody could
# tell us whether Kaggle takes the machine away then. What a job has written by then it does hand over (tried out); so a first round ends in time
MORE = f"{data}/runs/wide_more/school.npz"


def made_by(job):
    """Where the new boards are that another job's lesson made."""
    return (glob.glob(f"{given}/**/{job}/data/practice8", recursive=True) or [f"{given}/nothing"])[0]


AGAIN = ["--run", "wide_more", "--wide", "--start", WIDE, "--earlier", f"{made_by('chessr-school-lesson')}:back,{made_by('chessr-school-wins')}", "--often", 1]
SATURDAY, HOURS_LEFT = 1798848000, 2.7
# its third night: nothing more is fetched from DeepMind's files. The network names the moves that tempt it in our own positions, and there is more practice instead of single moves
THIRD = ["--run", "wide_third", "--wide", "--earlier", ",".join(map(made_by, ("chessr-school-wide-more", "chessr-school-wins", "chessr-school-lesson"))), "--often", 4, "--gigabytes", 0, "--own-roots", 1, "--pool", 4, "--glance", 2]


def taught_by(teacher):
    """The folders with this teacher's answers, of all the machines on which Stockfish has looked again."""
    return ",".join(sorted(glob.glob(f"{given}/**/data/teachers/{teacher}", recursive=True))) or f"{given}/nothing"


PUPIL = ["--gigabytes", 0, "--only-earlier", "--workers", 0, "--shape", "28,18,96", "--lr", 1e-4, "--warmup", 300, "--readers", 4, "--n-shards", 24, "--room", 3_000_000, "--room-old", 3_000_000, "--look", 512, "--checks", 8]
PUPILS = [f"short={data}/runs/pupil_short/last.npz", f"long={data}/runs/pupil_long/last.npz", "--start", NEW, "--record", f"{data}/runs/eight_narrow", "--labels", f"{data}/runs/eight_labels", "--finer", f"{data}/runs/finer"]
LATER = {"name": "wide", "new": WIDE, "best": NEW, "planner": f"{data}/runs/school_wins/best.npz"}
AFTER = ["--new", f"wide={WIDE}", "--today", NEW, "--planner", LATER["planner"], "--run", "wide_mark", "--practice", given]
SECOND = ["--new", f"wide_more={MORE}", "--today", NEW, "--planner", LATER["planner"], "--run", "more_mark", "--practice", given, "--think", f"{root}/configs/think.json"]          # with today's dream, and with one that thinks on
SECOND_THOUGHTS = ["--think", f"{root}/configs/second.json", "--today-thinks", f"{root}/configs/think.json", "--least", 0, "--today", NEW, "--planner", LATER["planner"], "--run", "second_mark", "--practice", given, "--plain"]
LONGER = [x.replace("second.json", "second_many.json").replace("second_mark", "second_mark_long") if isinstance(x, str) else x for x in SECOND_THOUGHTS]
BOTH = [x.replace("second_many.json", "second_both.json").replace("second_mark_long", "second_mark_both") if isinstance(x, str) else x for x in LONGER]
# a short judge that remembers the boards before learns from step 8's network (chessr/recall.py), on the new boards of the first wide night, which that network has never learned from
RECALL = ["--judge", NEW, "--practice", given, "--earlier", made_by("chessr-school-wins")]
# three sizes of step, and a judge that never sees the board, side by side for half an hour; then three hours with the best size. The lesson may be handed in while the trial still waits for its place
# (push_school.py early): what the trial has found it then takes from the code that it fetches when it starts (TRIED), and if that is not there yet it makes the trial itself
RATES = step("learn_recall.py", *RECALL, "--run", "recall_rates", "--n-earlier", 40, "--precision", "mixed_float16", "--kinds", "both,both*2.5,both*6,blind*2.5", "--n-valid", 4096, "--checks", 4, "--lines", 0, "--until", 38,
             minutes=45)
TRIED = f"{root}/configs/recall_rates.json"
LATER_BY = 0 if os.path.exists(TRIED) else 40
TWO = {"env": {"JAX_PLATFORMS": "cpu", "XLA_FLAGS": "--xla_force_host_platform_device_count=2"}}
# then it plays: today's best player with it, as many boards as today, and with two rules that think longer. The one that takes as long as today's player is the one that counts
REMEMBERS = ["--today-thinks", f"{root}/configs/second_many.json", "--recall-thinks", ",".join(f"{root}/configs/{n}.json" for n in ("remember", "remember_long", "remember_longer")), "--least", 0, "--today", NEW,
             "--planner", LATER["planner"], "--run", "recall_mark", "--practice", given, "--plain"]
PROPOSED = "optimist"                                                                           # the copy that proposes best (scripts/try_proposals.py read)
PROPOSALS = f"{data}/runs/school_{PROPOSED}/school.npz"                                         # step 8's network with it


def proposals_mark(*args, minutes):
    """The network with the copy put in against the one of today, both thinking on by today's rule."""
    return [step("with_proposals.py", "--judge", NEW, "--copies", f"{data}/runs/proposals/copies.npz", "--kind", PROPOSED, "--out", PROPOSALS, minutes=10),
            step("test_school.py", "--new", f"{PROPOSED}={PROPOSALS}", "--today-thinks", f"{root}/configs/think.json", "--least", 0.05, "--today", NEW, "--planner", LATER["planner"], "--run", "proposals_mark",
                 "--practice", given, "--plain", *args, minutes=minutes)]


PLANS = {
    "wide": {"needs": "TpuDevice", "steps": [learn(*GROW, "--precision", "mixed_bfloat16", "--until", 516, "--gigabytes", 49, "--workers", max(CORES - 64, 1), "--shape", "26,0,226",
                                                   "--lr", 2e-4, "--warmup", 3000, minutes=528, again=True)]},
    "wide-more": {"needs": "TpuDevice", "steps": [learn(*AGAIN, "--precision", "mixed_bfloat16", "--until", "516" if SATURDAY - T0 < 3600 * HOURS_LEFT else "150,516", "--gigabytes", 8,
                                                        "--root-share", 1, "--room-old", 46_000_000, "--workers", max(CORES - 64, 1), "--shape", "24,24,104", "--portions", "8,4,1",
                                                        "--pool", 4, "--glance", 3, "--often", 4, "--film", "--lr", 1.5e-4, "--warmup", 2000, "--averages", "0.1,0.05", minutes=528, again=True)]},
    "wide-more-small": {**FOUR, "steps": [learn(*AGAIN, "--steps", 16, "--at-once", 2, *LITTLE, "--until", "45,80", "--shortest", 1, "--n-earlier", 3, "--name", 128, "--n-files", 1,
                                                 "--name-every", 5, "--shape", "2,2,4", "--portions", "2,1", "--calls", 3, "--pool", 4, "--glance", 3, "--often", 4, "--film", "--averages", "0.1,0.05", minutes=95, again=True)]},
    # the steps as large as they were when the second night's average fell fastest (scripts/step_size.py: 6.7e-5 with a quarter of the boards a step, so twice that), level until four fifths of the night are over
    "wide-third": {"needs": "TpuDevice", "steps": [learn(*THIRD, "--start", MORE, "--precision", "mixed_bfloat16", "--until", 516, "--room-old", 64_000_000, "--workers", max(CORES - 64, 1), "--shape", "32,24,16",
                                                         "--film", "--lr", 1.3e-4, "--hold", 0.8, "--warmup", 2000, "--averages", "0.1,0.05", minutes=528, again=True)]},
    "wide-third-small": {**FOUR, "steps": [learn(*THIRD, *LITTLE, "--start", WIDE, "--steps", 16, "--at-once", 2, "--until", 80, "--n-earlier", 3, "--name", 128, "--name-every", 5, "--shape", "2,2,2", "--portions", "2,1",
                                                  "--calls", 3, "--own-roots", 0.02, "--averages", "0.1,0.05", "--hold", 0.5, minutes=95, again=True)]},                       # level steps at first, in case the second night asks for them
    # a machine of our own with one large card (kaggle/elsewhere.py): first of all, in how many portions does the card take the step of a wide night fastest, and what does it do meanwhile? Nothing is kept of what is learned
    "own-first": {"needs": "RocmDevice", "steps": [learn(*THIRD, "--run", "own_first", "--start", MORE, "--precision", "mixed_bfloat16", "--until", 40, "--n-shards", 16, "--n-earlier", 60, "--room-old", 16_000_000, "--readers", 12, "--workers", 0,
                                                         "--shape", "256,192,128", "--portions", "8,4,2,1", "--calls", 8, "--film", "--lr", 1e-5, "--warmup", 200, "--checks", 1, "--n-valid", 2048, minutes=50)]},
    "own-small": {"env": {"JAX_PLATFORMS": "cpu"}, "steps": [learn(*THIRD, *LITTLE, "--run", "own_small", "--start", MORE, "--steps", 8, "--at-once", 2, "--until", 50, "--n-earlier", 2, "--workers", 0, "--shape", "2,2,2", "--portions", "2,1", "--calls", 2,
                                                                    minutes=60)]},
    # who sees better at one look (docs/IMAGINATION.md)? Our own networks and Stockfish with one node and with a thousand; and Leela's, which are fetched only with the author's yes
    "exam": {"env": {"JAX_PLATFORMS": "cpu"}, "steps": [*(step("exam.py", "take", "--engine", "STOCKFISH", "--name", f"stockfish_{n}", "--nodes", n, "--processes", CORES, "--option", "Threads=1", "--option", "Hash=16", minutes=15) for n in (1, 1000)),
                                                        step("exam.py", "ours", "--new", f"step8={NEW},wide={WIDE},wide_more={MORE}", minutes=100)]},
    "leela": {"steps": [step("leela.py", "--until", 200, minutes=220)]},
    **{f"deepmind-{x}": {"steps": [step("deepmind.py", "--only", x, "--until", 280, minutes=300)]} for x in ("136M", "270M")},                                        # DeepMind's larger networks, fetched there, only with the author's yes
    **{f"exam-ruler-{k}": {"steps": [step("exam.py", "label", "--nodes", 1_000_000, "--share", f"{k}/3", "--minutes", 80, minutes=90)]} for k in range(3)},         # the values to measure by, finer: Stockfish looks 17 times as long
    "tests-doubt": {"env": {"JAX_PLATFORMS": "cpu"}, "steps": [step("run_tests.py", "tests/test_schoollearn.py", "tests/test_schooldata.py", "-k", "doubt or put_together or portions or grades", minutes=60)]},
    "wide-small": {**EIGHT, "steps": [learn(*SMALLER, "--name-every", 5, minutes=90, again=True)]},
    "wide-small-again": {**EIGHT, "steps": [learn(*SMALLER, "--name-every", 5, "--crash-at", 8, minutes=100, again=True)]},                                # with a crash on purpose
    # after it: mark 1, then the planner's lesson and mark 2; and both in miniature, with the network of the small lesson
    "wide-mark": {"needs": "Cuda", "steps": [step("test_school.py", *AFTER, "--precision", "mixed_float16", minutes=230)]},
    # the same after the second night
    "more-mark": {"needs": "Cuda", "steps": [step("test_school.py", *SECOND, "--precision", "mixed_float16", minutes=230)]},
    "more-wins": {"needs": "Cuda", "steps": play("mixed_float16", 360, CARDS, CARDS, games=170, **{**LATER, "name": "more", "new": MORE})},
    # would it pay to think further ahead where it matters? With the wide network, then with step 8's
    "deeper": {"needs": "Cuda", "steps": [step("test_deeper.py", "--judge", judge, "--practice", given, "--run", f"deeper_{name}", "--precision", "mixed_float16", "--until", u, minutes=m)
                                          for name, judge, u, m in (("wide", WIDE, 100, 150), ("narrow", NEW, 70, 260))]},
    "deeper-small": {"env": {"JAX_PLATFORMS": "cpu"}, "steps": [step("test_deeper.py", "--judge", judge, "--practice", given, "--run", f"deeper_{name}", "--n", n, "--boards", 50, "--batch", 64, "--block", 3,
                                                                     "--workers", 2, minutes=100) for name, judge, n in (("narrow", NEW, 24), ("wide", WIDE, 8))]},
    # dreams that go on almost everywhere, to try rules on: positions the measurement above has not used
    "thoughts": {"needs": "Cuda", "steps": [step("record_thoughts.py", "--judge", judge, "--practice", given, "--run", f"thoughts_{name}", "--precision", "mixed_float16", "--until", 90, minutes=m)
                                            for name, judge, m in (("narrow", NEW, 115), ("wide", WIDE, 230))]},
    # does the judge read a picture as well as a real board, the further the dream goes?
    "drift": {"env": {"JAX_PLATFORMS": "cpu"}, "steps": [step("check_drift.py", "--judges", f"narrow={NEW},wide={WIDE}", "--practice", given, minutes=100)]},
    # rules for thinking on, tried on the recording: several searches at once, each from another start, and the same with the best one on the openings kept back
    **{f"lab-{k}": {"steps": [step("try_thinking.py", ",".join(f"{data}/runs/thoughts_{n}" for n in ("narrow", "wide")), "--workers", 4, "--search", 50, "--seed", k, "--out", f"{data}/runs/lab_{k}/found.json", minutes=75)]}
       for k in range(4)},
    "thoughts-small": {"env": {"JAX_PLATFORMS": "cpu"}, "steps": [step("record_thoughts.py", "--judge", judge, "--practice", given, "--run", f"thoughts_{name}", "--n", n, "--batch", 32, "--block", 4,
                                                                       "--workers", 2, minutes=60) for name, judge, n in (("narrow", NEW, 8), ("wide", WIDE, 4))]},
    # the same with six moves of every board, and dreams that come back to a board for the next three: the same positions, on free processors (step 8's network, the openings to try rules on) or on the cards
    **{f"wider-cpu-{k}": {"env": {"JAX_PLATFORMS": "cpu"}, "steps": [step("record_wider.py", "--judge", NEW, "--positions", f"{data}/runs/thoughts_narrow/positions.npz", "--only", "try", "--share", f"{k}/5", "--run", f"wider_{k}",
                                                                          "--workers", 1, "--batch", 64, "--block", 16, "--until", 420, minutes=450)]} for k in range(5)},
    **{f"wider-{name}": {"needs": "Cuda", "steps": [step("record_wider.py", "--judge", judge, "--positions", f"{data}/runs/thoughts_narrow/positions.npz", "--run", f"wider_{name}", "--precision", "mixed_float16",
                                                         "--until", u, minutes=u + 20)]} for name, judge, u in (("narrow", NEW, 45), ("wide", WIDE, 60))},
    # does the player carry over what it finds out in one line of a dream to the others? Its dreams once more, this time with the moves: first where it made real mistakes, then anywhere
    **{f"echoes{small}": {**where, "steps": [step("echoes.py", "think", "--record", f"{data}/runs/eight_narrow", "--judge", NEW, "--think", f"{root}/configs/second.json", "--mistakes", f"{data}/runs/eight_why_0,{data}/runs/eight_why_1",
                                                  "--also", 20000, "--run", "echoes", *more, minutes=minutes)]} for small, where, more, minutes in (
        ("", {"needs": "Cuda"}, ["--precision", "mixed_float16", "--processes", 4, "--batch", 256, "--block", 48, "--until", 4.3], 12),
        ("-slow", {"env": {"JAX_PLATFORMS": "cpu"}}, ["--until", 100], 110))},
    # eight candidates instead of four, with rules that stop where a thought is not worth it; then, on a free processor, Stockfish says what all eight are worth, with 100,000 nodes each
    "eight": {"needs": "Cuda", "steps": [step("record_wider.py", "--judge", NEW, "--positions", f"{data}/runs/thoughts_narrow/positions.npz", "--candidates", 8, "--run", "eight_narrow",
                                              "--precision", "mixed_float16", "--block", 512, "--until", 22, minutes=34)]},
    **{f"eight-labels-{k}": {"steps": [step("label_candidates.py", f"{data}/runs/eight_narrow", "--run", "eight_labels", "--share", f"{k}/2", "--until", 150, minutes=165)]} for k in range(2)},
    # rules for eight candidates and for four, looked for on the same dreams, with the same boards, starting from the same rules; two searches each
    **{f"eight-lab-{k}": {"steps": [step("try_wider.py", f"{data}/runs/eight_narrow", "--labels", f"{data}/runs/eight_labels", "--candidates", (8, 4)[k % 2], "--workers", 4, "--search", 50, "--seed", 20 + k // 2,
                                         "--rounds", 12, "--boards", 150, "--today", f"{root}/configs/second_four.json", "--start", ",".join(f"{data}/runs/uneven_lab_{i}/found.json" for i in range(2)),
                                         "--out", f"{data}/runs/eight_lab_{k}/found.json", minutes=70)]} for k in range(4)},
    # with the rule that came out of it: why does the player still go wrong? Two parts, other positions in each
    **{f"eight-why-{k}": {"env": {"JAX_PLATFORMS": "cpu"}, "steps": [step("check_mistakes.py", "--record", f"{data}/runs/eight_narrow", "--labels", f"{data}/runs/eight_labels", "--judge", NEW, "--think", f"{root}/configs/second.json",
                                                                          "--n", 300, "--skip", 300 * k, "--run", f"eight_why_{k}", minutes=100)]} for k in range(2)},
    # is the network worse on the boards that decide its dreams than on those it practises on?
    **{f"decisive-{k}": {"env": {"JAX_PLATFORMS": "cpu"}, "steps": [step("check_decisive.py", "--record", f"{data}/runs/eight_narrow", "--judge", NEW, "--think", f"{root}/configs/second.json",
                                                                         "--n", 800, "--skip", 800 * k, minutes=110)]} for k in range(2)},
    # two networks that think, each for itself, and then confer: the wide one thinks about the same positions and moves as step 8's in the plans below
    **{f"wide-thinks-{k}": {"env": {"JAX_PLATFORMS": "cpu"}, "steps": [step("think_longer.py", "think", "--record", f"{data}/runs/eight_narrow", "--judge", WIDE, "--think", f"{root}/configs/second.json", "--same-moves",
                                                                            "--run", "wide_thinks", "--price", 1, "--rounds", 12, "--share", f"{k}/4", "--block", 32, "--batch", 64, "--until", 680, minutes=695)]} for k in range(4)},
    # two minds cost as much as one that thinks twice as long: the wide one alone, as long as step 8's network in the plans below, on the cards; and the same with the network after the second wide night
    **{f"{name}-longer{small}": {**where, "steps": [step("think_longer.py", "think", "--record", f"{data}/runs/eight_narrow", "--judge", judge, "--think", f"{root}/configs/second.json", "--same-moves", "--run", f"{name}_longer",
                                                         *more, minutes=minutes)]} for name, judge in (("wide", WIDE), ("more", MORE), ("third", f"{data}/runs/wide_third/school.npz")) for small, where, more, minutes in (
        ("", {"needs": "Cuda"}, ["--price", 0.02, "--processes", 4, "--precision", "mixed_float16", "--batch", 256, "--until", 50], 60),
        ("-small", {"env": {"JAX_PLATFORMS": "cpu"}}, ["--price", 0.1, "--processes", 2, "--n", 12, "--block", 6, "--rounds", 20], 80))},
    # a glance at six replies before a thought goes on with three: the same positions as in the plans below, at a quarter of the price, so that other numbers can be tried on the record. On the cards, or on free processors
    "glance": {"needs": "Cuda", "steps": [step("think_longer.py", "think", "--record", f"{data}/runs/eight_narrow", "--judge", NEW, "--think", f"{root}/configs/second_glance.json", "--run", "glance", "--price", 0.25, "--rounds", 24,
                                               "--processes", 4, "--precision", "mixed_float16", "--batch", 256, "--until", 35, minutes=45)]},
    **{f"glance-{k}": {"env": {"JAX_PLATFORMS": "cpu"}, "steps": [step("think_longer.py", "think", "--record", f"{data}/runs/eight_narrow", "--judge", NEW, "--think", f"{root}/configs/second_glance.json", "--run", "glance",
                                                                       "--price", 0.25, "--rounds", 24, "--share", f"{k}/2", "--block", 64, "--batch", 64, "--until", 570, minutes=585)]} for k in range(2)},
    # and what is left after thinking much longer (the plans below, with a thought at a fiftieth of its price)?
    **{f"longer-why-{k}": {"env": {"JAX_PLATFORMS": "cpu"}, "steps": [step("check_mistakes.py", "--record", f"{data}/runs/eight_narrow", "--labels", f"{data}/runs/eight_labels", "--judge", NEW, "--think", f"{root}/configs/second.json",
                                                                           "--longer", f"{data}/runs/longer", "--price", 0.02, "--rounds", 60, "--n", 300, "--skip", 300 * k, "--run", f"longer_why_{k}", minutes=300)]} for k in range(2)},
    # would it choose better if it thought much longer, up to fifteen times as long as it may today?
    **{f"longer-{k}": {"env": {"JAX_PLATFORMS": "cpu"}, "steps": [step("think_longer.py", "think", "--record", f"{data}/runs/eight_narrow", "--judge", NEW, "--think", f"{root}/configs/second.json", "--price", 0.02,
                                                                       "--share", f"{k}/4", "--batch", 64, "--until", 680, minutes=695)]} for k in range(4)},
    "eight-small": {"env": {"JAX_PLATFORMS": "cpu"}, "steps": [
        step("record_wider.py", "--judge", NEW, "--positions", f"{data}/runs/thoughts_narrow/positions.npz", "--candidates", 8, "--run", "eight_narrow", "--share", "0/800", "--workers", 2, "--batch", 64, "--block", 8, minutes=45),
        step("label_candidates.py", f"{data}/runs/eight_narrow", "--run", "eight_labels", minutes=55)]},
    # rules for second thoughts, tried on that record: several searches at once, each with its own luck
    **{f"second-lab-{k}": {"steps": [step("try_wider.py", f"{data}/runs/wider_narrow", "--workers", 4, "--search", 60, "--seed", k, "--rounds", 8 if k > 1 else 4,
                                          "--out", f"{data}/runs/second_lab_{k}/found.json", minutes=100)]} for k in range(4)},                                         # the last two: for thinking twice as long
    # thinking longer where it matters: the same search for rules that stop where a thought is not worth it, from the best rules of the searches above (16 thoughts everywhere; 32)
    **{f"uneven-lab-{k}": {"steps": [step("try_wider.py", f"{data}/runs/wider_narrow", "--workers", 4, "--search", 50, "--seed", 10 + k, "--rounds", 12, "--boards", 150,
                                          "--start", ",".join(f"{data}/runs/second_lab_{i}/found.json" for i in ((0, 1), (2,))[k]), "--out", f"{data}/runs/uneven_lab_{k}/found.json", minutes=70)]} for k in range(2)},
    # second thoughts, and thinking longer where it matters: the rule that the lab has found (configs/second.json) in the player itself, against today's way of thinking on
    "second-mark": {"needs": "Cuda", "steps": [step("test_school.py", *SECOND_THOUGHTS, "--precision", "mixed_float16", "--n-held-out", 10000, minutes=110)]},
    # the same with four candidates instead of eight: the one of the two that gives away less goes into the match
    "second-mark-four": {"needs": "Cuda", "steps": [step("test_school.py", *(x.replace("second.json", "second_four.json").replace("second_mark", "second_mark_four") if isinstance(x, str) else x for x in SECOND_THOUGHTS),
                                                         "--precision", "mixed_float16", "--n-held-out", 10000, minutes=110)]},
    # the same as `second-mark`, with a glance at their six likeliest replies before a thought goes on with three
    "second-mark-glance": {"needs": "Cuda", "steps": [step("test_school.py", *(x.replace("second.json", "second_glance.json").replace("second_mark", "second_mark_glance") if isinstance(x, str) else x for x in SECOND_THOUGHTS),
                                                           "--precision", "mixed_float16", "--n-held-out", 10000, minutes=110)]},
    # the same as `second-mark`, but it thinks on as long as a thought is worth three hundredths of that, with twice the boards: for the match it has to be clearly better than the better one of the two
    "second-mark-long": {"needs": "Cuda", "steps": [step("test_school.py", *LONGER, "--precision", "mixed_float16", "--n-held-out", 10000, "--batch", 64, minutes=170)]},
    # the same as `second-mark-long`, with the glance at six: only if the glance has passed in the lab
    "second-mark-both": {"needs": "Cuda", "steps": [step("test_school.py", *BOTH, "--precision", "mixed_float16", "--n-held-out", 10000, "--batch", 64, minutes=200)]},
    "second-both-small": {"env": {"JAX_PLATFORMS": "cpu", "XLA_FLAGS": "--xla_force_host_platform_device_count=2"}, "steps": [
        step("test_school.py", *BOTH, "--precision", "mixed_bfloat16", "--n", 16, "--n-held-out", 32, "--batch", 16, minutes=100)]},
    "second-long-small": {"env": {"JAX_PLATFORMS": "cpu", "XLA_FLAGS": "--xla_force_host_platform_device_count=2"}, "steps": [
        step("test_school.py", *LONGER, "--precision", "mixed_bfloat16", "--n", 16, "--n-held-out", 32, "--batch", 16, minutes=100)]},
    "second-small": {"env": {"JAX_PLATFORMS": "cpu", "XLA_FLAGS": "--xla_force_host_platform_device_count=2"}, "steps": [
        step("test_school.py", *SECOND_THOUGHTS, "--precision", "mixed_bfloat16", "--n", 16, "--n-held-out", 32, "--batch", 16, minutes=100)]},
    # can the network learn to propose the moves it misses? Only copies of its last layer learn; then Stockfish says, on a free processor, what the moves are worth that they propose
    "proposals": {"needs": "Cuda", "steps": [step("try_proposals.py", "learn", "--judge", NEW, "--practice", given, "--precision", "mixed_float16", "--until", 25, minutes=45)]},
    "proposals-value": {"env": {"JAX_PLATFORMS": "cpu"}, "steps": [step("try_proposals.py", "value", "--until", 150, minutes=165), step("try_proposals.py", "read", minutes=178)]},
    "proposals-small": {"env": {"JAX_PLATFORMS": "cpu", "XLA_FLAGS": "--xla_force_host_platform_device_count=2"}, "steps": [
        step("try_proposals.py", "learn", "--judge", NEW, "--practice", given, "--precision", "mixed_bfloat16", "--until", 12, "--batch", 6, "--n-test", 48, "--say-every", 5, minutes=60),
        step("try_proposals.py", "value", "--until", 10, minutes=80), step("try_proposals.py", "read", minutes=95)]},
    "proposals-mark": {"needs": "Cuda", "steps": proposals_mark("--precision", "mixed_float16", "--n-held-out", 10000, minutes=110)},
    "proposals-mark-small": {"env": {"JAX_PLATFORMS": "cpu", "XLA_FLAGS": "--xla_force_host_platform_device_count=2"}, "steps": proposals_mark("--precision", "mixed_bfloat16", "--n", 16, "--n-held-out", 32, "--batch", 16, minutes=100)},
    "wide-wins": {"needs": "Cuda", "steps": play("mixed_float16", 360, CARDS, CARDS, games=170, **LATER)},
    "wide-later-small": {"env": {"JAX_PLATFORMS": "cpu", "XLA_FLAGS": "--xla_force_host_platform_device_count=2"}, "steps": [
        step("test_school.py", *AFTER, "--precision", "mixed_bfloat16", "--n", 16, "--n-held-out", 32, "--batch", 16, minutes=100),
        *play("mixed_bfloat16", 130, [*TINY, "--lessons", 30, "--batch", 8, "--keep-every", 1], [*TINY, "--n-openings", 4], **LATER)]},
    "tests": {"env": {"JAX_PLATFORMS": "cpu"}, "steps": [step("run_tests.py", "tests/test_fastwide.py", "tests/test_wide.py", "tests/test_schoollearn.py", minutes=100)]},
    "tests-dreams": {"env": {"JAX_PLATFORMS": "cpu"}, "steps": [step("run_tests.py", "tests/test_wider.py", "tests/test_record_wider.py", "tests/test_dreamlearn.py", "tests/test_thinking.py", "tests/test_record_thoughts.py", "tests/test_dream_wider.py", "-k", "not pictures", minutes=105)]},
    "tests-uneven": {"env": {"JAX_PLATFORMS": "cpu"}, "steps": [step("run_tests.py", "tests/test_dream_wider.py", "tests/test_wider.py", "tests/test_duel_planners.py", minutes=100)]},       # with the real network: too much for the laptop
    "tests-eight": {"env": {"JAX_PLATFORMS": "cpu"}, "steps": [step("run_tests.py", "tests/test_dream_wider.py", "tests/test_duel_planners.py", "-s", minutes=100)]},
    "tests-recall": {"env": {"JAX_PLATFORMS": "cpu"}, "steps": [step("run_tests.py", "tests/test_recall.py", "-x", minutes=55)]},         # made-up networks, but the laptop needs half an hour for them
    "tests-recall-fast": {"env": {"JAX_PLATFORMS": "cpu"}, "steps": [step("run_tests.py", "tests/test_recall.py", "tests/test_fastwide.py", "-k", "written_for_a_tpu or says_and_learns", "-s", minutes=55)]},
    "tests-pictures": {"env": {"JAX_PLATFORMS": "cpu"}, "steps": [step("run_tests.py", "tests/test_dreamlearn.py", "-k", "pictures", "-s", minutes=60)]},         # the slow part of them
    # the lesson: nearly nine hours on the TPU machine, whose other processors let Stockfish value new boards meanwhile
    "lesson": {"needs": "TpuDevice", "steps": [learn("--precision", "mixed_bfloat16", "--until", 516, "--gigabytes", 72, "--workers", max(CORES - 24, 1), "--shape", "14,18,250", "--lr", 2.8e-4,
                                                     minutes=528, again=True)]},
    # is DeepMind's data what we take it for, and on the same scale as ours?
    "data": {"steps": [step("check_school_data.py", "--shards", given, "--file", 1327, "--seed", 1, "--n", 2000, "--n-values", 8000, minutes=35)]},
    # how long should Stockfish look at a new board?
    "labels": {"steps": [step("check_labels.py", "--practice", given, "--workers", 4, minutes=30)]},
    # the same in miniature on a free processor that pretends to be eight chips
    "small": {**EIGHT, "steps": [learn("--steps", 60, "--name-every", 5, *LITTLE, minutes=60, again=True)]},
    "small-again": {**EIGHT, "steps": [learn("--steps", 24, "--name-every", 3, "--crash-at", 10, *LITTLE, minutes=60, again=True)]},                       # with a crash on purpose
    "small-stuck": {**EIGHT, "steps": [learn("--steps", 24, "--name-every", 3, "--crash-at", -10, "--patience", 4, *LITTLE, minutes=60, again=True)]},     # or it stops answering
    # short lessons on the graphics cards, to compare: with and without relations between squares, and with Muon instead of AdamW
    **{f"trial-{name}": {"needs": "Cuda", "steps": [learn("--precision", "mixed_float16", "--until", 230, "--steps", 20000, "--lr", 1.4e-4, "--shape", "6,18,338", "--run", f"trial_{name}", *FEW, *more, minutes=240, again=True)]}
       for name, more in (("related", []), ("plain", ["--plain"]), ("muon", ["--muon"]))},
    # has the network outgrown its teacher? Stockfish looks again, for longer, at boards of step 9's first night, which step 8's network has not seen; then that network learns from them with the old answers and
    # with the new ones, and is asked about boards whose worth is known better than either
    **{f"teacher-{k}": {"steps": [step("relabel.py", made_by("chessr-school-wins"), "--nodes", 20000, "--share", f"{k}/5", "--until", 690, minutes=705)]} for k in range(5)},
    **{f"pupil-{name}": {"needs": "Cuda", "steps": [learn("--precision", "mixed_float16", "--start", NEW, "--run", f"pupil_{name}", *PUPIL, "--earlier", taught_by(name), "--steps", 20000, "--until", 170, minutes=180, again=True)]}
       for name in ("short", "long")},
    "recall-rates": {"needs": "Cuda", "steps": [RATES]},
    "recall": {"needs": "Cuda", "steps": [*[RATES] * bool(LATER_BY), step("learn_recall.py", *RECALL, "--n-earlier", 150, "--precision", "mixed_float16", "--rates-from", f"{data}/runs/recall_rates/lesson.json" if LATER_BY else TRIED,
                                                                         "--until", 187 + LATER_BY, minutes=200 + LATER_BY)]},
    # which of the two boards before is worth remembering, before anything is learned; then the lesson in miniature
    "recall-small": {**TWO, "steps": [step("learn_recall.py", *RECALL, "--run", "recall_begin", "--kinds", "both,before,own,forgets", "--steps", 0, "--n-earlier", 2, "--rows", 4, "--look", 16, "--fit", 2048, "--n-valid", 2048, minutes=75),
                                      step("learn_recall.py", *RECALL, "--run", "recall_small", "--precision", "mixed_bfloat16", "--steps", 12, "--checks", 2, "--warmup", 4, "--n-earlier", 1, "--rows", 2, "--look", 8, "--fit", 64, "--n-valid", 64,
                                           "--lines", 16, "--pace", 8, "--times", 2, "--say-every", 1, "--until", 110, minutes=115)]},
    "recall-wide-small": {**TWO, "steps": [step("learn_recall.py", "--judge", WIDE, *RECALL[2:], "--run", "recall_wide_small", "--kinds", "both", "--precision", "mixed_bfloat16", "--steps", 8, "--checks", 2, "--warmup", 4, "--n-earlier", 1,
                                                "--rows", 2, "--look", 8, "--fit", 128, "--n-valid", 64, "--lines", 16, "--pace", 8, "--times", 2, "--say-every", 1, "--until", 110, minutes=115)]},
    # the same as the TPU would do it: both judges in the form that is fast there, a step's rows in two portions
    "recall-wide-fast-small": {**FOUR, "steps": [step("learn_recall.py", "--judge", WIDE, *RECALL[2:], "--run", "recall_wide_fast_small", "--kinds", "both", "--precision", "mixed_bfloat16", "--fast", "--portions", 2, "--steps", 8, "--checks", 2,
                                                      "--warmup", 4, "--n-earlier", 1, "--rows", 2, "--look", 8, "--fit", 128, "--n-valid", 64, "--lines", 16, "--pace", 8, "--times", 2, "--say-every", 1, "--until", 110, minutes=115)]},
    "recall-mark": {"needs": "Cuda", "steps": [step("test_school.py", *REMEMBERS, "--recall", f"{data}/runs/recall/both.npz", "--precision", "mixed_float16", "--n-held-out", 10000, "--batch", 64, minutes=150)]},
    "recall-mark-small": {**TWO, "steps": [step("test_school.py", *REMEMBERS, "--recall", f"{data}/runs/recall_small/both.npz", "--precision", "mixed_bfloat16", "--n", 16, "--n-held-out", 32, "--batch", 16, minutes=110)]},
    # which states of the boards before are worth remembering, and how many blocks should be left to do the rest? Before anything is learned
    "what-to-remember": {"env": {"JAX_PLATFORMS": "cpu"}, "steps": [step("what_to_remember.py", *RECALL, minutes=230)]},
    "what-to-remember-fast": {"env": {"JAX_PLATFORMS": "cpu"}, "steps": [step("what_to_remember.py", *RECALL, "--fit", 1024, minutes=230)]},
    "pupils-mark": {"needs": "Cuda", "steps": [step("check_pupils.py", *PUPILS, "--precision", "mixed_float16", minutes=30)]},
    "teacher-small": {**FOUR, "steps": [
        step("relabel.py", made_by("chessr-school-wins"), "--nodes", 20000, "--most", 240, "--shard", 60, minutes=20),
        *(learn("--start", NEW, "--run", f"pupil_{name}", *LITTLE, "--gigabytes", 0, "--only-earlier", "--earlier", f"{data}/teachers/{name}", "--workers", 0, "--steps", 12, "--shape", "2,1,1", "--until", end, minutes=end + 8)
          for name, end in (("short", 45), ("long", 70))),
        step("check_pupils.py", *PUPILS, "--precision", "mixed_bfloat16", "--n", 24, "--batch", 32, minutes=100)]},
    # a forecast for that, from what the network's last state shows of the boards after its eight likeliest moves; the comparison itself needs no network
    "probe": {"env": {"JAX_PLATFORMS": "cpu"}, "steps": [step("probe_teacher.py", "look", f"{data}/runs/eight_narrow", "--judge", NEW, minutes=80)]},
    # what they choose on the held-out positions
    "trial-mark": {"needs": "Cuda", "steps": [step("test_school.py", "--new", ",".join(f"{x}={data}/runs/trial_{x}/school.npz" for x in ("related", "plain")), "--run", "trial_mark",
                                                   "--practice", given, "--precision", "mixed_float16", minutes=150)]},
    # after the lesson: does a wider dream pay now? The measurement before step 8 again, with the new network
    "shapes": {"needs": "Cuda", "steps": [step("test_shapes.py", *SHAPES, "--precision", "mixed_float16", minutes=100)]},
    "shapes-small": {"env": {"JAX_PLATFORMS": "cpu", "XLA_FLAGS": "--xla_force_host_platform_device_count=2"},
                     "steps": [step("test_shapes.py", *SHAPES, "--precision", "mixed_bfloat16", "--n", 16, "--n-held-out", 32, "--batch", 16, minutes=45)]},
    # mark 1, on the graphics cards; then mark 2 on the TPU machine
    "mark": {"needs": "Cuda", "steps": [step("test_school.py", "--new", f"school={NEW}", "--practice", given, "--precision", "mixed_float16", minutes=150)]},
    "wins-tpu": {"needs": "TpuDevice", "steps": play("mixed_bfloat16", 460, ["--group", 8, "--max-groups", 64, "--workers", 64, "--lessons", 100000, "--batch", 64, "--keep-every", 20],
                                                 ["--group", 8, "--max-groups", 32, "--workers", 48])},
    # the same on the graphics cards: a fifth of the moves in as many hours, but no day in a queue
    "wins-cards": {"needs": "Cuda", "steps": play("mixed_float16", 425, CARDS, CARDS, games=105)},
    # where does the new best player stand? A measuring stick, not a mark
    "stockfish": {"needs": "Cuda", "steps": [step("duel_planners.py", "--name", "school_vs_stockfish", "--new", f"none={data}/runs/school_wins/best.npz", "--old", f"none={data}/runs/school_wins/best.npz",
                                                  "--dream", "3,3", "--same-dream", "--valuer", BEST, "--old-leads", "--new-judge", NEW, *DREAM, "--precision", "mixed_float16", "--n-openings", 200,
                                                  "--sf-nodes", 1000, 3000, 10000, *CARDS, minutes=150)]},
    "later-small": {"env": {"JAX_PLATFORMS": "cpu", "XLA_FLAGS": "--xla_force_host_platform_device_count=2"}, "steps": [
        step("test_school.py", "--new", f"school={NEW}", "--practice", given, "--precision", "mixed_bfloat16", "--n", 16, "--n-held-out", 32, "--batch", 16, minutes=90),
        *play("mixed_bfloat16", 80, [*TINY, "--lessons", 30, "--batch", 8, "--keep-every", 1], [*TINY, "--n-openings", 4])]},
}

# step 10: today's best player against itself, thinking on where configs/think.json says; first on positions, then in a match
MINE = f"{data}/runs/school_wins/best.npz"


def think(precision, mark, match, minutes):
    return ([step("test_school.py", "--think", f"{root}/configs/think.json", "--least", 0.15, "--today", NEW, "--planner", MINE, "--run", "think_mark", "--practice", given, "--precision", precision, *mark, minutes=minutes[0])],
            [step("duel_planners.py", "--name", "think_vs_best", "--new", f"none={MINE}", "--old", f"none={MINE}", "--dream", "3,3", "--same-dream", "--valuer", NEW, "--old-leads", "--new-judge", NEW,
                  "--think", f"{root}/configs/think.json", *DREAM, "--precision", precision, *match, minutes=minutes[1])])


PLANS["think-mark"], PLANS["think-match"] = ({"needs": "Cuda", "steps": s} for s in think("mixed_float16", ["--n-held-out", 10000], CARDS, (150, 230)))
# and against Stockfish, a measuring stick: 200 openings with both colours, 3,000 nodes a move
PLANS["think-stockfish"] = {"needs": "Cuda", "steps": [step("duel_planners.py", "--name", "think_vs_stockfish", "--new", f"none={MINE}", "--old", f"none={MINE}", "--dream", "3,3", "--same-dream", "--valuer", NEW, "--old-leads",
                                                            "--new-judge", NEW, "--think", f"{root}/configs/think.json", *DREAM, "--precision", "mixed_float16", "--n-openings", 200, "--sf-nodes", 3000, *CARDS, minutes=110)]}
# both think on in one and the same dream: the rule of configs/think.json alone (its trust in the first impression is 0.0042) against today's planner, which learned with the short dream
PLANS["think-plain"], PLANS["think-plain-small"] = ({**where, "steps": [step(
    "duel_planners.py", "--name", "plain_vs_planner", "--new", "none=rule:0.0042", "--old", f"none={MINE}", "--dream", "3,3", "--same-dream", "--valuer", NEW, "--old-leads", "--new-judge", NEW,
    "--think", f"{root}/configs/think.json", "--old-thinks", *DREAM, "--precision", precision, *match, minutes=minutes)]} for where, precision, match, minutes in (
        ({"needs": "Cuda"}, "mixed_float16", CARDS, 230), ({"env": {"JAX_PLATFORMS": "cpu", "XLA_FLAGS": "--xla_force_host_platform_device_count=2"}}, "mixed_bfloat16", [*TINY, "--n-openings", 4], 100)))
for part in (0, 1):                                                        # the same in two halves, for what is left of a week's hours: it counts when both are there (scripts/join_match.py)
    PLANS[f"think-plain-{part}"] = {"needs": "Cuda", "steps": [{**x, "args": [*x["args"], "--part", f"{part}/2"], "minutes": 130} for x in PLANS["think-plain"]["steps"]]}
# the new way of thinking by its rule alone, because the planner has learned with the short dream, against today's best player, planner and all
def by_rule(name):
    """No planner, only the rule of this file, with the trust in the first impression that it has in its last word."""
    with open(f"{root}/configs/{name}.json") as f:
        rule = json.load(f)["rule"]
    return f"none=rule:{rule['end'][3] if rule.get('end') else rule['trust']}"


# Saturday's marks choose one of these rules: eight candidates; four; eight, with a glance at six replies; eight, and thinking on for twice as long (with half the games at once, because of the memory); and that with the glance
FEWER = ["--workers", 4, "--group", 32, "--max-groups", 2]
for suffix, name, cards, (alone, measured) in (("", "second", CARDS, (230, 170)), ("-four", "second_four", CARDS, (230, 170)), ("-glance", "second_glance", CARDS, (230, 170)), ("-long", "second_many", FEWER, (500, 320)),
                                               ("-both", "second_both", FEWER, (500, 320))):
    way = ["--dream", "3,3", "--same-dream", "--valuer", NEW, "--old-leads", "--new-judge", NEW, "--think", f"{root}/configs/{name}.json", *DREAM]
    short = "second" + suffix.replace("-", "_")
    for small, where, precision in (("", {"needs": "Cuda"}, "mixed_float16"), ("-small", {"env": {"JAX_PLATFORMS": "cpu", "XLA_FLAGS": "--xla_force_host_platform_device_count=2"}}, "mixed_bfloat16")):
        PLANS[f"second-match{suffix}{small}"] = {**where, "steps": [step(
            "duel_planners.py", "--name", f"{short}_vs_think", "--new", by_rule(name), "--old", f"none={LATER['planner']}", "--old-think", f"{root}/configs/think.json", *way, "--precision", precision,
            *([*games(cards, TINY), "--n-openings", 4] if small else games(cards)), minutes=110 if small else alone)]}
        # does today's planner, which has learned with the short dream, help the new way of thinking? It reads the boards of the first four moves; the others get what it gives these on average (chessr/planner.py)
        PLANS[f"second-planner{suffix}{small}"] = {**where, "steps": [step(
            "duel_planners.py", "--name", f"{short}_planner_vs_rule", "--new", f"none={LATER['planner']}", "--old", by_rule(name), "--old-thinks", *way, "--precision", precision,
            *([*games(cards, TINY), "--n-openings", 4] if small else games(cards)), minutes=110 if small else alone)]}
        if not small:                                                      # in two halves of 500 games: the second is played only if the planner is not behind after the first (scripts/join_match.py puts them together)
            for part in (0, 1):
                PLANS[f"second-planner{suffix}-{part}"] = {**where, "steps": [{**x, "args": [*x["args"], "--part", f"{part}/2"], "minutes": 270 if cards is FEWER else 130} for x in PLANS[f"second-planner{suffix}"]["steps"]]}
        # if it does: it learns from wins while it thinks in the new way, five hours; then the same match against today's planner
        PLANS[f"second-wins{suffix}{small}"] = {**where, "steps": [
            step("train_plan_wins.py", "--config", f"{root}/configs/second_wins.json", "--run", f"{short}_wins", "--think", f"{name}.json", *DREAM, "--precision", precision,
                 *([*TINY, "--max-hours", 0.7, "--lessons", 60, "--batch", 2] if small else cards), minutes=75 if small else 315, **({} if small else {"hours_until": 5})),
            step("duel_planners.py", "--name", f"{short}_wins_vs_today", "--new", f"none={data}/runs/{short}_wins/best.npz", "--old", f"none={LATER['planner']}", "--old-thinks", *way, "--precision", precision,
                 *([*games(cards, TINY), "--n-openings", 4] if small else games(cards)), minutes=180 if small else 535)]}
        # and against Stockfish, a measuring stick for after that match: the 200 openings of `think-stockfish` with both colours, 3,000 and 10,000 nodes a move
        PLANS[f"second-stockfish{suffix}{small}"] = {**where, "steps": [step(
            "duel_planners.py", "--name", f"{short}_vs_stockfish", "--new", by_rule(name), "--old", by_rule(name), *way, "--precision", precision,
            *([*games(cards, TINY), "--n-openings", 2, "--sf-nodes", 100, 300] if small else ["--n-openings", 200, "--sf-nodes", 3000, 10000, *games(cards)]), minutes=110 if small else measured)]}
# where the time of a dream goes: a network four times as large makes it only a tenth slower. A quarter of an hour
PLANS["where"], PLANS["where-small"] = ({**where, "steps": [step("where_time_goes.py", "--judge", NEW, "--wide", WIDE, "--think", f"{root}/configs/second.json", "--precision", precision, *more, minutes=minutes)]}
                                        for where, precision, more, minutes in (({"needs": "Cuda"}, "mixed_float16", [], 24),
                                                                                ({"env": {"JAX_PLATFORMS": "cpu", "XLA_FLAGS": "--xla_force_host_platform_device_count=2"}}, "mixed_bfloat16", ["--n", 4, "--boards", "8", "--times", 1], 60)))
# how fast the player thinks with the bookkeeping done level by level, and whether it plays the same moves as with the old one; half an hour, a third of it for compiling the old one
PLANS["how-fast"], PLANS["how-fast-small"] = ({**where, "steps": [step("how_fast.py", "--judge", judge, "--think", f"{root}/configs/second_many.json", "--precision", precision, "--ways", ways, *more, minutes=minutes)
                                                                  for judge, ways, minutes in those]}
                                              for where, precision, more, those in (({"needs": "Cuda"}, "mixed_float16", ["--until", 25], ((NEW, "64:0.5,64:0.375,128:0.25,128:0.5,64:0.5:before", 29), (MORE, "64:0.5,64:0.375,128:0.25", 41))),
                                                                                    ({"env": {"JAX_PLATFORMS": "cpu", "XLA_FLAGS": "--xla_force_host_platform_device_count=2"}}, "mixed_bfloat16", ["--n", 4],
                                                                                     ((NEW, "4:0.5,2:1", 40), (MORE, "4:0.5", 60)))))
# the same once more, kernel by kernel: what takes the time inside the judge? Ten minutes
PLANS["kernels"], PLANS["kernels-small"] = ({**where, "steps": [step("where_time_goes.py", "--judge", NEW, "--wide", WIDE, "--think", f"{root}/configs/second.json", "--precision", precision, "--kernels", *more, minutes=minutes)]}
                                            for where, precision, more, minutes in (({"needs": "Cuda"}, "mixed_float16", [], 20),
                                                                                    ({"env": {"JAX_PLATFORMS": "cpu", "XLA_FLAGS": "--xla_force_host_platform_device_count=2"}}, "mixed_bfloat16", ["--n", 4, "--boards", "8", "--times", 1], 60)))
# the wide network after its second or its third night, if one of these rules has won by then: the mark, with today's dream and with one that thinks on by that rule; then 1,000 games against step 8's network that thinks
# in the same way; and against Stockfish. No planner anywhere. In miniature with the network of the first night. The third night's network comes after the long rule has won; its match can be played in two halves, and the
# second is played only if it is not behind after the first
for net, trained, suffix, name, cards, (mark, alone, measured) in (("third", f"{data}/runs/wide_third/school.npz", "", "second_many", FEWER, (230, 500, 320)), *(("more", MORE, *x) for x in (("-second", "second", CARDS, (150, 230, 170)), ("-four", "second_four", CARDS, (150, 230, 170)), ("-glance", "second_glance", CARDS, (150, 230, 170)), ("-long", "second_many", FEWER, (230, 500, 320)),
                                                     ("-both", "second_both", FEWER, (230, 500, 320))))):
    rule, goes_on = by_rule(name), ["--think", f"{root}/configs/{name}.json"]
    for small, where, precision, judge in (("", {"needs": "Cuda"}, "mixed_float16", trained), ("-small", {"env": {"JAX_PLATFORMS": "cpu", "XLA_FLAGS": "--xla_force_host_platform_device_count=2"}}, "mixed_bfloat16", WIDE)):
        way = ["--new", rule, "--old", rule, "--dream", "3,3", "--same-dream", "--old-leads", "--new-judge", judge, *goes_on, *DREAM, "--precision", precision]
        PLANS[f"{net}-mark{suffix}{small}"] = {**where, "steps": [step(
            "test_school.py", "--new", f"wide_{net}={judge}", "--today", NEW, "--planner", LATER["planner"], "--run", f"{net}_mark" + suffix.replace("-", "_"), "--practice", given, "--plain", *goes_on, "--precision", precision,
            *(["--n", 16, "--n-held-out", 32, "--batch", 16] if small else ["--batch", 64] if cards is FEWER else []), minutes=110 if small else mark)]}
        PLANS[f"{net}-match{suffix}{small}"] = {**where, "steps": [step(
            "duel_planners.py", "--name", f"{net}_vs_step8" + suffix.replace("-", "_"), "--valuer", NEW, "--old-thinks", *way, *([*games(cards, TINY), "--n-openings", 4] if small else games(cards)), minutes=110 if small else alone)]}
        PLANS[f"{net}-stockfish{suffix}{small}"] = {**where, "steps": [step(
            "duel_planners.py", "--name", f"{net}_vs_stockfish" + suffix.replace("-", "_"), "--valuer", judge, *way, *([*games(cards, TINY), "--n-openings", 2, "--sf-nodes", 100, 300] if small else ["--n-openings", 200, "--sf-nodes", 3000, 10000, *games(cards)]),
            minutes=110 if small else measured)]}
for part in (0, 1):
    PLANS[f"third-match-{part}"] = {**PLANS["third-match"], "steps": [{**x, "args": [*x["args"], "--part", f"{part}/2"], "minutes": 285} for x in PLANS["third-match"]["steps"]]}
# today's network with the last layer of the copy that proposes best (PROPOSED) against today's network; both think on in the same way, no planner on either side
PLANS["proposals-match"], PLANS["proposals-match-small"] = ({**where, "steps": [proposals_mark(minutes=0)[0], step(
    "duel_planners.py", "--name", "proposals_vs_today", "--new", "none=rule:0.0042", "--old", "none=rule:0.0042", "--dream", "3,3", "--same-dream", "--valuer", NEW, "--old-leads",
    "--new-judge", f"{data}/runs/school_{PROPOSED}/school.npz", "--think", f"{root}/configs/think.json", "--old-thinks", *DREAM, "--precision", precision, *match, minutes=minutes)]} for where, precision, match, minutes in (
        ({"needs": "Cuda"}, "mixed_float16", CARDS, 230), ({"env": {"JAX_PLATFORMS": "cpu", "XLA_FLAGS": "--xla_force_host_platform_device_count=2"}}, "mixed_bfloat16", [*TINY, "--n-openings", 4], 110)))
# where it still goes wrong, and what was missing there
for skip in (0, 400, 800):
    PLANS[f"mistakes{f'-{skip}' * bool(skip)}"] = {"env": {"JAX_PLATFORMS": "cpu"}, "steps": [step("check_mistakes.py", "--record", f"{data}/runs/thoughts_narrow", "--judge", NEW, "--think", f"{root}/configs/think.json",
                                                                                                   "--skip", skip, "--run", f"mistakes_{skip}", minutes=100)]}
# a finer ruler for what a player gives away
for part in (0, 1):
    PLANS[f"finer-{part}"] = {"env": {"JAX_PLATFORMS": "cpu"}, "steps": [step("finer_labels.py", "label", "--record", f"{data}/runs/thoughts_narrow", "--part", f"{part}/2", "--n", 3000, "--until", 160, minutes=175)]}
PLANS["think-small"] = {"env": {"JAX_PLATFORMS": "cpu", "XLA_FLAGS": "--xla_force_host_platform_device_count=2"}, "steps": sum(think("mixed_bfloat16", ["--n", 16, "--n-held-out", 32, "--batch", 16], [*TINY, "--n-openings", 4], (60, 110)), [])}


PLANS["wins"] = PLANS["wide"]                                              # under this name the job is waiting for the TPU


def prepare(plan):
    say("cores", CORES, "memory", os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") // 2 ** 30, "GB",
        subprocess.run("df -h /kaggle/working /tmp /dev/shm | awk '{print $4, $6}' | tr '\\n' ' '", shell=True, capture_output=True, text=True).stdout)
    places = glob.glob(f"{given}/**/places.json", recursive=True)[0]
    src = os.path.dirname(places)
    places = json.load(open(places))
    for name, to in places.items():
        os.makedirs(os.path.dirname(f"{data}/{to}"), exist_ok=True)
        shutil.copy(f"{src}/{name}", f"{data}/{to}")
    for f in glob.glob(f"{given}/**/data/runs/*", recursive=True):          # networks, planners and marks of earlier jobs
        shutil.copytree(f, f"{data}/runs/{os.path.basename(f)}", ignore=shutil.ignore_patterns("*.keras"), dirs_exist_ok=True)
    brought = {f: os.stat(f).st_mtime_ns for f in glob.glob(f"{data}/**/*", recursive=True) if os.path.isfile(f)}
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "chess", "keras==3.16.0", "protobuf"], check=True)
    # no JAX_COMPILATION_CACHE_DIR: with it every program was silent for as long again as it took to compile (step 7)
    env = {**os.environ, "KERAS_BACKEND": "jax", "TF_CPP_MIN_LOG_LEVEL": "3", "CHESSR_DATA": data, "XLA_PYTHON_CLIENT_MEM_FRACTION": "0.92", **plan.get("env", {})}
    sf = "/tmp/sf"
    for _ in range(6):                                                      # a hiccup of the download must not end the job
        if not subprocess.run(f"mkdir -p {sf} && cd {sf} && wget -q https://github.com/official-stockfish/Stockfish/releases/download/sf_19/"
                              "stockfish-linux-x86-64-universal.tar.gz -O sf.tgz && tar xzf sf.tgz && rm sf.tgz", shell=True).returncode:
            break
        time.sleep(30)
    engine = [p for p in glob.glob(f"{sf}/**/stockfish*", recursive=True) if os.path.isfile(p) and os.path.getsize(p) > 1e6]
    if engine:
        os.chmod(engine[0], 0o755)
        env["STOCKFISH"] = engine[0]
    else:
        say("no Stockfish: the lesson has to do without new boards")
    if plan.get("needs"):
        r = subprocess.run([sys.executable, "-c", "import jax, keras; print('jax', jax.__version__, 'keras', keras.__version__, jax.devices())"], env=env, capture_output=True, text=True)
        say(r.stdout.strip()[:120], "...", r.stdout.strip()[-60:], r.stderr.strip()[-300:])
        if plan["needs"] not in r.stdout:
            sys.exit(f"no {plan['needs']} here: stopping, so that no free hours are wasted")
    return env, brought


def smaller(args, times) -> list:
    """The same lesson with what is extra left out, and half as many rows a step `times` times over: the usual cause of a failure is a step too big for the devices' memory.
    With times = 0 all rows stay: when the machine itself has ended the lesson, its own memory was full, and for that the rows hardly count."""
    def last(name):
        return str(args[len(args) - args[::-1].index(name)])
    shape = [int(x) and max(1, int(x) // 2 ** times) for x in last("--shape").split(",")]
    more = ["--shape", ",".join(map(str, shape))] + (["--lr", f"{float(last('--lr')) * 0.5 ** (times / 2):.2e}"] if "--lr" in args else [])
    if "--portions" in args:                                                # they have to divide the rows
        ways = dict.fromkeys(max(1, int(x) // 2 ** times) for x in last("--portions").split(","))
        more += ["--portions", ",".join(str(k) for k in ways if all(x % k == 0 for x in shape)) if times else "1"]
        more[-1] = more[-1] or "1"
    if "--pool" in args:                                                    # what is new is the first suspect: without it, and every new row once
        more += ["--pool", "1", "--glance", "1", "--often", "1"]
    return more


def run(s, env, more=()):
    args = [*s["args"], *map(str, more)]
    left = s["minutes"] - (time.time() - T0) / 60
    if "hours_until" in s:
        args += ["--max-hours", f"{s['hours_until'] - (time.time() - T0) / 3600:.3f}"]
    say("==", s["script"], " ".join(args))
    p = subprocess.Popen([sys.executable, "-u", f"{root}/scripts/{s['script']}", *args], env=env, cwd=root, stdin=subprocess.DEVNULL, start_new_session=True)
    try:
        rc = p.wait(60 * left)
    except subprocess.TimeoutExpired:
        rc = "stopped: out of time"
    subprocess.run(["pkill", "-9", "-s", str(p.pid)])                       # whatever it left behind
    say("exit", rc)
    return rc


def main():
    plan = PLANS[sys.argv[1]]
    env, brought = prepare(plan)
    bad, halved, alone = 0, 0, [] if "STOCKFISH" in env else ["--workers", 0]
    for s in plan["steps"]:
        rc = run(s, env, alone if s["script"] == "school.py" else [])
        while rc and s.get("again") and s["minutes"] - (time.time() - T0) / 60 > 45 and bad < 3:           # something went wrong: go on from the last weights
            bad += 1
            halved += rc != -9 or bad > 1                                   # -9: ended from outside. Then it gets one more try with all its rows
            mine = f"{data}/runs/{s['args'][s['args'].index('--run') + 1] if '--run' in s['args'] else 'school'}"
            last = [f for f in (f"{mine}/last.npz", f"{mine}/school.npz") if os.path.exists(f)]
            time.sleep(20)
            rc = run(s, env, [*alone, *smaller(s["args"], halved), *(["--start", last[0]] if last else [])])
        bad += bool(rc)
    for f, t in brought.items():                                            # only what this job made goes out
        if os.path.exists(f) and os.stat(f).st_mtime_ns == t:
            os.remove(f)
    for f in glob.glob(f"{data}/practice8/grown_*.npz"):
        os.remove(f)
    for f in ("code", "newer"):
        shutil.rmtree(f"/kaggle/working/{f}", ignore_errors=True)
    say("done" if not bad else f"done, but {bad} times something went wrong")


if __name__ == "__main__":
    main()
