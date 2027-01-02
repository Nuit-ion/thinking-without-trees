"""Step 8, the school: the network learns to judge from about a billion boards (docs/IMAGINATION.md).

    python scripts/school.py learn --run school --until 520 --precision mixed_bfloat16         the lesson, and everything that feeds it
    python scripts/school.py value --folder data/practice8 --until 500                         Stockfish values tempting boards (started by the lesson)

Three sources, all read while the lesson runs (chessr/schooldata.py):
    singles    DeepMind's public files (CC-BY 4.0), a new board every time, at most --gigabytes of them
    families   our own 99 million positions, those with three or more valued moves
    practice   the boards of step 7, and new ones like them: every --name-every minutes the network, as it is then, names the moves that tempt it in
               positions of DeepMind's, and Stockfish values the boards on all processors that are free. What tempts it now is what it learns next
Step 9: --wide, a network twice as wide that begins as the one it is grown from. --earlier: the new boards of earlier lessons are shown again, and what those had
of DeepMind's files is not fetched again. Without families if their number in --shape is 0.
Kept apart: the 2,000 positions of step 3d and all positions of the openings that step 7 held out. How well the network does on the latter is
measured every now and then, in the numbers of step 7; the weights that are least wrong about the differences between the candidates are kept.
Writes data/runs/<run>/: school.npz (the judge, for DreamLearner(valuer=...)), last.npz, lesson.json; and --folder: tempted_*.npz (the new boards, as step 7's valued_*.npz).
"""
from __future__ import annotations

import argparse
import faulthandler
import gzip
import json
import multiprocessing as mp
import os
import queue
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path

os.environ.setdefault("KERAS_BACKEND", "jax")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

from chessr import encoding as enc, paths, schooldata as data  # noqa: E402
from chessr.baselearn import BOARDS  # noqa: E402

T0 = float(os.environ.get("SCHOOL_T0", time.time()))           # when the job began: its hours are what counts


def say(*a):
    print(f"[{(time.time() - T0) / 60:.1f} min]", *a, flush=True)


def in_use() -> tuple:
    """How many GB of the machine's memory are taken, how many of them by this process, and how many there may be (0, 0, 0 where nobody can say)."""
    try:
        info = {k: int(v.split()[0]) / 1e6 for k, v in (line.split(":", 1) for line in Path("/proc/meminfo").read_text().splitlines())}
        mine = [int(line.split()[1]) / 1e6 for line in Path("/proc/self/status").read_text().splitlines() if line.startswith("VmRSS")]
        most = info["MemTotal"]
    except (OSError, ValueError, KeyError, IndexError):
        return 0.0, 0.0, 0.0
    for f in ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"):
        try:
            most = min(most, int(Path(f).read_text()) / 1e9)
        except (OSError, ValueError):                          # not there, or "max"
            pass
    return info["MemTotal"] - info["MemAvailable"], sum(mine), most


def watch(step: float = 15, every: float = 5):
    """Says so whenever so many GB more are taken than the last time. Who takes too much is ended by the machine without a word: then this is the last trace."""
    said = 0.0
    while True:
        taken, mine, most = in_use()
        if taken > said + step:
            say(f"memory of the machine: {taken:.0f} of {most:.0f} GB are taken, {mine:.0f} of them by the lesson itself")
            said = taken
        time.sleep(every)


def lower_priority(n: int):
    if hasattr(os, "nice"):
        os.nice(n)


# ------------------------------------------------------------------ reading
def kept_apart(roots, check) -> np.ndarray:
    """The keys of all positions that only serve to measure."""
    import chess
    from make_practice import held_out
    with np.load(roots) as z:
        keys = [data.key_of(z["tokens"][held_out(z["opening"])])]
    for part in json.loads(Path(check).read_text()).values():
        t = []
        for x in part:
            b = chess.Board(x["fen"] + " 0 1")
            for u in x["moves"]:
                b.push_uci(u)
            t.append(enc.encode_board(b))
        keys.append(data.key_of(np.stack(t)))
    return np.unique(np.concatenate(keys))


def read(jobs, made, apart, part: int, share: float, note: str, ours: float = 0):
    """A reader: takes files from `jobs`, puts rows into `made`. share: for how many of DeepMind's positions the list of allowed moves is written down
    too, so that the network can name moves there; ours: in how many of our own it may do so. note: the list of what was downloaded."""
    lower_priority(5)
    while (job := jobs.get()) is not None:
        kind, path, n = job
        try:
            if kind == "singles":
                with open(note, "a") as f:
                    f.write(f"{path} {n}\n")
                raw = data.fetch(path)
                rows, size = data.without(data.bag_rows(raw), apart), len(raw)
                del raw
                for i in range(0, len(rows["move"]), part):
                    x = {k: v[i:i + part] for k, v in rows.items()}
                    made.put((kind, x))
                    t = x["tokens"][:int(share * len(x["move"]))]
                    if len(t):
                        made.put(("roots", {"tokens": t, "legal": data.legal_bits([enc.legal_move_indices(enc.decode_board(r)) for r in t])}))
            elif kind == "families":
                rows, size = data.without(data.shard_rows(path), apart), os.path.getsize(path)
                made.put((kind, rows))
                if k := int(ours * len(rows["tokens"])):
                    made.put(("roots", {c: rows[c][:k] for c in ("tokens", "legal")}))
            else:
                size = os.path.getsize(path)
                made.put((kind, practice_rows(path)))
            made.put(("read", (kind, size)))
        except Exception as e:                                 # one bad file must not end the lesson
            made.put(("failed", (kind, f"{path}: {e!r}"[:300])))


def practice_rows(path) -> dict:
    with np.load(path) as z:
        x = {k: z[k] for k in ("index", "tokens", "moves", "value", "over", "opening", "own")} | {"best": z["line"][..., 0]}
    some = np.isfinite(x["value"][:, 1:5]).any(1)              # as good as decided: its moves were not valued
    return {k: v[some] for k, v in x.items()}


ROWS = ("tokens", "moves", "value", "over", "best")


class Library:
    """Starts the readers and puts what they bring on the shelves."""

    def __init__(self, a, apart):
        from make_practice import below, held_out
        ctx, rng = mp.get_context("spawn"), np.random.default_rng(8)
        self.singles, self.roots, self.wait, self.held, self.count = data.Stream(), [], {}, [], {}
        self.families, self.old, self.had = data.Shelf(a.room, 1), data.Shelf(a.room_old, 2, fresh=True), np.zeros(0, np.int64)
        self.new, self.valued = data.Shelf(a.room_new, 3, often=a.often, fresh=True), 0
        self.folder, self.ahead, self.known, self.only_earlier = Path(a.folder), a.ahead, set(), a.only_earlier
        practice = [("practice", str(f), 0) for x in a.practice.split(",") for f in below(x, "valued_*.npz")]
        shards = [("families", str(f), 0) for x in a.shards.split(",") for f in below(x, a.shard_files)]
        shards = [shards[i] for i in rng.permutation(len(shards))[:a.n_shards or None]] if int(a.shape.split(",")[1]) else []
        folders, earlier = [x.removesuffix(":back") for x in a.earlier.split(",") if x], []
        for x in folders:                                       # each folder's in an order drawn by lot, always the same one, or from back to front
            some = below(x, "tempted_*.npz")
            order = np.random.default_rng(8).permutation(len(some))[::-1 if x + ":back" in a.earlier.split(",") else 1]
            earlier += [("earlier", str(some[i]), 0) for i in order[:a.n_earlier or None]]
        note = self.folder / "fetched.txt"                      # a second attempt takes other files, and both together stay within --gigabytes
        had = dict(x.split() for x in note.read_text().splitlines()) if note.exists() else {}
        known = {line.split()[0] for x in folders for f in below(x, "fetched.txt") for line in f.read_text().splitlines()} | set(had)
        files, total, before = [], 0, sum(map(int, had.values()))
        for i, n in self.sizes(rng.permutation(data.N_FILES)) if a.gigabytes else ():
            if n <= a.largest * 1e6 and before + total + n <= a.gigabytes * 1e9 and len(files) < (a.n_files or 10 ** 9) and data.URL.format(i) not in known:
                files, total = files + [("singles", data.URL.format(i), n)], total + n
        say(f"{len(practice)} files of practice, {len(earlier)} of earlier lessons, {len(shards)} of our own positions, {len(files)} of DeepMind's ({total / 1e9:.2f} GB"
            + (f", after {before / 1e9:.2f} GB in an earlier attempt" if had else "") + f"); {len(known) - len(had)} that an earlier lesson had are left out")
        if not practice or not shards and not earlier:
            sys.exit("something is missing")
        ours = a.own_roots or float(bool(a.workers and not files))                            # a second attempt may find none of DeepMind's files left: without this nothing new would be named any more
        first, files = practice + files[:a.readers // 2] + earlier, files[a.readers // 2:]    # half the readers fetch, the others read what is here
        k = max(1, len(shards) // max(len(files), 1))                                         # a bit of everything at once, so that the lesson can begin
        for i in range(max(len(files), len(shards) // k + 1)):
            first += files[i:i + 1] + shards[i * k:(i + 1) * k]
        self.jobs, self.made = ctx.Queue(), ctx.Queue(maxsize=24)
        for job in first:
            self.wait[job[0]] = self.wait.get(job[0], 0) + 1
            self.jobs.put(job)
        for _ in range(a.readers):
            self.jobs.put(None)
        self.readers = [ctx.Process(target=read, args=(self.jobs, self.made, apart, a.part, a.root_share, str(note), ours), daemon=True) for _ in range(a.readers)]
        was = os.environ.get("JAX_PLATFORMS")
        os.environ["JAX_PLATFORMS"] = "cpu"                     # a reader must never reach for the devices the lesson runs on
        for p in self.readers:
            p.start()
        os.environ.pop("JAX_PLATFORMS")
        if was is not None:
            os.environ["JAX_PLATFORMS"] = was
        self.held_out = held_out
        threading.Thread(target=self.sort, daemon=True).start()
        threading.Thread(target=self.look_for_new, daemon=True).start()

    @staticmethod
    def sizes(order) -> list:
        from concurrent.futures import ThreadPoolExecutor

        def size(i):
            for _ in range(3):
                try:
                    return int(i), data.size_of(data.URL.format(i))
                except OSError:
                    time.sleep(2)
            return int(i), 10 ** 12                             # not there: it is left out
        with ThreadPoolExecutor(48) as pool:
            return list(pool.map(size, order))

    def sort(self):
        while True:
            while self.singles.left() > self.ahead:             # far enough ahead of the lesson: the memory is not endless
                time.sleep(1)
            kind, x = self.made.get()
            if kind == "singles":
                self.singles.add(x)
            elif kind == "roots":
                self.roots.append(x)
            elif kind == "families":
                self.families.add(x)
            elif kind == "earlier":
                self.old.add({k: x[k] for k in ROWS})
            elif kind == "practice":
                first = ~np.isin(x["index"], self.had)          # some files are there twice: a job of step 7 handed on what it was given
                x = {k: v[first] for k, v in x.items()}
                self.had = np.concatenate([self.had, x["index"]])
                away = self.held_out(x["opening"])
                if not self.only_earlier:
                    self.old.add({k: x[k][~away] for k in ROWS})
                self.held.append({k: x[k][away & x["own"]] for k in (*ROWS, "index")})
            else:
                name, n = x
                if kind == "failed":
                    say("could not read", n)
                    n = 0
                self.wait[name] -= 1
                self.count[name] = self.count.get(name, 0) + n
                if not self.wait[name]:
                    n = {"singles": self.singles, "families": self.families}.get(name, self.old).n
                    say(f"all {name} are read ({self.count.get(name, 0) / 1e9:.2f} GB): {n:,} positions")

    def look_for_new(self):
        """What Stockfish has valued since."""
        while True:
            for f in sorted(self.folder.glob("tempted_*.npz")):
                if f.name not in self.known:
                    self.known.add(f.name)
                    with np.load(f) as z:
                        self.valued += len(z["index"])
                    x = practice_rows(f)
                    self.new.add({k: x[k] for k in ROWS})
            time.sleep(5)

    def some_roots(self, n: int) -> dict | None:
        """n positions in which no moves were named yet (fewer, if there are no more)."""
        out = []
        while self.roots and n > 0:
            x = self.roots.pop(0)
            if len(x["tokens"]) > n:
                self.roots.insert(0, {k: v[n:] for k, v in x.items()})
                x = {k: v[:n] for k, v in x.items()}
            out.append(x)
            n -= len(x["tokens"])
        return {k: np.concatenate([o[k] for o in out]) for k in out[0]} if out else None

    def batch(self, shape, rng, pool: int = 1) -> dict | None:
        """Rows for one step: practice (one in eight at least from step 7 and earlier lessons, the others new), families, singles. pool: of the first two so many times as many,
        with a lot for each; the network takes those it can learn most from."""
        k, nf, ns = shape[0] * pool, shape[1] * pool, shape[2]
        if not self.old.n or any(self.wait.get(name) and not getattr(self, name).n for name in ("singles", "families")):
            return None                                          # nothing is taken off a shelf before there is something of everything
        new = self.new.draw(k - k // 8)
        old = self.old.draw(k - len(new["tokens"]) if new else k)
        parts = {"p": {c: np.concatenate([new[c], old[c]]) for c in ROWS} if new and old else old, "f": self.families.draw(nf), "s": self.singles.draw(ns)}
        if parts["s"] is None and not self.wait.get("singles"):  # DeepMind's files cannot be had: single moves of our own positions, or of earlier lessons
            x = self.families.draw(ns) or self.old.draw(ns)
            if x is not None:
                j = (rng.random(ns) * (x["moves"][:, :4] >= 0).sum(1)).astype(int)
                parts["s"] = {"tokens": x["tokens"], "move": np.maximum(x["moves"][np.arange(ns), j], 0), "value": x["value"][np.arange(ns), 1 + j]}
        if parts["f"] is None and not self.wait.get("families") and parts["p"]:             # our own positions cannot be read: rows that teach nothing in their place
            t = parts["p"]["tokens"][np.arange(nf) % k]
            parts["f"] = {"tokens": t, "legal": np.zeros((nf, 235), np.uint8), "moves": np.full((nf, data.KIDS), -1, np.int16), "value": np.full((nf, 1 + data.KIDS), np.nan, np.float32)}
        if any(x is None for x in parts.values()):
            return None
        b = {f"{c}_{name}": v for c, x in parts.items() for name, v in x.items()}
        for c in parts:
            t = b[f"{c}_tokens"]
            b[f"{c}_flip"] = (rng.random(len(t)) < 0.5) & (t[:, 64] == 0)
            if pool > 1 and c != "s":
                b[f"{c}_lot"] = rng.random(len(t), np.float32)
        return b


# ------------------------------------------------------------------ the lesson
def report(check: dict, win, rank) -> dict:
    """In step 7's numbers (scripts/train_base.py)."""
    from train_base import report as old
    return old({"value": check["value"], "over": check["over"]}, {"win": win, "rank": rank})


def size(done: float, hold: float = 0) -> float:
    """How large a step is, as a share of the largest, when so much of the lesson is done: it falls to nothing like a cosine, or stays as it is until `hold` and then falls in a straight line."""
    return min(1.0, (1 - done) / (1 - hold)) if hold else 0.5 * (1 + np.cos(np.pi * done))


def told(r: dict) -> str:
    return (f"error {r['error']:.4f}, between candidates {r['between candidates']:.4f}, replies {r['between replies']:.4f}, answers {r['between answers']:.4f}; one look gives "
            f"away {r['gives away']:.2f}; Stockfish's move among its first 4: {r['best move among 4']:.1f}%, same move {r['same move']:.1f}%")


def learn(a):
    out = paths.RUNS / a.run
    out.mkdir(parents=True, exist_ok=True)
    Path(a.folder).mkdir(parents=True, exist_ok=True)
    apart = kept_apart(a.roots, a.check)
    say(f"{len(apart):,} positions are kept apart")
    lib, shape = Library(a, apart), [int(x) for x in a.shape.split(",")]
    import jax

    from chessr.schoollearn import Averages, SchoolLearner
    devices = len(jax.devices())
    L = SchoolLearner(a.base, a.imagination, a.start, a.rules, a.precision, related=not a.plain, between=a.between, policy=a.policy, wide=a.wide, pool=a.pool, muon=a.muon)
    average = Averages([float(x) for x in a.averages.split(",")], L.m.same) if a.averages else None
    per_step = devices * (shape[0] * BOARDS + shape[1] * (1 + data.KIDS) + shape[2])
    say(f"{jax.devices()}: {per_step:,} boards a step, {sum(x.size for x in L.p) / 1e6:.1f} million weights learn")

    # what the devices look at besides the lesson is compiled meanwhile, one program after the other: while six of them were compiled at once, the machine ended the second wide night twice
    look = {"grade": a.look // devices * devices, "name": 8 * a.look // devices * devices, "glance": 8 * a.look // devices * devices}

    def prepare(*programs):
        for what, *rows in programs:
            try:
                L.prepare(what, *rows)
                say(f"ready to {what}")
            except Exception as e:
                say(f"cannot {what}: {e!r}"[:1500])
    n = look["grade"]
    programs = [("glance", np.zeros((8 * n, 68), np.uint8))] if a.workers and a.glance > 1 else []
    programs += [("name", np.zeros((8 * n, 68), np.uint8), np.zeros((8 * n, 235), np.uint8), np.zeros((8 * n, 2), np.float32))] if a.workers else []
    programs += [("grade", np.zeros((n, 68), np.uint8), np.zeros((n, 12), np.int16), np.zeros((n, BOARDS), np.int16))]
    last = threading.Thread(target=prepare, args=programs, daemon=True)
    last.start()
    threading.Thread(target=watch, daemon=True).start()

    rng, ready, over = np.random.default_rng(1), queue.Queue(8), threading.Event()

    def feed():
        try:
            while not over.is_set():
                b = lib.batch([x * devices * a.at_once for x in shape], rng, a.pool)
                if b is None:
                    time.sleep(0.5)
                    continue
                ready.put(L.spread(b, a.at_once))
        except Exception as e:                                    # shown by the lesson's loop
            ready.put(e)
    threading.Thread(target=feed, daemon=True).start()
    ends, check, history, best, stockfish = [T0 + 60 * x for x in a.until], None, [], None, None
    recent, i, begun, checks, named, last_named, t, said, steps_said = [], 0, 0, 0, len(list(Path(a.folder).glob("grown_*.npz"))), 0.0, None, time.time(), 0
    seen, checked, fell, earlier = 0, 0, False, out / "lesson.json"
    given = sum(len(np.load(f)["index"]) for f in Path(a.folder).glob("grown_*.npz"))                       # positions that went to Stockfish
    if Path(a.start).name == "last.npz" and earlier.exists():     # a second attempt: what was best stays until something is better, and a shorter lesson learns more slowly
        d = json.loads(earlier.read_text())
        history, best, seen = d["log"], d["best"], d["log"][-1]["boards"]
        a.lr *= max(1 - history[-1]["done"], 0.05) ** 0.5
        say(f"it goes on after {seen / 1e6:,.1f} million boards, best so far {best['between candidates']:.4f} between candidates; learning rate {a.lr:.1e}")

    def memory() -> str:
        use = jax.local_devices()[0].memory_stats() or {}
        return f"memory of a device: {use.get('peak_bytes_in_use', 0) / 1e9:.1f} of {use.get('bytes_limit', 0) / 1e9:.1f} GB"

    def measure(done):
        nonlocal best, check, checked
        if check is None:
            rows = {k: np.concatenate([x[k] for x in lib.held]) for k in lib.held[0]}
            order = np.unique(rows["index"], return_index=True)[1]                                          # the same ones every time
            order = np.random.default_rng(3).permutation(order)[:a.n_valid]
            check = {k: v[order] for k, v in rows.items()}
        checked = i
        ways = {"as it is": L.p, **({f"average over {w:g}": p for w, p in zip(average.widths, average.all)} if average and average.taken > 1 else {})}
        got = {}
        for way, p in ways.items():
            with L.being(p):
                got[way] = report(check, *L.look("grade", (check["tokens"], check["moves"], check["best"]), look["grade"]))
        r = {"step": i, "boards": seen + i * per_step, "minutes": round((time.time() - T0) / 60, 1), "done": done, "apart": L.apart(), **got["as it is"], **({"averages": {k: v for k, v in got.items() if k != "as it is"}} if len(got) > 1 else {})}
        first = min(got, key=lambda way: got[way]["between candidates"])
        better = best is None or got[first]["between candidates"] < best["between candidates"]
        history.append(r)
        say(f"== held out, {len(check['tokens']):,} positions, after {i:,} steps: {told(r)}{f'  kept ({first})' if better else ''}" + (f"  COPIES APART {r['apart']:.1e}" if r["apart"] > 1e-3 else ""))
        for way, x in r.get("averages", {}).items():
            say(f"   {way} of the way so far: {told(x)}")
        L.save(out / "last.npz")
        if better:
            best = {**r, **got[first], "weights": first}
            with L.being(ways[first]):
                L.save(out / "school.npz")
        if done >= 1:
            for k, (way, p) in enumerate(ways.items()):
                if k:
                    with L.being(p):
                        L.save(out / f"average_{average.widths[k - 1]:g}.npz")
        (out / "lesson.json").write_text(json.dumps({"settings": vars(a), "boards a step": per_step, "best": best, "log": history,
                                                     "shown": {k: getattr(lib, k).shown for k in ("singles", "families", "old", "new")},
                                                     "there": {k: getattr(lib, k).n for k in ("singles", "families", "old", "new")}, "read": lib.count}, indent=1))

    def show():
        """What the devices were doing while they were filmed. Nothing that goes wrong here may end the lesson."""
        from tpu_cost import measured
        try:
            jax.profiler.stop_trace()
            print(measured(out / "speed/film"), flush=True)
        except Exception as e:
            say(f"no film: {e!r}"[:600])

    def alive(times=1):
        """Ends the lesson if this is not called again in time. A device that runs out of memory can leave the others waiting for it for ever, without an
        error; this clock does not need Python to go on running."""
        faulthandler.dump_traceback_later(60 * a.patience * times, exit=True)

    # a step can be gone through in several ways that teach the same (--portions). They are compiled one after the other, beside the lesson, which begins with the first one that is
    # ready, times each of the others when it is, and stays with the fastest
    ways, cannot, pace, took, filming = [int(x) for x in a.portions.split(",")], set(), {}, [], False

    def compile(k, b):
        s = time.time()
        try:
            made = L.compile(k, b, np.zeros(a.at_once))
            say(f"ready for steps in {k} portions, after {time.time() - s:.0f}s")
        except Exception as e:
            cannot.add(k)
            return say(f"cannot do steps in {k} portions: {e!r}"[:1500])
        if a.film:
            try:                                                  # the program itself, to be read together with the film
                (out / "speed").mkdir(exist_ok=True)
                with gzip.open(out / f"speed/portions_{k}.hlo.gz", "wt", compresslevel=5) as f:
                    f.write(made.as_text())
                say(f"in {k} portions it needs {made.memory_analysis().temp_size_in_bytes / 1e9:.2f} GB a device for what is calculated in between")
            except Exception as e:
                say(f"nothing kept of the program: {e!r}"[:600])

    def aside(done, patience=1):
        """What the devices do besides the lesson: they name moves for Stockfish every now and then, and sooner if it would run out of work, and show how well the network does by now."""
        nonlocal named, last_named, given, stockfish, checks
        wait = time.time() - last_named
        if "name" in L._ready and lib.roots and (done < 0.97 or len(ends) > 1) and (wait > 60 * a.name_every or wait > 120 and given - lib.valued < a.name // 4 <= sum(len(x["tokens"]) for x in lib.roots)):
            x, s = lib.some_roots(a.name * (a.glance if "glance" in L._ready else 1)), time.time()
            if a.glance > 1 and "glance" in L._ready:              # of so many times as many positions those it is most in doubt about: Stockfish's time is better spent there
                d, lot, there = L.look("glance", (x["tokens"],), look["glance"])[0], np.random.default_rng((10, named)).random(len(x["tokens"])), len(x["tokens"])
                pick = np.sort(np.argsort(-(2 * np.log(np.maximum(d, 1e-4)) - np.log(-np.log(np.clip(lot, 1e-12, 1 - 1e-12)))))[:max(there // a.glance, 1)])
                x = {k: v[pick] for k, v in x.items()}
                say(f"glanced at {there:,} positions, {time.time() - s:.0f}s: mean doubt {d.mean():.4f}, about the {len(pick):,} chosen ones {d[pick].mean():.4f}")
            moves, chance = L.look("name", (x["tokens"], x["legal"], np.random.default_rng((8, named)).random((len(x["tokens"]), 2), np.float32)), look["name"])
            keep = (chance > 0.03) & (chance < 0.97) | (np.random.default_rng((9, named)).random(len(chance)) < 0.25)    # few that are as good as decided
            f = Path(a.folder) / f"grown_{named:03d}.npz"
            np.savez(f.with_name("growing.npz"), tokens=x["tokens"][keep], moves=moves[keep], index=(named + 1) * 10 ** 8 + np.flatnonzero(keep))
            os.replace(f.with_name("growing.npz"), f)
            say(f"named the moves that tempt it in {len(keep):,} positions, {time.time() - s:.0f}s; {keep.sum():,} of them go to Stockfish")
            named, last_named, given = named + 1, time.time(), given + int(keep.sum())
            alive(patience)
            if stockfish is None:
                stockfish = subprocess.Popen([sys.executable, "-u", __file__, "value", "--folder", str(a.folder), "--workers", str(a.workers), "--nodes", str(a.nodes),
                                              "--shard", str(a.shard), "--until", str(a.until[-1])], stdin=subprocess.DEVNULL, env={**os.environ, "SCHOOL_T0": str(T0), "JAX_PLATFORMS": "cpu"})
        if "grade" in L._ready and not lib.wait["practice"] and done >= checks / a.checks:
            measure(done)
            alive(patience)
            checks = int(done * a.checks) + 1
    alive(3 + len(ways))                                          # the first step has to be compiled, which takes longer than any other
    while True:
        try:
            b = ready.get(timeout=50 * a.patience)
        except queue.Empty:                                       # better to begin anew than to wait for the end of the job
            sys.exit(f"nothing to learn from for {50 * a.patience / 60:.0f} minutes; still to be read: {lib.wait}, there: singles {lib.singles.n}, families {lib.families.n}, practice {lib.old.n}")
        if isinstance(b, Exception):
            raise b
        if L.way is None:
            threading.Thread(target=lambda rows: [compile(k, rows) for k in ways], args=(b,), daemon=True).start()
            while not L.ways:
                if len(cannot) == len(ways):
                    sys.exit("no way to take a step")
                aside(0.0, 3 + len(ways))                         # the devices have nothing else to do yet, and Stockfish neither
                time.sleep(1)
        trying = next((k for k in list(L.ways) if k not in pace), None)
        if trying:                                                # on its own, so that neither the loader nor other work of the devices is in the numbers
            L.way = trying
            jax.block_until_ready((L.p, b))
        now = time.time()
        done = 0.0 if t is None else min(1.0, max((i - begun) / a.steps if a.steps else 0, (now - t) / max(ends[0] - t, 1)))
        if a.hold and done >= a.hold and not fell:                # the next lesson may go on from here, as if this one had not ended
            fell = True
            L.save(out / "level.npz")
            say(f"the steps become smaller from now on, after {i:,}; the weights as they are: {out / 'level.npz'}")
        recent.append(L.update(b, a.lr * np.minimum(1.0, (i - begun + 1 + np.arange(a.at_once)) / a.warmup) * size(done, a.hold)))
        if average:
            average.take(L.p)
        if trying:
            jax.block_until_ready((L.p, recent[-1]))
            took.append(time.time() - now)
            if len(took) >= a.calls:
                pace[trying] = float(np.median(took[1:])) / a.at_once
                say(f"steps in {trying} portions: {pace[trying] * 1e3:.0f} ms each, {per_step / pace[trying]:,.0f} boards a second")
                took.clear()
                L.way = min(pace, key=pace.get)
                if len(pace) + len(cannot) == len(ways):
                    say(f"the lesson goes on in {L.way} portions")
        i += a.at_once
        if a.crash_at and i >= abs(a.crash_at) and Path(a.start).name != "last.npz":
            if a.crash_at < 0:
                threading.Event().wait()                          # as if a device did not answer any more
            raise RuntimeError("a crash on purpose")
        if t is None:
            jax.block_until_ready(recent[-1])
            t = said = time.time()
            steps_said = i
            while len(ends) > 1 and ends[0] - t < 60 * a.shortest:
                ends.pop(0)                                       # too short a round to be worth it
            alive()
            say(f"the first step is done; {memory()}")
        if filming:                                               # where does a step's time go? The next lesson can be made faster if we know
            jax.block_until_ready(recent[-1])
            filming = show()
        elif a.film and len(pace) + len(cannot) == len(ways) and not (out / "speed/film").exists():        # once a job, whatever comes of it
            jax.block_until_ready(recent[-1])
            (out / "speed/film").mkdir(parents=True)
            try:
                from tpu_cost import film
                film(out / "speed/film")
                filming = True
            except Exception as e:
                say(f"no film: {e!r}"[:600])
        if len(recent) > 2:                                       # never more than two calls ahead of the devices
            jax.block_until_ready(recent[-3])
            alive()
        if time.time() - said > 60 * a.say_every or done >= 1:
            some = jax.device_get(recent[len(recent) % (len(recent) // 200 + 1)::len(recent) // 200 + 1])      # not all: thousands of single numbers take their time
            m = {k: float(np.mean([x[k] for x in some])) for k in some[0]}
            s = (i - steps_said) * per_step / (time.time() - said)
            say(f"step {i:,}, {i * per_step / 1e6:,.0f} million boards, {s:,.0f} a second: " + ", ".join(f"{k} {v:.4f}" for k, v in m.items()) +
                f" | shown/there in millions: singles {lib.singles.shown / 1e6:.1f}/{lib.singles.n / 1e6:.1f}, families {lib.families.shown / 1e6:.2f}/{lib.families.n / 1e6:.2f}, "
                f"earlier {lib.old.shown / 1e6:.2f}/{lib.old.n / 1e6:.2f}, new {lib.new.shown / 1e6:.3f}/{lib.new.n / 1e6:.3f} | {memory()}")
            if not np.isfinite(m["value"]):
                sys.exit("the lesson is not a number any more")
            recent, said, steps_said = [], time.time(), i
        aside(done)
        if done >= 1 and len(ends) == 1:
            break
        if done >= 1:                                             # everything is kept; if the machine is still there, the next round begins
            if checked != i:                                      # it could not be graded
                L.save(out / "last.npz")
            ends.pop(0)
            if average:
                average.taken = 0
            t, begun, checks, fell = time.time(), i, 1, False
            say(f"a round is over after {i:,} steps; the next one ends {(ends[0] - T0) / 60:.0f} minutes after the job began")
    over.set()
    alive()
    last.join(0 if checked else 600)
    if "grade" in L._ready and checked != i:
        measure(1.0)
    elif not checked:
        L.save(out / "school.npz")                                # better than nothing: the marks will tell
    if stockfish:
        try:
            stockfish.wait(120)                                   # it writes what it has
        except subprocess.TimeoutExpired:
            stockfish.kill()
    for p in lib.readers:
        p.terminate()
    say(f"the lesson is over: {i:,} steps, {(seen + i * per_step) / 1e6:,.0f} million boards in all; kept: what it was after {(best['boards'] if best else seen + i * per_step) / 1e6:,.1f} million")
    os._exit(0)                                                   # readers and threads have nothing left to do


# ------------------------------------------------------------------ Stockfish, meanwhile
def _start(nodes):
    import make_practice
    lower_priority(10)
    make_practice._start(nodes, 1, False)                         # a small memory is enough for so few nodes, and nobody asks for the later boards


def value(a):
    """Values the boards of the newest named positions first; what tempted the network an hour ago can wait."""
    from make_practice import _value
    folder, end, per = Path(a.folder), T0 + 60 * a.until[-1], 8
    piles, known, free = [], set(), threading.Semaphore(3 * a.workers)
    before = [np.load(f)["index"] for f in sorted(folder.glob("tempted_*.npz"))]                    # the lesson was interrupted and goes on

    def jobs():
        while time.time() < end:
            free.acquire()
            for f in sorted(folder.glob("grown_*.npz")):
                if f.name not in known:
                    known.add(f.name)
                    with np.load(f) as z:
                        todo = ~np.isin(z["index"], np.concatenate(before)) if before else slice(None)
                        piles.append([{k: z[k][todo] for k in z.files}, 0])
            while piles and piles[-1][1] >= len(piles[-1][0]["index"]):
                piles.pop()
            if not piles:
                free.release()
                time.sleep(3)
                continue
            d, i = piles[-1]
            piles[-1][1] += per
            yield d["index"][i:i + per], d["tokens"][i:i + per], d["moves"][i:i + per]
    rows, shard, t, said, done, boards, given = [], len(before), time.time(), time.time(), 0, 0, {}

    def noted():
        for j in jobs():
            given[int(j[0][0])] = j
            yield j

    def write():
        nonlocal rows, shard
        if rows:
            x = {k: np.concatenate([r[k] for r in rows]) for k in rows[0]}
            np.savez_compressed(folder / "writing.npz", **x)
            os.replace(folder / "writing.npz", folder / f"tempted_{shard:04d}.npz")                # not valued_*.npz: the checks look for held-out positions in those
            rows, shard = [], shard + 1
    with mp.get_context("spawn").Pool(a.workers, _start, (a.nodes,)) as pool:
        for i, (v, over, line, _) in pool.imap_unordered(_value, noted()):
            free.release()
            _, tokens, moves = given.pop(int(i[0]))
            rows.append({"index": i, "tokens": tokens, "moves": moves, "value": v, "over": over, "line": line[..., :1],
                         "opening": np.full(len(i), 99, np.uint32), "own": np.zeros(len(i), bool)})           # 99: of no opening that is held out
            done, boards = done + len(i), boards + int((np.isfinite(v) & ~over).sum())
            if len(rows) * per >= a.shard:
                write()
            if time.time() - said > 900:
                said = time.time()
                say(f"  Stockfish: {done:,} positions, {boards:,} boards, {boards / (said - t):,.0f} a second")
        write()
    say(f"  Stockfish valued {boards:,} boards of {done:,} positions, {boards / (time.time() - t):,.0f} a second")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["learn", "value"])
    ap.add_argument("--run", default="school")
    ap.add_argument("--base", default=str(paths.RUNS / "rl_long/last.keras"))
    ap.add_argument("--imagination", default=str(paths.RUNS / "imagine_gpu/winner"))
    ap.add_argument("--rules", default=str(paths.RUNS / "fair_rules/rules.npz"))
    ap.add_argument("--start", default=str(paths.RUNS / "practised/winner.npz"), help="the judge it begins as")
    ap.add_argument("--plain", action="store_true", help="without relations between squares, for comparison")
    ap.add_argument("--wide", action="store_true", help="twice as wide (step 9)")
    ap.add_argument("--muon", action="store_true", help="the matrices inside the network's blocks learn by Muon instead of AdamW, with the same learning rate")
    ap.add_argument("--averages", default="", help="running averages of the weights beside the lesson, each over such a share of the way so far: a,b (chessr/schoollearn.py). They are graded as well, and the best of all is kept")
    ap.add_argument("--pool", type=int, default=1, help="look at so many times as many positions of practice and families as a step has room for, and learn from those the network is in doubt about")
    ap.add_argument("--glance", type=int, default=1, help="the same for the new positions that Stockfish gets")
    ap.add_argument("--portions", default="1", help="a device goes through its rows of a step in so many portions (chessr/schoollearn.py); --shape has to be divisible by it. "
                    "Several, as in 8,4,1: whichever turns out to be the fastest")
    ap.add_argument("--calls", type=int, default=6, help="how many calls each of these ways is timed for; the first one does not count")
    ap.add_argument("--film", action="store_true", help="record what a device does during a few steps, and say where the time goes (scripts/tpu_cost.py)")
    ap.add_argument("--at-once", type=int, default=8, help="steps handed over to the devices in one go")
    ap.add_argument("--earlier", default="", help="where the tempted_*.npz and fetched.txt of earlier lessons are, any depth below; several: a,b. a:back: its files "
                    "from back to front, so that those come first that a lesson with `a` alone did not get to")
    ap.add_argument("--only-earlier", action="store_true", help="step 7's practice only serves to measure; what tempts the network comes from --earlier alone")
    ap.add_argument("--n-earlier", type=int, default=0, help="only so many of those files, of each folder (0: all)")
    ap.add_argument("--room-old", type=int, default=32_000_000, help="rows of step 7 and of earlier lessons, at most")
    ap.add_argument("--practice", default=str(paths.DATA / "kaggle"), help="where step 7's valued_*.npz are, any depth below; several: a,b")
    ap.add_argument("--shards", default=str(paths.DATA / "shards_v1"), help="where our own positions are, any depth below; several: a,b")
    ap.add_argument("--shard-files", default="train-*.tfrecord*")
    ap.add_argument("--n-shards", type=int, default=0, help="only so many of them (0: all)")
    ap.add_argument("--gigabytes", type=float, default=78, help="of DeepMind's files, at most, all attempts of a job together (0: none, single moves of our own positions instead)")
    ap.add_argument("--largest", type=float, default=1e4, help="only files up to so many megabytes")
    ap.add_argument("--n-files", type=int, default=0)
    ap.add_argument("--roots", default=str(paths.DATA / "practice/roots.npz"))
    ap.add_argument("--check", default=str(paths.EVAL / "longer/positions.json"))
    ap.add_argument("--folder", default=str(paths.DATA / "practice8"), help="named positions and what Stockfish says")
    ap.add_argument("--precision", default="float32")
    ap.add_argument("--shape", default="14,18,250", help="rows per device and step: practice (11 boards each), families (6), singles")
    ap.add_argument("--lr", type=float, default=2.8e-4)
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--hold", type=float, default=0, help="the steps stay as large as they are until so much of the lesson is done, and then become smaller in a straight line (0: they do so from the beginning, like a cosine)")
    ap.add_argument("--between", type=float, default=60.0)
    ap.add_argument("--policy", type=float, default=1.0)
    ap.add_argument("--until", default="520", help="minutes after the job began; the learning rate falls to zero by then. Several, as in 150,516: a round of the lesson ends at "
                    "each of them, with everything kept, and the next one begins; for a machine that may be taken away")
    ap.add_argument("--shortest", type=float, default=30, help="minutes; a round that would be shorter is left out, unless it is the last one")
    ap.add_argument("--steps", type=int, default=0, help="end a round after so many steps, if that is sooner")
    ap.add_argument("--crash-at", type=int, default=0, help="end with an error after so many steps, unless it begins from last.npz: to rehearse a second attempt (-n: stop answering after n steps)")
    ap.add_argument("--patience", type=float, default=20, help="minutes after which a lesson that does not go on is ended")
    ap.add_argument("--checks", type=int, default=16)
    ap.add_argument("--n-valid", type=int, default=12288)
    ap.add_argument("--look", type=int, default=2048, help="positions at a time, all devices together, when it is graded; eight times as many when it names moves")
    ap.add_argument("--say-every", type=float, default=3)
    ap.add_argument("--readers", type=int, default=20)
    ap.add_argument("--part", type=int, default=1_000_000, help="rows handed over at once")
    ap.add_argument("--ahead", type=float, default=1.5e8, help="singles read before they are needed")
    ap.add_argument("--room", type=int, default=42_000_000, help="families, at most")
    ap.add_argument("--room-new", type=int, default=36_000_000)
    ap.add_argument("--often", type=float, default=2.5, help="how often a new tempting position is shown, on average, at most")
    ap.add_argument("--root-share", type=float, default=0.06, help="in how many of DeepMind's positions the network may name moves that tempt it")
    ap.add_argument("--own-roots", type=float, default=0, help="the same for our own positions; for a lesson without DeepMind's files")
    ap.add_argument("--name", type=int, default=2_200_000, help="positions in which it names moves at a time")
    ap.add_argument("--name-every", type=float, default=35, help="minutes; sooner if Stockfish would run out of work")
    ap.add_argument("--workers", type=int, default=0, help="processors for Stockfish (0: no new boards)")
    ap.add_argument("--nodes", type=int, default=5000, help="Stockfish's, for a new board (scripts/check_labels.py)")
    ap.add_argument("--shard", type=int, default=40000)
    a = ap.parse_args()
    a.until = [float(x) for x in a.until.split(",")]
    try:
        {"learn": learn, "value": value}[a.what](a)
    except BaseException:                                         # readers and queues must not keep a failed lesson alive: the job begins anew
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)


if __name__ == "__main__":
    main()
