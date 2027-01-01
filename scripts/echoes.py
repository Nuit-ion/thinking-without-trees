"""Does the player carry over what it finds out in one line of a dream to the others? (docs/IMAGINATION.md, "Echoes".) A measurement; nothing is trained.

    python scripts/echoes.py think --record data/runs/eight_narrow --judge data/runs/school/school.npz --think configs/second.json --mistakes data/runs/eight_why_0,data/runs/eight_why_1 --run echoes
    python scripts/echoes.py read --record data/runs/eight_narrow --think configs/second.json --mistakes data/runs/eight_why_0,data/runs/eight_why_1 --run echoes

Every pictured board names its likeliest moves by itself. If a reply turns out to be strong after one of our moves, the boards of the other lines do not hear of it. Chess programs have used that for decades (killer moves,
the history heuristic), and KataGo corrects the network's value in one part of the search by what it has found out about similar places in another.

think: as scripts/think_longer.py, but the --wide likeliest moves of every board are kept as well, with their numbers (chessr/encoding.py); only the positions of some mistakes (scripts/check_mistakes.py) or a share of all.
read: an echo of a move at a board is how the same move (same side, same squares) did on the other boards of the same dream where it was pictured.
    1. The move that was missing in a real mistake: how often had it done well elsewhere, compared with the other moves that nobody looked at there?
    2. All boards on which six moves were pictured: does the echo tell which one is best, beyond the network's own chances? Learned on one half of the openings, tested on the other.
    3. The same for values: is the network wrong about a board in the same way as about others that the same move has led to?
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

import record_wider as rw  # noqa: E402
import think_longer as tl  # noqa: E402
from chessr import encoding as enc, paths, wider  # noqa: E402

GOOD = 0.02                                                         # a move does well if it is worse than the best one pictured there by no more than this


class Keeper:
    """`see` of scripts/record_wider.py, which also keeps the likeliest moves of every board it was asked about: their numbers and log chances."""

    def __init__(self, wide):
        self.wide, self.kept = wide, {}

    def __call__(self, bs, todo, ours, look):
        got = []

        def looking(tokens, ids):
            out = look(tokens, ids, whole=True)
            got.extend(zip(ids, out[4]))
            return out[:4]
        v, d, p, first = rw.see(bs, todo, ours, looking)
        for k, (ids, lp) in zip(np.flatnonzero(d > 0), got):        # no doubt: the game is over, and nobody was asked
            best = np.argsort(-lp[:len(ids)], kind="stable")[:self.wide]
            self.kept[todo[k]] = np.asarray(ids)[best], lp[best]
        return v, d, p, first


def moves_of(r, keep, turns) -> dict:
    """What the record of a Recorder does not say: which moves were pictured (reply, answer; -1: none), and the likeliest ones of every board, k and their log chances l: 0 of the candidates', 1 after their replies, 2 after our answers."""
    (n, T), K, W = r.x["at"].shape, r.K, keep.wide
    shapes = {"0": (n, K), "1": (n, T, 3), "2": (n, T, 3, 3)}
    x = {f"k{k}": np.full((*s, W), -1, np.int16) for k, s in shapes.items()} | {f"l{k}": np.full((*s, W), np.nan, np.float16) for k, s in shapes.items()}
    x |= {"reply": np.full((n, T, 3), -1, np.int16), "answer": np.full((n, T, 3, 3), -1, np.int16)}

    def put(k, at, key):
        ids, lp = keep.kept.get(key, ((), ()))
        x[f"k{k}"][at][:len(ids)], x[f"l{k}"][at][:len(ids)] = ids, lp
    for (i, j, q), path in r.ours.items():
        x["reply"][i, j, q] = enc.move_to_index(path[-1], not turns[i])
        put("1", (i, j, q), (i, path))
    for (i, b), (path, _) in r.last.items():
        if b < K:
            put("0", (i, b), (i, path))
        else:
            at = (i, *np.unravel_index(b - K, (T, 3, 3)))
            x["answer"][at] = enc.move_to_index(path[-1], turns[i])
            put("2", at, (i, path))
    return x


def wanted(folders) -> list:
    """The mistakes of scripts/check_mistakes.py."""
    return [x for f in folders.split(",") if f for x in json.loads((Path(f) / "mistakes.json").read_text())["mistakes"]]


def think(a):
    t0, (rule, _) = time.time(), wider.read_rule(a.think)
    rule, (share, shares) = replace(rule, enough=rule.enough * a.price), map(int, a.share.split("/"))
    with np.load(Path(a.record) / "positions.npz") as z:
        tokens, group = z["tokens"], z["group"]
    index = np.concatenate([np.load(f)["index"] for f in sorted(Path(a.record).glob("wider_*.npz"))])
    first = np.array(sorted({x["index"] for x in wanted(a.mistakes) if "missing" in x}), int)
    others = np.random.default_rng(8).permutation(index[(group[index] % 5 < 3) & ~np.isin(index, first)])
    mine = np.concatenate([first, others[:a.also if a.mistakes else None]])
    mine, look, out, longest = mine[share::shares][:a.n or None], rw.looker(a), paths.RUNS / a.run, 0.0
    out.mkdir(parents=True, exist_ok=True)
    for s in range(0, len(mine), a.block):
        t, i = time.time(), mine[s:s + a.block]
        if s and t - t0 + 1.15 * longest > 60 * a.until:
            print(f"[{(t - t0) / 60:.1f} min] time is over: {s:,} of {len(mine):,} positions", flush=True)
            break
        keep = Keeper(a.wide)
        r, about = tl.recorder(tokens[i], look, max(rule.candidates, 4), wider.DREAM + rule.each * a.rounds, see=keep)
        *_, (_, boards, _) = wider.loops(r.rec, rule, a.rounds)
        x = r.x | about | moves_of(r, keep, [enc.decode_board(k).turn for k in tokens[i]])
        most = int((r.x["at"] >= 0).sum(1).max())
        x = {k: v[:, :most] if k in ("at", "way", "w1", "e1", "q1", "w2", "e2", "p2", "k1", "l1", "k2", "l2", "reply", "answer") else v for k, v in x.items()}
        np.savez_compressed(out / f"echo_{share}_{s:05d}.npz", index=i, group=group[i], enough=rule.enough, rounds=a.rounds, **wider.packed(x))
        longest = max(longest, time.time() - t)
        print(f"[{(time.time() - t0) / 60:.1f} min] {s + len(i):,} of {len(mine):,} positions, {boards.mean():.0f} boards each; {boards.sum() / (time.time() - t):.0f} a second", flush=True)


def together(a):
    """The same by several processes, those among the graphics cards."""
    try:
        cards = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout.count("GPU ")
    except OSError:
        cards = 0
    each = -(-a.processes // max(cards, 1))
    run = [subprocess.Popen([sys.executable, "-u", __file__, *sys.argv[1:], "--processes", "1", "--share", f"{k}/{a.processes}"], stdin=subprocess.DEVNULL, env={
        **os.environ, "XLA_PYTHON_CLIENT_MEM_FRACTION": f"{0.9 / each:.2f}", **({"CUDA_VISIBLE_DEVICES": str(k % cards)} if cards else {})}) for k in range(a.processes)]
    sys.exit(any([p.wait() for p in run]))


class Board:
    """One pictured board: our win chance as the network sees it at once (own) and after all the thinking (last), its doubt; its likeliest moves and their log chances; the boards after the moves pictured there, by their numbers."""
    __slots__ = ("ours", "own", "last", "doubt", "moves", "logs", "next")

    def __init__(self, ours, own, last, doubt, moves, logs):
        self.ours, self.own, self.last, self.doubt, self.next = ours, own, last, doubt, {}
        n = int((moves >= 0).sum())
        self.moves, self.logs = moves[:n].tolist(), logs[:n].astype(float).tolist()

    def worth(self) -> dict:
        """Every move pictured here -> what it is worth to the side that makes it."""
        return {m: b.last if self.ours else -b.last for m, b in self.next.items()}


def tree(x, i, m, s, names, slots) -> dict:
    """All boards of one dream: the numbers of the moves that lead there -> Board."""
    K, boards, at = s.begun.shape[1] - wider.NINE * m.at.shape[1], {}, {}
    for c in range(K):
        if np.isfinite(m.v[i, c]):
            at[c] = (int(x["moves"][i, c]),)
            boards[at[c]] = Board(False, m.v[i, c], s.last[i, c], m.d[i, c], x["k0"][i, c], x["l0"][i, c])
    for t in np.flatnonzero(m.at[i] >= 0):
        start, k = at[int(m.at[i, t])], slots[i, t]
        for r in np.flatnonzero(np.isfinite(m.v1[i, t])):
            path = (*start, int(x["reply"][i, k, r]))
            if path not in boards:
                boards[path] = boards[start].next[path[-1]] = Board(True, m.v1[i, t, r], m.v1[i, t, r], m.d1[i, t, r], x["k1"][i, k, r], x["l1"][i, k, r])
            for a in range(3):
                b = K + wider.NINE * t + 3 * r + a
                if np.isfinite(m.v[i, b]):
                    at[b] = (*path, int(x["answer"][i, k, r, a]))
                    boards[at[b]] = boards[path].next[at[b][-1]] = Board(False, m.v[i, b], s.last[i, b], m.d[i, b], x["k2"][i, k, r, a], x["l2"][i, k, r, a])
    for b in boards.values():
        if b.ours and b.next:
            b.last = max(y.last for y in b.next.values())
    return boards


def trees(folder, think):
    """(index, opening, tree) of every position."""
    rule, _ = wider.read_rule(think)
    for f in sorted(Path(folder).glob("echo_*.npz")):
        with np.load(f) as z:
            x = wider.unpacked({k: z[k] for k in z.files})
        rec, r = wider.Record(x), replace(rule, enough=float(x["enough"]))
        *_, (s, _, m) = wider.loops(rec, r, int(x["rounds"]))
        s, names = wider.in_the_end(m, s, r), pictured(rec, m)
        slots = rec.known(np.where(m.at >= 0, names[np.arange(rec.n)[:, None], np.maximum(m.at, 0)], -1), m.way)
        for i in range(rec.n):
            yield int(x["index"][i]), int(x["group"][i]), tree(x, i, m, s, names, slots)


def pictured(rec, m):
    from check_mistakes import pictured
    return pictured(rec, m)


def echoes(boards) -> dict:
    """(ours, move) -> where it was pictured: [(path of the board, how much better off its side is than the network thought at once, than with the best other move pictured there)]."""
    out = defaultdict(list)
    for path, b in boards.items():
        w = b.worth()
        own = b.own if b.ours else -b.own
        for m, y in w.items():
            out[b.ours, m].append((path, y - own, y - max((v for k, v in w.items() if k != m), default=y)))
    return out


def heard(echo, ours, move, path) -> list:
    """The echoes of a move at a board: not those of the board itself, nor of boards behind it."""
    return [e for e in echo.get((ours, move), ()) if e[0][:len(path)] != path]


def features(es) -> list:
    """Of the echoes of a move: was it pictured elsewhere at all? did it do well anywhere, and on what share of the boards? how much better than thought was its side off, on average and at best?"""
    if not es:
        return [0, 0, 0, 0, 0]
    good = [e[2] >= -GOOD for e in es]
    return [1, float(any(good)), float(np.mean(good)), float(np.mean([e[1] for e in es])), float(max(e[1] for e in es))]


NAMES = ("pictured elsewhere", "did well anywhere", "share of boards where it did well", "better than thought, on average", "better than thought, at best")


def fit(X, which, yes, steps=60, ridge=1.0):
    """The best of each set of moves, by chance exp(X w): X (rows, features), which: the set of each row (0, 1, ...), yes: is it the best one. Newton's way. -> w"""
    w, n = np.zeros(X.shape[1]), which.max() + 1
    for _ in range(steps):
        p = np.exp(X @ w - np.maximum.reduceat(X @ w, np.searchsorted(which, np.arange(n)))[which])
        p /= np.bincount(which, p)[which]
        mean = np.stack([np.bincount(which, p * c) for c in X.T], 1)[which]
        H = (X - mean).T @ ((X - mean) * p[:, None]) + ridge * np.eye(len(w))
        step = np.linalg.solve(H, X.T @ (yes - p) - ridge * w)
        w += step
        if np.abs(step).max() < 1e-6:
            break
    return w


def told(X, which, yes, w):
    """log chance of the best one in each set, and its place in the order"""
    y = X @ w
    top = np.maximum.reduceat(y, np.searchsorted(which, np.arange(which.max() + 1)))
    total = np.log(np.bincount(which, np.exp(y - top[which]))) + top
    best = np.flatnonzero(yes)
    return y[best] - total, np.bincount(which, y > y[best][which]).astype(int) + 1


def behind(b):
    """What the boards after the moves pictured here say about it, without its own word."""
    return (max if b.ours else min)(y.last for y in b.next.values())


def about_mistakes(lost):
    """lost: of every mistake its opening, what is known about it, and (is it the missing one, log chance, features) of the likely moves that nobody had looked at on that board."""
    yes = np.array([f for *_, r in lost for hit, _, f in r if hit])
    no, chance = (np.array([y[k] for *_, r in lost for y in r if not y[0]]) for k in (2, 1))
    cost, chance = np.array([x["loss"] for _, x, _ in lost]), np.exp(chance)
    print(f"   {len(lost)} missing moves, {len(no):,} others")
    for k, name in enumerate(NAMES):
        print(f"     {name:36s} missing {yes[:, k].mean():6.3f} (by what they cost {(yes[:, k] * cost).sum() / cost.sum():6.3f}), others {no[:, k].mean():6.3f} (by their chance {(no[:, k] * chance).sum() / chance.sum():6.3f})")
    place = np.array([sum(lp > next(q for hit, q, _ in r if hit) for _, lp, _ in r) + 1 for *_, r in lost])
    print(f"     by the network's chances the missing one comes next in {100 * np.mean(place == 1):.0f}%, among the next three in {100 * np.mean(place <= 3):.0f}%", flush=True)


def about_six(sets):
    """sets: of every board with six moves pictured its opening, whose move it is, and (is it the best one, log chance, features) of the six."""
    from try_thinking import interval
    group, which, ours = np.array([g for g, *_ in sets]), np.repeat(np.arange(len(sets)), 6), np.array([o for _, o, _ in sets])
    yes, lp, F = (np.array([y[k] for *_, r in sets for y in r], float) for k in range(3))
    learn, out = group % 2 == 0, {}
    for side, where in (("both sides", ours | ~ours), ("our moves", ours), ("their moves", ~ours)):
        l, t = learn & where, ~learn & where
        if min(l.sum(), t.sum()) < 20:
            continue
        said = []
        for X in (lp[:, None], np.concatenate([lp[:, None], F], 1)):
            w = fit(X[l[which]], np.repeat(np.arange(l.sum()), 6), yes[l[which]])
            said.append((*told(X[t[which]], np.repeat(np.arange(t.sum()), 6), yes[t[which]], w), w))
        (plain, before, _), (echo, after, w) = said
        out[side] = d = interval(echo - plain, group[t])
        print(f"   {side}, {t.sum():,} boards: log chance of the best one {plain.mean():.4f}, with the echo {d[0]:+.4f} [{d[1]:+.4f}, {d[2]:+.4f}]; among the first three {100 * (before <= 3).mean():.1f}% and {100 * (after <= 3).mean():.1f}%; "
              f"weights {w.round(2).tolist()}", flush=True)
    return out


def read(a):
    from try_thinking import interval
    missing = {}
    for x in wanted(a.mistakes):
        if "missing" in x:
            b, path = enc.chess.Board(x["board"]), []
            for u in [x["judged worse"], *x["line"]][:x["half-move"]]:
                path.append(enc.move_to_index(enc.chess.Move.from_uci(u), b.turn))
                b.push_uci(u)
            missing[x["index"]] = tuple(path[:-1]), path[-1], x
    lost, sets, values, n = [], [], [], 0
    for index, group, boards in trees(paths.RUNS / a.run, a.think):
        echo, led, n = echoes(boards), defaultdict(list), n + 1
        for path in boards:
            led[len(path) % 2, path[-1]].append(path)

        def asked(b, path, moves, hit):
            return [(m == hit, lp, features(heard(echo, b.ours, m, path))) for m, lp in moves]
        if index in missing and missing[index][0] in boards:
            path, move, x = missing[index]
            b = boards[path]
            rest = [(m, lp) for m, lp in zip(b.moves, b.logs) if m not in b.next]
            if move in dict(rest):
                lost.append((group, x, asked(b, path, rest, move)))
        for path, b in boards.items():
            if len(b.moves) >= 6 and all(m in b.next for m in b.moves[:6]):
                w = b.worth()
                sets.append((group, b.ours, asked(b, path, list(zip(b.moves, b.logs))[:6], max(b.moves[:6], key=w.get))))
            if b.next:                                              # boards to which the same move of the same side has led, none in front of or behind this one
                same = [boards[p].own - behind(boards[p]) for p in led[len(path) % 2, path[-1]] if boards[p].next and p[:len(path)] != path and path[:len(p)] != p]
                values.append((group, b.own - behind(b), np.mean(same) if same else np.nan))
    print(f"{n:,} dreams, {len(values):,} boards with a thought, {len(sets):,} of them with six moves pictured", flush=True)
    print("1. the move that was missing in a real mistake, and the other likely moves of the same board that nobody had looked at either")
    for causes in (("second look", "not proposed"), ("not reached",)):
        some = [y for y in lost if y[1]["cause"] in causes]
        if some:
            print(f"   {' or '.join(causes)}:")
            about_mistakes(some)
    print("2. which of six pictured moves is best? learned on the openings with even numbers, tested on the others")
    about_six(sets)
    v = np.array(values, float)
    g, e, same = v[np.isfinite(v[:, 2])].T
    l = g % 2 == 0
    if min(l.sum(), (~l).sum()) > 10:
        c = (e[l] * same[l]).sum() / max((same[l] ** 2).sum(), 1e-12)
        d = 100 * (1 - np.array(interval(e[~l] ** 2 - (e[~l] - c * same[~l]) ** 2, g[~l].astype(int))) / (e[~l] ** 2).mean())
        print(f"3. {len(e):,} boards with another one to which the same move has led: the network is off by the same way ({np.corrcoef(e, same)[0, 1]:+.3f} alike); taking {c:.2f} of that away leaves {d[0]:.1f}% of the squared error "
              f"[{d[2]:.1f}, {d[1]:.1f}] on the openings with odd numbers", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["think", "read"])
    ap.add_argument("--record", default="", help="the folder with positions.npz and wider_*.npz: which positions")
    ap.add_argument("--think", required=True)
    ap.add_argument("--mistakes", default="", help="folders with mistakes.json; with think: these positions first")
    ap.add_argument("--also", type=int, default=0, help="with think and --mistakes: so many others, drawn by lot")
    ap.add_argument("--processes", type=int, default=1)
    ap.add_argument("--run", default="echoes")
    ap.add_argument("--judge", default="")
    ap.add_argument("--price", type=float, default=1.0)
    ap.add_argument("--rounds", type=int, default=12)
    ap.add_argument("--wide", type=int, default=16)
    ap.add_argument("--share", default="0/1")
    ap.add_argument("--n", type=int, default=0)
    ap.add_argument("--block", type=int, default=64)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--until", type=float, default=1e9)
    ap.add_argument("--base", default=str(paths.RUNS / "rl_long/last.keras"))
    ap.add_argument("--imagination", default=str(paths.RUNS / "imagine_gpu/winner"))
    ap.add_argument("--precision", default="float32")
    a = ap.parse_args()
    {"think": think if a.processes == 1 else together, "read": read}[a.what](a)


if __name__ == "__main__":
    main()
