"""A second judge for the dreams (docs/IMAGINATION.md, step 4).

    python scripts/train_judge.py games --out data/judge                    # here: which games, which positions are kept apart
    python scripts/train_judge.py grow  --out data/judge --roots 300000     # the dream of every root: 21 boards
    python scripts/train_judge.py label --out data/judge --minutes 100      # Stockfish values them, roots in random order
    python scripts/train_judge.py train --out data/judge --minutes 150
    python scripts/train_judge.py test  --out data/judge                    # mark 1; writes test.json

Out: games.jsonl.gz, keep_apart.txt, boards.npz, labels.npy, judge.npz (the weights kept), log.jsonl, test.json.
"""
from __future__ import annotations

import argparse
import gzip
import json
import multiprocessing
import os
import sys
import time
import zlib
from pathlib import Path

os.environ["KERAS_BACKEND"] = "jax"
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import chess  # noqa: E402
import chess.engine  # noqa: E402
import numpy as np  # noqa: E402

from chessr import encoding as enc  # noqa: E402
from chessr import paths  # noqa: E402

OWN = ("wins_check_A", "wins_check_C", "wins_C_vs_start", "planner_none_vs_rule", "dreams_r20_one_look", "dreamer_sf")
APART = ("wins_A_vs_start", "wins_C_vs_A")                     # the games behind step 3d's test
VALID = 3                                                      # percent of games held out


def key(b: chess.Board) -> str:
    return " ".join(b.fen().split()[:4])


def board(fen, moves=()):
    b = chess.Board(fen + " 0 1" if len(fen.split()) == 4 else fen)
    for u in moves:
        b.push_uci(u)
    return b


def held_out(game: str) -> bool:
    return zlib.crc32(game.encode()) % 100 < VALID


# ------------------------------------------------------------------ games (here)
def games(a, out):
    test = json.loads((paths.EVAL / "longer/positions.json").read_text())
    apart = {key(board(x["fen"], x["moves"])) for part in test.values() for x in part}
    for x in test["collapses"]:                               # and the board after the bad move
        apart.add(key(board(x["fen"], x["moves"] + [x["played"]])))
    n = {}
    with gzip.open(out / "games.jsonl.gz", "wt") as f:
        for name in OWN + ("rl_long_50k",):
            for p in sorted((paths.MATCHES / name).glob("*.jsonl.gz")):
                with gzip.open(p, "rt") as g:
                    for i, r in enumerate(map(json.loads, g)):
                        f.write(json.dumps({"game": f"{name}/{p.stem}/{i}", "own": name in OWN, "fen": r["fen"], "moves": r["moves"]}) + "\n")
                        n[name] = n.get(name, 0) + 1
    (out / "keep_apart.txt").write_text("\n".join(sorted(apart)))
    print(n, len(apart), "positions kept apart")


# ------------------------------------------------------------------ grow
def grow(a, out):
    """Roots: every position of our own dreaming games, the rest from one-look games. Then the dream of each."""
    from chessr.judgelearn import JudgeLearner, legal_ids, tokens_of
    rng = np.random.default_rng(0)
    apart = set((out / "keep_apart.txt").read_text().splitlines())
    own, other = [], []
    with gzip.open(out / "games.jsonl.gz", "rt") as f:
        for r in map(json.loads, f):
            (own if r["own"] else other).append(r)
    rng.shuffle(other)
    roots, seen = [], set()
    for r in own + other:
        moves = r["moves"].split()
        steps = range(len(moves)) if r["own"] else sorted(rng.choice(len(moves), min(len(moves), 6), replace=False)) if moves else []
        b = board(r["fen"])
        ks = set(steps)
        for k in range(len(moves)):
            if k in ks and b.legal_moves.count() > 0:
                h = key(b)
                if h not in apart and (h, r["game"]) not in seen:
                    seen.add((h, r["game"]))
                    roots.append((r["game"], r["fen"], moves[:k]))
            b.push_uci(moves[k])
        if len(roots) >= a.roots:
            break
    roots = roots[:a.roots]
    print(len(roots), "roots,", sum(r[0].split("/")[0] in OWN for r in roots), "from our own dreaming games", flush=True)
    J = JudgeLearner(a.base, a.imagination, a.precision)
    B, t = 512, time.time()
    rows = {k: [] for k in ("root", "depth", "path", "fen")}
    toks, games_of = [], []
    for i in range(0, len(roots), B):
        if a.grow_minutes and time.time() - t > 60 * a.grow_minutes:
            print(f"  out of time: keeping the first {i} roots", flush=True)
            break
        part = roots[i:i + B]
        bs = [board(f, m) for _, f, m in part]
        tk, lg = tokens_of(bs), legal_ids(bs)
        pad = -len(bs) % 64
        x = J.grow(np.concatenate([tk, np.repeat(tk[-1:], pad, 0)]), np.concatenate([lg, np.repeat(lg[-1:], pad, 0)]))
        for j, b in enumerate(bs):
            r = i + j
            toks.append(tk[j])
            games_of.append(part[j][0])

            def add(c, d, path):
                rows["root"].append(r), rows["depth"].append(d), rows["fen"].append(c.fen())
                rows["path"].append(path + [-1] * (3 - len(path)))
            add(b, 0, [])
            for c in range(x["move"].shape[1]):
                m1 = int(x["move"][j, c])
                if m1 < 0:
                    continue
                b1 = b.copy(stack=False)
                b1.push(enc.index_to_move(m1, b.turn))
                add(b1, 1, [m1])
                if b1.is_game_over(claim_draw=False):
                    continue
                for q in range(x["replies"].shape[2]):
                    m2 = int(x["replies"][j, c, q])
                    mv2 = enc.index_to_move(m2, b1.turn)
                    if mv2 not in b1.legal_moves:
                        continue
                    b2 = b1.copy(stack=False)
                    b2.push(mv2)
                    add(b2, 2, [m1, m2])
                    if b2.is_game_over(claim_draw=False):
                        continue
                    m3 = int(x["best"][j, c, q])
                    mv3 = enc.index_to_move(m3, b2.turn)
                    if mv3 in b2.legal_moves:
                        b3 = b2.copy(stack=False)
                        b3.push(mv3)
                        add(b3, 3, [m1, m2, m3])
        if (i // B) % 50 == 0:
            print(f"  {i + len(part)} roots, {len(rows['root'])} boards, {time.time() - t:.0f}s", flush=True)
    np.savez(out / "boards.npz", tokens=np.stack(toks), game=np.array(games_of), root=np.array(rows["root"], np.int32),
             depth=np.array(rows["depth"], np.int8), path=np.array(rows["path"], np.int16), fen=np.array(rows["fen"]))
    print(len(rows["root"]), "boards", f"{time.time() - t:.0f}s", flush=True)


# ------------------------------------------------------------------ label
ENGINE = None


def value_for_mover(fen: str, nodes: int) -> float:
    """Expected score for the side to move; rules first."""
    global ENGINE
    b = chess.Board(fen)
    if b.is_checkmate():
        return 0.0
    if b.is_stalemate() or b.is_insufficient_material():
        return 0.5
    if ENGINE is None:
        ENGINE = chess.engine.SimpleEngine.popen_uci(str(paths.stockfish_path()))
        ENGINE.configure({"Threads": 1, "Hash": 16})
    s = ENGINE.analyse(b, chess.engine.Limit(nodes=nodes), game=object())["score"].pov(b.turn).score(mate_score=10000)
    return float(1 / (1 + 10 ** (-np.clip(s, -3000, 3000) / 400)))


def label_root(job):
    idx, fens, nodes = job
    return idx, [value_for_mover(f, nodes) for f in fens]


def label(a, out):
    d = np.load(out / "boards.npz")
    root, fen = d["root"], d["fen"]
    lab = np.load(out / "labels.npy") if (out / "labels.npy").exists() else np.full(len(root), np.nan, np.float32)
    start = np.r_[0, np.flatnonzero(np.diff(root)) + 1, len(root)]
    order = np.random.default_rng(1).permutation(len(start) - 1)
    jobs = [(np.arange(start[r], start[r + 1]), list(fen[start[r]:start[r + 1]]), a.nodes) for r in order
            if np.isnan(lab[start[r]:start[r + 1]]).any()]
    workers = a.workers or max(1, (os.cpu_count() or 2) - 2)
    print(f"{len(jobs)} roots to value with {workers} workers", flush=True)
    t, done = time.time(), 0
    pool = multiprocessing.Pool(workers)
    try:
        for idx, v in pool.imap_unordered(label_root, jobs, chunksize=4):
            lab[idx] = v
            done += 1
            if done % 2000 == 0:
                np.save(out / "labels.npy", lab)
                print(f"  {done} roots, {np.isfinite(lab).sum()} boards, {time.time() - t:.0f}s", flush=True)
            if time.time() - t > 60 * a.minutes:
                break
    finally:
        pool.terminate()
    np.save(out / "labels.npy", lab)
    print(f"valued {np.isfinite(lab).sum()} of {len(lab)} boards, {time.time() - t:.0f}s", flush=True)


# ------------------------------------------------------------------ train
def data(out):
    d = dict(np.load(out / "boards.npz"))
    lab = np.load(out / "labels.npy")
    over = np.array([chess.Board(f).is_game_over(claim_draw=False) for f in d["fen"]]) if not (out / "over.npy").exists() else np.load(out / "over.npy")
    np.save(out / "over.npy", over)
    valid_game = np.array([held_out(g) for g in d["game"]])
    v = valid_game[d["root"]]
    use = np.isfinite(lab) & ~over
    return d, lab, use & ~v, use & v


def train(a, out):
    from chessr.judgelearn import JudgeLearner
    d, lab, tr, va = data(out)
    tr, va = np.flatnonzero(tr), np.flatnonzero(va)
    rng = np.random.default_rng(2)
    if len(va) < 64:                                  # a tiny trial: too few games to hold some out
        va = tr[:256]
    va = np.sort(rng.choice(va, min(len(va), a.n_valid), replace=False))
    chunk = 512 if len(va) >= 512 else 64
    va = va[:len(va) // chunk * chunk]
    print(f"{len(tr)} boards to learn from, {len(va)} held out", flush=True)
    J = JudgeLearner(a.base, a.imagination, a.precision, lr=a.lr)

    def batch(i):
        return {"tokens": d["tokens"][d["root"][i]], "path": d["path"][i], "target": lab[i].astype(np.float32)}

    def check():
        got = [J.judge(**{k: v for k, v in batch(va[i:i + chunk]).items() if k != "target"}) for i in range(0, len(va), chunk)]
        old, new = (np.concatenate(x) for x in zip(*got))
        t, dep = lab[va], d["depth"][va]
        r = {"old": float(np.mean((old - t) ** 2)), "new": float(np.mean((new - t) ** 2))}
        for k in range(4):
            w = dep == k
            r[f"new_{k}"], r[f"old_{k}"] = float(np.mean((new[w] - t[w]) ** 2)), float(np.mean((old[w] - t[w]) ** 2))
        return r
    best, t, step, log = None, time.time(), 0, open(out / "log.jsonl", "a")
    first = check()
    print("held out, squared error of the win chance:", {k: round(v, 5) for k, v in first.items()}, flush=True)
    while True:
        m = J.update(batch(rng.choice(tr, a.batch)))
        step += 1
        if step % a.every == 0 or time.time() - t > 60 * a.minutes:
            r = {**check(), "step": step, "epochs": step * a.batch / len(tr), "minutes": (time.time() - t) / 60,
                 **{k: float(v) for k, v in J._jax.device_get(m).items()}}
            log.write(json.dumps(r) + "\n")
            log.flush()
            better = best is None or r["new"] < best[0]
            print(f"step {step} ({r['epochs']:.2f} passes, {r['minutes']:.0f} min): held out {r['new']:.5f} (old judge {r['old']:.5f}), "
                  f"after 3 half-moves {r['new_3']:.5f} ({r['old_3']:.5f}); training error {r['error']:.4f}{'  kept' if better else ''}", flush=True)
            if better:
                best = (r["new"], step)
                J.save(out / "judge.npz")
            elif step - best[1] >= a.patience * a.every:
                print("no better for a while: stop", flush=True)
                break
            if time.time() - t > 60 * a.minutes:
                break
    print("kept the weights of step", best[1], flush=True)


# ------------------------------------------------------------------ test
def test(a, out):
    """Mark 1: planner A on the 2,000 fresh positions of step 3d, scoring with the old and the new judge."""
    from chessr.judgelearn import legal_ids, tokens_of
    from chessr.planlearn import PlanLearner
    two = bool(a.planner_new)                  # step 4b: the relearned planner reads the new judge, planner A the old one
    arms = {"A": (0, False, a.planner), **({"B": (0, False, a.planner_new)} if two else {})}
    L = PlanLearner(a.base, a.imagination, arms, a.precision, valuer=a.judge or str(out / "judge.npz"))
    new_fz = L.m.fz
    old_fz = {k: v for k, v in new_fz.items() if k != "valuer"}
    T = json.loads((Path(a.check) / "positions.json").read_text())["fresh"][:a.n_test]
    lab = json.loads((Path(a.check) / "labels.json").read_text())[:a.n_test]
    sf = np.full((len(T), 4), np.nan)
    for i, r in enumerate(lab):
        sf[i, :len(r)] = r
    bs = [board(x["fen"], x["moves"]) for x in T]
    tk, lg = tokens_of(bs), legal_ids(bs)
    pad = -len(bs) % 64
    tk, lg = np.concatenate([tk, np.repeat(tk[-1:], pad, 0)]), np.concatenate([lg, np.repeat(lg[-1:], pad, 0)])
    n, res, ok = len(bs), {}, np.ones(len(bs), bool)
    jax = L._jax
    tree = jax.jit(lambda fz, t, l: L.m.tree(L.m.tv, fz, t, l, jax.numpy.zeros((t.shape[0], 8, 2), jax.numpy.uint32)))
    col = [{u: j for j, u in enumerate(x["candidates"])} for x in T]

    def worth(i, m):
        """Stockfish's value of move id m in position i (nan if it is not one of the 4 it valued)."""
        j = col[i].get(enc.index_to_move(int(m), bs[i].turn).uci())
        return np.nan if j is None else sf[i, j]
    qs = {}
    for name, fz in (("old", old_fz), ("new", new_fz)):
        arm = np.full(64, int(two and name == "new"), np.int32)
        got, qs[name] = {"planner": [], "rule": []}, []
        for i in range(0, len(tk), 64):
            r = L.act(tk[i:i + 64], lg[i:i + 64], np.zeros((64, 8, 2), np.uint32), np.zeros((64, 0, 256), np.float32),
                      arm, greedy=True, fz=fz)
            x = jax.device_get(tree(fz, tk[i:i + 64], lg[i:i + 64]))
            got["planner"] += list(r[0])
            qs[name].append(np.where(x["ok"], x["q"], np.nan))
            got["rule"] += list(x["move"][np.arange(64), np.where(x["ok"], x["q"] + 0.02 * x["logp"], -np.inf).argmax(-1)])
        if name == "old":
            planner_old = got["planner"]
        for who, mv in got.items():
            v = np.array([worth(i, m) for i, m in enumerate(mv[:n])])
            ok &= np.isfinite(v)
            res[f"{who}_{name}"] = np.nanmax(sf, 1) - v
    dq = np.abs(np.concatenate(qs["new"]) - np.concatenate(qs["old"]))[:n]
    print(f"{ok.sum()} of {n} positions: every choice among the 4 moves Stockfish valued; the judges' outcomes differ by "
          f"{np.nanmean(dq):.4f} on average, the planner's move by {np.mean(np.array(got['planner'][:n]) != np.array(planner_old[:n])):.1%}", flush=True)
    res = {k: v[ok] for k, v in res.items()}
    n = int(ok.sum())
    rng = np.random.default_rng(0)
    boot = rng.integers(0, n, (10000, n))
    report = {}
    for who in ("planner", "rule"):
        old, new = res[f"{who}_old"], res[f"{who}_new"]
        g = (old - new)[boot].mean(1)
        report[who] = {"old": float(old.mean() * 100), "new": float(new.mean() * 100), "gain": float((old - new).mean() * 100),
                       "ci95": [float(x * 100) for x in np.percentile(g, [2.5, 97.5])], "share": float((old - new).mean() / old.mean())}
        print(f"{who}: gives away {old.mean() * 100:.2f} per 100 moves with the old judge, {new.mean() * 100:.2f} with the new; "
              f"gain {report[who]['gain']:+.2f} {np.round(report[who]['ci95'], 2).tolist()} ({report[who]['share']:+.0%})", flush=True)
    p = report["planner"]
    report["passed"] = bool(p["share"] >= 0.10 and p["ci95"][0] > 0)
    print("MARK 1 (planner A gives away at least 10% less, interval above 0):", "PASSED" if report["passed"] else "FAILED", flush=True)
    (out / (a.report or "test.json")).write_text(json.dumps(report, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["games", "grow", "label", "train", "test"])
    ap.add_argument("--out", default=str(paths.DATA / "judge"))
    ap.add_argument("--base", default=str(paths.RUNS / "rl_long/last.keras"))
    ap.add_argument("--imagination", default=str(paths.RUNS / "imagine_gpu/winner"))
    ap.add_argument("--planner", default=str(paths.RUNS / "plan_wins/A.npz"))
    ap.add_argument("--check", default=str(paths.EVAL / "longer"), help="step 3d's positions.json and labels.json")
    ap.add_argument("--planner-new", help="test: a planner that reads the new judge (step 4b); planner A keeps the old one")
    ap.add_argument("--judge", help="test: the new judge's weights (default: <out>/judge.npz)")
    ap.add_argument("--report", help="test: file name for the result (default test.json)")
    ap.add_argument("--precision", default="float32")
    ap.add_argument("--roots", type=int, default=300000)
    ap.add_argument("--nodes", type=int, default=30000)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--minutes", type=float, default=60)
    ap.add_argument("--grow-minutes", type=float, default=0, help="grow: stop after this long and keep what is grown")
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--every", type=int, default=1000)
    ap.add_argument("--patience", type=int, default=6)
    ap.add_argument("--n-valid", type=int, default=32768)
    ap.add_argument("--n-test", type=int, default=2000)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    {"games": games, "grow": grow, "label": label, "train": train, "test": test}[a.what](a, out)
    if a.what == "label":
        os._exit(0)


if __name__ == "__main__":
    main()
