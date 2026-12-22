"""Where does the imagination get the rules wrong, and what does it cost? (docs/IMAGINATION.md, step 6)

    python scripts/check_pictures.py --dream        # the fair dream of the 2,000 test positions, every line of it (free Kaggle machine)
    python scripts/check_pictures.py                # the report: every dreamt line followed on a real board
    python scripts/check_pictures.py --dream --rules data/runs/fair_rules/rules.npz --out data/runs/fair_pictures_new    # step 6b

The dream itself never sees a rule book. Here python-chess checks it afterwards: replies and answers that are not allowed,
mates it did not notice, and what the simple rule would give away if only those mistakes were put right.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

os.environ["KERAS_BACKEND"] = "jax"
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
sys.path[:0] = [str(Path(__file__).resolve().parent.parent), str(Path(__file__).resolve().parent)]

import numpy as np  # noqa: E402

from chessr import encoding as enc, paths  # noqa: E402

L, R, A, KEEP = 4, 3, 3, ("move", "replies", "best", "value", "there", "over", "logp", "q", "ok")


def dream(a, out):
    import jax

    from chessr.dreamlearn import DreamLearner
    from test_fair import load
    _, bs, _, *rows = load(a.check, a.n)
    m = DreamLearner(a.base, a.imagination, a.precision, valuer=a.judge, replies=R, answers=A, rules=a.rules)
    n, res, t0 = len(bs), [], time.time()
    f = m.split(lambda tv, fz, tokens, legal, twice: {k: v for k, v in m.tree(tv, fz, tokens, legal, twice).items() if k in KEEP}, 2)
    for i in range(0, n, a.batch):
        part = [np.concatenate([x[i:i + a.batch], np.repeat(x[:1], a.batch - len(x[i:i + a.batch]), 0)]) for x in rows]
        res.append(jax.device_get(f(m.tv, m.fz, *part)))
        if i // a.batch % 10 == 0:
            print(f"{i + a.batch} positions, {time.time() - t0:.0f}s", flush=True)
    np.savez(out, **{k: np.concatenate([r[k] for r in res])[:n] for k in KEEP})


def fault(b, mv):
    """Why a dreamt move is not allowed."""
    if not b.is_pseudo_legal(mv):
        return "no such move"
    if b.is_check():
        return "leaves the king in check"
    return "king walks into check" if b.king(b.turn) == mv.from_square else "the piece is pinned"


def follow(bs, d):
    """Every line on a real board. state: 0 goes on, 1 mate, 2 stalemate, 3 not allowed, 4 not dreamt, per level."""
    n = len(bs)
    s = [np.full((n, L), 4), np.full((n, L, R), 4), np.full((n, L, R, A), 4)]
    why, there = Counter(), (d["there"][:, 5:17].reshape(n, L, R), d["there"][:, 17:].reshape(n, L, R, A))

    def state(b):
        return 0 if any(b.legal_moves) else 1 if b.is_check() else 2
    for i, b in enumerate(bs):
        for x in range(L):
            if not d["ok"][i, x]:
                continue
            b.push(enc.index_to_move(int(d["move"][i, x]), b.turn))
            s[0][i, x] = state(b)
            for y in range(R):
                if not there[0][i, x, y]:
                    continue
                mv = enc.index_to_move(int(d["replies"][i, x, y]), b.turn)
                if mv not in b.legal_moves:
                    s[1][i, x, y] = 3
                    why["reply: " + ("the game was over: " if s[0][i, x] else "") + fault(b, mv)] += 1
                    continue
                b.push(mv)
                s[1][i, x, y] = state(b)
                for z in range(A):
                    if there[1][i, x, y, z]:
                        mv = enc.index_to_move(int(d["best"][i, x, y, z]), b.turn)
                        if mv not in b.legal_moves:
                            s[2][i, x, y, z] = 3
                            why["answer: " + ("the game was over: " if s[1][i, x, y] else "") + fault(b, mv)] += 1
                            continue
                        b.push(mv)
                        s[2][i, x, y, z] = state(b)
                        b.pop()
                b.pop()
            b.pop()
    return s, why


def outcome(d, s, mates=True, moves=True):
    """(n, L) what the dream would have said with its mistakes about the rules put right; the judge's values stay the dream's."""
    n = len(d["ok"])
    v1, v2, v3 = d["value"][:, 1:5], d["value"][:, 5:17].reshape(n, L, R), d["value"][:, 17:].reshape(n, L, R, A)
    o1, o2 = d["over"][:, 1:5], d["over"][:, 5:17].reshape(n, L, R)
    t2, t3 = d["there"][:, 5:17].reshape(n, L, R), d["there"][:, 17:].reshape(n, L, R, A)
    if moves:
        t2, t3 = t2 & (s[1] != 3), t3 & (s[2] != 3)
    if mates:
        end = {1: 1.0, 2: 0.5}                                          # for the side that moved
        for k, w in end.items():
            v3 = np.where(s[2] == k, w, v3)
            v2, o2 = np.where(s[1] == k, 1 - w, v2), o2 | (s[1] == k)
            v1, o1 = np.where(s[0] == k, w, v1), o1 | (s[0] == k)
    own = np.where(t3, v3, -np.inf).max(-1)
    c = np.where(o2 | ~np.isfinite(own), v2, own)
    worst = np.where(t2, c, np.inf).min(-1)
    return np.where(o1 | ~np.isfinite(worst), v1, worst)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dream", action="store_true")
    ap.add_argument("--base", default=str(paths.RUNS / "rl_long/last.keras"))
    ap.add_argument("--imagination", default=str(paths.RUNS / "imagine_gpu/winner"))
    ap.add_argument("--judge", default=str(paths.DATA / "judge_l4/judge/judge.npz"))
    ap.add_argument("--rules", help="a closer look at what is allowed on a pictured board (scripts/train_rules.py)")
    ap.add_argument("--check", default=str(paths.EVAL / "longer"))
    ap.add_argument("--precision", default="float32")
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--out", default=str(paths.RUNS / "fair_pictures"))
    ap.add_argument("--mark", nargs=3, type=float, metavar=("MISSED", "FORBIDDEN", "AWAY"),
                    help="passed with at most so many mates missed, forbidden moves dreamt, and win chance given away per 100 moves by the simple rule")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.dream:
        dream(a, out / "lines.npz")
    from test_fair import load
    d = dict(np.load(out / "lines.npz"))
    n = len(d["ok"])
    _, bs, sf, *_ = load(a.check, n)
    s, why = follow(bs, d)
    best, at = np.nanmax(sf, 1), np.arange(n)

    def away(q, trust=0.02):
        """Win chance given away per 100 moves by the simple rule, per position."""
        x = np.where(d["ok"] & np.isfinite(sf), d["logp"] * trust + np.nan_to_num(q, nan=-9), -np.inf).argmax(1)
        return 100 * (best - sf[at, x]), x
    print(f"{n} positions")
    missed = 0
    for k, name in enumerate(("candidates", "replies", "answers")):
        x, real = s[k], s[k] < 4
        over = [d["over"][:, 1:5], d["over"][:, 5:17], d["over"][:, 17:]][k].reshape(x.shape)
        missed += int(((x == 1) & ~over).sum())
        print(f"  {name}: {real.sum()} dreamt, {(x == 3).sum()} not allowed ({100 * (x == 3).sum() / real.sum():.2f}%), {(x == 1).sum()} really mate, "
              f"of these {((x == 1) & ~over).sum()} not noticed; {((x == 0) & over).sum()} wrongly over")
    for k, v in why.most_common():
        print(f"    {v:5d}  {k}")
    hit = np.flatnonzero(((s[0] == 1) & ~d["over"][:, 1:5]).any(1))
    print("  mates in one that the dream did not notice, positions:", hit.tolist())
    q = {"as dreamt": outcome(d, s, False, False), "mates put right": outcome(d, s, True, False), "forbidden moves left out": outcome(d, s, False, True),
         "both": outcome(d, s)}
    assert np.abs(np.where(d["ok"], q["as dreamt"] - d["q"], 0)).max() < 1e-4
    files = sorted((paths.EVAL / "search").glob("answers_*.npz"))
    if files and n == 2000:                                             # scripts/check_search.py answers: the same dream on real boards
        w = np.empty((n, 4))
        for f in files:
            p = np.load(f)
            w[p["at"]] = p["W_new"][3, 0]
        q["real boards"] = w
    res = {k: away(v) for k, v in q.items()}
    boot = np.random.default_rng(0).integers(0, n, (10000, n))
    for k, (v, x) in res.items():
        g = res["as dreamt"][0] - v
        lo, hi = np.percentile(g[boot].mean(1), [2.5, 97.5])
        print(f"  the simple rule, {k}: gives away {v.mean():.2f} per 100 moves ({g.mean():+.2f} [{lo:+.2f}, {hi:+.2f}] less), another move in {(x != res['as dreamt'][1]).sum()} positions")
    report = {"gives_away": {k: float(v.mean()) for k, (v, _) in res.items()}, "not_allowed": dict(why), "mates_missed": missed, "missed_mates": hit.tolist()}
    if a.mark:
        now = (missed, sum(why.values()), report["gives_away"]["as dreamt"])
        report["passed"] = bool(n == 2000 and all(x <= y for x, y in zip(now, a.mark)))
        print(f"MARK 6b: {now[0]} mates missed (at most {a.mark[0]:g}), {now[1]} forbidden moves dreamt (at most {a.mark[1]:g}), the simple rule gives away "
              f"{now[2]:.3f} (at most {a.mark[2]:g}):", "PASSED" if report["passed"] else "FAILED" if n == 2000 else "a trial, no verdict", flush=True)
    (out / "report.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
