"""What the big dreams of scripts/test_shapes.py say about the way on (docs/IMAGINATION.md, "Before step 8"). No network runs here; half a minute.

    python scripts/read_shapes.py data/kaggle/practice_shapes/data/runs/shapes --practice data/kaggle

    two stages   first a short look at many candidates, then a closer one at the best few of them: do fewer boards find as much?
    naming       what the best of the first k candidates gives away, and what the simple rule makes of them. Measured against the best move that any of
                 our networks named; with --practice (where the valued_*.npz are) also: how often Stockfish's own move is not among them
    judging      what the rule would give away if it were less wrong about the candidates, by so many percent
    schooling    one look at the board after each of step 3d's candidates, our networks and DeepMind's of the same size on the same moves
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

from test_base import drawer  # noqa: E402
from test_shapes import TODAY, boards, inside  # noqa: E402

BIG, WHO = (8, 4, 4), ("one judge", "two judges")


def load(f):
    with np.load(f) as z:
        d = {k: z[k] for k in z.files}
    return d["tokens"], d["group"], {w: {k.split(": ")[1]: v for k, v in d.items() if k.startswith(w)} for w in WHO if f"{w}: lost" in d}


def worth(x, r, a):
    """The rule's score of all 8 candidates if each gets r replies and a answers to each (none: the board after the move, as it is)."""
    q = inside(x, BIG, (8, r, a)) if r else x["value"][:, 1:9]
    return np.where(x["ok"], q + 0.02 * x["logp"], -np.inf)


def chosen(x, score):
    return x["lost"][np.arange(len(score)), score.argmax(-1)]


def first(score, k):
    return np.where(np.arange(score.shape[1]) < k, score, -np.inf)


def two_stages(x, now, mean):
    for look in ((8, 0, 0), (8, 1, 1), (8, 2, 2), (6, 2, 2)):
        s = first(worth(x, *look[1:]), look[0])
        rank = np.argsort(np.argsort(-s, 1), 1)
        for keep in (3, 4):
            for r, a in ((3, 3), (4, 4)):
                cost = boards(look) + keep * (r + r * a - look[1] - look[1] * look[2])
                v = chosen(x, np.where((rank < keep) & np.isfinite(s), worth(x, r, a), -np.inf))
                m = mean(now - v)
                print(f"    a look at {look}, then ({r}, {a}) for the best {keep}: {cost:4d} boards {v.mean():.3f}   {m[0]:+.3f} [{m[1]:+.3f}, {m[2]:+.3f}]")


def naming(x):
    print("    best of the first k:  ", "  ".join(f"{k}: {np.nanmin(np.where(x['ok'], x['lost'], np.nan)[:, :k], 1).mean():.2f}" for k in (1, 2, 3, 4, 5, 6, 8)))
    s = worth(x, *BIG[1:])
    print("    the rule among them:  ", "  ".join(f"{k}: {chosen(x, first(s, k)).mean():.2f}" for k in (1, 2, 3, 4, 5, 6, 8)))


def judging(x):
    truth = np.where(x["ok"], -x["lost"] / 100, np.nan)                                     # up to what the candidates of a position share
    for (k, r, a) in (TODAY, (8, *TODAY[1:]), BIG):
        q = np.where(x["ok"], inside(x, BIG, (8, r, a)), np.nan)[:, :k]
        e = q - truth[:, :k]
        e = e - np.nanmean(e, 1, keepdims=True)
        out = []
        for s in (0, .05, .1, .15, .2, .3, .5):
            w = truth[:, :k] + (1 - s) * (e + 0.02 * x["logp"][:, :k])
            out.append(f"-{s:.0%}: {x['lost'][np.arange(len(w)), np.where(np.isfinite(w), w, -np.inf).argmax(-1)].mean():.3f}")
        print(f"    {(k, r, a)}, error {np.sqrt(np.nanmean(e ** 2)):.3f}:  ", "  ".join(out))


def stockfish_says(tokens, folder):
    """From the material of step 7, for each of these positions: Stockfish's move, its value of the position, the four old candidates and theirs."""
    from make_practice import below
    want, n = {t.tobytes(): i for i, t in enumerate(tokens)}, len(tokens)
    best, value, moves, worth4 = np.full(n, -1), np.full(n, np.nan), np.full((n, 4), -1), np.full((n, 4), np.nan)
    for f in below(folder, "valued_*.npz"):
        with np.load(f) as z:
            rows = [(want[b], j) for j, t in enumerate(z["tokens"]) if (b := t.tobytes()) in want]
            if rows:
                i, j = np.array(rows).T
                v = z["value"][j]
                best[i], value[i], moves[i], worth4[i] = z["line"][j, 0, 0], v[:, 0], z["moves"][j, :4], 1 - v[:, 1:5]
    return best, value, moves, worth4


def missing(x, said):
    """How often Stockfish's own move is not among the candidates, and what that costs. Its value of a position and of the board after a move come from
    two searches; what they differ by when its move IS among the candidates is taken off."""
    best, value, moves, worth4 = said
    same = (x["move"][:, :, None] == moves[:, None]) & (moves[:, None] >= 0) & np.isfinite(worth4)[:, None] & np.isfinite(x["lost"])[:, :, None]
    top = np.where(same, worth4[:, None] + x["lost"][:, :, None] / 100, np.nan)             # the best move anybody named, by its distance from a known one
    top, k = np.nanmax(np.where(same.any((1, 2))[:, None], top.reshape(len(top), -1), 0), 1), (best >= 0) & same.any((1, 2))
    hit, gap = x["move"] == best[:, None], value - top
    print(f"    Stockfish's own move ({k.sum():,} positions) is among the first k:  ", "  ".join(f"{n}: {hit[k][:, :n].any(1).mean():.1%}" for n in (1, 2, 3, 4, 6, 8)))
    named = hit.any(1)
    print(f"    the position is worth more than the best named move by {100 * gap[k & named].mean():.2f} if Stockfish's move is among all 8, by "
          f"{100 * gap[k & ~named].mean():.2f} if not: missing it costs {100 * (gap[k & ~named].mean() - gap[k & named].mean()) * (~named[k]).mean():.2f} per 100 moves")


def schooling(tokens, x, name):
    import chess
    from chessr import encoding as enc
    from review_numbers import LONGER, Test, ci
    P = json.loads((LONGER / "positions.json").read_text())["fresh"]
    sf = np.array([r + [np.nan] * (4 - len(r)) for r in json.loads((LONGER / "labels.json").read_text())], np.float64)
    J = {n: np.load(LONGER / "judges" / f"{f}.npy") for n, f in (("rl_long", "rl_long"), ("step 4's judge", "step4_judge"))}
    for w in x:
        v = np.full(sf.shape, np.nan)
        for i, p in enumerate(P):
            white = chess.Board(p["fen"] + " 0 1").turn ^ bool(len(p["moves"]) % 2)
            at = {int(m): j for j, m in enumerate(x[w]["move"][i]) if m >= 0}
            for j, u in enumerate(p["candidates"]):
                m = at.get(enc.move_to_index(chess.Move.from_uci(u), white))
                if m is not None:
                    v[i, j] = x[w]["value"][i, 1 + m]
        J[name if w == WHO[0] else f"{name}, two judges"] = v
    J["DeepMind's"] = np.load(LONGER / "dm9m.npy")
    common = np.isfinite(sf) & np.all([np.isfinite(v) for v in J.values()], 0)
    T, R = Test(np.where(common, sf, np.nan)), {}
    for k, v in J.items():
        c = T.scale(np.where(common, v, np.nan))
        R[k] = (*T.between(c), T.gives_away(c))
        print(f"    {k:18s} error between moves {R[k][0]:.4f} {ci(R[k][1], '.4f')}, gives away {100 * R[k][2].mean():.2f}")
    for a, b in (("step 4's judge", name), (name, f"{name}, two judges"), (name, "DeepMind's")):
        if b not in J:
            continue
        (e, q, y), (f, r, z) = R[a], R[b]
        print(f"    {a} -> {b}: error smaller by {(e - f) / e:.1%} {ci(100 * (q - r) / q, '.1f')}, gives away less by {100 * (y - z).mean():.2f} {ci(100 * (y - z)[T.boot].mean(1))}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--practice", help="where the valued_*.npz are, any depth below")
    ap.add_argument("--name", default="step 7", help="of the network that dreamt")
    a = ap.parse_args()
    for where in ("fresh", "held out"):
        tokens, group, players = load(Path(a.folder) / f"dreams_{where.replace(' ', '_')}.npz")
        said = stockfish_says(tokens, a.practice) if a.practice and where == "held out" else None
        mean, one = drawer(group, np.random.default_rng(0)), players[WHO[0]]
        now = chosen(one, first(worth(one, *TODAY[1:]), TODAY[0]))
        for who, x in players.items():
            print(f"{where}, {who}: {len(tokens):,} positions, given away per 100 moves\n  two stages (how much less than one judge on today's dream, {now.mean():.3f})")
            two_stages(x, now, mean)
            print("  naming")
            naming(x)
            if said:
                missing(x, said)
            print("  judging: errors smaller by so much")
            judging(x)
        if where == "fresh":
            print("schooling: one look after each move")
            schooling(tokens, players, a.name)


if __name__ == "__main__":
    main()
