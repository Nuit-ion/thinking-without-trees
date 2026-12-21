"""The measurements behind docs/REVIEW.md that no earlier script prints. Nothing is trained.

    python scripts/review_numbers.py judge rl_long/last.keras step4_judge     (one or two minutes each on a processor)
    python scripts/review_numbers.py mirror      (noise or missing knowledge? the same boards, seen in a mirror)
    python scripts/review_numbers.py others      (the same question on other people's games; three minutes)
    python scripts/review_numbers.py own         (and on step 3b's material from our own games)
    python scripts/eval_dm9m_av.py ... --candidates data/eval/longer/positions.json     (DeepMind's, in its own environment)
    python scripts/review_numbers.py material    (what we have to learn from)
    python scripts/review_numbers.py report

The positions are the 2,000 of step 3d: one own move of planner A from each of 2,000 games, with Stockfish's value of the
model's 4 candidate moves. "Error between moves": how wrong a judge is about the differences between the 4 moves of one
position, the only thing that decides a move. An error all 4 share does no harm, nor does a wrong scale, so both are taken out:
the scale by the best increasing curve, fitted on one half of the positions and used on the other.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ["KERAS_BACKEND"] = "jax"
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402

from chessr import encoding as enc, paths  # noqa: E402

LONGER = paths.EVAL / "longer"
STEP4 = paths.DATA / "judge_l4/judge/judge.npz"
TRUST = (0, .005, .01, .02, .03, .05, .08)
LOSES = ((.05, .1), (.1, .2), (.2, 1.01), (.1, 1.01))


def judge_of(name):
    """boards -> win chance of the side to move, by a checkpoint of ours or by step 4's judge."""
    if name == "step4_judge":
        from check_search import looker
        look = looker("new", str(STEP4), 256)
        return lambda bs: look(np.stack([enc.encode_board(b, b.is_repetition(2)) for b in bs]), [enc.legal_move_indices(b) for b in bs])[1]
    from chessr.inference import ModelPlayer
    m = ModelPlayer(paths.RUNS / name, k=1)
    return lambda bs: m.evaluate(bs)[1]


def after_each_move(positions, k, look):
    """(n, k) win chance of the mover right after each of the given moves; the rules decide finished games."""
    V, boards, at = np.full((len(positions), k), np.nan), [], []
    for i, (b, moves) in enumerate(positions):
        for j, m in enumerate(moves[:k]):
            c = b.copy()
            c.push(m)
            if c.is_checkmate():
                V[i, j] = 1.0
            elif c.is_stalemate() or c.is_insufficient_material() or c.is_repetition(3):
                V[i, j] = 0.5
            else:
                boards.append(c)
                at.append((i, j))
    at = np.array(at)
    V[at[:, 0], at[:, 1]] = 1 - np.concatenate([look(boards[s:s + 256]) for s in range(0, len(boards), 256)])
    return V


def judge(names):
    import chess
    positions = []
    for x in json.loads((LONGER / "positions.json").read_text())["fresh"]:
        b = chess.Board(x["fen"] + " 0 1")
        for u in x["moves"]:
            b.push_uci(u)
        positions.append((b, [chess.Move.from_uci(u) for u in x["candidates"]]))
    (LONGER / "judges").mkdir(exist_ok=True)
    for name in names:
        t = time.time()
        np.save(LONGER / "judges" / (name.split("/")[0] + ".npy"), after_each_move(positions, 4, judge_of(name)))
        print(name, f"{time.time() - t:.0f}s", flush=True)


def board_of(t):
    """The stored position, seen by its mover, with the mover as White."""
    import chess
    b = chess.Board(None)
    for sq in np.flatnonzero(t[:64]):
        b.set_piece_at(int(sq), chess.Piece((int(t[sq]) - 1) % 6 + 1, bool(t[sq] <= 6)))
    b.castling_rights = sum(m for i, m in enumerate((chess.BB_H1, chess.BB_A1, chess.BB_H8, chess.BB_A8)) if int(t[64]) >> i & 1)
    b.ep_square, b.halfmove_clock = chess.square(int(t[65]) - 1, 5) if t[65] else None, int(t[66])
    return b


def records(folder, part, n):
    import tensorflow as tf
    for s in tf.data.TFRecordDataset(str(paths.DATA / folder / f"valid-evals_{part:04d}.tfrecord.gz"), compression_type="GZIP").take(n):
        yield tf.train.Example.FromString(s.numpy()).features.feature


def mirror():
    """Today's judge on the 2,000 positions once more, left and right swapped (only where nobody may castle)."""
    import chess
    V, boards, at = np.full((2000, 4), np.nan), [], []
    for i, x in enumerate(json.loads((LONGER / "positions.json").read_text())["fresh"]):
        b = chess.Board(x["fen"] + " 0 1")
        for u in x["moves"]:
            b.push_uci(u)
        for j, u in enumerate(x["candidates"]):
            c = b.copy()
            c.push_uci(u)
            if any(c.legal_moves) and not c.castling_rights and not c.is_insufficient_material() and not c.is_repetition(3):
                boards.append(c.transform(chess.flip_horizontal))
                boards[-1].halfmove_clock = c.halfmove_clock
                at.append((i, j))
    look, at = judge_of("rl_long/last.keras"), np.array(at)
    V[at[:, 0], at[:, 1]] = 1 - np.concatenate([look(boards[s:s + 256]) for s in range(0, len(boards), 256)])
    np.save(LONGER / "mirror.npy", V)


def own(n=1200):
    """Held-out positions of step 3b's material (our own games): Stockfish's best five moves there, seen by both judges."""
    import chess
    d = np.load(paths.DATA / "plan/test.npz")                            # one position from each of n stretches of play
    at, ply = np.random.default_rng(5).permutation(len(d["tokens"]))[:n], np.random.default_rng(6).integers(0, 8, n)
    best, sf = d["best"][at, ply], d["worth"][at, ply]
    positions = [(board_of(t), [enc.index_to_move(int(m), chess.WHITE) for m in b if m >= 0]) for t, b in zip(d["tokens"][at, ply], best)]
    np.savez(LONGER / "own.npz", sf=np.where(best >= 0, sf, np.nan).astype(np.float64), today=after_each_move(positions, 5, judge_of("rl_long/last.keras")),
             step4=after_each_move(positions, 5, judge_of("step4_judge")))


def others(n=1300):
    """Held-out positions of the big file: Stockfish's best 2 to 5 moves there, as today's judge and step 4's see them."""
    import chess
    positions, sf = [], []
    for k, part in enumerate((55, 85, 115, 145, 175), 1):
        for f in records("shards_v1", part, 3000):
            w = list(f["mpv_wp"].float_list.value)[:5]
            if len(w) > 1 and len(sf) < n * k // 5:
                b = board_of(np.frombuffer(f["tokens"].bytes_list.value[0], np.uint8))
                positions.append((b, [enc.index_to_move(m, chess.WHITE) for m in f["mpv_moves"].int64_list.value]))
                sf.append(w + [np.nan] * (5 - len(w)))
    np.savez(LONGER / "others.npz", sf=np.array(sf), today=after_each_move(positions, 5, judge_of("rl_long/last.keras")),
             step4=after_each_move(positions, 5, judge_of("step4_judge")))
    print(len(sf), "positions")


def material():
    for folder, parts in (("shards", (3, 13, 23, 33)), ("shards_v1", (45, 70, 95, 120, 145, 170, 190))):
        k, gap = [], []
        for p in parts:
            for f in records(folder, p, 2500):
                w = -np.sort(-np.array(f["mpv_wp"].float_list.value))
                k.append(len(w))
                if len(w) > 1:
                    gap.append(w[0] - w[1])
        k, gap = np.array(k), np.array(gap)
        print(f"{folder}: {len(k)} sampled, {np.mean(k > 1):.1%} with 2 or more moves valued ({k[k > 1].mean():.1f} on average); "
              f"best and second within 0.02 in {np.mean(gap < .02):.0%} of these")
    n, seen, lost = 0, set(), []
    for f in sorted((paths.DATA / "plan").glob("train_*.npz")):
        d = np.load(f)
        w = np.where(d["best"] >= 0, d["worth"], np.nan).reshape(-1, 5)
        lost.append(np.nanmax(w, 1, keepdims=True) - w)
        seen |= {hash(t.tobytes()) for t in d["tokens"].reshape(-1, 68)[:, :64]}
        n += len(w)
    lost = np.concatenate(lost)
    print(f"plan (our own games): {n} positions, {len(seen)} different, {np.isfinite(lost).sum()} moves valued; "
          f"{np.sum(lost >= .1)} of them lose 0.10 or more")


def isotonic(x, y, new):
    """The best increasing curve from x to y, read off at new."""
    v, w, e = [], [], []
    o = np.argsort(x, kind="stable")
    for a, t in zip(x[o], y[o]):
        v.append(t), w.append(1.0), e.append(a)
        while len(v) > 1 and v[-2] >= v[-1]:
            b, wb, eb = v.pop(), w.pop(), e.pop()
            v[-1], w[-1], e[-1] = (v[-1] * w[-1] + b * wb) / (w[-1] + wb), w[-1] + wb, eb
    return np.interp(new, e, v)


class Test:
    """Positions with Stockfish's value sf (n, k) of some moves each, and what judges make of them."""

    def __init__(self, sf):
        self.sf, n = sf, len(sf)
        self.n, self.at, self.there = n, np.arange(n), np.isfinite(sf)
        self.best = np.where(self.there, sf, -1).argmax(1)
        self.loss = sf[self.at, self.best][:, None] - sf
        rng = np.random.default_rng(0)
        self.half, self.boot = rng.permutation(n) < n // 2, rng.integers(0, n, (4000, n))

    def scale(self, v):
        out, k = np.full(v.shape, np.nan), np.isfinite(v) & self.there
        for h in (self.half, ~self.half):
            a, b = k & h[:, None], k & ~h[:, None]
            out[b] = isotonic(v[a], self.sf[a], v[b])
        return out

    def between(self, c):
        """The error between moves: over all positions, and over each resampling of them."""
        e = c - self.sf
        e = e - np.nanmean(e, 1, keepdims=True)
        k = np.isfinite(e).sum(1)
        a, b = np.where(k >= 2, np.nansum(e ** 2, 1), 0), np.where(k >= 2, k, 0)
        return np.sqrt(a.sum() / b.sum()), np.sqrt(a[self.boot].sum(1) / b[self.boot].sum(1))

    def gives_away(self, c, logp=0.0, t=0.0):
        return self.loss[self.at, np.where(self.there, np.nan_to_num(c, nan=-1) + t * logp, -np.inf).argmax(1)]

    def tuned(self, c, logp):
        """What the choice 'judge + trust x log policy' gives away; the trust is chosen on the other half."""
        x = np.zeros(self.n)
        for h in (self.half, ~self.half):
            t = min((self.gives_away(c, logp, t)[h].mean(), t) for t in TRUST)[1]
            x[~h] = self.gives_away(c, logp, t)[~h]
        return x

    def fooled(self, c):
        """Per range of loss: how often a move that loses so much looks better than the best one."""
        r = {}
        for a, b in LOSES:
            m = (self.loss >= a) & (self.loss < b)
            w, k = ((c > c[self.at, self.best][:, None]) & m).sum(1), m.sum(1)
            r[a, b] = w.sum() / k.sum(), w[self.boot].sum(1) / k[self.boot].sum(1)
        return r


def ci(q, f="+.2f"):
    return "[" + ", ".join(format(v, f) for v in np.percentile(q, [2.5, 97.5])) + "]"


def report():
    P = json.loads((LONGER / "positions.json").read_text())["fresh"]
    sf = np.array([r + [np.nan] * (4 - len(r)) for r in json.loads((LONGER / "labels.json").read_text())], np.float64)
    T, d = Test(sf), np.load(LONGER / "dream_fresh.npz")
    V, logp = d["value"], np.where(np.isfinite(d["logp"]), d["logp"], -20.0)

    def worst(p):
        v = np.where(np.isnan(V), np.inf, V)[:, :, :2, p].min(2)
        return np.where(np.isfinite(v), v, np.nan)
    J = {f.stem: T.scale(np.load(f)) for f in sorted((LONGER / "judges").glob("*.npy"), key=lambda f: f.stat().st_mtime)}
    J |= {f"our dream, {p + 1} half-moves": T.scale(worst(p)) for p in (0, 1, 2, 4, 6, 8)}
    if (LONGER / "dm9m.npy").exists():
        J["DeepMind's"] = T.scale(np.load(LONGER / "dm9m.npy"))
    got = np.array([x["candidates"].index(x["played"]) if x["played"] in x["candidates"] else -1 for x in P])
    A = np.where(got >= 0, T.loss[T.at, np.maximum(got, 0)], np.nan)
    A = np.where(np.isfinite(A), A, np.nanmean(A))
    gap = sf - np.nanmean(sf, 1, keepdims=True)
    print(f"typical difference between the 4 moves of a position: {np.sqrt(np.nanmean(gap[T.there.sum(1) >= 2] ** 2)):.3f}")
    print(f"gives away per 100 moves: first choice {100 * T.loss[:, 0].mean():.2f}, planner A {100 * A.mean():.2f}")
    R = {k: (*T.between(c), T.tuned(c, logp)) for k, c in J.items()}
    for k, (e, q, x) in R.items():
        print(f"  {k:28s} error between moves {e:.3f} {ci(q, '.3f')}; choosing by it gives away {100 * x.mean():.2f} "
              f"(better than planner A by {100 * (A - x).mean():+.2f} {ci(100 * (A - x)[T.boot].mean(1))})")
    for a, b, what in (("baseline_v0", "fullloop_control", "16 million fresh positions, the same lesson"), ("fullloop_control", "rl_long", "learning from wins"),
                       ("rl_long", "step4_judge", "390,000 boards of our own games, each valued"), ("rl_long", "DeepMind's", "theirs instead of ours")):
        if a in R and b in R:
            (e, q, x), (f, r, y) = R[a], R[b]
            print(f"  {a} -> {b} ({what}): error between moves smaller by {e - f:+.4f} {ci(q - r, '+.4f')}, gives away less by "
                  f"{100 * (x - y).mean():+.2f} {ci(100 * (x - y)[T.boot].mean(1))}")

    def bad_moves(T, J):
        F = {k: T.fooled(c) for k, c in J.items()}
        for r in LOSES:
            m = (T.loss >= r[0]) & (T.loss < r[1])
            first = next(iter(F.values()))[r]
            print(f"  moves that lose {r[0]:.2f} to {min(r[1], 1):.2f} ({m.sum()}) look better than the best one: " + "; ".join(
                f"{k} {f[r][0]:.1%}" + ("" if f[r] is first else f" (fewer by {100 * (first[0] - f[r][0]):.1f} {ci(100 * (first[1] - f[r][1]), '.1f')})") for k, f in F.items()))
    print("bad moves that look good, our own games:")
    bad_moves(T, {k: J[k] for k in ("rl_long", "step4_judge", "DeepMind's") if k in J})
    e = J["rl_long"] - sf
    e, big = e - np.nanmean(e, 1, keepdims=True), np.nanmax(T.loss, 1) >= .1
    print(f"  positions with a candidate that loses 0.10 or more: {big.mean():.0%} of all, {np.nansum(e[big] ** 2) / np.nansum(e ** 2):.0%} of our judge's squared error between moves")
    for file, what in (("own.npz", "our own games, step 3b's material"), ("others.npz", "other people's games")):
        if not (LONGER / file).exists():
            continue
        o = np.load(LONGER / file)
        U = Test(o["sf"])
        K = {"today's": U.scale(o["today"]), "step 4's": U.scale(o["step4"])}
        (e, q), (f, r) = (U.between(c) for c in K.values())
        x, y = (U.gives_away(c) for c in K.values())
        print(f"{what} ({U.n} positions, Stockfish's best 2 to 5 moves): error between moves {e:.4f} -> {f:.4f}, smaller by {ci(q - r, '+.4f')}; "
              f"gives away {100 * x.mean():.2f} -> {100 * y.mean():.2f}, less by {ci(100 * (x - y)[U.boot].mean(1))}; "
              f"{(np.nanmax(U.loss, 1) >= .1).mean():.0%} have such a move that loses 0.10 or more")
        bad_moves(U, K)
    if (LONGER / "mirror.npy").exists():
        v, w = np.load(LONGER / "judges/rl_long.npy"), np.load(LONGER / "mirror.npy")
        k = (np.isfinite(w).sum(1) == T.there.sum(1)) & (T.there.sum(1) >= 2)
        U = Test(sf[k])
        print(f"seen in a mirror ({U.n} positions): r = {np.corrcoef(w[k][U.there], v[k][U.there])[0, 1]:.3f}; error between moves "
              f"{U.between(U.scale(v[k]))[0]:.4f}, both views averaged {U.between(U.scale((v[k] + w[k]) / 2))[0]:.4f}")
    c = T.scale(np.nanmean(V[:, :, :2, 1:3], (2, 3)))
    print("if only the error between moves were smaller (the dream's average outcome, trust 0.02):  " + ", ".join(
        f"x{f:.1f}: {100 * T.gives_away(sf + f * (c - sf), logp, .02 * f).mean():.2f}" for f in (1, .8, .6, .4, .2)))
    x = np.sort(-A)
    print(f"planner A: the costliest 2% of its moves make {x[:T.n // 50].sum() / x.sum():.0%} of what it gives away, the costliest 10% {x[:T.n // 10].sum() / x.sum():.0%}")

    lab = np.load(STEP4.with_name("labels.npy"))                        # step 4: Stockfish's value of every board of a dream
    f = np.isfinite(lab)
    edge = np.flatnonzero(np.diff(np.r_[False, f, False].astype(np.int8)))
    x = np.stack([lab[a:b] for a, b in zip(edge[::2], edge[1::2]) if b - a == 21]).astype(np.float64)
    c = x[:, 1:].reshape(len(x), 4, 5)                                  # root; per candidate: after it, then reply and best move, twice
    v1, v2, v3 = 1 - c[:, :, 0], c[:, :, [1, 3]], 1 - c[:, :, [2, 4]]
    T, low = Test(v1), v2.min(2)
    print(f"a perfect judge at the end of the dream's own lines ({len(x)} other positions; first choice gives away {100 * T.loss[:, 0].mean():.2f}):")
    noise = np.sqrt(np.square(np.minimum(low - v1, 0))[low < v1].mean())
    for name, q in (("after 2 half-moves", low), ("after 3 half-moves", v3.min(2)),
                    (f"Stockfish against itself (label noise {noise:.3f})", v1 + np.random.default_rng(0).normal(0, noise, v1.shape))):
        print(f"  {name}: gives away {100 * T.gives_away(q).mean():.2f}")
    print(f"  both dreamt replies miss a much better answer (0.05 or more) in {(low - v1 >= .05).mean():.0%} of lines, "
          f"our own next move throws away as much in {(v2 - v3 >= .05).mean():.0%}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["judge", "mirror", "others", "own", "material", "report"])
    ap.add_argument("models", nargs="*", help="for judge: checkpoints relative to the runs directory, or step4_judge")
    a = ap.parse_args()
    judge(a.models) if a.what == "judge" else {"mirror": mirror, "others": others, "own": own, "material": material, "report": report}[a.what]()


if __name__ == "__main__":
    main()
