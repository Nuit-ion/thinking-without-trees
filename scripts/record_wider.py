"""Record dreams that go on almost everywhere and come back for second looks, so that rules for both can be tried without a graphics card (docs/IMAGINATION.md, "Second thoughts").

    python scripts/record_wider.py --judge data/runs/wide/school.npz --practice data/kaggle --run wider

As scripts/record_thoughts.py, with six moves of every board instead of three: every position gets today's dream (4 moves whose values Stockfish has said, 3 replies to each, 3 answers to each reply), then all
the thoughts that the rules in ASKED want, one rule after the other. Real boards. What is kept of each: chessr/wider.py, Record.

With --candidates 8 the candidates are the network's own likeliest moves (what Stockfish says of them is kept where it is known: scripts/label_candidates.py asks it about all of them), the dream still begins
with the first four, and the rules are those of UNEVEN, which stop where a thought is not worth it; then the first of them again for a player who only knows four candidates.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

from chessr import encoding as enc, paths  # noqa: E402
from chessr.arena import MAX_LEGAL  # noqa: E402
from chessr.wider import DREAM, NINE, Record, Rule, by_glance, fewer, loops, packed  # noqa: E402
from record_thoughts import encoded, facts, over  # noqa: E402
from test_deeper import handed_out, numbers, share_out  # noqa: E402

T0 = time.time()
SIX = 6
ASKED = [(Rule(), 8), (Rule(theirs=0.5, ours=0.5), 8), (Rule(theirs=2.0, ours=2.0), 8), (Rule(theirs=1.0, ours=1.0, share=1.0), 6), (Rule(own=0.3, soft=0.03, prior=0.5, theirs=1.0, ours=1.0, share=0.5), 6),
         (Rule(theirs=8.0, ours=8.0), 4)]                             # and how many times
FOUND = Rule(own=0.128, soft=0.0175, prior=0.149, trust=0.00393, doubt=1.55, least=0.00805, theirs=0.432, ours=0.316, share=0.945, enough=0.0002, candidates=8)      # the middle of the best twenty (scripts/try_wider.py --boards 150), and more thoughts
UNEVEN = [(FOUND, 12), (replace(FOUND, doubt=2.4, least=0.03, trust=0.002, enough=0.0005), 12), (replace(FOUND, theirs=1.2, ours=1.0, enough=0.0004), 12),
          (replace(FOUND, soft=0.011, prior=0.4, own=0.2, trust=0.008, enough=0.0004), 12)]
SHARD = 8192                                                        # positions in a file


def see(bs, todo, ours, look):
    """todo: (position, the moves that lead there); ours: it is our move there. Win chances for us, doubts, log chances of the six likeliest moves of each board (NaN: no such move), and these moves.
    Where the game is over there is no doubt, and there are no moves."""
    v, d, p, first = np.full(len(todo), np.nan), np.zeros(len(todo)), np.full((len(todo), SIX), np.nan), [()] * len(todo)
    rows, raw, ids, legal = [], [], [], []
    for k, (i, path) in enumerate(todo):
        b = bs[i]
        for m in path:
            b.push(m)
        moves = list(b.legal_moves)
        end = over(b, moves)
        if end is None:
            rows.append(k)
            raw.append(facts(b))
            ids.append(numbers(b, moves))
            legal.append(moves)
        else:
            v[k] = (1 + end if ours else 1 - end) / 2
        for _ in path:
            b.pop()
    if rows:
        w, e, which, best = look(encoded(raw), ids)
        v[rows], d[rows] = w if ours else 1 - w, np.maximum(e, 1e-3)
        for k, moves, j, lp in zip(rows, legal, which.tolist(), best):
            n = min(SIX, len(moves))
            first[k], p[k, :n] = [moves[x] for x in j[:n]], lp[:n]
    return v, d, p, first


def looker(a):
    """boards (tokens, the numbers of their allowed moves) -> win chance of the side to move, how wide the network's distribution of it is, the six likeliest moves (places in the list) and
    their log chances; whole: also the log chances of all moves. By the judge that also names the moves."""
    import jax
    import jax.numpy as jnp
    from chessr.dreamlearn import DreamLearner
    from chessr.imagine import room_for
    m = DreamLearner(a.base, a.imagination, a.precision, valuer=a.judge, lead=True, **room_for(a.judge))

    @jax.jit
    def look(fz, tokens, legal):
        r = m.net(fz, "valuer", [m.net(fz, "encode", tokens.astype(jnp.int32)), m.mask_of(legal)])
        lg = jnp.take_along_axis(r["policy"].astype(jnp.float32), jnp.maximum(legal, 0).astype(jnp.int32), 1)
        lp = jax.nn.log_softmax(jnp.where(legal >= 0, lg, -jnp.inf), -1)
        p = jax.nn.softmax(r["value"].astype(jnp.float32), -1)
        c = (jnp.arange(p.shape[-1]) + 0.5) / p.shape[-1]
        w = p @ c
        best, which = jax.lax.top_k(lp, SIX)
        return w, jnp.sqrt((p * (c - w[:, None]) ** 2).sum(-1)), which, best, lp

    def run(tokens, ids, whole=False):
        out, n = [], len(tokens)
        for s in range(0, n, a.batch):
            t, g = np.zeros((a.batch, 68), np.uint8), np.full((a.batch, MAX_LEGAL), -1, np.int16)
            t[:len(tokens[s:s + a.batch])] = tokens[s:s + a.batch]
            for k, x in enumerate(ids[s:s + a.batch]):
                g[k, :len(x)] = x
            out.append(look(m.fz, t, g)[:5 if whole else 4])         # the next one is made ready while this one is looked at
        return [np.concatenate(x)[:n] for x in zip(*jax.device_get(out))]
    return run


class Recorder:
    """Dreams about real boards, kept as chessr/wider.py wants them. tops: the candidates of each position, logp (n, K) their log chances. see: another function of this kind, one that keeps more.
    glance: as in the rule (chessr/wider.py); the moves and chances of a board where a thought has started are kept in the order of what the glance at the boards after them says."""

    def __init__(self, bs, tops, logp, look, room, see=see, glance=0.0):
        n, K = logp.shape
        self.bs, self.look, self.K, self.see, self.ours = bs, look, K, see, {}                       # ours: (position, thought, reply) -> how to get there
        self.glance, self.seen = glance, {}                                                           # seen: (position, board) -> what the glance said of its six moves, in their new order
        shapes = {"w1": (3,), "e1": (3,), "q1": (3, SIX), "w2": (3, 3), "e2": (3, 3), "p2": (3, 3, SIX)} | ({"o1": (3,), "od": (3,)} if glance else {})      # o: what the glance said of the three put aside
        self.x = {"v0": np.full((n, K), np.nan), "d0": np.full((n, K), np.nan), "p0": np.full((n, K, SIX), np.nan), "logp": logp, "at": np.full((n, room), -1), "way": np.zeros((n, room), int)}
        self.x |= {k: np.full((n, room, *s), np.nan) for k, s in shapes.items()}
        todo = [(i, (m,)) for i, moves in enumerate(tops) for m in moves]
        i, c = np.array([(i, c) for i, moves in enumerate(tops) for c in range(len(moves))]).T
        self.x["v0"][i, c], self.x["d0"][i, c], self.x["p0"][i, c], first = self.see(bs, todo, False, look)
        self.last = {(a, b): (path, f) for a, b, (_, path), f in zip(i.tolist(), c.tolist(), todo, first)}              # (position, board) -> how to get there, its likeliest moves
        self.rec = Record(self.x, self.more)

    def more(self, rows, slots, boards, ways):
        x = self.x
        if self.glance:
            self.look_around([(i, b) for i, b, w in zip(rows.tolist(), boards.tolist(), ways.tolist()) if w == 0])
            for i, k, b, w in zip(rows.tolist(), slots.tolist(), boards.tolist(), ways.tolist()):
                if w == 0:
                    for j, (v, d, *_) in enumerate(self.seen[i, b][3:]):
                        x["o1"][i, k, j], x["od"][i, k, j] = v, d
        nodes = [(i, k, w, *self.last[i, b]) for i, k, b, w in zip(rows.tolist(), slots.tolist(), boards.tolist(), ways.tolist())]
        todo = [(i, k, r, (*path, m), w) for i, k, w, path, first in nodes for r, m in enumerate(first[3 * (w == 1):][:3])]
        if self.glance:
            had = [self.seen[i, b][3 * (w == 1) + r] for i, b, w in zip(rows.tolist(), boards.tolist(), ways.tolist()) for r in range(len(self.last[i, b][1][3 * (w == 1):][:3]))]
            v, d, q, first = (np.array([h[j] for h in had]) if j < 3 else [h[j] for h in had] for j in range(4))
        else:
            v, d, q, first = self.see(self.bs, [(t[0], t[3]) for t in todo], True, self.look)
        self.ours |= {t[:3]: t[3] for t in todo}
        at = tuple(np.array([t[:3] for t in todo]).T)
        x["w1"][at], x["e1"][at], x["q1"][at] = v, d, q
        todo = [(i, k, r, a, (*path, m)) for (i, k, r, path, w), f in zip(todo, first) for a, m in enumerate(f[3 * (w == 2):][:3])]
        if not todo:
            return
        v, d, p, first = self.see(self.bs, [(t[0], t[4]) for t in todo], False, self.look)
        at = tuple(np.array([t[:4] for t in todo]).T)
        x["w2"][at], x["e2"][at], x["p2"][at] = v, d, p
        self.last |= {(i, self.K + NINE * k + 3 * r + a): (path, f) for (i, k, r, a, path), f in zip(todo, first)}


    def look_around(self, nodes):
        """A glance at the boards after the six likeliest moves of the opponent at these boards (position, board); the moves that look best for them come first from now on."""
        todo = [(i, b, (*self.last[i, b][0], m)) for i, b in nodes for m in self.last[i, b][1]]
        v, d, q, first = self.see(self.bs, [(i, path) for i, _, path in todo], True, self.look)
        s = 0
        for i, b in nodes:
            path, moves = self.last[i, b]
            k = len(moves)
            p = self.x["p0"][i, b] if b < self.K else self.x["p2"][(i, *np.unravel_index(b - self.K, (self.x["p2"].shape[1], 3, 3)))]           # a view: what is written here stays
            order = by_glance(v[s:s + k], p[:k], self.glance)
            p[:k] = p[:k][order]
            self.last[i, b] = path, [moves[j] for j in order]
            self.seen[i, b] = [(v[s + j], d[s + j], q[s + j], first[s + j]) for j in order]
            s += k


def block(d, mine, look, candidates=0) -> dict:
    """candidates: 0, the four whose values are known; otherwise so many, the likeliest ones."""
    bs = [enc.decode_board(t) for t in d["tokens"][mine]]
    legal = [list(b.legal_moves) for b in bs]
    ids = [numbers(b, ms) for b, ms in zip(bs, legal)]
    w, e, _, _, lp = look(d["tokens"][mine], ids, whole=True)
    C = candidates or 4
    tops, logp, sf, number = [], np.full((len(bs), C), -np.inf), np.full((len(bs), C), np.nan), np.full((len(bs), C), -1, np.int16)
    for j, (i, ms, k, p) in enumerate(zip(mine, legal, ids, lp)):
        by, known = {int(x): (m, y) for x, m, y in zip(k, ms, p)}, {int(x): v for x, v in zip(d["moves"][i], d["sf"][i]) if x >= 0}
        those = [int(k[x]) for x in np.argsort(-p[:len(ms)], kind="stable")[:C]] if candidates else list(known)
        tops.append([by[x][0] for x in those])
        logp[j, :len(those)], sf[j, :len(those)], number[j, :len(those)] = [by[x][1] for x in those], [known.get(x, np.nan) for x in those], those
    asked = [*UNEVEN, (replace(FOUND, candidates=4), 12)] if candidates else ASKED
    r, said = Recorder(bs, tops, logp, look, DREAM + sum(rule.each * times for rule, times in asked)), []
    for rule, times in asked:
        r.rec.x = fewer(r.x, rule.candidates)
        for _ in loops(r.rec, rule, times):
            pass
        said.append((r.x["at"] >= 0).sum() / len(bs))
    return r.x | {"root_v": w, "root_d": e, "sf": sf, "moves": number, "group": d["group"][mine], "index": mine}, said


def part(a, out):
    d, look, (share, shares) = handed_out(out), looker(a), map(int, a.share.split("/"))
    kept_back = d["group"] % 5 >= 3                                   # as scripts/try_wider.py divides the openings
    mine = np.flatnonzero({"all": kept_back | True, "try": ~kept_back, "back": kept_back}[a.only])[share::shares][a.part::a.of]

    def say(*x):
        if a.part == 0:
            print(f"[{(time.time() - T0) / 60:.1f} min]", *x, flush=True)
    say(f"{len(mine):,} positions each for {a.of} processes")
    for s in range(0, len(mine), a.block):
        if time.time() - T0 > 60 * a.until:
            return say(f"time is over: {s:,} of {len(mine):,} positions")
        t = time.time()
        x, said = block(d, mine[s:s + a.block], look, a.candidates)
        np.savez(out / f"part_{a.part}_{s:05d}.npz", **packed(x))
        n, boards = len(x["at"]), sum(np.isfinite(x[k]).sum() for k in ("v0", "w1", "w2"))
        say(f"{s + n:,} positions; {boards / n:.0f} boards each, {boards / (time.time() - t):.0f} a second; thoughts after each rule {[round(float(y), 1) for y in said]}; ways {np.bincount(x['way'][x['at'] >= 0], minlength=3)}")


def by_several(processes):
    """This very command once more by several processes, each with its --share of the positions, those among the graphics cards."""
    try:
        cards = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout.count("GPU ")
    except OSError:
        cards = 0
    each = -(-processes // max(cards, 1))
    run = [subprocess.Popen([sys.executable, "-u", *sys.argv, "--processes", "1", "--share", f"{k}/{processes}"], stdin=subprocess.DEVNULL, env={
        **os.environ, "XLA_PYTHON_CLIENT_MEM_FRACTION": f"{0.9 / each:.2f}", **({"CUDA_VISIBLE_DEVICES": str(k % cards)} if cards else {})}) for k in range(processes)]
    sys.exit(any([p.wait() for p in run]))


def together(out):
    """All that was recorded, in a few files."""
    P = sorted(out.glob("part_*.npz"))
    x = {}
    for f in P:
        with np.load(f) as z:
            for k in z.files:
                x.setdefault(k, []).append(z[k])
    x = {k: np.concatenate(v) for k, v in x.items()}
    order, most = np.argsort(x["index"]), int((x["at"] >= 0).sum(1).max())
    assert len(np.unique(x["index"])) == len(order)
    for s in range(0, len(order), SHARD):
        i = order[s:s + SHARD]
        np.savez_compressed(out / f"wider_{s // SHARD:02d}.npz", **{k: v[i][:, :most] if k in ("at", "way", "w1", "e1", "q1", "w2", "e2", "p2") else v[i] for k, v in x.items()})
    for f in P:
        f.unlink()
    print(f"{len(order):,} positions, up to {most} thoughts each", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--judge", required=True, help="the network that says who is winning and names the moves")
    ap.add_argument("--run", default="wider", help="where the record goes")
    ap.add_argument("--base", default=str(paths.RUNS / "rl_long/last.keras"))
    ap.add_argument("--imagination", default=str(paths.RUNS / "imagine_gpu/winner"))
    ap.add_argument("--practice", default=str(paths.DATA / "practice"), help="where step 7's valued_*.npz are, any depth below")
    ap.add_argument("--precision", default="float32")
    ap.add_argument("--positions", default="", help="the positions.npz of an earlier record: the same positions, and the same openings are kept back")
    ap.add_argument("--candidates", type=int, default=0, help="so many of the likeliest moves instead of the four whose values are known")
    ap.add_argument("--only", choices=["all", "try", "back"], default="all", help="positions of the openings to try rules on, or of those kept back")
    ap.add_argument("--share", default="0/1", help="k/n: of these every n-th, from the k-th on")
    ap.add_argument("--n", type=int, default=20000)
    ap.add_argument("--skip", type=int, default=20000, help="leave out so many of the positions drawn by lot: scripts/test_deeper.py had them")
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--block", type=int, default=256, help="positions a process thinks about at a time")
    ap.add_argument("--until", type=float, default=1e9, help="minutes")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--part", type=int, default=-1)
    ap.add_argument("--of", type=int, default=1)
    a = ap.parse_args()
    out = paths.RUNS / a.run
    out.mkdir(parents=True, exist_ok=True)
    if a.part >= 0:
        return part(a, out)
    codes = share_out(__file__, a, out, dict(np.load(a.positions)) if a.positions else None)
    together(out)
    sys.exit(any(codes))


if __name__ == "__main__":
    t = time.time()
    try:
        main()
    finally:
        if "--part" not in sys.argv:
            print(f"{(time.time() - t) / 60:.0f} minutes", flush=True)
