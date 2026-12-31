"""Record dreams that go on almost everywhere, so that rules for where to think on can be tried afterwards without a graphics card (docs/IMAGINATION.md, "Loops that doubt").

    python scripts/record_thoughts.py --judge data/runs/wide/school.npz --practice data/kaggle --run thoughts

Every position gets today's dream (4 moves whose values Stockfish has said, 3 replies to each, 3 answers to each reply), then a thought from each of its 36 last boards, then all the
thoughts that the rules in ASKED want, one rule after the other: some 1,000 boards. Real boards, as in scripts/test_deeper.py. What is kept of each: chessr/thinking.py, Record.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

os.environ["KERAS_BACKEND"] = "jax"
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import chess  # noqa: E402
import numpy as np  # noqa: E402

from chessr import encoding as enc, paths  # noqa: E402
from chessr.arena import MAX_LEGAL  # noqa: E402
from chessr.thinking import FIRST, MORE, A, C, R, Record, Rule, loops, packed  # noqa: E402
from test_deeper import handed_out, numbers, share_out  # noqa: E402

T0 = time.time()
SOFT = {"own": 0.3, "soft": 0.03, "prior": 0.5}
ASKED = [(Rule(own=0.25, look="line", each=2), 16), (Rule(**SOFT, look="doubt", each=4), 8), (Rule(soft=0.01, look="doubt", each=4, least=0.02), 8), (Rule(**SOFT, look="line", each=2), 8)]     # and how many times
ROOM = FIRST + sum(rule.each * times for rule, times in ASKED)
SHARD = 8192                                                        # positions in a file
KINDS = np.arange(1, 7, dtype=np.uint8)[None, :, None]


# ------------------------------------------------------------------ boards
def facts(b):
    """What encoding.encode_board says about a board, before it is spread out over 68 numbers."""
    ep = chess.square_file(b.ep_square) + 1 if b.ep_square is not None and b.has_legal_en_passant() else 0
    return (b.pawns, b.knights, b.bishops, b.rooks, b.queens, b.kings, b.occupied_co[not b.turn], b.clean_castling_rights()), (ep, min(b.halfmove_clock, enc.HALFMOVE_CAP), 0 if b.turn else 1)


def encoded(raw) -> np.ndarray:
    """encoding.encode_board for many boards at once: as slow for all of them together as that is for a few."""
    big, small = np.array([r[0] for r in raw], "<u8"), np.array([r[1] for r in raw], np.uint8)
    bits = np.unpackbits(big.view(np.uint8).reshape(-1, 8, 8), axis=2, bitorder="little").reshape(-1, 8, 64)
    t, black = np.zeros((len(raw), 68), np.uint8), small[:, 2] == 1
    t[:, :64] = (bits[:, :6] * KINDS).sum(1) + 6 * bits[:, 6]
    t[black, :64] = t[black][:, np.arange(64) ^ 56]
    rights = bits[:, 7][:, [chess.H1, chess.A1, chess.H8, chess.A8]]
    rights[black] = rights[black][:, [2, 3, 0, 1]]
    t[:, 64], t[:, 65:] = rights @ np.array([1, 2, 4, 8], np.uint8), small
    return t


def over(b, moves):
    """search.terminal_value, when the allowed moves are known."""
    if not moves:
        return -1.0 if b.is_check() else 0.0
    return 0.0 if b.is_insufficient_material() or b.halfmove_clock >= 100 or b.is_repetition(2) else None


def see(bs, todo, ours, look):
    """todo: (position, the moves that lead there); ours: it is our move there. Win chances for us, doubts, of each board its likeliest moves with their log chances.
    Where the game is over there is no doubt, and there are no moves."""
    v, d, first = np.full(len(todo), np.nan), np.zeros(len(todo)), [((), ())] * len(todo)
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
        for k, moves, j, lp in zip(rows, legal, which.tolist(), best.tolist()):
            n = min(3, len(moves))
            first[k] = [moves[x] for x in j[:n]], lp[:n]
    return v, d, first


def looker(a):
    """boards (tokens, the numbers of their allowed moves) -> win chance of the side to move, how wide the network's distribution of it is, the three likeliest moves (places in the list) and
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
        best, which = jax.lax.top_k(lp, 3)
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


# ------------------------------------------------------------------ recording
class Recorder:
    """Dreams about real boards, kept as chessr/thinking.py wants them."""

    def __init__(self, bs, tops, logp, look):
        n = len(bs)
        self.bs, self.look, self.last = bs, look, {}                 # last: (position, board) -> how to get there, its likeliest moves
        shapes = {"0": (C,), "1": (C, R), "2": (C, R, A)}
        self.x = x = {a + k: np.full((n, *s), np.nan) for k, s in shapes.items() for a in "vdp"} | {a + k: np.full((n, ROOM, *s), np.nan) for k, s in (("1", (R,)), ("2", (R, A))) for a in "weq"}
        x["at"], x["logp"] = np.full((n, ROOM), -1), logp
        nodes = [(i, (), (moves, logp[i]), (i,)) for i, moves in enumerate(tops)]
        for width, to, ours in ((C, "v0 d0 p0", False), (R, "v1 d1 p1", True), (A, "v2 d2 p2", False)):
            nodes = self.grow(nodes, to, ours)
        self.keep(nodes, lambda i, c, r, a: MORE * c + A * r + a)
        del x["p0"]
        self.rec = Record(x, self.more)

    def grow(self, nodes, to, ours):
        """nodes: (position, path, (moves, their log chances), place). Makes these moves; what the network says about the boards goes to the arrays `to`, one place further. Those boards as new nodes."""
        kids = [(i, (*path, m), (*at, k), p) for i, path, (ms, ps), at in nodes for k, (m, p) in enumerate(zip(ms, ps))]
        if not kids:
            return []
        v, d, first = see(self.bs, [k[:2] for k in kids], ours, self.look)
        at = tuple(np.array([k[2] for k in kids]).T)
        for name, x in zip(to.split(), (v, d, [k[3] for k in kids])):
            self.x[name][at] = x
        return [(i, path, f, at) for (i, path, at, _), f in zip(kids, first)]

    def keep(self, nodes, number):
        self.last |= {(i, number(*at)): (path, first) for i, path, first, at in nodes if len(first[0])}

    def more(self, rows, slots, boards):
        nodes = [(i, *self.last[i, b], (i, k)) for i, k, b in zip(rows.tolist(), slots.tolist(), boards.tolist())]
        for to, ours in (("w1 e1 q1", True), ("w2 e2 q2", False)):
            nodes = self.grow(nodes, to, ours)
        self.keep(nodes, lambda i, k, r, a: FIRST + MORE * k + A * r + a)


def block(d, mine, look) -> dict:
    bs = [enc.decode_board(t) for t in d["tokens"][mine]]
    legal = [list(b.legal_moves) for b in bs]
    ids = [numbers(b, ms) for b, ms in zip(bs, legal)]
    w, e, _, _, lp = look(d["tokens"][mine], ids, whole=True)
    tops, logp, sf = [], np.full((len(bs), C), -np.inf), np.full((len(bs), C), np.nan)
    for j, (i, ms, k, p) in enumerate(zip(mine, legal, ids, lp)):
        by = {int(x): (m, y) for x, m, y in zip(k, ms, p)}
        four = [(by[int(x)], v) for x, v in zip(d["moves"][i], d["sf"][i]) if x >= 0]
        tops.append([m for (m, _), _ in four])
        logp[j, :len(four)], sf[j, :len(four)] = [y for (_, y), _ in four], [v for _, v in four]
    r = Recorder(bs, tops, logp, look)
    r.rec.ready(np.where(r.rec.goes_on(np.tile(np.arange(FIRST), (len(bs), 1))), np.arange(FIRST), -1))
    said = [(r.x["at"] >= 0).sum() / len(bs)]
    for rule, times in ASKED:
        for _ in loops(r.rec, rule, times):
            pass
        said.append((r.x["at"] >= 0).sum() / len(bs))
    return r.x | {"root_v": w, "root_d": e, "sf": sf, "group": d["group"][mine], "index": mine}, said


def part(a, out):
    d, look = handed_out(out), looker(a)
    mine = np.arange(len(d["sf"]))[a.part::a.of]

    def say(*x):
        if a.part == 0:
            print(f"[{(time.time() - T0) / 60:.1f} min]", *x, flush=True)
    say(f"{len(mine):,} positions each for {a.of} processes")
    for s in range(0, len(mine), a.block):
        if time.time() - T0 > 60 * a.until:
            return say(f"time is over: {s:,} of {len(mine):,} positions")
        t = time.time()
        x, said = block(d, mine[s:s + a.block], look)
        np.savez(out / f"part_{a.part}_{s:05d}.npz", **packed(x))
        n, boards = len(x["at"]), sum(np.isfinite(x[k]).sum() for k in ("v0", "v1", "v2", "w1", "w2"))
        say(f"{s + n:,} positions; {boards / n:.0f} boards each, {boards / (time.time() - t):.0f} a second; thoughts after each rule {[round(y, 1) for y in said]}")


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
        np.savez_compressed(out / f"thoughts_{s // SHARD:02d}.npz", **{k: v[i][:, :most] if k in ("at", "w1", "e1", "q1", "w2", "e2", "q2") else v[i] for k, v in x.items()})
    for f in P:
        f.unlink()
    print(f"{len(order):,} positions, up to {most} thoughts each", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--judge", required=True, help="the network that says who is winning and names the moves")
    ap.add_argument("--run", default="thoughts", help="where the record goes")
    ap.add_argument("--base", default=str(paths.RUNS / "rl_long/last.keras"))
    ap.add_argument("--imagination", default=str(paths.RUNS / "imagine_gpu/winner"))
    ap.add_argument("--practice", default=str(paths.DATA / "practice"), help="where step 7's valued_*.npz are, any depth below")
    ap.add_argument("--precision", default="float32")
    ap.add_argument("--n", type=int, default=40000)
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
    codes = share_out(__file__, a, out)
    together(out)
    sys.exit(any(codes))


if __name__ == "__main__":
    t = time.time()
    try:
        main()
    finally:
        if "--part" not in sys.argv:
            print(f"{(time.time() - t) / 60:.0f} minutes", flush=True)
