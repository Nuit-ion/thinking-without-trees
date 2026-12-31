"""Would it pay to think further ahead where it matters? (docs/IMAGINATION.md, step 9.) A measurement; nothing is trained.

    python scripts/test_deeper.py --judge data/runs/wide/school.npz --practice data/kaggle --run deeper_wide

Everybody chooses among the same 4 moves of held-out positions, whose values Stockfish has said, looks at real boards, and asks the same network who is winning and which
moves are likely. What differs is where they look:

    dream    today's: 3 replies to each move, 3 answers to each reply, 53 boards; a move is worth what its worst reply leaves us
    loops    the same dream, and then again and again a closer look: the line that decides what the favourite is worth is dreamt on from its end, 3 replies and 3 answers
             (the author's loops of step 5, with a fair dream under them). "two lines": the runner-up's line as well, for what makes us change our mind may lie there.
             "2 and 2": both lines, with 2 replies and 2 answers, so that the same number of boards goes deeper
    search   AlphaZero's tree search (chessr/search.py): a measuring stick, not a way of playing

The positions are shared out among --workers processes, those among the graphics cards. They come in an order drawn by lot, a block after the other; what a block says is
kept at once, and after --until minutes no new one is begun.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

os.environ["KERAS_BACKEND"] = "jax"
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

from check_search import Dreamt, Tree, worst  # noqa: E402
from chessr import encoding as enc, paths  # noqa: E402
from chessr.arena import MAX_LEGAL  # noqa: E402
from chessr.search import PUCT, softmax_priors, terminal_value  # noqa: E402

T0 = time.time()
TRUST = 0.02                                                       # the rule: outcome + this x log policy
STOPS = (50, 100, 200, 400)                                        # boards after which the search is asked
WAYS = {"loops": (1, 3, 3, (0, 1, 2, 4, 8, 16)), "loops, two lines": (2, 3, 3, (1, 2, 4, 8)), "loops, two lines, 2 and 2": (2, 2, 2, (1, 2, 4, 8, 16))}      # lines a loop, replies, answers, looked at after


def positions(a) -> dict:
    """Held-out positions (as in the marks), 4 moves of each, what Stockfish says they are worth for the side to move, which game they belong to."""
    from make_practice import held_out
    from train_base import load
    d = load(a.practice)
    i = np.flatnonzero(held_out(d["opening"]))
    i = np.random.default_rng(4).permutation(i)[a.skip:a.skip + a.n]
    sf = np.where(d["moves"][i, :4] >= 0, 1 - d["value"][i, 1:5].astype(np.float64), np.nan)
    some = np.isfinite(sf).sum(1) > 1
    return {"tokens": d["tokens"][i][some], "moves": np.where(np.isfinite(sf), d["moves"][i, :4], -1)[some], "sf": sf[some], "group": np.unique(d["opening"][i][some], return_inverse=True)[1]}


def looker(a):
    """boards (tokens, the numbers of their allowed moves) -> logits of these moves, win chance of the side to move, by the judge that also names the moves."""
    import jax
    import jax.numpy as jnp
    from chessr.dreamlearn import DreamLearner
    from chessr.imagine import room_for
    m = DreamLearner(a.base, a.imagination, a.precision, valuer=a.judge, lead=True, **room_for(a.judge))

    @jax.jit
    def look(fz, tokens, legal):
        r = m.net(fz, "valuer", [m.net(fz, "encode", tokens.astype(jnp.int32)), m.mask_of(legal)])
        return jnp.take_along_axis(r["policy"].astype(jnp.float32), jnp.maximum(legal, 0).astype(jnp.int32), 1), m.wp(r["value"].astype(jnp.float32))

    def run(tokens, ids):
        out, n = [], len(tokens)
        for s in range(0, n, a.batch):
            t, g = np.zeros((a.batch, 68), np.uint8), np.full((a.batch, MAX_LEGAL), -1, np.int16)
            t[:len(tokens[s:s + a.batch])] = tokens[s:s + a.batch]
            for k, x in enumerate(ids[s:s + a.batch]):
                g[k, :len(x)] = x
            out.append(look(m.fz, t, g))                            # the next one is made ready while this one is looked at
        out = jax.device_get(out)
        lg, wp = (np.concatenate([o[k] for o in out])[:n] for k in (0, 1))
        return [x[:len(k)] for x, k in zip(lg, ids)], wp
    return run


def numbers(b, moves):
    return np.fromiter((enc.move_to_index(m, b.turn) for m in moves), np.int16, len(moves))


def think(a, bs, tops, logp, look, say) -> dict:
    """(way, looks) -> what each candidate is worth, boards looked at on average."""
    seen, out = {}, {}

    def see(todo):
        """What every (position, board) is worth for us and which moves are likely there; each board is looked at once."""
        new = []
        for i, x in todo:
            if (i, x.path) in seen:
                continue
            b = bs[i]
            for m in x.path:
                b.push(m)
            v = terminal_value(b)
            if v is None:
                ms = list(b.legal_moves)
                new.append((i, x, enc.encode_board(b), numbers(b, ms), ms))
                seen[i, x.path] = None
            else:
                seen[i, x.path] = (1 + v if x.ours else 1 - v) / 2, ()
            for _ in x.path:
                b.pop()
        if new:
            for (i, x, _, _, ms), g, w in zip(new, *look(np.stack([y[2] for y in new]), [y[3] for y in new])):
                seen[i, x.path] = float(w) if x.ours else 1 - float(w), [ms[k] for k in np.argsort(-g, kind="stable")[:3]]
        for i, x in todo:
            x.wp, x.first = seen[i, x.path]

    def dream_on(ends, replies, own):
        """From boards with the opponent to move: its replies, and our answers to each."""
        for width, ours in ((replies, True), (own, False)):
            nxt = []
            for i, x in ends:
                x.kids = [Dreamt((*x.path, m), ours) for m in x.first[:width]]
                nxt += [(i, k) for k in x.kids]
            see(nxt)
            ends = nxt

    for way, (lines, replies, own, stops) in WAYS.items():
        t, trees = time.time(), [[Dreamt((m,), False) for m in ms] for ms in tops]
        see([(j, c) for j, cs in enumerate(trees) for c in cs])
        dream_on([(j, c) for j, cs in enumerate(trees) for c in cs], 3, 3)      # today's dream
        for loop in range(stops[-1] + 1):
            if loop in stops:
                W, count, stack = np.full((len(bs), 4), np.nan), 0, [c for cs in trees for c in cs]
                for j, cs in enumerate(trees):
                    W[j, :len(cs)] = [c.worth() for c in cs]
                while stack:
                    count += 1
                    stack += stack.pop().kids
                out[way, loop] = W, 1 + count / len(bs)
            if loop == stops[-1]:
                break
            ends = []
            for j, cs in enumerate(trees):
                left = lines
                for c in sorted(range(len(cs)), key=lambda c: -(cs[c].worth() + TRUST * logp[j, c])):
                    x = cs[c].ending()
                    if left and x.first:
                        ends.append((j, x))
                        left -= 1
            dream_on(ends, replies, own)
        say(f"{way}: {[round(out[way, s][1]) for s in stops]} boards after {list(stops)} loops, {time.time() - t:.0f}s")
    return out


def search(a, bs, tops, logp, first, look, say) -> dict:
    rules, t, trees, out = PUCT(None), time.time(), [], {}
    for b, ms, lp, w in zip(bs, tops, logp, first):
        p = np.exp(lp[:len(ms)])
        trees.append(Tree(b, ms, p / p.sum(), 2 * float(w) - 1))
    for step in range(1, a.boards + 1):
        got = [x for x in (tr.walk(rules) for tr in trees) if x is not None]
        if got:
            for (path, node, _, _, moves), g, w in zip(got, *look(np.stack([x[2] for x in got]), [x[3] for x in got])):
                node.expand(moves, softmax_priors(g), 2 * float(w) - 1)
                rules._backup(path, 2 * float(w) - 1)
        if step in STOPS:
            N, M = np.full((len(bs), 4), np.nan), np.full((len(bs), 4), np.nan)
            for j, tr in enumerate(trees):
                k = len(tr.root.moves)
                N[j, :k] = tr.root.N + 1e-3 * (tr.root.W / np.maximum(tr.root.N, 1))
                M[j, :k] = [np.nan if c is None else (1 - worst(c)) / 2 for c in tr.root.children]
            out["search, most visits", step], out["search, worst reply", step] = (N, step), (np.where(N >= .1 * np.nanmax(N, 1, keepdims=True), M, np.nan), step)
            say(f"search: {step} boards, {np.mean([tr.steps for tr in trees]) / step:.1f} half-moves deep on average, {time.time() - t:.0f}s")
    return out


def share_out(script, a, out, given=None):
    """A process for each part, those among the graphics cards. The positions are loaded once, here: every process loading all that was ever valued was more than the memory holds."""
    np.savez(out / "positions.npz", **(given or positions(a)))
    try:
        cards = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout.count("GPU ")
    except OSError:
        cards = 0
    each = -(-a.workers // max(cards, 1))
    run = [subprocess.Popen([sys.executable, "-u", script, *sys.argv[1:], "--part", str(i), "--of", str(a.workers)], stdin=subprocess.DEVNULL, env={
        **os.environ, "XLA_PYTHON_CLIENT_MEM_FRACTION": f"{0.9 / each:.2f}", **({"CUDA_VISIBLE_DEVICES": str(i % cards)} if cards else {})}) for i in range(a.workers)]
    codes = [p.wait() for p in run]
    if any(codes):
        print(f"a part failed: {codes}", flush=True)                # what the others found out stays
    return codes


def handed_out(out) -> dict:
    with np.load(out / "positions.npz") as z:
        return {k: z[k] for k in z.files}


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
        block(a, d, mine[s:s + a.block], look, say, out / f"part_{a.part}_{s:05d}.npz")


def block(a, d, mine, look, say, to):
    bs = [enc.decode_board(x) for x in d["tokens"][mine]]
    legal = [list(b.legal_moves) for b in bs]
    ids = [numbers(b, ms) for b, ms in zip(bs, legal)]
    lg, wp = look(d["tokens"][mine], ids)
    tops, logp, sf = [], np.full((len(bs), 4), -np.inf), np.full((len(bs), 4), np.nan)
    for j, (i, ms, k, g) in enumerate(zip(mine, legal, ids, lg)):
        by = {int(x): (m, p) for x, m, p in zip(k, ms, np.log(np.maximum(softmax_priors(g), 1e-9)))}
        four = [(by[int(x)], v) for x, v in zip(d["moves"][i], d["sf"][i]) if x >= 0]
        tops.append([m for (m, _), _ in four])
        logp[j, :len(four)], sf[j, :len(four)] = [p for (_, p), _ in four], [v for _, v in four]
    got = think(a, bs, tops, logp, look, say) | search(a, bs, tops, logp, wp, look, say)
    np.savez_compressed(to, at=mine, logp=logp, sf=sf, group=d["group"][mine], names=[f"{w}|{s}" for w, s in got], worth=np.stack([w for w, _ in got.values()]),
                        boards=[b for _, b in got.values()])


def report(a, out):
    P = [{k: p[k] for k in p.files} for p in map(np.load, sorted(out.glob("part_*.npz")))]
    assert all((p["names"] == P[0]["names"]).all() for p in P) and len(np.unique(np.concatenate([p["at"] for p in P]))) == sum(len(p["at"]) for p in P)
    sf, logp, group, worth = (np.concatenate([p[k] for p in P], ax) for k, ax in (("sf", 0), ("logp", 0), ("group", 0), ("worth", 1)))
    names, boards, n = [str(x).split("|") for x in P[0]["names"]], np.average([p["boards"] for p in P], 0, [len(p["sf"]) for p in P]), len(sf)
    loss, k = 100 * (np.nanmax(sf, 1, keepdims=True) - sf), np.unique(group, return_inverse=True)[1]
    size, rng = np.bincount(k), np.random.default_rng(0)
    draws = rng.integers(0, len(size), (4000, len(size)))

    def mean(x):
        """Whole openings are drawn again and again: positions of one opening belong together."""
        s = np.bincount(k, x)[draws].sum(1) / size[draws].sum(1)
        return [round(float(v), 3) for v in (x.mean(), *np.quantile(s, [.025, .975]))]

    def gives_away(score):
        return loss[np.arange(n), np.where(np.isfinite(sf), np.nan_to_num(score, nan=-9.0), -np.inf).argmax(1)]
    res = {"positions": n, "openings": len(size), "judge": Path(a.judge).name, "likeliest move": mean(gives_away(logp))}
    print(f"{n:,} positions of {len(size)} openings, given away per 100 moves (among 4 moves whose values are known); in brackets how much less than today's dream")
    print(f"  the likeliest move, one look: {res['likeliest move'][0]:.2f}")
    today = None
    for (way, stop), w, b in zip(names, worth, boards):
        x = gives_away(w if "most visits" in way else w + TRUST * np.where(np.isfinite(logp), logp, 0))
        today = x if today is None else today
        r = res[f"{way}, {stop}"] = {"boards": round(float(b), 1), "gives away": round(float(x.mean()), 3), "less than today's dream": mean(today - x)}
        d, low, high = r["less than today's dream"]
        print(f"  {way + (f' {stop} times' if 'loops' in way else ''):46s} {b:4.0f} boards  {x.mean():.2f}  ({d:+.2f} [{low:+.2f}, {high:+.2f}])", flush=True)
    (out / "deeper.json").write_text(json.dumps(res, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--judge", required=True, help="the network that says who is winning and names the moves")
    ap.add_argument("--run", default="deeper", help="where the result goes")
    ap.add_argument("--base", default=str(paths.RUNS / "rl_long/last.keras"))
    ap.add_argument("--imagination", default=str(paths.RUNS / "imagine_gpu/winner"))
    ap.add_argument("--practice", default=str(paths.DATA / "practice"), help="where step 7's valued_*.npz are, any depth below")
    ap.add_argument("--precision", default="float32")
    ap.add_argument("--n", type=int, default=20000)
    ap.add_argument("--skip", type=int, default=0, help="leave out so many of the positions drawn by lot")
    ap.add_argument("--boards", type=int, default=400, help="how many the search looks at")
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--block", type=int, default=512, help="positions a process thinks about at a time")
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
    report(a, out)
    sys.exit(any(codes))


if __name__ == "__main__":
    t = time.time()
    main()
    if "--part" not in sys.argv:
        print(f"{(time.time() - t) / 60:.0f} minutes", flush=True)
