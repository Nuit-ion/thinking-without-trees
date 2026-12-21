"""Is it the judge or the way of thinking that holds the planner back? (docs/REVIEW.md) Nothing is trained.

A measuring stick, not a way of playing: AlphaZero's tree search (chessr/search.py, its settings untouched) thinks with
our own frozen network on the 2,000 fresh positions of step 3d. At the root it may only choose among the 4 moves that
Stockfish valued, as the planner does, so what each choice gives away is known. If it goes on improving with more
boards, the network knows more than our dream gets out of it. If it stops early, the network's judge is the limit.

    python scripts/check_search.py search --part 0 --of 4      (graphics card; every part takes its share of the positions)
    python scripts/check_search.py missing                     (Stockfish: what do moves outside the 4 cost?)
    python scripts/check_search.py answers --part 0 --of 4     (graphics card; what if our dream loops could try other answers of ours?)
    python scripts/check_search.py report
"""
from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ["KERAS_BACKEND"] = "jax"
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

from check_longer_dreams import analyse, board, value_for  # noqa: E402
from chessr import encoding as enc, paths  # noqa: E402
from chessr.arena import MAX_LEGAL  # noqa: E402
from chessr.search import PUCT, Node, softmax_priors, terminal_value  # noqa: E402

STOPS = (5, 10, 20, 50, 100, 200, 400, 800)                   # playouts (new boards, or finished games) after which we look
SHAPES = ((2, 1), (2, 2), (3, 2), (3, 3))                     # replies dreamt at every step, answers of ours to each; (2, 1) as in step 5
LOOPS = (0, 1, 2, 4, 8, 16)


class Tree:
    """One position. Every playout adds one board and averages its value into the moves that led there."""

    def __init__(self, b, moves, priors, value):
        self.b, self.root, self.steps = b, Node(), 0
        self.root.expand(moves, priors, value)

    def walk(self, rules: PUCT):
        """To a board not seen yet: (path, node, tokens, legal ids, moves). None if the game ends there: counted at once."""
        node, path, b, out = self.root, [], self.b, None
        while node.moves is not None and node.terminal is None:
            i = rules._select(node)
            path.append((node, i))
            b.push(node.moves[i])
            if node.children[i] is None:
                node.children[i] = Node()
            node = node.children[i]
        if node.terminal is None:
            node.terminal = terminal_value(b)
        if node.terminal is not None:
            rules._backup(path, node.terminal)
        else:
            moves = list(b.legal_moves)
            ids = np.fromiter((enc.move_to_index(m, b.turn) for m in moves), np.int16, len(moves))
            out = (path, node, enc.encode_board(b), ids, moves)
        self.steps += len(path)
        for _ in path:
            b.pop()
        return out


def worst(node: Node) -> float:
    """The same boards added up the other way: each side takes its best move, only the last boards count."""
    if node.terminal is not None:
        return node.terminal
    v = [-worst(c) for c in node.children if c is not None and (c.terminal is not None or c.moves is not None)]
    return max(v) if v else node.value


def looker(judge: str, new_judge: str, size: int):
    """boards -> logits of their legal moves, win chance for the side to move. judge: old (the model's own) or new (step 4's)."""
    import jax
    import jax.numpy as jnp
    from chessr.dreamlearn import DreamLearner
    m = DreamLearner(paths.RUNS / "rl_long/last.keras", paths.RUNS / "imagine_gpu/winner", valuer=new_judge if judge == "new" else None)

    @jax.jit
    def look(tv, fz, tokens, legal):
        z, mask = m.net(fz, "encode", tokens.astype(jnp.int32)), m.mask_of(legal)
        r = m.judge_net.stateless_call(tv, [], [z, mask])[0]
        v = m.net(fz, "valuer", [z, mask])["value"] if judge == "new" else r["value"]
        return jnp.take_along_axis(r["policy"], jnp.maximum(legal, 0).astype(jnp.int32), 1).astype(jnp.float32), m.wp(v.astype(jnp.float32))

    def run(tokens, ids):
        n = len(tokens)
        t, g = np.zeros((size, 68), np.uint8), np.full((size, MAX_LEGAL), -1, np.int16)
        t[:n] = tokens
        for i, x in enumerate(ids):
            g[i, :len(x)] = x
        lg, wp = jax.device_get(look(m.tv, m.fz, t, g))
        return [lg[i, :len(x)] for i, x in enumerate(ids)], wp[:n]
    return run


def search(a, out):
    P = json.loads((paths.EVAL / "longer/positions.json").read_text())["fresh"][:a.n]
    mine = np.arange(len(P))[a.part::a.of]
    bs, rules, stops = [board(P[i]["fen"], P[i]["moves"]) for i in mine], PUCT(None), [s for s in STOPS if s <= a.nodes]
    n, keep, order = len(bs), {"at": mine, "stops": np.array(stops)}, []
    for judge in a.judges.split(","):
        look, t = looker(judge, a.new_judge, n + -n % 64), time.time()
        legal = [list(b.legal_moves) for b in bs]
        lg, wp = look(np.stack([enc.encode_board(b, b.is_repetition(2)) for b in bs]),
                      [np.array([enc.move_to_index(m, b.turn) for m in ms], np.int16) for b, ms in zip(bs, legal)])
        trees = []
        order = [[ms[k].uci() for k in np.argsort(-g, kind="stable")] for ms, g in zip(legal, lg)]
        same = np.mean([o[:len(P[i]["candidates"])] == P[i]["candidates"] for o, i in zip(order, mine)])
        print(f"{judge}: the model's first moves are step 3d's candidates in {same:.1%}", flush=True)
        for b, i, ms, g, w in zip(bs, mine, legal, lg, wp):
            by = {m.uci(): (m, p) for m, p in zip(ms, softmax_priors(g))}
            four = [by[u] for u in P[i]["candidates"]]
            p = np.array([x[1] for x in four])
            trees.append(Tree(b, [x[0] for x in four], p / p.sum(), 2 * float(w) - 1))
        V, open_ = np.full((n, 4), np.nan), []                    # the judge alone, right after each move
        for j, tr in enumerate(trees):
            for k, m in enumerate(tr.root.moves):
                tr.b.push(m)
                v = terminal_value(tr.b)
                if v is None:
                    open_.append((j, k, enc.encode_board(tr.b), enc.legal_move_indices(tr.b)))
                else:
                    V[j, k] = (1 - v) / 2
                tr.b.pop()
        for s in range(0, len(open_), n):
            part = open_[s:s + n]
            for (j, k, _, _), w in zip(part, look(np.stack([x[2] for x in part]), [x[3] for x in part])[1]):
                V[j, k] = 1 - w
        N, Q, M = (np.full((len(stops), n, 4), np.nan) for _ in range(3))
        for step in range(1, stops[-1] + 1):
            got = [x for x in (tr.walk(rules) for tr in trees) if x is not None]
            if got:
                lg, wp = look(np.stack([x[2] for x in got]), [x[3] for x in got])
                for (path, node, _, _, moves), g, w in zip(got, lg, wp):
                    v = 2 * float(w) - 1
                    node.expand(moves, softmax_priors(g), v)
                    rules._backup(path, v)
            if step in stops:
                s = stops.index(step)
                for j, tr in enumerate(trees):
                    r = tr.root
                    k = len(r.moves)
                    N[s, j, :k] = r.N
                    Q[s, j, :k] = np.where(r.N > 0, (r.W / np.maximum(r.N, 1) + 1) / 2, np.nan)
                    M[s, j, :k] = [np.nan if c is None else (1 - worst(c)) / 2 for c in r.children]
                print(f"{judge}: {step} boards, {np.mean([tr.steps for tr in trees]) / step:.1f} half-moves deep on average, {time.time() - t:.0f}s", flush=True)
        keep |= {f"V_{judge}": V, f"N_{judge}": N, f"Q_{judge}": Q, f"M_{judge}": M}
    np.savez_compressed(out / f"part_{a.part}.npz", **keep)
    (out / f"order_{a.part}.json").write_text(json.dumps({int(i): o for i, o in zip(mine, order)}))


class Dreamt:
    """A board of a growing dream: our win chance there, the moves the network likes best there, the boards that follow it."""
    __slots__ = ("path", "ours", "wp", "first", "kids")

    def __init__(self, path, ours):
        self.path, self.ours, self.wp, self.first, self.kids = path, ours, None, (), []

    def worth(self):
        """The opponent takes the reply that is worst for us, we take our best answer."""
        return (max if self.ours else min)(k.worth() for k in self.kids) if self.kids else self.wp

    def ending(self):
        """The last board of the line that decides what it is worth."""
        return (max if self.ours else min)(self.kids, key=Dreamt.worth).ending() if self.kids else self


def answers(a, out):
    """Step 5's loops with the fixed rule instead of the planner: every loop continues the line that decides the favourite's
    score, with the opponent's replies and one or more answers of ours to each. Real boards; the choice is worst reply + 0.02 log policy."""
    P = json.loads((paths.EVAL / "longer/positions.json").read_text())["fresh"][:a.n]
    mine = np.arange(len(P))[a.part::a.of]
    bs, keep = [board(P[i]["fen"], P[i]["moves"]) for i in mine], {"at": mine}
    for judge in a.judges.split(","):
        size = a.batch
        look, t, seen = looker(judge, a.new_judge, size), time.time(), {}

        def see(todo):
            """Value and first moves of every (position, board), each board looked at once."""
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
                    new.append((i, x, enc.encode_board(b), np.fromiter((enc.move_to_index(m, b.turn) for m in ms), np.int16, len(ms)), ms))
                    seen[i, x.path] = None
                else:
                    seen[i, x.path] = (1 + v if x.ours else 1 - v) / 2, ()
                for _ in x.path:
                    b.pop()
            for s in range(0, len(new), size):
                part = new[s:s + size]
                for (i, x, _, _, ms), g, w in zip(part, *look(np.stack([y[2] for y in part]), [y[3] for y in part])):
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

        lg = [g for s in range(0, len(bs), size) for g in look(np.stack([enc.encode_board(b, b.is_repetition(2)) for b in bs[s:s + size]]), [
            np.array([enc.move_to_index(m, b.turn) for m in b.legal_moves], np.int16) for b in bs[s:s + size]])[0]]
        logp = np.full((len(bs), 4), -np.inf)
        for j, (b, i, g) in enumerate(zip(bs, mine, lg)):
            p = {m.uci(): v for m, v in zip(b.legal_moves, np.log(softmax_priors(g)))}
            logp[j, :len(P[i]["candidates"])] = [p[u] for u in P[i]["candidates"]]
        W, B = np.full((len(SHAPES), len(LOOPS), len(bs), 4), np.nan), np.zeros((len(SHAPES), len(LOOPS)))
        for k, (replies, own) in enumerate(SHAPES):
            tops = [[Dreamt((b.parse_uci(u),), False) for u in P[i]["candidates"]] for b, i in zip(bs, mine)]
            see([(j, c) for j, cs in enumerate(tops) for c in cs])
            dream_on([(j, c) for j, cs in enumerate(tops) for c in cs], replies, own)
            for loop in range(LOOPS[-1] + 1):
                if loop in LOOPS:
                    s = LOOPS.index(loop)
                    for j, cs in enumerate(tops):
                        W[k, s, j, :len(cs)] = [c.worth() for c in cs]
                    stack = [c for cs in tops for c in cs]
                    while stack:
                        x = stack.pop()
                        B[k, s] += 1 / len(bs)
                        stack += x.kids
                if loop == LOOPS[-1]:
                    break
                ends = []
                for j, cs in enumerate(tops):
                    for c in sorted(range(len(cs)), key=lambda c: -(cs[c].worth() + .02 * logp[j, c])):
                        x = cs[c].ending()
                        if x.first:
                            ends.append((j, x))
                            break
                dream_on(ends, replies, own)
            print(f"{judge}: {replies} replies, {own} answers: {B[k].round(0).astype(int).tolist()} boards after {list(LOOPS)} loops, {time.time() - t:.0f}s", flush=True)
        keep |= {f"W_{judge}": W, f"B_{judge}": B, "logp": logp}
    np.savez_compressed(out / f"answers_{a.part}.npz", **keep)


def outside(x):
    """Stockfish's best move of all, and its value if the model did not consider it."""
    b = board(x["fen"], x["moves"])
    side, best = b.turn, analyse(b, 200000)["pv"][0]
    if best.uci() in x["candidates"]:
        return best.uci(), None
    b.push(best)
    return best.uci(), value_for(b, side, 60000)


def missing(a, out):
    P = json.loads((paths.EVAL / "longer/positions.json").read_text())["fresh"][:a.n]
    with ProcessPoolExecutor(a.workers) as ex:
        r = list(ex.map(outside, P, chunksize=4))
        (out / "missing.json").write_text(json.dumps(r))
        print("best moves done", flush=True)
        for c in multiprocessing.active_children():               # the engine's thread would keep them alive for ever
            c.terminate()
        os._exit(0)


def report(a, out):
    P = json.loads((paths.EVAL / "longer/positions.json").read_text())["fresh"][:a.n]
    lab = json.loads((paths.EVAL / "longer/labels.json").read_text())[:a.n]
    n = len(P)
    sf = np.full((n, 4), np.nan)
    for i, r in enumerate(lab):
        sf[i, :len(r)] = r
    loss, at = np.nanmax(sf, 1, keepdims=True) - sf, np.arange(n)
    boot = np.random.default_rng(0).integers(0, n, (10000, n))
    got = np.array([x["candidates"].index(x["played"]) if x["played"] in x["candidates"] else -1 for x in P])
    A = np.where(got >= 0, loss[at, np.maximum(got, 0)], np.nan)
    A = np.where(np.isfinite(A), A, np.nanmean(A))
    res = {}

    def show(name, x):
        r = [100 * x.mean(), 100 * (A - x).mean(), *np.percentile(100 * (A - x)[boot].mean(1), [2.5, 97.5])]
        res[name] = [round(float(v), 3) for v in r]
        print(f"  {name:58s} gives away {r[0]:.2f} per 100 moves; better than planner A by {r[1]:+.2f} [{r[2]:+.2f}, {r[3]:+.2f}]")

    def less(name, d):
        r = [100 * d.mean(), *np.percentile(100 * d[boot].mean(1), [2.5, 97.5])]
        res[name] = [round(float(v), 3) for v in r]
        print(f"      {name}: {r[0]:+.2f} [{r[1]:+.2f}, {r[2]:+.2f}]")
    print(f"{n} positions")
    show("first choice, 1 board", loss[:, 0])
    show("planner A, 21 boards", A)
    parts, D = [np.load(f) for f in sorted(out.glob("part_*.npz"))], {}
    if parts:
        assert sorted(np.concatenate([p["at"] for p in parts])) == list(range(n)), "parts are missing"
        stops = parts[0]["stops"]
    for judge in ("old", "new"):
        if not parts or f"N_{judge}" not in parts[0].files:
            continue
        x = {k: np.empty((len(stops), n, 4)) for k in "NQM"}
        for k in x:
            for p in parts:
                x[k][:, p["at"]] = p[f"{k}_{judge}"]
        V = np.empty((n, 4))
        for p in parts:
            V[p["at"]] = p[f"V_{judge}"]
        show(f"{judge} judge alone, right after the move", loss[at, np.where(np.isfinite(sf), V, -1).argmax(1)])
        for s, boards in enumerate(stops):
            N, Q, M = (np.where(np.isfinite(sf), x[k][s], np.nan) for k in "NQM")
            show(f"{judge} judge, averaging, {boards} boards", loss[at, np.nan_to_num(N + np.nan_to_num(Q) * 1e-3, nan=-1).argmax(1)])
            busy = N >= .1 * np.nanmax(N, 1, keepdims=True)      # a move hardly looked at has no reliable outcome
            D[judge, int(boards)] = loss[at, np.where(busy & np.isfinite(M), M, -1).argmax(1)]
            show(f"{judge} judge, worst reply on them, {boards} boards", D[judge, int(boards)])
    if parts and "N_new" in parts[0].files:
        sizes = [int(b) for b in stops if b >= 20]
        less("step 4's judge gives away less than today's, mean of 20 to 800 boards", np.mean([D["old", b] - D["new", b] for b in sizes], 0))
        less("100 to 400 boards, today's judge", D["old", 100] - D["old", 400])
        less("400 to 800 boards, today's judge", D["old", 400] - D["old", 800])
    parts, X = [np.load(f) for f in sorted(out.glob("answers_*.npz"))], {}
    for judge in ("old", "new"):
        if not parts or f"W_{judge}" not in parts[0].files:
            continue
        W, logp = np.empty((len(SHAPES), len(LOOPS), n, 4)), np.empty((n, 4))
        for p in parts:
            W[:, :, p["at"]], logp[p["at"]] = p[f"W_{judge}"], p["logp"]
        for k, (replies, own) in enumerate(SHAPES):
            choice = [np.where(np.isfinite(sf), np.nan_to_num(w + .02 * logp, nan=-9), -np.inf).argmax(1) for w in W[k]]
            x = [loss[at, c] for c in choice]
            X[judge, k], name = x, f"{judge} judge, {replies} replies, {own} answers"
            for s, loops in enumerate(LOOPS):
                show(f"{name}, {loops} loops, {np.mean([p[f'B_{judge}'][k, s] for p in parts]):.0f} boards", x[s])
                if s:
                    less(f"{name}, {loops} loops: better than without loops by", x[0] - x[s])
            print("      its first favourite, compared with Stockfish's opinion: " + ", ".join(
                f"{loops} loops {np.nanmean(w[at, choice[0]] - sf[at, choice[0]]):+.3f}" for loops, w in zip(LOOPS, W[k])))
            if k:
                less(f"{name}, no loops: better than 2 replies and 1 answer by", X[judge, 0][0] - x[0])
    if ("new", 3) in X:
        less("no loops: 3 replies, 3 answers and step 4's judge instead of 2 replies, 1 answer and today's judge", X["old", 0][0] - X["new", 3][0])
        for what, a, b, loops in (("a second answer (2 replies)", 0, 1, 0), ("a third answer (3 replies)", 2, 3, 0), ("a third reply (2 answers)", 1, 2, 0),
                                  ("4 loops instead of none (3 replies, 3 answers)", 3, 3, 4)):
            less(f"both judges averaged, {what}", np.mean([X[j, a][0] - X[j, b][LOOPS.index(loops)] for j in ("old", "new")], 0))
    f = out / "missing.json"
    if f.exists():
        r, order = json.loads(f.read_text()), {}
        for q in out.glob("order_*.json"):
            order |= {int(k): v for k, v in json.loads(q.read_text()).items()}
        cost = np.array([0.0 if v is None else v - np.nanmax(sf[i]) for i, (_, v) in enumerate(r)])
        rank = np.array([order[i].index(u) for i, (u, _) in enumerate(r)])
        g = 100 * cost[boot].mean(1)
        print(f"  the best move of all is among the 4 in {np.mean([v is None for _, v in r]):.1%}; leaving out the others costs "
              f"{100 * cost.mean():.2f} per 100 moves [{np.percentile(g, 2.5):.2f}, {np.percentile(g, 97.5):.2f}]")
        print("  it is among the model's first " + ", ".join(f"{k}: {np.mean(rank < k):.1%}" for k in (1, 2, 4, 6, 8, 12, 16)))
        res["outside"] = {"among_4": float(np.mean([v is None for _, v in r])), "cost": float(100 * cost.mean())}
    (out / "report.json").write_text(json.dumps(res, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["search", "missing", "answers", "report"])
    ap.add_argument("--out", default=str(paths.EVAL / "search"))
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--of", type=int, default=1)
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--nodes", type=int, default=800)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--judges", default="old,new")
    ap.add_argument("--new-judge", default=str(paths.DATA / "judge_l4/judge/judge.npz"))
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    {"search": search, "missing": missing, "answers": answers, "report": report}[a.what](a, out)


if __name__ == "__main__":
    main()
