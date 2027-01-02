"""Two trained planners against each other, both choosing from the same dreams, best move always (docs/IMAGINATION.md).

    python scripts/duel_planners.py --name A_vs_start --new none=data/runs/plan_wins/A.npz --old none=data/runs/planner/none.npz

Step 6: --dream 3,3 gives the new side dreams with 3 replies and 3 answers of ours; the old side keeps today's (2 and 1),
unless --same-dream: then both sides choose from the same dreams, and only the planners differ.

Step 7: --new-judge gives the new side a second judge of its own, which also names the moves its dream follows. Everything else is the same
for both sides, and the old one keeps --valuer. One compiled dream serves both. Step 8: with --old-leads the old side's judge names its moves too.
Step 9: if one of the two judges is twice as wide, each side has a dream of its own, of the same shape: the narrow judge would cost four times as much in the wide one's.

--sf-nodes 1000 3000: the new side plays Stockfish with so many nodes a move instead of the old side, as in scripts/arena.py. A measuring stick, no mark.

--part 3/10 plays only the openings 3, 13, 23, ... (3,4/10: also 4, 14, ...) and says no result: ten machines can share a match
(scripts/join_match.py). On a machine without a graphics card: --exact --group 1.

A planner is <version>=<weights>, version none (no scratchpad) or kept (it goes along through the game). none=rule:0.0042: no planner, the dream's own rule, with that much trust
in the first impression.
Result: data/matches/<name>/ as written by scripts/arena.py (score of the new one). --mark: Elo it has to reach.
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import sys
import time
from pathlib import Path

os.environ["KERAS_BACKEND"] = "jax"
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

from chessr import paths  # noqa: E402


def verdict(out: Path, name: str, mark: float):
    """Sums up the games in out/new_vs_old.jsonl.gz: score, Elo with its 95% interval, mark reached or not."""
    from arena import show, summarize
    res = summarize(out, 4000)
    (out / "summary.json").write_text(json.dumps(res, indent=1))
    show(res)
    q = res["players"]["new_vs_old"]["rungs"][0]
    ok = q["elo_vs_rung"] >= mark and q["ci95"][0] > 0
    (out / "verdict.json").write_text(json.dumps({"elo": q["elo_vs_rung"], "ci95": q["ci95"], "mark": mark, "passed": bool(ok), "behind": q["elo_vs_rung"] < 0}))
    print(f"{name}: {q['elo_vs_rung']:+.1f} [{q['ci95'][0]:+.1f}, {q['ci95'][1]:+.1f}]; mark (+{mark:g} Elo, whole interval above 0): "
          f"{'PASSED' if ok else 'FAILED'}", flush=True)


def main():
    from chessr.arena import play_match
    from chessr.dreamlearn import N_TWICE, Memory
    from chessr.imagine import is_wide, room_for
    from chessr.planlearn import PlanLearner
    from chessr.thinking import read_rule
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--new", required=True)
    ap.add_argument("--old", required=True)
    ap.add_argument("--base", default=str(paths.RUNS / "rl_long/last.keras"))
    ap.add_argument("--imagination", default=str(paths.RUNS / "imagine_gpu/winner"))
    ap.add_argument("--openings", default=str(paths.EVAL / "book_10ply.epd"))
    ap.add_argument("--n-openings", type=int, default=500)
    ap.add_argument("--part", help="k/n: only every n-th opening, starting with number k (from 0); several: 3,4/10")
    ap.add_argument("--mark", type=float, default=0.0)
    ap.add_argument("--valuer", help="weights of a second judge for the new side's dreams (step 4); the old side keeps the old one")
    ap.add_argument("--new-judge", help="the new side's own second judge, which also names the moves (step 7); with --valuer for the old side")
    ap.add_argument("--old-leads", action="store_true", help="with --new-judge: --valuer names the moves of the old side, too (step 8)")
    ap.add_argument("--think", help="with --new-judge: the new side's dreams go on where it matters, by the rule in this file (step 10, chessr/thinking.py)")
    ap.add_argument("--old-thinks", action="store_true", help="with --think: the old side's dreams do so too")
    ap.add_argument("--old-think", help="with --think: the old side's dreams go on by the rule in this other file")
    ap.add_argument("--recall", help="with --new-judge: on the new side this short judge, which remembers the boards before, judges every pictured board (chessr/recall.py)")
    ap.add_argument("--dream", help="replies and answers of ours in the new side's dreams, for example 3,3 (step 6)")
    ap.add_argument("--rules", help="the new side's closer look at what is allowed on a pictured board (step 6b)")
    ap.add_argument("--same-dream", action="store_true", help="the old side has the new side's dream, second judge and closer look too")
    ap.add_argument("--sf-nodes", type=int, nargs="+", default=[], help="against Stockfish with so many nodes a move, every opening at every level")
    ap.add_argument("--max-plies", type=int, default=600, help="games longer than this are drawn (short ones for a trial)")
    ap.add_argument("--fixed", action="store_true", help="always dream about max-groups at once: one batch size to compile")
    ap.add_argument("--exact", action="store_true", help="never dream about an empty place: one more batch size to compile for every number of groups")
    ap.add_argument("--lockstep", action="store_true", help="workers x group games at once that all wait for the same side: every batch is one side's, and full; --max-groups does not count")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--group", type=int, default=32)
    ap.add_argument("--max-groups", type=int, default=1, help="groups dreamt at once; 64 boards in float32 need about 5 GB")
    ap.add_argument("--precision", default="float32")
    a = ap.parse_args()
    if a.lockstep:
        a.max_groups = a.workers
    kind = {"none": (0, False), "kept": (8, True)}
    arms = {n: (*kind[x.split("=", 1)[0]], x.split("=", 1)[1]) for n, x in (("new", a.new), ("old", a.old))}
    memory, notes = Memory(), {}
    shape, sides = dict(zip(("replies", "answers"), map(int, a.dream.split(",")))) if a.dream else {}, []
    assert a.valuer and a.same_dream or not a.new_judge
    assert (a.new_judge or not a.think) and (a.think or not a.old_thinks and not a.old_think) and not (a.old_thinks and a.old_think)
    assert a.new_judge or not a.recall
    if a.dream and not a.same_dream:                                  # two shapes of dream: each side has its own
        sides = [(PlanLearner(a.base, a.imagination, {"new": arms["new"]}, a.precision, valuer=a.valuer, rules=a.rules, **shape), 0, None),
                 (PlanLearner(a.base, a.imagination, {"old": arms["old"]}, a.precision), 0, None)]
    elif a.old_thinks and a.old_leads and a.new_judge == a.valuer and not a.recall:    # one and the same dream, and both think on in it: only the planners differ
        L = PlanLearner(a.base, a.imagination, arms, a.precision, valuer=a.valuer, rules=a.rules, lead=True, think=read_rule(a.think), **shape)
        sides = [(L, 0, None), (L, 1, None)]
    elif a.new_judge and (a.think or a.recall or is_wide(a.new_judge) != is_wide(a.valuer)):      # the same shape of dream, but not of network, or only one goes on
        sides = [(PlanLearner(a.base, a.imagination, {n: arms[n]}, a.precision, valuer=judge, rules=a.rules, lead=lead, think=think, recall=a.recall if n == "new" else None, **shape), 0, None)
                 for n, judge, lead, think in (("new", a.new_judge, True, read_rule(a.think) if a.think else None),
                                               ("old", a.valuer, a.old_leads, read_rule(a.old_think or a.think) if a.old_think or a.old_thinks else None))]
    elif a.new_judge:                                                 # the same dream with other weights for each side
        L = PlanLearner(a.base, a.imagination, arms, a.precision, valuer=a.valuer, rules=a.rules, lead=a.old_leads,
                        **room_for(a.valuer, a.new_judge), **shape)
        sides = [(L, 0, L.m.other(a.new_judge, True)), (L, 1, None)]
    if sides:
        assert not any(k for k, _, _ in arms.values())                # without scratchpads
        step = 8 * sides[0][0].m.n_dev
        size = -(-5 * a.group * a.max_groups // (8 * step)) * step    # each side moves in about half of the games
        if a.sf_nodes or a.lockstep:
            size = -(-a.group * a.max_groups // step) * step          # one side in all of them
    else:
        assert a.same_dream or not a.rules
        L = PlanLearner(a.base, a.imagination, arms, a.precision, valuer=a.valuer, rules=a.rules, **shape)
        fz_old = {k: v for k, v in L.m.fz.items() if k != "valuer"}
        start = [L.start["new"], L.start["old"]]
    fens = [" ".join(x.split()[:4]) for x in Path(a.openings).read_text().splitlines() if x.strip()][:a.n_openings]
    ks, n = (a.part or "0/1").split("/")
    ks, n = {int(k) for k in ks.split(",")}, int(n)
    assert ks <= set(range(n))
    match = "new_vs_stockfish" if a.sf_nodes else "new_vs_old"
    specs = [{"opening": i, "fen": f, "white": w, "nodes": x, "uid": 2 * (i + k * len(fens)) + (not w)} for k, x in enumerate(a.sf_nodes or [0]) for i, f in enumerate(fens) if i % n in ks for w in (True, False)]
    times = {}

    def pick(tokens, legal, uid):
        t, real = time.time(), (uid >= 0) & (legal[:, 0] >= 0)
        move = choose(tokens, legal, uid)
        who = "new" if a.sf_nodes else {(0,): "new", (1,): "old"}.get(tuple(np.unique((tokens[real, 67] & 1) != (uid[real] & 1))), "both")
        times.setdefault((len(uid), who), []).append(time.time() - t)
        return move

    def choose(tokens, legal, uid):
        _, first = np.unique(uid, return_index=True)                  # groups may be repeated to fill the batch
        first = first[(uid[first] >= 0) & (legal[first, 0] >= 0)]
        twice = np.zeros((len(uid), N_TWICE, 2), np.uint32)
        twice[first] = memory.look(uid[first], tokens[first])
        arm = ((tokens[:, 67] & 1) != (uid & 1)).astype(np.int32)     # even number: the new one (0) is White
        if sides:
            move, after = np.zeros(len(uid), np.int16), np.zeros((len(uid), 2), np.uint32)
            for k, (side, who, fz) in enumerate(sides):
                rows = first[arm[first] == k]
                for s in range(0, len(rows), size):
                    r = rows[s:s + size]
                    i = np.concatenate([r, np.repeat(r[:1], size - len(r))])
                    may = legal[i]                                    # a copy; those that only fill the batch have one move and so nothing to think about
                    may[len(r):, 1:] = -1
                    x = side.act(tokens[i], may, twice[i], np.zeros((size, 0, 256), np.float32), np.full(size, who, np.int32), greedy=True, fz=fz)
                    move[r], after[r] = x[0][:len(r)], x[6][:len(r)]
            memory.moved(uid[first], after[first])                    # against Stockfish nobody asks it about the board after its move
            return move
        mine = np.stack([notes.get((int(u), int(k)), start[k]) for u, k in zip(uid, arm)])
        move, _, _, _, new, _, after, _ = L.act(tokens, legal, twice, mine, arm, greedy=True)
        if a.valuer and not a.same_dream:                             # the old side dreams with the old judge
            o_move, _, _, _, o_new, _, o_after, _ = L.act(tokens, legal, twice, mine, arm, greedy=True, fz=fz_old)
            move, new, after = np.where(arm == 1, o_move, move), np.where((arm == 1)[:, None, None], o_new, new), np.where((arm == 1)[:, None], o_after, after)
        memory.moved(uid[first], after[first])
        for i in first:
            notes[int(uid[i]), int(arm[i])] = new[i]
        return move
    pick.by_game = True
    out = paths.MATCHES / a.name
    out.mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps(vars(a), indent=1))
    (out / "players.json").write_text(json.dumps([match]))
    t = time.time()

    def sink_to(f):
        def keep(r):
            f.write(json.dumps({**r, "score": r["score"] if r["white"] or r["nodes"] else 1 - r["score"]}) + "\n")      # against Stockfish it is the player's already
            f.flush()                                                 # a job that is stopped leaves its finished games
            for k in (0, 1):
                notes.pop((r["uid"], k), None)
            memory.forget(r["uid"])
        return keep
    with gzip.open(out / f"{match}.part", "wt") as f:
        st = play_match(pick, specs, str(paths.stockfish_path()), a.workers, a.group, a.max_groups, a.max_plies, sink=sink_to(f), rep=True, fixed=a.fixed, exact=a.exact, lockstep=a.lockstep,
                        report=lambda s, t: print(f"  {s['games']}/{len(specs)} games, {t:.0f}s", flush=True))
    (out / f"{match}.part").replace(out / f"{match}.jsonl.gz")
    for (size, who), x in sorted(times.items()):                      # in lockstep every step belongs to one player
        rest = x[1:] or x
        print(f"  {len(x)} times {size} positions, {who}: {np.mean(rest):.2f}s, half of them under {np.median(rest):.2f}s, {size / np.mean(rest):.2f} a second; the first took {x[0]:.0f}s", flush=True)
    print(f"{len(specs)} games in {time.time() - t:.0f}s; {st['positions']:,} positions, {st['positions'] / st['batches']:.0f} at once on average", flush=True)
    if a.sf_nodes:
        from arena import show, summarize
        res = summarize(out, 4000)
        (out / "summary.json").write_text(json.dumps(res, indent=1))
        show(res)
    elif not a.part:                                                  # no Elo from a part of a match
        verdict(out, a.name, a.mark)


if __name__ == "__main__":
    main()
