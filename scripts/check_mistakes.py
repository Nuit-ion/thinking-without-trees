"""Where the player that thinks on still goes wrong: what was missing? (docs/IMAGINATION.md, "Loops that doubt".) A measurement; nothing is trained.

    python scripts/check_mistakes.py --record data/runs/thoughts_narrow --judge data/runs/school/school.npz --think configs/think.json
    python scripts/check_mistakes.py --record data/runs/eight_narrow --labels data/runs/eight_labels --judge data/runs/school/school.npz --think configs/second.json         the way of thinking of chessr/wider.py
    python scripts/check_mistakes.py ... --longer data/runs/longer --price 0.02 --rounds 60          what is left after thinking as long as scripts/think_longer.py did

Takes recorded positions (scripts/record_thoughts.py) in which the rule's choice gives away more than --least, and thinks again there on real boards, so that every board has its moves. Stockfish then looks much
longer (--nodes) at the best move and at the chosen one. Where the mistake is real, take the move the player judges worse of the two, and follow Stockfish's best play from there, asking the network about every board
on the way: from which half-move on does it see at least half of what it had missed?

    blind         not within --deep half-moves: only a better judge helps
    not proposed  it would see it, but a move on the way there is not among the few that a dream looks at
    second look   it is among the next three likeliest moves, which only a second thought looks at, and none did (chessr/wider.py)
    not reached   all moves on the way were proposed, but no thought went there: more thoughts, or a better sense for where to look
    outvoted      the board was in the dream, and did not count enough

Of every real mistake it is written down (mistakes.json) which move was the first one missing: whose it is, how far down the line, and how many other moves the network finds likelier.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
import time
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

os.environ["KERAS_BACKEND"] = "jax"
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import chess  # noqa: E402
import numpy as np  # noqa: E402

import make_practice  # noqa: E402
from chessr import encoding as enc, paths, wider  # noqa: E402
from chessr.thinking import FIRST, MORE, A, R, Record, loops, read_rule, score, unpacked  # noqa: E402

CAUSES = ("blind", "not proposed", "second look", "not reached", "outvoted")


def choices(folder, rule, rounds) -> tuple:
    """What the rule chooses in every recorded position of the openings to try on, and what that gives away: index, choice, loss."""
    out = []
    for f in sorted(Path(folder).glob("thoughts_*.npz")):
        with np.load(f) as z:
            x = {k: z[k] for k in z.files}
        i = np.flatnonzero(x["group"] % 5 < 3)
        for s in np.split(i, range(512, len(i), 512)):
            y = unpacked({k: v[s] for k, v in x.items()})
            *_, (st, _) = loops(Record(y), rule, rounds)
            c = np.where(np.isnan(y["sf"]), -np.inf, score(st, y["logp"], rule)).argmax(1)
            out.append((y["index"], c, np.nanmax(y["sf"], 1) - y["sf"][np.arange(len(s)), c]))
    return tuple(np.concatenate(o) for o in zip(*out))


def wider_choices(folder, labels, rule, rounds) -> tuple:
    """The same for a record of scripts/record_wider.py with the values of scripts/label_candidates.py; also the candidates (n, K) and these values."""
    from try_wider import labelled
    out = []
    for f in sorted(Path(folder).glob("wider_*.npz")):
        with np.load(f) as z:
            x = {k: z[k] for k in z.files}
        i, sf = labelled(x, np.flatnonzero(x["group"] % 5 < 3), labels)
        for s in np.split(np.arange(len(i)), range(512, len(i), 512)):
            y = wider.fewer(wider.unpacked({k: v[i[s]] for k, v in x.items()} | {"sf": sf[s]}), rule.candidates)
            c, lost = np.zeros(len(s), int), np.zeros(len(s))
            for rows, st, _, m in wider.thinking(wider.Record(y), rule, rounds):
                c[rows] = np.where(np.isnan(y["sf"][rows]), -np.inf, wider.choice(m, wider.in_the_end(m, st, rule), y["logp"][rows], rule)).argmax(1)
            lost = np.nanmax(y["sf"], 1) - y["sf"][np.arange(len(s)), c]
            out.append((y["index"], c, lost, y["moves"][:, :rule.candidates], y["sf"][:, :rule.candidates]))
    return tuple(np.concatenate(o) for o in zip(*out))


def longer_choices(folder, labels, price) -> tuple:
    """The same for a player that has thought for long (scripts/think_longer.py) and stops when no thought is worth `price` times what its rule asks for."""
    import think_longer as tl
    from try_wider import labelled
    d = tl.taken(folder)
    i, sf = labelled(d, np.arange(len(d["index"])), labels)
    sf, n = np.where(sf == 65535, np.nan, sf / 65534.0), np.arange(len(i))
    c = np.where(np.isnan(sf), -np.inf, d["worth"][tl.stopped(d, price)[i], i]).argmax(1)
    return d["index"][i], c, np.nanmax(sf, 1) - sf[n, c], d["moves"][i], sf


def pictured(rec, m) -> list:
    """What the record calls the boards after our answers in these thoughts, position by position (chessr/wider.py, `thinking`)."""
    row, names = np.arange(rec.n)[:, None], np.tile(np.arange(rec.K), (rec.n, 1))
    for t in range(m.at.shape[1]):
        at, way = m.at[:, t:t + 1], m.way[:, t:t + 1]
        k = rec.known(np.where(at >= 0, names[row, np.maximum(at, 0)], -1), way)
        names = np.concatenate([names, np.where(k >= 0, rec.K + wider.NINE * k + np.arange(wider.NINE), -1)], 1)
    return names


def _look(job):
    """(board, its name) -> name, win chance for whoever moved last, Stockfish's best play from there. As the labels were made (scripts/make_practice.py), only longer."""
    b, k = job
    if not any(b.legal_moves) or b.is_insufficient_material():
        return k, (1.0 if b.is_checkmate() else 0.5), []
    make_practice.ENGINE.say("ucinewgame")
    v, pv = make_practice.ask(b.fen(), make_practice.SETTINGS[0])
    return k, 1 - v, [chess.Move.from_uci(u) for u in pv]


def lines_of(boards):
    """The moves from the first board on, of (number, path) of the boards on the way."""
    return boards[-1][1][1:] if boards else ()


def main():
    import record_thoughts as rt
    import record_wider as rw
    from test_deeper import numbers
    ap = argparse.ArgumentParser()
    ap.add_argument("--record", required=True)
    ap.add_argument("--judge", required=True)
    ap.add_argument("--think", required=True)
    ap.add_argument("--labels", default="", help="the record is one of scripts/record_wider.py with all its candidates valued (scripts/label_candidates.py), and the rule one of chessr/wider.py")
    ap.add_argument("--longer", default="", help="the folder of the long_*.npz of scripts/think_longer.py: what is left after such long thinking by the rule")
    ap.add_argument("--price", type=float, default=0.02, help="with --longer: a thought has to be worth so many times what the rule asks for")
    ap.add_argument("--rounds", type=int, default=60, help="with --longer: so many rounds at most")
    ap.add_argument("--run", default="mistakes")
    ap.add_argument("--base", default=str(paths.RUNS / "rl_long/last.keras"))
    ap.add_argument("--imagination", default=str(paths.RUNS / "imagine_gpu/winner"))
    ap.add_argument("--precision", default="float32")
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--skip", type=int, default=0, help="leave out the first ones of the order drawn by lot: another job had them")
    ap.add_argument("--least", type=float, default=0.02)
    ap.add_argument("--nodes", type=int, default=1_000_000)
    ap.add_argument("--deep", type=int, default=12)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    t0, (rule, rounds) = time.time(), (wider.read_rule if a.labels else read_rule)(a.think)

    def say(*x):
        print(f"[{(time.time() - t0) / 60:.1f} min]", *x, flush=True)
    if a.longer:
        index, _, lost, *known = longer_choices(a.longer, a.labels, a.price)
        rule, rounds = replace(rule, enough=rule.enough * a.price), a.rounds
    else:
        index, _, lost, *known = wider_choices(a.record, a.labels, rule, rounds) if a.labels else choices(a.record, rule, rounds)
    wrong = np.flatnonzero(lost > a.least)
    say(f"{len(lost):,} recorded positions; the thinking player gives away {100 * lost.mean():.3f} per 100 moves, {100 * lost[wrong].sum() / lost.sum():.0f}% of it in the {len(wrong):,} positions where it loses more than {a.least}")
    mine = np.sort(np.random.default_rng(3).permutation(index[wrong])[a.skip:a.skip + a.n])
    with np.load(Path(a.record) / "positions.npz") as z:
        d = {k: z[k] for k in z.files}
    if known:                                                         # the network's likeliest moves and what they are worth, instead of the four of the practice
        place = {int(i): j for j, i in enumerate(index)}
        d["moves"], d["sf"] = ({i: x[place[i]] for i in mine.tolist()} for x in known)

    # think again, on real boards
    look = (rw if a.labels else rt).looker(a)
    bs = [enc.decode_board(t) for t in d["tokens"][mine]]
    legal = [list(b.legal_moves) for b in bs]
    ids = [numbers(b, ms) for b, ms in zip(bs, legal)]
    lp, tops = look(d["tokens"][mine], ids, whole=True)[4], []
    K = rule.candidates if a.labels else 4
    logp, sf = np.full((len(bs), K), -np.inf), np.full((len(bs), K), np.nan)
    for j, (i, ms, k, p) in enumerate(zip(mine, legal, ids, lp)):
        by = {int(x): (m, y) for x, m, y in zip(k, ms, p)}
        four = [(by[int(x)], v) for x, v in zip(d["moves"][i], d["sf"][i]) if x >= 0]
        tops.append([m for (m, _), _ in four])
        logp[j, :len(four)], sf[j, :len(four)] = [y for (_, y), _ in four], [v for _, v in four]
    rows = np.arange(len(bs))
    if a.labels:
        r = rw.Recorder(bs, tops, logp, look, wider.DREAM + rule.each * rounds)
        *_, (s, boards, m) = wider.loops(r.rec, rule, rounds)
        s = wider.in_the_end(m, s, rule)
        worth, chosen = s.last[:, :K], np.where(np.isnan(sf), -np.inf, wider.choice(m, s, logp, rule)).argmax(1)
    else:
        r = rt.Recorder(bs, tops, logp, look)
        *_, (s, boards) = loops(r.rec, rule, rounds)
        worth, chosen = s.worth, np.where(np.isnan(sf), -np.inf, score(s, logp, rule)).argmax(1)
    best = np.nanargmax(sf, 1)
    say(f"thought again in {len(bs)} of them, {boards.mean():.0f} boards each; the choice still differs from the best move in {100 * (chosen != best).mean():.0f}%")
    dreamt = [set() for _ in bs]                                      # every board of the dream, as the moves that lead there
    if a.labels:
        used = pictured(r.rec, m).tolist()
    else:
        used = [[*range(FIRST), *(FIRST + MORE * k + A * x + y for k in range(r.x["at"].shape[1]) for x in range(rule.replies) for y in range(rule.answers))]] * len(bs)
    for i in rows:
        for b in used[i]:
            path = r.last.get((i, b), ((), ()))[0]
            dreamt[i] |= {path[:n] for n in range(1, len(path) + 1)}

    # Stockfish, for much longer
    some = np.flatnonzero(chosen != best)
    after = {(i, c): bs[i].copy(stack=False) for i in some for c in (chosen[i], best[i])}
    for (i, c), b in after.items():
        b.push(tops[i][c])
    with mp.get_context("spawn").Pool(a.workers, make_practice._start, (a.nodes, 128)) as pool:
        said = {k: (v, pv) for k, v, pv in pool.imap_unordered(_look, [(b, k) for k, b in after.items()])}
    real = np.array([said[i, best[i]][0] - said[i, chosen[i]][0] for i in some])
    label = np.array([sf[i, best[i]] - sf[i, chosen[i]] for i in some])
    say(f"Stockfish looked for {a.nodes:,} nodes: by the labels these choices give away {label.mean():.4f}, in truth {real.mean():.4f}; {100 * (real > a.least).mean():.0f}% are real mistakes, in {100 * (real < 0).mean():.0f}% the choice is even the better move")

    # follow best play from the move that is judged worse of the two
    lines, told = [], []
    for i in some[real > a.least]:
        off = {c: worth[i, c] - said[i, c][0] for c in (chosen[i], best[i])}
        c = max(off, key=lambda c: abs(off[c]))
        b, path = after[i, c].copy(), [tops[i][c]]
        lines.append((i, c, []))
        for m in [None, *said[i, c][1][:a.deep]]:
            if m is not None:
                b.push(m)
                path.append(m)
            ms = list(b.legal_moves)
            if rt.over(b, ms) is not None:
                break
            lines[-1][2].append((len(told), tuple(path)))
            told.append((b.copy(stack=False), ms))
    out = look(rt.encoded([rt.facts(b) for b, _ in told]), [numbers(b, ms) for b, ms in told], whole=True)
    got, seen_at, whose, kept = defaultdict(list), [], defaultdict(float), []
    for i, c, boards in lines:
        truth, thought = said[i, c][0], worth[i, c]
        loss, need = said[i, best[i]][0] - said[i, chosen[i]][0], abs(thought - truth) / 2
        v = np.array([out[0][n] if k % 2 else 1 - out[0][n] for k, (n, _) in enumerate(boards)])     # the first board is the opponent's to move
        good = np.abs(v - truth) <= need
        k = next((k for k in range(len(good)) if good[k:k + 3].all()), None)
        side = "too good" if thought > truth else "too bad"
        whose["the chosen move seems " + side if c == chosen[i] else "the best move seems " + side] += loss
        kept.append({"index": int(mine[i]), "board": bs[i].fen(), "chosen": tops[i][chosen[i]].uci(), "best": tops[i][best[i]].uci(), "loss": loss, "label": float(sf[i, best[i]] - sf[i, chosen[i]]),
                     "judged worse": tops[i][c].uci(), "truth": truth, "thought": float(thought), "on the way": v.round(4).tolist(), "doubt": [float(out[1][n]) for n, _ in boards], "line": [m.uci() for m in lines_of(boards)],
                     "seen": k, "cause": "blind"})
        if k is None:
            got["blind"].append(loss)
            continue
        seen_at.append(k)
        cause = "outvoted"
        for (n, _), (_, path) in zip(boards[:k], boards[1:k + 1]):                                   # from one board to the next
            if path not in dreamt[i]:
                b, ms = told[n]
                p = out[4][n][:len(ms)]
                rank = int((p > p[ms.index(path[-1])]).sum())
                if a.labels:
                    cause = "not proposed" if rank >= rw.SIX else "second look" if rank >= rw.SIX // 2 else "not reached"
                else:
                    wide = (R if len(path) == 2 else A) if len(path) <= 3 else rule.replies if len(path) % 2 == 0 else rule.answers
                    cause = "not proposed" if rank >= wide else "not reached"
                m = path[-1]
                kept[-1] |= {"missing": m.uci(), "half-move": len(path), "whose": "theirs" if len(path) % 2 == 0 else "ours", "rank": rank + 1, "chance": float(np.exp(p[ms.index(m)])), "moves": len(ms),
                             "chances": np.sort(np.exp(p))[::-1][:12].round(4).tolist(), "takes": b.is_capture(m), "check": b.gives_check(m), "promotes": m.promotion is not None, "in check": b.is_check()}
                break
        got[cause].append(loss)
        kept[-1]["cause"] = cause
    total, n = sum(map(sum, got.values())), sum(map(len, got.values()))
    print(f"{n} real mistakes, by what was missing (share of the win chance they cost, share of the mistakes):")
    for k in CAUSES:
        print(f"  {k:13s} {100 * sum(got[k]) / total:3.0f}%  {100 * len(got[k]) / n:3.0f}%")
    print("  which of the two moves is judged worse:", ", ".join(f"{k} {100 * v / total:.0f}%" for k, v in sorted(whose.items(), key=lambda x: -x[1])))
    print("  where the network does see it, it does so after this many half-moves of best play:", ", ".join(f"{k}: {(np.array(seen_at) == k).sum()}" for k in range(a.deep + 1)))
    f = paths.RUNS / a.run
    f.mkdir(parents=True, exist_ok=True)
    (f / "mistakes.json").write_text(json.dumps({"positions": int(len(bs)), "labels": float(label.mean()), "truth": float(real.mean()), "causes": got, "seen at": seen_at, "whose": whose, "mistakes": kept}, indent=1))
    missing = [x for x in kept if x["cause"] == "not proposed"]
    print("the move that was not proposed:")
    for name, by in (("whose", lambda x: x["whose"]), ("half-move", lambda x: x["half-move"]), ("place in the network's order", lambda x: next(f"up to {r}" for r in (4, 5, 6, 8, 12, 20, 300) if x["rank"] <= r)),
                     ("kind", lambda x: "takes" if x["takes"] else "check" if x["check"] else "promotes" if x["promotes"] else "quiet")):
        share = defaultdict(float)
        for x in missing:
            share[by(x)] += x["loss"] / max(sum(y["loss"] for y in missing), 1e-9)
        print(f"  {name}:", ", ".join(f"{k} {100 * v:.0f}%" for k, v in sorted(share.items(), key=lambda s: str(s[0]))))
    say("done")


if __name__ == "__main__":
    main()
