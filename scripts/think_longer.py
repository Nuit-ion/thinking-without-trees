"""Does it pay to think much longer? (docs/IMAGINATION.md, "Much longer") A measurement; nothing is trained.

    python scripts/think_longer.py think --record data/runs/eight_narrow --judge data/runs/school/school.npz --think configs/second.json --share 0/4
    python scripts/think_longer.py read --record data/runs/eight_narrow --labels data/runs/eight_labels

think   The player thinks in recorded positions of the openings to try on, on real boards, by the rule of --think, only that a thought has to be worth no more than --price times what it asks for. After every round
        is written down what the candidates are worth, how many boards it has looked at, and what the best thought that is left would be worth. All that it pictured is kept too, as scripts/record_wider.py keeps it.
read    What it gives away if it stops as soon as no thought is worth so much any more, for many such prices: one run shows all budgets. (A cheap player would not have thought quite the same: in its last round
        it would have left out the thoughts that are worth less than its price.)
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from dataclasses import replace
from pathlib import Path

os.environ["KERAS_BACKEND"] = "jax"
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

import record_wider as rw  # noqa: E402
from chessr import encoding as enc, paths, wider  # noqa: E402
from test_deeper import numbers  # noqa: E402

PRICES = (1, 0.5, 0.25, 0.12, 0.06, 0.03, 0.01)


def recorder(tokens, look, K, room):
    """The player at these positions, its K likeliest moves glanced at; and what it says of the positions themselves, with the numbers of these moves, -1: none."""
    bs = [enc.decode_board(t) for t in tokens]
    legal = [list(b.legal_moves) for b in bs]
    ids = [numbers(b, ms) for b, ms in zip(bs, legal)]
    (w, e, _, _, lp), tops, logp, number = look(tokens, ids, whole=True), [], np.full((len(bs), K), -np.inf), np.full((len(bs), K), -1, np.int16)
    for j, (ms, k, p) in enumerate(zip(legal, ids, lp)):
        those = np.argsort(-p[:len(ms)], kind="stable")[:K]
        tops.append([ms[x] for x in those])
        logp[j, :len(those)], number[j, :len(those)] = p[those], [int(k[x]) for x in those]
    return rw.Recorder(bs, tops, logp, look, room), {"root_v": w, "root_d": e, "moves": number, "sf": np.full(logp.shape, np.nan)}


def think_on(r, rule, rounds):
    """What the candidates are worth after each round (rounds + 1, n, K), the boards looked at, and what the best thought left is worth."""
    worth, boards, left = [], [], []
    for s, b, m in wider.loops(r.rec, rule, rounds):
        logp = r.x["logp"]
        worth.append(wider.choice(m, s, logp, rule))
        boards.append(b)
        left.append(wider.wishes(m, s, logp, rule)[2])
        if (left[-1] <= rule.enough).all():
            break
    return np.stack(worth), np.stack(boards), np.stack(left)


def think(a):
    t0, (rule, _), (share, shares) = time.time(), wider.read_rule(a.think), map(int, a.share.split("/"))
    asked, rule = rule.enough, replace(rule, enough=rule.enough * a.price)
    with np.load(Path(a.record) / "positions.npz") as z:
        tokens, group = z["tokens"], z["group"]
    index = np.concatenate([np.load(f)["index"] for f in sorted(Path(a.record).glob("wider_*.npz"))])
    mine = np.random.default_rng(8).permutation(index[group[index] % 5 < 3])[share::shares][:a.n or None]
    look, out, longest = rw.looker(a), paths.RUNS / a.run, 0.0
    out.mkdir(parents=True, exist_ok=True)
    for s in range(0, len(mine), a.block):
        t, i = time.time(), mine[s:s + a.block]
        if s and t - t0 + 1.15 * longest > 60 * a.until:
            print(f"[{(t - t0) / 60:.1f} min] time is over: {s:,} of {len(mine):,} positions", flush=True)
            break
        r, about = recorder(tokens[i], look, max(rule.candidates, 4), wider.DREAM + rule.each * a.rounds)
        worth, boards, left = think_on(r, rule, a.rounds)
        most = int((r.x["at"] >= 0).sum(1).max())
        kept = {k: v[:, :most] if k in ("at", "way", "w1", "e1", "q1", "w2", "e2", "p2") else v for k, v in r.x.items()}
        np.savez_compressed(out / f"long_{share}_{s:05d}.npz", worth=worth.astype(np.float32), boards=boards.astype(np.int32), left=left.astype(np.float32), index=i, group=group[i], asked=asked,
                            **wider.packed(kept | about))
        longest = max(longest, time.time() - t)
        print(f"[{(time.time() - t0) / 60:.1f} min] {s + len(i):,} positions; the last {len(i)} looked at {boards[-1].mean():.0f} boards each, at most {boards[-1].max():,}; "
              f"{(boards[-1].sum() / (time.time() - t)):.0f} a second", flush=True)


def taken(folder) -> dict:
    """All that was thought, the shorter ones filled up with how things stood at their end."""
    P = [dict((k, z[k]) for k in ("worth", "boards", "left", "index", "group", "moves", "asked")) for z in map(np.load, sorted(Path(folder).glob("long_*.npz")))]
    R = max(len(p["worth"]) for p in P)
    d = {k: np.concatenate([np.concatenate([p[k], np.repeat(p[k][-1:], R - len(p[k]), 0)]) for p in P], 1) for k in ("worth", "boards", "left")}
    assert len({float(p["asked"]) for p in P}) == 1
    return d | {k: np.concatenate([p[k] for p in P]) for k in ("index", "group", "moves")} | {"asked": float(P[0]["asked"])}


def stopped(d, price) -> np.ndarray:
    """The round after which each position stops if a thought costs that much (times what the rule asks for)."""
    over = d["left"] <= price * d["asked"] * (1 + 1e-6)
    return np.where(over.any(0), over.argmax(0), len(over) - 1)


def table(d, sf, prices=PRICES) -> str:
    """sf (n, K): what the candidates are worth in truth, NaN: none. Every price against the first one."""
    from try_thinking import interval
    n, best, rows, first = np.arange(len(sf)), np.nanmax(sf, 1), [], None
    for p in prices:
        r = stopped(d, p)
        y = np.where(np.isnan(sf), -np.inf, d["worth"][r, n])
        lost, boards = 100 * (best - sf[n, y.argmax(1)]), d["boards"][r, n]
        first = (lost, boards, y.argmax(1)) if first is None else first
        x = interval(first[0] - lost, d["group"])
        rows.append(f"  price {p:5}: {boards.mean():6.0f} boards (a tenth more than {np.quantile(boards, 0.9):5.0f}), gives away {lost.mean():.3f}; less than with price {prices[0]}: {x[0]:+.3f} [{x[1]:+.3f}, {x[2]:+.3f}]; "
                    f"another move in {100 * (y.argmax(1) != first[2]).mean():.1f}%, still thinking at the end {100 * (d['left'][-1] > p * d['asked'] * (1 + 1e-6)).mean():.1f}%")
    return "\n".join(rows)


def read(a):
    from try_wider import labelled
    d = taken(paths.RUNS / a.run)
    i, sf = labelled({"index": d["index"], "moves": d["moves"]}, np.arange(len(d["index"])), a.labels)
    d = {k: v[:, i] if k in ("worth", "boards", "left") else v[i] if np.ndim(v) else v for k, v in d.items()}
    print(f"{len(i):,} positions of {len(np.unique(d['group'])):,} openings\n{table(d, np.where(sf == 65535, np.nan, sf / 65534.0))}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["think", "read"])
    ap.add_argument("--record", default="", help="the folder with positions.npz and wider_*.npz: only which positions")
    ap.add_argument("--labels", default="", help="what scripts/label_candidates.py wrote")
    ap.add_argument("--judge", default="")
    ap.add_argument("--think", default="")
    ap.add_argument("--run", default="longer")
    ap.add_argument("--price", type=float, default=0.01)
    ap.add_argument("--rounds", type=int, default=60)
    ap.add_argument("--share", default="0/1", help="k/n: of the positions, in an order drawn by lot, every n-th from the k-th on")
    ap.add_argument("--n", type=int, default=0, help="so many of them at most")
    ap.add_argument("--block", type=int, default=128, help="positions at a time")
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--until", type=float, default=1e9, help="minutes; a block that would not be finished by then is not begun")
    ap.add_argument("--base", default=str(paths.RUNS / "rl_long/last.keras"))
    ap.add_argument("--imagination", default=str(paths.RUNS / "imagine_gpu/winner"))
    ap.add_argument("--precision", default="float32")
    a = ap.parse_args()
    {"think": think, "read": read}[a.what](a)


if __name__ == "__main__":
    main()
