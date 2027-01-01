"""Second thoughts inside the player: a dream that comes back to its boards for other moves is worth exactly what the recorder finds with the same rule if it walks to every picture alone."""
import argparse
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from chessr import encoding as enc, paths

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
BASE, RUN = str(paths.RUNS / "rl_long/last.keras"), str(paths.RUNS / "imagine_gpu/winner")


def test_a_plain_rule_needs_nobodys_eyes():
    """Without a planner the first judge is not asked; the moves and what they are worth stay the same."""
    school, rules = paths.RUNS / "school/school.npz", paths.RUNS / "fair_rules/rules.npz"
    if not school.exists() or not (paths.EVAL / "longer/positions.json").exists():
        pytest.skip("needs step 8's network and step 3d's positions")
    import chessr.planlearn as pl
    from chessr.dreamlearn import DreamLearner
    from chessr.wider import Rule
    from test_fair import load
    _, _, _, t, l, _ = load(paths.EVAL / "longer", 16)
    asked, got = [], []

    def learner(*x, eyes, **more):
        asked.append(eyes)
        return DreamLearner(*x, eyes=eyes or len(asked) == 1, **more)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(pl, "DreamLearner", learner)
        for _ in range(2):
            L = pl.PlanLearner(BASE, RUN, {"new": (0, False, "rule:0.0042")}, valuer=str(school), lead=True, rules=str(rules), replies=3, answers=3, think=(Rule(theirs=1.0, ours=1.0, share=1.0, enough=0.003), 2))
            got.append(L.act(t, l, np.zeros((16, 8, 2), np.uint32), np.zeros((16, 0, 256), np.float32), np.zeros(16, np.int32), greedy=True))
    assert asked == [False, False]                                    # the first time it was asked all the same
    np.testing.assert_array_equal(got[0][0], got[1][0])
    for k in ("q", "logp", "value", "there", "over"):
        np.testing.assert_allclose(got[0][7][k], got[1][7][k], atol=2e-4, err_msg=k)
    assert np.abs(got[0][7]["line"][..., 2]).max() > 0 and not got[1][7]["line"][..., 2].any()
    np.testing.assert_allclose(got[0][2], got[1][2], atol=0.05)      # and just as sure of it


def test_todays_planner_chooses_among_eight():
    """The planner on top of a dream that knows eight moves. What they are worth does not depend on who is asked; without its corrections the rule chooses as if there were no planner at all."""
    school, rules, planner = paths.RUNS / "school/school.npz", paths.RUNS / "fair_rules/rules.npz", paths.RUNS / "school_wins/best.npz"
    if not school.exists() or not planner.exists() or not (paths.EVAL / "longer/positions.json").exists():
        pytest.skip("needs step 8's network and planner, and step 3d's positions")
    from chessr.planlearn import PlanLearner
    from chessr.wider import Rule
    from test_fair import load
    _, _, _, t, l, _ = load(paths.EVAL / "longer", 64)
    n, rule, got = len(t), (0, False, "rule:0.0042"), []
    for arms in ({"planner": (0, False, str(planner)), "rule": rule}, {"rule": rule}):
        L = PlanLearner(BASE, RUN, arms, valuer=str(school), lead=True, rules=str(rules), replies=3, answers=3, think=(Rule(theirs=1.0, ours=1.0, share=1.0, enough=0.003, candidates=8), 3))
        assert L.m.eyes == ("planner" in arms)
        got += [L.act(t, l, np.zeros((n, 8, 2), np.uint32), np.zeros((n, 0, 256), np.float32), np.full(n, k, np.int32), greedy=True) for k in range(len(arms))]
    planned, ruled, alone = got
    for other in (ruled, alone):
        assert (planned[7]["ok"] == other[7]["ok"]).mean() > 0.99 and planned[7]["ok"].shape == (n, 8) and planned[7]["ok"][:, 4:].any()
        for k in ("q", "logp"):
            assert (np.abs(planned[7][k] - other[7][k]) < 2e-3).mean() > 0.98, k
    assert (ruled[0] == alone[0]).mean() > 0.96 and all((x[0][:, None] == l).any(1).all() for x in got)
    print("the planner chooses another move than the rule in", (planned[0] != ruled[0]).sum(), "of", n, "positions; of its moves", (planned[1] > 3).sum(), "are a fifth to eighth, of the rule's", (ruled[1] > 3).sum(), flush=True)
    assert 0 < (planned[0] != ruled[0]).mean() < 0.6


@pytest.mark.parametrize("names", [("none", "uneven", "eight", "glance"), ("none", "deep", "wide")], ids=["uneven", "even"])                     # in two halves: that much fits into a small machine
def test_second_thoughts_in_pictures_are_a_plain_walk_through_them(names):
    school, rules = paths.RUNS / "school/school.npz", paths.RUNS / "fair_rules/rules.npz"
    if not school.exists() or not (paths.EVAL / "longer/positions.json").exists():
        pytest.skip("needs step 8's network and step 3d's positions")
    import jax
    import jax.numpy as jnp
    import record_wider as rw
    from chessr.dreamlearn import DreamLearner
    from chessr.wider import Rule, choice, loops
    from test_fair import load
    _, _, _, t, l, _ = load(paths.EVAL / "longer", 16)
    bs = [enc.decode_board(x) for x in t]                             # without the history of the game
    wide = Rule(theirs=3.0, ours=3.0, share=0.5, soft=0.03, prior=0.4)
    thinks = {"none": (Rule(), 0), "deep": (Rule(), 3), "wide": (wide, 3), "uneven": (replace(wide, enough=0.003), 5),             # every position as long as it needs
              "eight": (replace(wide, enough=0.003, candidates=8), 5),                                                               # and with eight moves to choose from
              "glance": (replace(wide, enough=0.003, candidates=8, glance=0.02), 5)}                                                 # and a glance at six replies, in the dream itself as well
    thinks = {k: thinks[k] for k in names}
    eights = ("eight", "glance")
    twice, got = np.zeros((len(bs), 8, 2), np.uint32), {}
    for name in ("plain", *thinks):
        m = DreamLearner(BASE, RUN, valuer=str(school), lead=True, rules=str(rules), replies=3, answers=3, think=thinks.get(name), eyes=name not in eights)
        x = jax.device_get(jax.jit(lambda *x: m.tree(*x, count=True))(m.tv, m.fz, t, l, twice))
        got[name] = {k: v for k, v in x.items() if k != "feat"}
        jax.clear_caches()                                                                                                                 # only the numbers are needed from here on
    ok, logp = got["plain"]["ok"], np.where(got["plain"]["ok"], got["plain"]["logp"], -np.inf)
    for k in ("move", "there", "over", "logp"):
        for name in thinks:
            if name not in eights or name == "eight" and k in ("there", "over"):
                np.testing.assert_allclose(got[name][k], got["plain"][k], atol=1e-4, err_msg=k)

    @jax.jit
    def follow(fz, tokens, path):
        """The last picture of each path (-1: no more moves): win chance of the side to move, doubt, six likeliest moves, how many there are."""
        z = m.net(fz, "encode", tokens.astype(jnp.int32))
        for mv in path.T:
            z = jnp.where((mv >= 0)[:, None, None], m.net(fz, "step", [z, jnp.maximum(mv, 0)]), z)
        s, r, check = m.net(fz, "read", z), m.net(fz, "rules", z), m.net(fz, "check", z)[:, 0]
        may = s["legal"] + r["legal"] > 0
        said = m.net(fz, "valuer", [z, may.astype(jnp.float32)])
        p, w = jax.nn.softmax(said["value"], -1), m.wp(said["value"])
        off = jnp.sqrt((p * ((jnp.arange(p.shape[-1]) + 0.5) / p.shape[-1] - w[:, None]) ** 2).sum(-1))
        lp, first = jax.lax.top_k(jax.nn.log_softmax(jnp.where(may, said["policy"], -jnp.inf), -1), 6)
        over = ~may.any(-1)
        return jnp.where(over, jnp.where(check + r["check"] > 0, 0.0, 0.5), w), jnp.where(over, 0.0, jnp.maximum(off, 1e-3)), first, lp, may.sum(-1)

    def walk(_, todo, ours, __):
        """As rw.see, for pictures; a move is its number in the vocabulary."""
        out, size = [], 64
        for k in range(0, len(todo), size):
            some, path = todo[k:k + size], np.full((size, 9), -1, np.int32)
            for row, (_, p) in zip(path, some):
                row[:len(p)] = p
            out.append([x[:len(some)] for x in jax.device_get(follow(m.fz, t[[i for i, _ in some] + [0] * (size - len(some))], path))])
        v, d, first, lp, count = (np.concatenate(x) for x in zip(*out))
        return v if ours else 1 - v, d, np.where((np.arange(6) < count[:, None]) & (d > 0)[:, None], lp, np.nan), [a[:n].tolist() for a, n in zip(first, count)]
    off = {}
    look = rw.looker(argparse.Namespace(base=BASE, imagination=RUN, precision="float32", judge=str(school), batch=64))
    chances = look(t, [[int(k) for k in x if k >= 0] for x in l], whole=True)[4]
    order = np.argsort(-chances, 1, kind="stable")[:, :8]
    chances = np.take_along_axis(chances, order, 1)
    eight = [[int(l[i, j]) for j, c in zip(o, cs) if np.isfinite(c)] for i, (o, cs) in enumerate(zip(order, chances))]
    if "eight" in names:
        known = [{int(k) for k in ks[o]} for ks, o in zip(got["eight"]["move"], got["eight"]["ok"])]
        assert all(k <= set(e) for k, e in zip(known, eight)) and sum(len(k) > 4 for k in known) > 3      # it has thought about a fifth move here and there
    for where, tops in (("pictures", [[int(k) for k in ks[o]] for ks, o in zip(got["plain"]["move"], ok)]),
                        ("real boards", [[enc.index_to_move(int(k), b.turn) for k in ks[o]] for b, ks, o in zip(bs, got["plain"]["move"], ok)])):
        see = walk if where == "pictures" else rw.see
        r = rw.Recorder(bs, tops, logp, look, 200, see=see)
        for name, think in thinks.items():
            there, chance = ok, logp
            if name in eights:
                those = eight if where == "pictures" else [[enc.index_to_move(k, b.turn) for k in ks] for b, ks in zip(bs, eight)]
                r, chance = rw.Recorder(bs, those, chances, look, 200, see=see, glance=think[0].glance), chances
            *_, (s, cost, mind) = loops(r.rec, *think)
            if name in eights:
                may = np.isfinite(choice(mind, s, chance, think[0]))
                assert where != "pictures" or (may == got[name]["ok"]).mean() > 0.95
                there = may & got[name]["ok"]
            x = off[where, name] = np.abs(s.last[:, :there.shape[1]] - got[name]["q"])[there]
            ways = np.bincount(mind.way[mind.at >= 0], minlength=3)
            print(f"{where}, {name}: off by {x.mean():.5f} on average, {np.median(x):.5f} in the middle, at most", np.round(np.sort(x)[::-1][:6], 4), "boards", cost.mean().round(1), "ways", ways, flush=True)
            assert name in ("none", "deep") or (ways > 10).all()
            assert where != "pictures" or (cost == got[name]["boards"]).mean() > 0.8, (name, cost, got[name]["boards"])
            assert name not in ("uneven", *eights) or cost.min() < 64 and cost.max() > 150
    for name in thinks:
        assert np.quantile(off["pictures", name], 0.9) < 2e-3 and off["pictures", name].mean() < 2e-3, name
        assert off["real boards", name].mean() < 0.03, name
        assert name in ("none", *eights) or np.abs(got[name]["q"] - got["none"]["q"])[ok].mean() > 0.01
