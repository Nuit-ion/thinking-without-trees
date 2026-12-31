"""Second thoughts inside the player: a dream that comes back to its boards for other moves is worth exactly what the recorder finds with the same rule if it walks to every picture alone."""
import argparse
import sys
from pathlib import Path

import numpy as np
import pytest

from chessr import encoding as enc, paths

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
BASE, RUN = str(paths.RUNS / "rl_long/last.keras"), str(paths.RUNS / "imagine_gpu/winner")


def test_second_thoughts_in_pictures_are_a_plain_walk_through_them(monkeypatch):
    school, rules = paths.RUNS / "school/school.npz", paths.RUNS / "fair_rules/rules.npz"
    if not school.exists() or not (paths.EVAL / "longer/positions.json").exists():
        pytest.skip("needs step 8's network and step 3d's positions")
    import jax
    import jax.numpy as jnp
    import record_wider as rw
    from chessr.dreamlearn import DreamLearner
    from chessr.wider import Rule, loops
    from test_fair import load
    _, _, _, t, l, _ = load(paths.EVAL / "longer", 16)
    bs = [enc.decode_board(x) for x in t]                             # without the history of the game
    thinks = {"none": (Rule(), 0), "deep": (Rule(), 3), "wide": (Rule(theirs=3.0, ours=3.0, share=0.5, soft=0.03, prior=0.4), 3)}
    twice, got = np.zeros((len(bs), 8, 2), np.uint32), {}
    for name in ("plain", *thinks):
        m = DreamLearner(BASE, RUN, valuer=str(school), lead=True, rules=str(rules), replies=3, answers=3, think=thinks.get(name))
        x = jax.device_get(jax.jit(m.tree)(m.tv, m.fz, t, l, twice))
        got[name] = {k: v for k, v in x.items() if k != "feat"}
    ok, logp = got["plain"]["ok"], np.where(got["plain"]["ok"], got["plain"]["logp"], -np.inf)
    for k in ("move", "there", "over", "logp"):
        for name in thinks:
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
    see, off = rw.see, {}
    look = rw.looker(argparse.Namespace(base=BASE, imagination=RUN, precision="float32", judge=str(school), batch=64))
    for where, tops in (("pictures", [[int(k) for k in ks[o]] for ks, o in zip(got["plain"]["move"], ok)]),
                        ("real boards", [[enc.index_to_move(int(k), b.turn) for k in ks[o]] for b, ks, o in zip(bs, got["plain"]["move"], ok)])):
        monkeypatch.setattr(rw, "see", walk if where == "pictures" else see)
        r = rw.Recorder(bs, tops, logp, look)
        for name, think in thinks.items():
            *_, (s, cost, mind) = loops(r.rec, *think)
            x = off[where, name] = np.abs(s.last[:, :4] - got[name]["q"])[ok]
            ways = np.bincount(mind.way[mind.at >= 0], minlength=3)
            print(f"{where}, {name}: off by {x.mean():.5f} on average, {np.median(x):.5f} in the middle, at most", np.round(np.sort(x)[::-1][:6], 4), "boards", cost.mean().round(1), "ways", ways, flush=True)
            assert name != "wide" or (ways > 10).all()
    for name in thinks:
        assert np.quantile(off["pictures", name], 0.9) < 2e-3 and off["pictures", name].mean() < 2e-3, name
        assert off["real boards", name].mean() < 0.03, name
        assert name == "none" or np.abs(got[name]["q"] - got["none"]["q"])[ok].mean() > 0.01
