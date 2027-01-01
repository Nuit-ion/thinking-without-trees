"""Step 8: the school's boards are the ones that were valued, all three kinds teach, and several devices learn what one does."""
import os
import subprocess
import sys

import numpy as np
import pytest

from chessr import encoding as enc, paths
from chessr.baselearn import BOARDS, FLIP, FLIP_MOVE
from chessr.schooldata import KIDS, legal_bits

sys.path.insert(0, str(paths.ROOT / "scripts") if hasattr(paths, "ROOT") else "scripts")
BASE, IMAGINE, RULES, START = paths.RUNS / "rl_long/last.keras", paths.RUNS / "imagine_gpu/winner", paths.RUNS / "fair_rules/rules.npz", paths.RUNS / "practised/winner.npz"
needs_model = pytest.mark.skipif(not (RULES.exists() and START.exists()), reason="needs the trained networks")


def worth(b):
    """A made-up value: counting men."""
    men = sum({1: 1, 2: 3, 3: 3, 4: 5, 5: 9, 6: 0}[p.piece_type] * (1 if p.color == b.turn else -1) for p in b.piece_map().values())
    return 1 / (1 + 10 ** (-men / 4))


def batch(rng, ns, nf, k):
    """Rows of all three kinds, and the boards they stand for in the order the network sees them (None: no such board)."""
    from make_practice import boards_of
    from test_baselearn import practice, somewhere
    b, boards = {c: [] for c in ("s_tokens", "s_move", "s_value", "f_tokens", "f_legal", "f_moves", "f_value")}, []

    def after(x, m):
        c = x.copy()
        c.push(m)
        return c
    for _ in range(ns):
        x = somewhere(rng, int(rng.integers(4, 90)))
        m = list(x.legal_moves)[0]
        boards.append(after(x, m))
        for c, v in zip(("s_tokens", "s_move", "s_value"), (enc.encode_board(x), enc.move_to_index(m, x.turn), worth(boards[-1]))):
            b[c].append(v)
    for _ in range(nf):
        x = somewhere(rng, int(rng.integers(4, 90)))
        ms = [list(x.legal_moves)[i] for i in rng.permutation(x.legal_moves.count())[:KIDS]]
        mine = [x] + [after(x, m) for m in ms] + [None] * (KIDS - len(ms))
        boards += mine
        for c, v in zip(("f_tokens", "f_legal", "f_moves", "f_value"), (enc.encode_board(x), legal_bits([enc.legal_move_indices(x)])[0],
                                                                        [enc.move_to_index(m, x.turn) for m in ms] + [-1] * (KIDS - len(ms)),
                                                                        [np.nan if c is None else worth(c) for c in mine])):
            b[c].append(v)
    p = practice(rng, k)
    for i in range(k):
        boards += boards_of(p["tokens"][i], p["moves"][i])
    b = {c: np.stack(v) for c, v in b.items()} | {f"p_{c}": p[c] for c in ("tokens", "moves", "value", "over")} | {"p_best": p["line"][..., 0]}
    b = {c: v.astype(np.float32) if v.dtype == np.float64 else v.astype(np.int16) if v.dtype == np.int64 else v for c, v in b.items()}
    return b | {f"{c}_flip": np.zeros(len(b[f"{c}_tokens"]), bool) for c in "sfp"}, boards


LEARN = """
import sys
sys.path[:0] = [r"{scripts}", r"{tests}"]
import numpy as np, jax
from chessr.schoollearn import SchoolLearner
import test_schoollearn as T
b, _ = T.batch(np.random.default_rng(3), 4, 2, 2)
for c in "sfp":
    b[c + "_flip"] = b[c + "_tokens"][:, 64] == 0
L = SchoolLearner(T.BASE, T.IMAGINE, T.START, T.RULES)
log = [L.update(L.spread(b), 3e-4) for _ in range(2)]
np.savez(r"{out}", n=len(jax.devices()), apart=L.apart(), **{{k: np.float32([float(x[k]) for x in log]) for k in log[0]}},
         **{{f"w{{i}}": np.asarray(x) for i, x in enumerate(L.p) if i % 17 == 0 or i > 175}})
"""


@needs_model
def test_the_network_sees_the_boards_that_were_valued():
    import jax
    from chessr.schoollearn import SchoolLearner
    L = SchoolLearner(BASE, IMAGINE, START, RULES)
    b, boards = batch(np.random.default_rng(2), 5, 4, 3)
    see = jax.jit(lambda fz, b: (*(x := L._pictures(fz, b)), L.m.net(fz, "read", x[0])["board"].argmax(-1)))
    for flips in (False, True):
        for c in "sfp":
            b[c + "_flip"] = flips & (b[c + "_tokens"][:, 64] == 0)
        flipped = np.r_[b["s_flip"], np.repeat(b["f_flip"], 1 + KIDS), np.repeat(b["p_flip"], BOARDS)]
        z, legal, t, ok, where, best, known, now = (np.asarray(x) for x in see(L.m.fz, b))
        assert len(now) == len(boards) and np.array_equal(where, np.r_[5 + 6 * np.arange(4), 29 + np.arange(33)])
        for i, (x, f) in enumerate(zip(boards, flipped)):
            if x is None:
                assert not ok[i]
                continue
            want = enc.encode_board(x)[:64]
            assert np.array_equal(now[i], want[FLIP[:64]] if f else want)
            assert ok[i] == (any(x.legal_moves) or i < 29) and (not ok[i] or abs(t[i] - worth(x)) < 1e-6)
        for i, m, k in zip(where, best, known):
            if boards[i] is not None and k:
                ids = enc.legal_move_indices(boards[i])
                assert m in (FLIP_MOVE[ids] if flipped[i] else ids)
                if i < 29:                                                     # in the positions of the families the true list counts
                    assert set(np.flatnonzero(legal[i])) == set((FLIP_MOVE[ids] if flipped[i] else ids).tolist())
        assert known.mean() > 0.9 and not legal[:5].any()


@needs_model
def test_it_learns_grades_and_names(tmp_path):
    import jax
    from chessr.baselearn import BaseLearner
    from chessr.imagine import judge_arrays
    from chessr.schoollearn import SchoolLearner
    from test_baselearn import practice
    L, rng = SchoolLearner(BASE, IMAGINE, START, RULES), np.random.default_rng(5)
    p = practice(rng, 6)
    rows = (p["tokens"], p["moves"], p["line"][..., 0])
    L.prepare("grade", *(r[:4] for r in rows))
    win, rank = L.look("grade", rows, 4)
    old = BaseLearner(BASE, IMAGINE, RULES)
    had = old.grade({**p, "flip": np.zeros(6, bool)}, judge_arrays(old.m.judge_net, START))
    np.testing.assert_allclose(win, had["win"], atol=2e-5)                       # with nothing learned it is step 7's network
    np.testing.assert_array_equal(rank, had["rank"])
    del old
    b, _ = batch(rng, 6, 4, 2)
    legal, lots = b["f_legal"], rng.random((4, 2)).astype(np.float32)
    L.prepare("name", b["f_tokens"], legal, lots)
    moves, chance = L.look("name", (b["f_tokens"], legal, lots), 4)
    from make_practice import boards_of
    for i in range(4):
        x, ids = enc.decode_board(b["f_tokens"][i]), np.flatnonzero(np.unpackbits(legal[i]))
        assert set(moves[i, :4][moves[i, :4] >= 0]) <= set(ids) and (moves[i, :4] >= 0).sum() == min(4, len(ids)) and 0 <= chance[i] <= 1
        assert sum(c is not None for c in boards_of(b["f_tokens"][i], moves[i])) == 1 + (moves[i, :10] >= 0).sum()
    first = {k: float(v) for k, v in L.update(L.spread(b), 3e-4).items()}
    for _ in range(20):
        last = L.update(L.spread(b), 3e-4)
    last = {k: float(v) for k, v in last.items()}
    print(first, last)
    assert all(last[k] < 0.8 * first[k] for k in ("between", "policy", "error singles", "error families", "error practice")) and last["value"] < first["value"]
    new = jax.device_get(L.p)
    assert sum(v.name == "relations" and np.abs(x).max() > 1e-4 for v, x in zip(L.m.judge_net.variables, new)) == 10
    L.save(tmp_path / "x.npz")
    assert all(np.array_equal(x, y) for x, y in zip(judge_arrays(L.m.judge_net, tmp_path / "x.npz"), new))


@needs_model
def test_in_portions_it_is_the_same_step():
    import jax
    from chessr.schoollearn import SchoolLearner
    b, _ = batch(np.random.default_rng(6), 4, 2, 2)
    for c in "sfp":
        b[c + "_flip"] = b[c + "_tokens"][:, 64] == 0
    seen = []
    for portions in (1, 2):
        L = SchoolLearner(BASE, IMAGINE, START, RULES, portions=portions)
        log = [{k: float(v) for k, v in L.update(L.spread(b), 3e-4).items()} for _ in range(2)]
        seen.append((log, jax.device_get(L.p)))
        del L
    for x, y in zip(*(s[0] for s in seen)):
        for k in x:
            np.testing.assert_allclose(y[k], x[k], rtol=2e-3, atol=1e-5, err_msg=k)
    assert max(float(np.abs(x - y).max()) for x, y in zip(*(s[1] for s in seen))) < 5e-5


@needs_model
@pytest.mark.parametrize("nf", [4, 0])
def test_it_learns_where_it_is_in_doubt(nf):
    """With a pool the network glances at the positions and takes those it is in doubt about: the same step as if it had been given just these."""
    import jax
    from chessr.schoollearn import SchoolLearner
    rng = np.random.default_rng(11)
    b, _ = batch(rng, 3, max(nf, 1), 6)
    b = {c: v[:nf] if c[0] == "f" else v for c, v in b.items()}
    for c in "sfp":
        b[c + "_flip"] = (b[c + "_tokens"][:, 64] == 0) & (rng.random(len(b[c + "_tokens"])) < 0.5)
    lot = {c: rng.random(len(b[c + "_tokens"]), np.float32) for c in "pf"}
    L = SchoolLearner(BASE, IMAGINE, START, RULES, pool=2)
    log = {k: float(v) for k, v in L.update(L.spread(b | {f"{c}_lot": x for c, x in lot.items()}), 3e-4).items()}
    after = jax.device_get(L.p)
    del L
    L, seen = SchoolLearner(BASE, IMAGINE, START, RULES), {}
    L.prepare("grade", np.zeros((3, 68), np.uint8), np.zeros((3, 12), np.int16), np.zeros((3, BOARDS), np.int16))
    L.prepare("glance", np.zeros((3, 68), np.uint8))
    rows, chosen, doubts = {c: v for c, v in b.items() if c[0] == "s"}, [], []
    for c in "pf":
        t, f = b[c + "_tokens"], b[c + "_flip"]
        if not len(t):
            rows |= {k: v for k, v in b.items() if k[0] == c}
            continue
        t = np.where(f[:, None], np.concatenate([t[:, FLIP[:64]], t[:, 64:65], np.where(t[:, 65:66] > 0, 9 - t[:, 65:66], 0), t[:, 66:]], 1), t).astype(np.uint8)
        d = L.look("glance", (t,), 3)[0]
        assert d.shape == (len(t),) and (d > 0).all() and (d < 0.5).all() and d.std() > 0
        best = np.argsort(-(2 * np.log(d) - np.log(-np.log(lot[c]))))[:len(t) // 2]
        rows |= {k: v[best] for k, v in b.items() if k[0] == c}
        chosen, doubts, seen[c] = [*chosen, *d[best]], [*doubts, *d], best
    want = {k: float(v) for k, v in L.update(L.spread(rows), 3e-4).items()}
    assert log.pop("doubt offered") == pytest.approx(np.mean(doubts), rel=1e-3) and log.pop("doubt chosen") == pytest.approx(np.mean(chosen), rel=1e-3)
    assert set(log) == set(want) and len(set(seen["p"])) == 3
    for k in want:
        np.testing.assert_allclose(log[k], want[k], rtol=2e-3, atol=1e-5, err_msg=k)
    assert max(float(np.abs(x - y).max()) for x, y in zip(after, jax.device_get(L.p))) < 5e-5


def test_an_average_of_the_weights_beside_the_lesson():
    import jax.numpy as jnp

    from chessr.schoollearn import Averages, power
    assert abs(power(0.1) - 6.94) < 0.01 and abs(power(0.05) - 16.97) < 0.01                                          # the numbers of Karras and others
    rng, n = np.random.default_rng(3), 400
    path = np.cumsum(rng.normal(size=(n, 6)), 0).astype(np.float32) * 0.01                                            # where the lesson goes ...
    seen, a = path + rng.normal(size=path.shape).astype(np.float32), Averages((0.1, 0.05))                            # ... and the weights, which jitter about it
    for x in seen:
        p = [jnp.asarray(x[:4].reshape(2, 2)), jnp.asarray(x[4:])]
        a.take(p)
    np.testing.assert_allclose(np.concatenate([np.asarray(y).ravel() for y in p]), seen[-1])                          # the lesson's own weights are as they were
    assert a.taken == n and [y.shape for y in a.all[1]] == [(2, 2), (2,)]
    for width, one in zip(a.widths, a.all):
        w = np.diff(np.r_[0, np.arange(1, n + 1) / n] ** (power(width) + 1))                                          # how much each step counts
        at = (np.arange(1, n + 1) * w).sum()
        assert abs(np.sqrt((w * (np.arange(1, n + 1) - at) ** 2).sum()) / n - width) < 0.002
        mine = np.concatenate([np.asarray(y).ravel() for y in one])
        np.testing.assert_allclose(mine, (w[:, None] * seen).sum(0), atol=2e-3)
        assert np.abs(mine - path[-1]).mean() < 0.3 * np.abs(seen[-20:] - path[-20:]).mean()
    a.taken = 0
    a.take(p)
    assert all(np.array_equal(x, y) for one in a.all for x, y in zip(one, p))                                         # a new one begins with the weights as they are


def test_every_direction_counts_the_same():
    """The step of Muon: the directions stay, their sizes become about 1, however large the matrix is and whichever way it lies."""
    from chessr.schoollearn import in_blocks, straight
    rng = np.random.default_rng(0)
    for a, b in ((64, 64), (64, 256), (256, 64)):
        x = (rng.normal(size=(a, 8)) @ rng.normal(size=(8, b))) + 0.3 * rng.normal(size=(a, b))
        u, size, v = np.linalg.svd(x, full_matrices=False)
        y = straight(x, np)
        inside = u.T @ y @ v.T
        assert size[0] / size[-1] > 20 and np.abs(inside - np.diag(np.diag(inside))).max() < 1e-6
        assert 0.6 < np.diag(inside)[:-6].min() and np.diag(inside).max() < 1.3 and np.sqrt((y * y).mean()) == pytest.approx(0.9 / max(a, b) ** 0.5, rel=0.15)
        np.testing.assert_allclose(straight(1e-4 * x, np), y, rtol=1e-2, atol=1e-4)
    narrow = [(256, 256), (3, 249, 8, 32), (256, 8, 32), (8, 32), (8, 32, 256), (256,), (256, 1024), (1024,), (1024, 256), (256, 128), (256, 4), ()]
    assert in_blocks(narrow) == [None, None, (256, 256), None, (256, 256), None, (256, 1024), None, (1024, 256), None, None, None]
    assert in_blocks([(512, 2048), (512, 512), (512, 16, 32), (16, 32, 512), (512, 256)]) == [(512, 2048), None, (512, 512), (512, 512), None]


@needs_model
def test_muon_changes_the_matrices_inside_the_blocks_only():
    """One step with and without it: all other weights are the same to the last digit, and the steps of these are as large as they should be."""
    import jax
    from chessr.schoollearn import SchoolLearner, in_blocks, straight
    b, _ = batch(np.random.default_rng(3), 3, 1, 3)
    got, rate = {}, 3e-4
    for muon in (False, True):
        L = SchoolLearner(BASE, IMAGINE, START, RULES, muon=muon)
        was = jax.device_get(L.p)
        L.update(L.spread(b), rate)
        got[muon] = jax.device_get(L.p)
        kept = jax.device_get(L.opt[0])
        del L
    inside, count = in_blocks([x.shape for x in was]), 0
    for x, y, z, s, m in zip(was, got[False], got[True], inside, kept):
        if s is None:
            np.testing.assert_array_equal(y, z)
            continue
        step = ((z - x) / rate + 0.01 * x).reshape(s)
        np.testing.assert_allclose(step, -0.2 * max(s) ** 0.5 * straight(1.95 * m.reshape(s).astype(np.float64), np), atol=0.02)                    # after one step the memory is the gradient itself
        assert 0.1 < np.sqrt((step ** 2).mean()) < 0.25
        count += x.size
    assert count > 0.7 * sum(x.size for x in was)


def test_the_ways_through_a_step_can_be_changed():
    """The lesson tries several ways to go through its steps and stays with the fastest (scripts/school.py): the weights must not notice."""
    import jax
    from chessr.schoollearn import SchoolLearner
    b, _ = batch(np.random.default_rng(7), 4, 4, 4)
    for c in "sfp":
        b[c + "_flip"] = b[c + "_tokens"][:, 64] == 0
    L, rates, seen = SchoolLearner(BASE, IMAGINE, START, RULES), np.full(2, 3e-4), []
    b, start = L.spread(b, 2), (L.p, L.opt)
    for k in (1, 2):
        L.compile(k, b, rates)
    for ways in ((None, None), (1, 2), (2, 1)):
        L.p, L.opt = start
        for L.way in ways:
            log = L.update(b, rates)
        seen.append((jax.device_get(log), jax.device_get(L.p)))
    for log, p in seen[1:]:
        for k in log:
            np.testing.assert_allclose(log[k], seen[0][0][k], rtol=3e-3, atol=1e-5, err_msg=k)
        assert max(float(np.abs(x - y).max()) for x, y in zip(p, seen[0][1])) < 1e-4


AGREE = """
import numpy as np, jax
from types import SimpleNamespace
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
from chessr.dreamlearn import DreamLearner
from chessr.schoollearn import first_copy
m = SimpleNamespace(mesh=Mesh(np.array(jax.devices()), ("b",)))
every = NamedSharding(m.mesh, P())


def differing(x):
    return jax.make_array_from_single_device_arrays(x.shape, every, [jax.device_put((x + k).astype(x.dtype), d) for k, d in enumerate(jax.devices())])


mine = [np.arange(6, dtype=np.float32).reshape(2, 3), np.int32(7), np.linspace(0, 1, 5, dtype=np.float32)]
state = ([differing(mine[0])], (differing(np.asarray(mine[1])), differing(mine[2])))
copies = lambda s: [[np.asarray(c.data) for c in x.addressable_shards] for x in jax.tree.leaves(s)]
assert len(jax.devices()) == 8 and all(abs(c[7] - c[0] - 7).max() < 1e-5 for c in copies(state))
for x, c in zip(mine, copies(first_copy(lambda *a, **k: DreamLearner.mapped(m, *a, **k))(state))):
    assert len(c) == 8 and all((y == x).all() and y.dtype == np.asarray(x).dtype for y in c)
"""


def test_copies_that_drifted_apart_are_made_equal():
    env = {**os.environ, "XLA_FLAGS": "--xla_force_host_platform_device_count=8", "JAX_PLATFORMS": "cpu", "PYTHONPATH": str(paths.ROOT), "KERAS_BACKEND": "jax"}
    subprocess.run([sys.executable, "-c", AGREE], env=env, check=True, stdin=subprocess.DEVNULL, timeout=100)


COPIES = """
import sys
sys.path[:0] = [r"{scripts}", r"{tests}"]
import numpy as np, jax
from chessr import paths
from chessr.schoollearn import SchoolLearner
import test_schoollearn as T
b, _ = T.batch(np.random.default_rng(3), 32, 16, 16)
L = SchoolLearner(T.BASE, T.IMAGINE, paths.RUNS / "wide/school.npz", T.RULES, precision="mixed_bfloat16", wide=True)
for _ in range(2):
    L.update(L.spread(b, 2), [3e-4, 3e-4])
print(len(jax.devices()), "devices, their copies are apart by", L.apart())
sys.exit(L.apart() > 0)
"""


@needs_model
@pytest.mark.skipif(not (os.path.isdir("/kaggle") and (paths.RUNS / "wide/school.npz").exists()), reason="needs some 16 GB of memory and the network of step 9's first night")
def test_the_copies_stay_the_same():
    """Every device keeps the weights for itself, so each has to take exactly the same step. Until 30 December they did not when several steps were taken in one call: after
    the gradients had been added up over the devices, each one still added up what the relations of its squares share, and not always in the same order."""
    here = os.path.dirname(os.path.abspath(__file__))
    code = COPIES.format(scripts=os.path.join(os.path.dirname(here), "scripts"), tests=here)
    env = {**os.environ, "XLA_FLAGS": "--xla_force_host_platform_device_count=8", "JAX_PLATFORMS": "cpu", "PYTHONPATH": os.path.dirname(here), "KERAS_BACKEND": "jax"}
    subprocess.run([sys.executable, "-c", code], env=env, check=True, stdin=subprocess.DEVNULL)


@needs_model
def test_two_devices_learn_the_same_as_one(tmp_path):
    here, res, run = os.path.dirname(os.path.abspath(__file__)), [], []
    for n in (1, 2):
        code = LEARN.format(scripts=os.path.join(os.path.dirname(here), "scripts"), tests=here, out=tmp_path / f"{n}.npz")
        env = {**os.environ, "XLA_FLAGS": f"--xla_force_host_platform_device_count={n}", "JAX_PLATFORMS": "cpu", "PYTHONPATH": os.path.dirname(here), "KERAS_BACKEND": "jax"}
        run.append(subprocess.run([sys.executable, "-c", code], env=env, check=True, stdin=subprocess.DEVNULL))
        res.append(dict(np.load(tmp_path / f"{n}.npz")))
    one, two = res
    assert int(one["n"]) == 1 and int(two["n"]) == 2 and float(two["apart"]) < 1e-6
    for k in one:
        if k not in ("n", "apart"):
            np.testing.assert_allclose(one[k], two[k], atol=2e-4, rtol=2e-3, err_msg=k)
