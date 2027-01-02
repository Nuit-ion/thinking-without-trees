"""The judge that remembers the boards before (chessr/recall.py), with small made-up networks: it is given the right things, begins as the whole judge's last blocks, learns what that one says,
and two devices learn what one does."""
import json
import os
import subprocess
import sys
from pathlib import Path

import chess
import keras
import numpy as np
import pytest

from chessr import encoding as enc, paths
from chessr.baselearn import BOARDS
from chessr.imagine import MIRROR, build_read, build_rules, build_step, judge_arrays, save_judge, split
from chessr.recall import KINDS, LAST, LESSONS, LINE, MARKS, Recall, RecallLearner, build_short, drift, first_weights, parts_of, passed, remembers, way_in

sys.path.insert(0, str(paths.ROOT / "scripts") if hasattr(paths, "ROOT") else "scripts")
sys.path.insert(0, str(Path(__file__).resolve().parent))
CFG = dict(d_model=32, n_heads=4, d_policy=16, value_bins=16, n_prelude=2, n_core=2, n_coda=2, n_notes=3, full_steps=True, max_loops=2, rep=True)


def networks(folder: Path, wide: bool = False) -> dict:
    """A small base network, an imagination, a closer look at what is allowed and a judge, none of which has learned anything."""
    from chessr.dreamer import build_check
    from chessr.retrofit import build_retrofit
    keras.utils.set_random_seed(3)
    base = build_retrofit(CFG)
    base.save(folder / "base.keras")
    run = folder / "imagination"
    run.mkdir()
    (run / "config.json").write_text(json.dumps({"cut": 1, "blocks": 1}))
    for name, net in (("step", build_step(32, 8, 1)), ("read", build_read(32)), ("check", build_check(32))):
        net.save_weights(run / f"{name}.weights.h5")
    rules = build_rules(32, 1)
    np.savez(folder / "rules.npz", blocks=1, by_pawn=1, **{f"a{i}": np.asarray(v.value) for i, v in enumerate(rules.variables)})
    judge, rng = split(base, 1, related=True, wide=wide)[1], np.random.default_rng(5)
    sure = id(judge.get_layer("value_head").out.kernel)                                           # one that sees a difference between two boards
    arrays = [np.asarray(v.value) * (40 if id(v) == sure else 1) + (rng.normal(0, 0.05, v.shape) if v.name == "relations" else 0) for v in judge.variables]
    save_judge(judge, arrays, folder / "judge.npz")
    return {"base": folder / "base.keras", "imagination": run, "judge": folder / "judge.npz", "rules": folder / "rules.npz"}


@pytest.fixture(scope="module")
def nets(tmp_path_factory):
    return networks(tmp_path_factory.mktemp("nets"))


def rows(rng, n: int) -> dict:
    from test_baselearn import practice
    p = practice(rng, n)
    return {"tokens": p["tokens"].astype(np.uint8), "moves": p["moves"].astype(np.int16), "value": p["value"].astype(np.float32), "over": p["over"], "best": p["line"][..., 0].astype(np.int16),
            "flip": p["tokens"][:, 64] == 0}


def learner(nets, **more):
    return RecallLearner(nets["base"], nets["imagination"], nets["judge"], nets["rules"], blocks=2, **more)


def test_the_same_position_with_the_other_side_to_move():
    from test_baselearn import somewhere
    rng, boards = np.random.default_rng(0), [chess.Board("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 98 1"), chess.Board("r3k3/8/8/8/8/8/8/R3K2R b Kq - 100 1")]
    boards += [b for b in (somewhere(rng, int(rng.integers(2, 90))) for _ in range(60)) if not b.is_check()]
    other = []
    for b in boards:
        b.push(chess.Move.null())
        other.append(enc.encode_board(b))
        b.pop()
    got = np.asarray(passed(np.stack([enc.encode_board(b) for b in boards]).astype(np.int32)))
    want = np.stack(other)
    want[:, 65] = 0                                                                               # nobody has just moved a pawn two squares
    assert np.array_equal(got, want) and len(boards) > 40


def test_the_way_in_sees_the_right_squares():
    rng, l = np.random.default_rng(1), Recall(5)
    z, memory = rng.normal(size=(3, 68, 4)).astype("float32"), rng.normal(size=(3, 68, 10)).astype("float32")
    e7e8n, g1f3, e2e4 = (enc.MOVE_TO_INDEX[x] for x in ((chess.E7, chess.E8, chess.KNIGHT), (chess.G1, chess.F3, None), (chess.E2, chess.E4, None)))
    moves = np.int32([[g1f3, e2e4], [e7e8n, -1], [e2e4, e7e8n]])
    l.build(z.shape, memory.shape, moves.shape)
    for v in l.variables:
        v.assign(rng.normal(size=v.shape))
    seen = np.asarray(l.seen(z, memory, moves))
    assert np.array_equal(seen[:, :, :4], z) and np.array_equal(seen[:, :, 4:14], memory[:, MIRROR])
    marks = seen[:, :, 14:14 + 2 * MARKS]
    for i, (last, before) in enumerate(moves):
        want = np.zeros((68, 2 * MARKS))
        for k, m in enumerate((last, before)):
            if m >= 0:
                f, t, piece = enc.MOVES[m]
                turn = 56 if k == 0 else 0                                                        # the last move was the other side's: now it comes from the far side
                want[f ^ turn, 7 * k] = want[t ^ turn, 7 * k + 1] = want[t ^ turn, 7 * k + 2 + (4 if piece is None else enc.PROMO_PIECES.index(piece))] = 1
        assert np.array_equal(marks[i], want)
    assert np.array_equal(seen[:, :, 14 + 2 * MARKS:], np.repeat(np.eye(68)[None], 3, 0))
    w = np.concatenate([np.asarray(v.value) for v in (l.of_board, l.of_memory, l.of_moves, l.of_place)])
    np.testing.assert_allclose(np.asarray(l(z, memory, moves)), seen @ w, atol=1e-5)


@pytest.mark.parametrize("wide", (False, True))
def test_with_all_blocks_and_a_perfect_way_in_it_is_the_whole_judge(tmp_path, wide):
    from chessr.rl import load_for_rl
    nets, rng = networks(tmp_path, wide), np.random.default_rng(2)
    judge = split(load_for_rl(nets["base"]), 1, related=True, wide=wide)[1]
    arrays, n = judge_arrays(judge, nets["judge"]), len(parts_of(judge)[0])
    assert n == 5
    for v, x in zip(judge.variables, arrays):
        v.assign(x)
    short, w = build_short(judge, n), 64 if wide else 32
    way = [np.zeros((32, w)), np.zeros((2 * w, w)), np.zeros((2 * MARKS, w)), np.zeros((68, w))]
    way[0][:, :32] = np.eye(32)                                                                   # the first block's state is the picture itself; a wide judge's has a second half
    if wide:
        more = judge.get_layer("more")
        way[0][:, 32:], way[3][:, 32:] = np.asarray(more.kernel), np.asarray(more.bias)
    for v, x in zip(short.variables, first_weights(short, judge, arrays, way)):
        v.assign(x)
    z, legal = rng.normal(size=(4, 68, 32)).astype("float32"), (rng.random((4, enc.N_MOVES)) < 0.1).astype("float32")
    got = short([z, rng.normal(size=(4, 68, 2 * w)).astype("float32"), np.int32([[5, 9]] * 4), legal])
    for k, x in judge([z, legal]).items():
        np.testing.assert_allclose(got[k], x, atol=2e-4, err_msg=k)


def test_least_squares():
    rng = np.random.default_rng(3)
    x, w = rng.normal(size=(4000, 6)), rng.normal(size=(6, 3))
    w[2] = 0
    y = x @ w + 0.1 * rng.normal(size=(4000, 3))
    for use, off in ((np.ones(6, bool), 0.03), (np.arange(6) != 2, 0.03), (np.arange(6) != 1, 0.03 + (w[1] ** 2).sum())):
        got, missed = way_in(x.T @ x, x.T @ y, (y ** 2).sum(), use, 1e-9)
        assert not got[~use].any() and missed / 4000 == pytest.approx(off, rel=0.1)
        assert missed == pytest.approx(((x @ got - y) ** 2).sum(), rel=1e-6)
        if use[1]:
            np.testing.assert_allclose(got, w, atol=0.01)


@pytest.mark.parametrize("keep", ((LAST,), (0, LAST)), ids=("last", "more"))
def test_it_goes_along_the_line_as_in_play(nets, keep):
    """What `grade` and `line` say is what the short net says when it is asked about one board after the other, with what it understood itself on the boards before."""
    L, rng, u = learner(nets, kinds=("both", "before", "own", "forgets", "blind"), keep=keep), np.random.default_rng(4), 32 * len(keep)
    b = {**rows(rng, 6), "flip": np.zeros(6, bool)}
    missed = L.begin([rows(rng, 16) for _ in range(3)])
    assert missed["both"] < min(missed["before"], missed["own"]) and max(missed["before"], missed["own"]) < missed["forgets"] < 1 and missed["both"] < missed["blind"] < 1
    fz, whole, net, judge = L.m.fz, L.whole, L.m.net, remembers(L.m.judge_net, 2, keep)

    def allowed(z):
        return (np.asarray(net(fz, "read", z)["legal"]) + np.asarray(net(fz, "rules", z)["legal"]) > 0).astype(np.float32)

    def ask(k, z, memory, moves):
        *given, picture = np.float32(KINDS[L.kinds[k]])
        z, legal, given = z * picture, allowed(z), np.repeat(given, u)
        r = L.short.stateless_call(L.p[k], [], [z, np.float32(memory * given), np.int32([moves]), legal])[0]
        assert np.array_equal(r["kept"][..., -32:], r["feat"])
        return np.asarray(r["kept"]), float(L.m.wp(r["value"])[0])

    def after(z, m):
        return np.asarray(net(fz, "step", [z, np.int32([m])]))

    def table(t):
        z, other = (np.asarray(net(fz, "encode", np.int32(x))) for x in (t, passed(np.int32(t))))
        f, g = (np.asarray(judge.stateless_call(whole, [], [x, np.ones((1, enc.N_MOVES), np.float32)])[0]["kept"]) for x in (z, other))
        return z, np.concatenate([f, g[:, MIRROR]], -1)
    got = L.grade(b, 6)
    for i in range(6):
        mv, (z0, root) = b["moves"][i], table(b["tokens"][i:i + 1])
        for k, kind in enumerate(L.kinds):
            z, memory, last, at = z0, root, -1, 1
            for a, e, which in ((0, 4, mv[10]), (4, 7, mv[11]), (7, 10, None)):
                said = [(after(z, max(m, 0)), m) for m in mv[a:e]]
                feats = []
                for x, m in said:
                    feat, win = ask(k, x, memory, [max(m, 0), last])
                    if m >= 0:
                        assert got[kind]["win"][i, at] == pytest.approx(win, abs=2e-5), (i, kind, at)
                    feats.append(feat)
                    at += 1
                if which is not None:
                    memory, last, z = np.concatenate([feats[which], memory[:, MIRROR, :u]], -1), max(mv[a + which], 0), said[which][0]
        assert got["both"]["win"][i, 0] == got["whole"]["win"][i, 0]
    lots = rng.random((6, LINE)).astype(np.float32)
    wins, there = L.line(b["tokens"], lots, 6)
    assert wins.shape == (6, LINE, 1 + len(L.kinds), 3) and there.shape == (6, LINE, 3)
    for i in range(2):
        z, memory = table(b["tokens"][i:i + 1])
        memory, last = [memory] * len(L.kinds), -1
        for p in range(LINE):
            likes = np.asarray(judge.stateless_call(whole, [], [z, allowed(z)])[0]["policy"])[0]
            best = np.argsort(-likes, kind="stable")[:3]
            if not (likes[best] > -1e8).all():
                break                                                                             # made-up networks: hardly ever
            pick, pictures = min(int(lots[i, p] * 3), 2), [after(z, m) for m in best]
            for j, x in enumerate(pictures):
                assert wins[i, p, 0, j] == pytest.approx(float(L.m.wp(judge.stateless_call(whole, [], [x, allowed(x)])[0]["value"])[0]), abs=2e-5)
            for k in range(len(L.kinds)):
                feats, win = zip(*(ask(k, x, memory[k], [m, last]) for x, m in zip(pictures, best)))
                np.testing.assert_allclose(wins[i, p, 1 + k], win, atol=3e-5)
                memory[k] = np.concatenate([feats[pick], memory[k][:, MIRROR, :u]], -1)
            z, last = pictures[pick], best[pick]
    d = drift(wins, there)
    assert d["between"].shape == (len(L.kinds), LINE) and np.isfinite(d["board"]).all() and d["lines"][0] == 6


def test_how_far_it_drifts():
    wins, there = np.zeros((2, 3, 2, 3)), np.ones((2, 3, 3), bool)
    wins[:, 0, 1] = 0.1                                                                           # all three boards seem better by as much: the differences between them are right
    wins[0, 1, 1] = [0.3, 0.0, 0.0]
    there[1, 2], wins[0, 2, 1], there[0, 2] = False, [0.5, 9, 9], [True, False, False]            # boards that are not there count for nothing, and one alone has no rivals
    d = drift(wins, there)
    np.testing.assert_allclose(d["board"][0], [0.1, np.sqrt(0.09 / 6), 0.5])
    np.testing.assert_allclose(d["between"][0], [0, np.sqrt((0.2 ** 2 + 2 * 0.1 ** 2) / 6), 0], atol=1e-12)
    assert d["lines"].tolist() == [2, 2, 1]


def test_it_learns_what_the_whole_judge_says(nets):
    L, rng = learner(nets), np.random.default_rng(6)
    some = [rows(rng, 16) for _ in range(4)]
    L.begin(some[:2])
    pulls = L.pulls(L.spread(some[0]))
    assert set(pulls) == set(LESSONS) and all(x > 0 for v in pulls.values() for x in v)
    L.weights = np.where(np.arange(len(LESSONS)) < 4, L.weights, 0)                               # the made-up values have nothing to do with what the made-up judge says
    first = {k: [] for k in L.kinds}
    for i in range(40):
        for kind, x in zip(L.kinds, L.update(L.spread(some[i % 4]), 3e-4)):
            first[kind].append({c: float(v) for c, v in x.items()})
    for kind, log in first.items():
        a, b = ({c: np.mean([x[c] for x in part]) for c in LESSONS} for part in (log[:4], log[-4:]))
        assert b["like value"] < 0.5 * a["like value"] and b["like policy"] < 0.9 * a["like policy"], (kind, a, b)        # the state was met as well as it can be from the start: the way in is calculated
    memory = {id(v): i for i, v in enumerate(L.short.variables)}[id(L.short.get_layer("recall").of_memory)]
    assert not np.asarray(L.p[1][memory]).any() and np.asarray(L.p[0][memory]).any()              # the one that forgets has nothing to do with it


def test_each_learns_with_steps_of_its_own(nets):
    """Side by side with others a short judge learns what it learns by itself; and one whose numbers have run away does not hold up the others."""
    import jax
    rng = np.random.default_rng(14)
    some, got = [rows(rng, 8) for _ in range(3)], {}
    for kinds, rate in ((("both*2", "forgets", "both"), 1e-4), (("both",), 2e-4), (("both",), 1e-4)):
        L = learner(nets, kinds=kinds)
        L.begin(some[:2])
        if len(kinds) > 1:
            L.p = [*L.p[:1], [x * np.nan for x in L.p[1]], *L.p[2:]]
        log = [L.update(L.spread(x), rate) for x in some]
        for k, p in zip(kinds, L.p):
            got[len(kinds), k, rate] = jax.device_get(p)
        assert all(np.isfinite(float(x["grad"])) == (k != "forgets") for step in log for k, x in zip(kinds, step))
    for k, rate in (("both*2", 2e-4), ("both", 1e-4)):
        for x, y in zip(got[3, k, 1e-4], got[1, "both", rate]):
            np.testing.assert_allclose(x, y, atol=1e-5)
    assert any(np.abs(x - y).max() > 1e-4 for x, y in zip(got[1, "both", 1e-4], got[1, "both", 2e-4]))


def test_a_picture_of_either_kind(nets):
    L, rng = learner(nets), np.random.default_rng(7)
    b = rows(rng, 4)
    L.begin([b])
    z, memory = rng.normal(size=(4, 68, 32)).astype(np.float32), rng.normal(size=(4, 68, 64)).astype(np.float32)
    moves = np.int32([[5, 9]] * 4)
    whole, short = ([np.asarray(x) for x in L.pictured(k)(z, memory, moves)] for k in ("whole", "short"))
    assert np.array_equal(whole[0], short[0]) and np.array_equal(whole[-1], short[-1]) and not np.allclose(whole[2], short[2]) and whole[4].shape == (4, 6)


TWO = """
import sys
sys.path[:0] = [{tests!r}, {root!r}]
import numpy as np, jax
from pathlib import Path
import test_recall as T
nets = {{k: Path(v) for k, v in {nets!r}.items()}}
rng = np.random.default_rng(8)
L = T.learner(nets)
some = [T.rows(rng, 8) for _ in range(3)]
missed = L.begin(some[:2])
log = [L.update(L.spread(x), 1e-3) for x in some]
win = L.grade(some[0], 8)["both"]["win"]
wins, there = L.line(some[0]["tokens"], rng.random((8, T.LINE)).astype(np.float32), 8)
np.savez({out!r}, n=len(jax.devices()), apart=L.apart(), missed=list(missed.values()), log=[[float(x[c]) for c in (*T.LESSONS, "grad")] for step in log for x in step], win=win, wins=np.where(there[:, :, None], wins, 0),
         **{{f"w{{i}}": np.asarray(x) for i, x in enumerate(L.p[0])}})
"""


def test_two_devices_learn_what_one_does(nets, tmp_path):
    got = []
    for n in (1, 2):
        out = tmp_path / f"{n}.npz"
        code = TWO.format(tests=str(Path(__file__).resolve().parent), root=str(Path(__file__).resolve().parent.parent), nets={k: str(v) for k, v in nets.items()}, out=str(out))
        env = {**os.environ, "XLA_FLAGS": f"--xla_force_host_platform_device_count={n}", "JAX_PLATFORMS": "cpu", "KERAS_BACKEND": "jax"}
        r = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, stdin=subprocess.DEVNULL)
        assert r.returncode == 0, r.stderr[-3000:]
        got.append(np.load(out))
    one, two = got
    assert one["n"] == 1 and two["n"] == 2 and two["apart"] == 0
    for k in ("missed", "log", "win", "wins"):
        np.testing.assert_allclose(one[k], two[k], rtol=2e-3, atol=2e-4, err_msg=k)
    for k in one.files:
        if k[0] == "w" and k[1:].isdigit():
            np.testing.assert_allclose(one[k], two[k], atol=2e-4, err_msg=k)


def test_as_written_for_a_tpu_it_learns_the_same(tmp_path):
    """A wide judge and its short one in the fast form of chessr/fastwide.py, the rows in two portions: the same step, and the same verdicts."""
    nets, rng = networks(tmp_path, wide=True), np.random.default_rng(21)
    some, two, check = [rows(rng, 8) for _ in range(2)], [rows(rng, 8) for _ in range(2)], {**rows(rng, 6), "flip": np.zeros(6, bool)}
    got = []
    for more in ({}, {"fast": True, "portions": 2}):
        L = learner(nets, kinds=("both", "blind"), **more)
        missed = L.begin(some)
        start = [np.array(v) for q in L.p for v in q]
        log = [[{c: float(v) for c, v in x.items()} for x in L.update(L.spread(b), 3e-4)] for b in two]
        moved = [(v, np.asarray(v) - s) for v, s in zip((v for q in L.p for v in q), start)]
        L.p = same = L.p if not got else same                                                    # from here on with the same weights: now only the way they are used may make a difference
        got.append((missed, log, moved, L.grade(check, 6), L.line(check["tokens"], np.zeros((6, LINE), np.float32), 6)[0]))
    (a, x, p, g, l), (b, y, q, h, k) = got
    assert all(a[c] == pytest.approx(b[c], rel=1e-3) for c in a) and len(x) == len(y) == 2
    for s, t in zip(x, y):
        for u, v in zip(s, t):
            assert u.keys() == v.keys() and all(u[c] == pytest.approx(v[c], rel=3e-3, abs=1e-5) for c in u), (u, v)
    apart = [np.linalg.norm(u - v) / max(np.linalg.norm(u), 1e-9) for (_, u), (_, v) in zip(p, q)]            # of how far they went; where a gradient is almost nothing rounding alone says which way Adam goes
    print(f"the steps of the two differ by at most {max(apart):.2%}, in the middle by {np.median(apart):.2%}")
    assert max(apart) < 0.03 and np.median(apart) < 0.01, sorted(apart)[-5:]
    for who in g:
        np.testing.assert_allclose(g[who]["win"], h[who]["win"], atol=1e-4)
    print(f"along a line of {LINE} half-moves by at most {np.abs(l - k).max():.1e}")
    np.testing.assert_allclose(l, k, atol=1e-4)


def test_how_the_lesson_is_read():
    from learn_recall import verdict

    def report(x):
        return {f"between {g}": x for g in ("candidates", "replies", "answers")}

    def says(at_end, early=0.20, late=0.14, forgets=0.20, line=(1, 1, 1, 1, 1, 1, 1, 1.4), average=True):
        log = [{"done": d, "whole": report(0.05), "both": report(0.05 * (1 + x + 0.5 * average)), "forgets": report(0.05 * (1 + forgets)), **({"both, average": report(0.05 * (1 + x))} if average else {})}
               for d, x in ((0, 0.5), (0.25, 0.3), (0.375, early), (0.5, 0.2), (0.75, late), (1.0, at_end))]
        return verdict(log, ("both", "forgets"), np.array(line))
    assert "into the player" in says(0.039)[0] and "TPU" in says(0.16)[0] and "+3.8%" in says(0.16)[0] and "NOT GOOD" in says(0.17)[0]          # 0.7 ** 4 = 0.24
    assert "player itself" in says(0.05, early=0.14)[0] and "TPU" not in says(0.05, early=0.14)[0].split(": ")[-1] and "TPU" in says(0.16, average=False)[0] and "player itself has to say and PASSED" in says(0.1)[0]
    assert "is what helps" in says(0.03)[1] and "NOT" in says(0.03, forgets=0.035)[1]
    assert "does not drift" in says(0.03)[2] and "DRIFTS" in says(0.03, line=(1, 1, 1, 1, 1, 1, 1, 1.6))[2]


def test_the_whole_lesson_in_miniature(nets, tmp_path):
    """The script, from the files of earlier lessons to its last word."""
    rng, folder = np.random.default_rng(9), tmp_path / "given"
    folder.mkdir()
    for name, n, opening, own, at in (("valued_0.npz", 24, 0, True, 0), ("valued_1.npz", 8, 50, True, 1000), ("tempted_0000.npz", 40, 99, False, 10 ** 8), ("tempted_0001.npz", 40, 99, False, 2 * 10 ** 8)):
        r = rows(rng, n)
        np.savez(folder / name, index=at + np.arange(n), tokens=r["tokens"], moves=r["moves"], value=r["value"], over=r["over"], line=np.repeat(r["best"][..., None], 8, -1),
                 opening=np.full(n, opening, np.uint32), own=np.full(n, own))
    root, tried = Path(__file__).resolve().parent.parent, tmp_path / "rates.json"
    was = {k: {f"between {g}": x for g in ("candidates", "replies", "answers")} for k, x in (("whole", 0.05), ("both*0.5", 0.07), ("both", 0.069), ("both*4", 0.08), ("both*4, average", 0.06), ("blind*8", 0.05))}
    tried.write_text(json.dumps({"settings": {"lr": 1e-4, "kinds": "both*0.5,both,both*4,blind*8"}, "log": [was]}))
    env = {**os.environ, "XLA_FLAGS": "--xla_force_host_platform_device_count=2", "JAX_PLATFORMS": "cpu", "KERAS_BACKEND": "jax", "CHESSR_DATA": str(tmp_path / "data"), "PYTHONIOENCODING": "utf-8"}
    r = subprocess.run([sys.executable, str(root / "scripts/learn_recall.py"), "--base", str(nets["base"]), "--imagination", str(nets["imagination"]), "--judge", str(nets["judge"]), "--rules", str(nets["rules"]),
                        "--earlier", str(folder), "--practice", str(folder), "--folder", str(tmp_path / "empty"), *map(str, ("--blocks", 2, "--readers", 1, "--fit", 16, "--rows", 4, "--steps", 6, "--checks", 2,
                        "--warmup", 2, "--n-valid", 24, "--look", 8, "--lines", 16, "--pace", 4, "--times", 2, "--say-every", 0.02, "--until", 30, "--rates-from", tried))], env=env, capture_output=True, text=True, encoding="utf-8",
                       stdin=subprocess.DEVNULL)
    assert r.returncode == 0 and "-> both:" in r.stdout and "goes on with 4.0e-04" in r.stdout, (r.stdout[-3000:], r.stderr[-3000:])
    run = tmp_path / "data/runs/recall"
    d = json.loads((run / "lesson.json").read_text())
    assert [x["step"] for x in d["log"]] == [0, 3, 6] and len(d["said"]) == 3 and np.shape(d["line"]["between"]) == (2, LINE) and min(d["times"].values()) > 0
    assert "held out, 24 positions" in r.stdout                                                   # those of other openings teach, and are not among them
    assert "both, average" in d["log"][-1] and "both, average" not in d["log"][0]
    with np.load(run / "both.npz") as z:
        assert int(z["blocks"]) == 2 and all(np.isfinite(z[k]).all() for k in z.files)


def test_what_to_remember(nets):
    """The measurement before any learning (scripts/what_to_remember.py) finds for the learner's own way in what the learner finds, and hands along what the short judge understood itself."""
    from what_to_remember import LAST as END, Looker
    L, S, rng = learner(nets), Looker(nets["base"], nets["imagination"], nets["judge"], nets["rules"]), np.random.default_rng(13)
    some, names = [{**rows(rng, 16), "flip": np.zeros(16, bool)} for _ in range(3)], ("tokens", "moves", "over")
    missed = L.begin(some)
    xx, xy, yy, y, count = (sum(np.asarray(x, np.float64) for x in v) for v in zip(*(S.sums({k: b[k] for k in names}) for b in some)))
    b, done = {**rows(rng, 8), "flip": np.zeros(8, bool)}, 3                                       # five blocks, of which the learner leaves two
    want, (start, whole) = L.grade(b, 8), S.begin({k: b[k] for k in names})
    whole = np.asarray(whole)
    np.testing.assert_allclose(whole, want["whole"]["win"], atol=2e-5)
    more = {("both", k): learner(nets, kinds=("both",), keep=k) for k in ((0, LAST), (0, 1, LAST))}
    for (kind, k), x in more.items():
        missed[kind, k] = x.begin(some)[kind]
        want[kind, k] = x.grade(b, 8)[kind]
    for name, kind in (("the last state", "both"), ("nothing", "forgets"), ("both", ("both", (0, LAST))), ("all from there on", ("both", (0, 1, LAST)))):
        way, off = way_in(xx, xy[done - 1], float(yy[done - 1]), S.use(S.kinds(done)[name]))
        assert off / (yy[done - 1] - (y[done - 1] ** 2).sum() / count) == pytest.approx(missed[kind], rel=1e-3)
        np.testing.assert_allclose(np.asarray(S.along(start, way.astype(np.float32), done))[:, 1:], want[kind]["win"][:, 1:], atol=2e-4, err_msg=name)
    at = np.cumsum([0, *S.sizes.values()])
    for k in (0, 1):                                                                              # a way in that only copies a state: two half-moves on, the verdict on that board comes back
        way, i = np.zeros((at[-1], 32), np.float32), at[list(S.sizes).index((done, k))]
        way[i:i + 32] = np.eye(32)
        got = np.asarray(S.along(start, way, done))
        np.testing.assert_allclose(got[:, 5:8], np.repeat(whole[:, :1], 3, 1), atol=2e-5)
        np.testing.assert_allclose(got[:, 8:], np.repeat(got[:, 1:2], 3, 1), atol=2e-5)
        assert np.abs(got[:, 1] - whole[:, 0]).max() > 1e-3
    assert S.kinds(done)["all from there on"] == [3, 4, END] and S.use([]).sum() == 32 + 2 * MARKS + 68


# ------------------------------------------------------------------ in the player
def player(nets, think=None, recall=None):
    from chessr.dreamlearn import DreamLearner
    from chessr.imagine import room_for
    return DreamLearner(nets["base"], nets["imagination"], valuer=str(nets["judge"]), replies=3, answers=3, rules=nets["rules"], lead=True, think=think, eyes=False, recall=recall, **room_for(nets["judge"]))


def table(rng, n: int):
    """Positions of a batch as the player gets them: tokens, allowed moves, hashes of boards seen twice (none)."""
    from test_baselearn import somewhere
    boards = []
    while len(boards) < n:
        b = somewhere(rng, int(rng.integers(6, 50)))
        if b.legal_moves.count() > 9:
            boards.append(b)
    legal = np.full((n, 218), -1, np.int16)
    for i, b in enumerate(boards):
        m = enc.legal_move_indices(b)
        legal[i, :len(m)] = m
    return np.stack([enc.encode_board(b) for b in boards]), legal, np.zeros((n, 8, 2), np.uint32)


def test_a_player_whose_short_judge_is_the_whole_one_plays_as_before(nets, tmp_path):
    import jax

    from chessr.wider import Rule
    rng, think = np.random.default_rng(11), (Rule(theirs=1.0, ours=1.0, share=1.0, enough=1e-4, candidates=8), 3)
    plain = player(nets, think)
    short, arrays = build_short(plain.valuer_net, 5), judge_arrays(plain.valuer_net, nets["judge"])
    way = [np.zeros((32, 32)), rng.normal(size=(64, 32)) * 0, np.zeros((2 * MARKS, 32)), np.zeros((68, 32))]
    way[0][:] = np.eye(32)
    np.savez(tmp_path / "whole.npz", blocks=5, **{f"a{i}": x for i, x in enumerate(first_weights(short, plain.valuer_net, arrays, way))})
    remembers, batch = player(nets, think, tmp_path / "whole.npz"), table(rng, 4)
    one, other = (jax.device_get(jax.jit(lambda *x, m=m: m.tree(m.tv, m.fz, *x, count=True))(*batch)) for m in (plain, remembers))
    assert set(one) == set(other) and (one["boards"] > 53).all()
    for k in one:
        np.testing.assert_allclose(other[k], one[k], atol=5e-4, err_msg=k)


@pytest.mark.parametrize("keep", ((LAST,), (0, LAST)), ids=("last", "more"))
def test_what_the_player_remembers_is_handed_along_every_line(nets, tmp_path, keep):
    """Everything that a dream and its thoughts picture, once more, slowly: one board after the other, each from what was understood on the two boards before it."""
    import jax
    import jax.numpy as jnp

    from chessr import wider
    L, rng = learner(nets, kinds=("both",), keep=keep), np.random.default_rng(12)
    L.begin([rows(rng, 16) for _ in range(3)])
    L.save(tmp_path)
    think, kept = (wider.Rule(theirs=1.0, ours=1.0, share=1.0, enough=1e-4, candidates=8), 3), {}
    m, (tokens, legal, twice), n = player(nets, think, tmp_path / "both.npz"), table(rng, 3), 3

    def see(z, move, memory, last):
        """One board: its picture, what is remembered there, win chance of the side to move, its six likeliest moves, is it over."""
        z, mv = net("step", [z[None], jnp.int32([move])]), jnp.int32([[move, last]])
        allowed = (net("read", z)["legal"] + net("rules", z)["legal"] > 0)
        r = net("short", [z, memory[None], mv, allowed.astype("float32")])
        order = np.argsort(-np.where(np.asarray(allowed[0]), np.asarray(r["policy"][0]), -np.inf), kind="stable")[:6]
        return z[0], jnp.concatenate([r["kept"][0], memory[MIRROR][:, :32 * len(keep)]], -1), float(m.wp(r["value"])[0]), order, not bool(allowed.any())
    fast = jax.jit(lambda name, x: m.net(m.fz, name, x), static_argnums=0)

    def net(name, x):
        return fast(name, x)
    go_on = wider.go_on

    def listen(*x):
        settled, pictured = go_on(*x)
        kept.update(pictured._asdict())
        return settled, pictured
    wider.go_on = listen
    try:
        out = jax.device_get(jax.jit(lambda *x: (m.tree(m.tv, m.fz, *x, count=True), dict(kept)))(tokens, legal, twice))
    finally:
        wider.go_on = go_on
    x, mind = out
    seen = 0
    for i in range(n):
        z = net("encode", jnp.int32(tokens[i:i + 1]))
        whole = [net("valuer", [y, jnp.ones((1, enc.N_MOVES), "float32")])["kept"][0] for y in (z, net("encode", passed(jnp.int32(tokens[i:i + 1]))))]
        memory, boards = jnp.concatenate([whole[0], whole[1][MIRROR]], -1), {}
        for c, move in enumerate(x["move"][i]):
            boards[c] = (*see(z[0], int(move), memory, -1), int(move))
            assert mind["v"][i, c] == pytest.approx(1 - boards[c][2], abs=5e-4)
        for t in range(mind["at"].shape[1]):
            a, w = int(mind["at"][i, t]), int(mind["way"][i, t])
            if a < 0:
                continue
            z1, mem1, _, six, over, last = boards[a]
            assert not over
            for r in range(3):
                reply = int(six[r + 3 * (w == 1)])
                z2, mem2, v, mine, over, _ = (*see(z1, reply, mem1, last), reply)
                assert mind["v1"][i, t, r] == pytest.approx(v, abs=5e-4), (i, t, r)
                for o in range(3):
                    answer, b = int(mine[o + 3 * (w == 2)]), 8 + 9 * t + 3 * r + o
                    boards[b] = (*see(z2, answer, mem2, reply), answer)
                    assert mind["v"][i, b] == pytest.approx(1 - boards[b][2], abs=5e-4), (i, t, r, o)
                    seen += 1
    assert seen > 9 * 4 * n                                                                       # more than the dream itself


def test_the_library_is_told_all_it_asks_for():
    """scripts/learn_recall.py borrows the big lesson's Library; a setting that one asks for and this one does not give ends the lesson in its first minute (found by a rehearsal on 2 January 2027)."""
    import ast
    root = Path(__file__).resolve().parent.parent / "scripts"
    shelf = next(x for x in ast.parse((root / "school.py").read_text(encoding="utf-8")).body if isinstance(x, ast.ClassDef) and x.name == "Library")
    asks = {x.attr for x in ast.walk(shelf) if isinstance(x, ast.Attribute) and isinstance(x.value, ast.Name) and x.value.id == "a"}
    calls = [x for x in ast.walk(ast.parse((root / "learn_recall.py").read_text(encoding="utf-8"))) if isinstance(x, ast.Call) and getattr(x.func, "id", "") == "SimpleNamespace"]
    gives = {k.arg for x in calls for k in x.keywords}
    assert len(asks) > 15 and asks <= gives, f"not given: {sorted(asks - gives)}"
