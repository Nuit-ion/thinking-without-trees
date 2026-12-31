"""Copies of the layer that proposes moves (scripts/try_proposals.py): they begin as the network, every board counts as it says, several devices learn what one does, and Stockfish values the right boards."""
import os
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from chessr import encoding as enc, paths
from chessr.baselearn import BOARDS

sys.path.insert(0, str(paths.ROOT / "scripts") if hasattr(paths, "ROOT") else "scripts")
A = dict(base=paths.RUNS / "rl_long/last.keras", imagination=paths.RUNS / "imagine_gpu/winner", rules=paths.RUNS / "fair_rules/rules.npz", judge=paths.RUNS / "school/school.npz", precision="float32")
needs_model = pytest.mark.skipif(not (A["judge"].exists() and A["rules"].exists()), reason="needs the trained networks")

LEARN = """
import sys
sys.path[:0] = [r"{scripts}", r"{tests}"]
import numpy as np, jax
import test_try_proposals as T
from try_proposals import Copies
C, b = Copies(T.SimpleNamespace(**T.A)), T.rows(np.random.default_rng(4), 4)
off = [np.asarray(C.learn(b, 1e-3)) for _ in range(2)]
np.savez(r"{out}", n=len(jax.devices()), off=np.array(off), **{{f"p{{i}}": np.asarray(x) for i, x in enumerate(C.p)}})
"""


def rows(rng, n):
    from test_baselearn import practice
    from try_proposals import rows_of
    d = practice(rng, n)
    return rows_of(d, np.arange(n))


def test_what_a_missing_move_costs():
    from try_proposals import cost_known
    value = np.array([[.6, .5, .45, .7, .9, .8, .75, np.nan, .3, .1, .95], [.6] + [np.nan] * 10], np.float32)
    moves = np.array([[0] * 10 + [1, 0], [0] * 12])
    over = np.zeros((2, BOARDS), bool)
    got = cost_known(moves, value, over)
    want = np.full((2, BOARDS), np.nan)
    want[0, 0] = .6 - (1 - .45)                      # the best candidate leaves the opponent 0.45
    want[0, 2] = .45 - (1 - .75)                     # after candidate 1: the best of its replies
    want[0, 5] = 0                                   # after reply 0: one of our answers leaves 0.1, better than the board was thought to be
    np.testing.assert_allclose(got, want, atol=1e-6)
    over[0, 2] = True
    assert np.isnan(cost_known(moves, value, over)[0, 2])


@needs_model
def test_the_copies_begin_as_the_network_and_boards_count_as_they_should():
    from try_proposals import KINDS, Copies
    C, b = Copies(SimpleNamespace(**A)), rows(np.random.default_rng(2), 3)
    moves, lp, v, d = (np.asarray(x) for x in C.likeliest(C.p, C.m.fz, b["tokens"], b["moves"]))
    assert moves.shape == (3, BOARDS, 1 + len(KINDS), 6)
    for k in range(1, 1 + len(KINDS)):
        np.testing.assert_array_equal(moves[:, :, k], moves[:, :, 0])
        np.testing.assert_allclose(np.where(moves[:, :, k] >= 0, lp[:, :, k], 0), np.where(moves[:, :, 0] >= 0, lp[:, :, 0], 0), atol=1e-4)
    from chessr import encoding
    from make_practice import boards_of
    for i in range(3):                                # they are moves of the boards that were valued
        for j, x in enumerate(boards_of(b["tokens"][i], b["moves"][i])):
            if x is not None and any(x.legal_moves):
                assert {int(m) for m in moves[i, j, 0] if m >= 0} <= set(encoding.legal_move_indices(x).tolist())
    b["best"] = np.where(np.isfinite(b["value"]), moves[:, :, 0, 2], -1).astype(np.int16)              # let the third move be the answer: its log chance is known here
    ok = b["best"] >= 0
    better = np.where(ok, np.maximum(b["value"] - v, 0), 0)
    w = {"plain": ok * 1.0, "doubt": ok * d ** 2, "surprise": better, "odds": np.minimum(better / d, 3), "optimist": ok / (1 + np.exp(-3 * (np.where(ok, b["value"] - v, 0) / d - 1.5))),
         "missed": np.where(ok & np.isfinite(b["missed"]), b["missed"], 0)}
    assert len({k for k in KINDS if w[k].sum() > 0}) == len(KINDS)
    off = [np.asarray(C.learn(b, 2e-3)) for _ in range(12)]
    np.testing.assert_allclose(off[0], [-(w[k] * np.where(ok, lp[:, :, 0, 2], 0)).sum() / w[k].sum() for k in KINDS], rtol=2e-3)
    assert (off[-1] < 0.8 * off[0]).all()
    after = np.asarray(C.likeliest(C.p, C.m.fz, b["tokens"], b["moves"])[0])
    np.testing.assert_array_equal(after[:, :, 0], moves[:, :, 0])      # the network itself stays as it is
    assert all((after[:, :, k] != moves[:, :, 0]).any() for k in range(1, 1 + len(KINDS)))


@needs_model
def test_two_devices_learn_what_one_does(tmp_path):
    got = []
    for n in (1, 2):
        env = {**os.environ, "JAX_PLATFORMS": "cpu", "XLA_FLAGS": f"--xla_force_host_platform_device_count={n}"}
        code = LEARN.format(scripts=paths.ROOT / "scripts", tests=paths.ROOT / "tests", out=tmp_path / f"{n}.npz")
        subprocess.run([sys.executable, "-c", code], check=True, env=env, cwd=paths.ROOT, stdin=subprocess.DEVNULL)
        with np.load(tmp_path / f"{n}.npz") as z:
            got.append({k: z[k] for k in z.files})
    assert [int(g["n"]) for g in got] == [1, 2]
    np.testing.assert_allclose(got[1]["off"], got[0]["off"], rtol=1e-3)
    for k in got[0]:
        if k[0] == "p":
            np.testing.assert_allclose(got[1][k], got[0][k], atol=2e-4, err_msg=k)


@needs_model
def test_from_the_lesson_to_the_table(tmp_path, monkeypatch, capsys):
    """All three parts, one after the other, on a handful of positions with a real Stockfish."""
    try:
        paths.stockfish_path()
    except FileNotFoundError:
        pytest.skip("no Stockfish here")
    import try_proposals
    from make_practice import boards_of, held_out
    from test_baselearn import practice
    d = practice(np.random.default_rng(8), 14)
    opening = np.array([110 + i if i % 2 else 200 * i for i in range(14)])
    assert held_out(opening).sum() == 7
    np.savez(tmp_path / "valued_0_0.npz", **d, index=np.arange(14), opening=opening, own=np.ones(14, bool))
    monkeypatch.setattr(paths, "RUNS", tmp_path)
    more = [x for k in ("base", "imagination", "rules", "judge") for x in (f"--{k}", str(A[k]))]
    for what in (["learn", "--practice", str(tmp_path), "--steps", "3", "--batch", "4", "--n-test", "5", "--say-every", "1"], ["value", "--nodes", "300", "--workers", "1"], ["read"]):
        monkeypatch.setattr(sys, "argv", ["try_proposals.py", *what, "--run", "p", *more])
        try_proposals.main()
    said = capsys.readouterr().out
    assert "3 steps" in said and "less than the network does today" in said and "nan" not in said.split("given away per 100")[1]
    with np.load(tmp_path / "p/proposed.npz") as x, np.load(tmp_path / "p/worth.npz") as y:
        assert y["done"].all() and len(y["top"]) == len(x["at"])
        for i in range(len(x["at"])):
            for j, b in enumerate(boards_of(x["tokens"][i], x["moves"][i])):
                if x["best"][i, j] < 0:
                    assert np.isnan(y["top"][i, j])
                    continue
                w = y["worth"][i, j][x["proposed"][i, j, :, :3] == x["best"][i, j]]              # Stockfish's own move is there, and nothing is better than the best
                assert np.nanmax(y["worth"][i, j]) <= y["top"][i, j] and (len(w) == 0 or np.ptp(w) == 0)
                legal = set(enc.legal_move_indices(b).tolist())
                assert all(np.isfinite(v) == (int(m) in legal) for m, v in zip(x["proposed"][i, j, :, :3].reshape(-1), y["worth"][i, j].reshape(-1)))


@needs_model
def test_a_copy_becomes_part_of_the_network(tmp_path):
    """The network file with a copy put in names the copy's moves and values every board as before."""
    from try_proposals import KINDS, Copies
    from with_proposals import put_in
    C, b = Copies(SimpleNamespace(**A)), rows(np.random.default_rng(3), 4)
    for _ in range(3):
        C.learn(b, 3e-3)
    moves, lp, v, d = (np.asarray(x) for x in C.likeliest(C.p, C.m.fz, b["tokens"], b["moves"]))
    np.savez(tmp_path / "copies.npz", kinds=np.array(C.kinds), **{f"a{i}": np.asarray(x) for i, x in enumerate(C.p)})
    assert 0 < put_in(C.m.valuer_net, A["judge"], tmp_path / "copies.npz", "optimist", tmp_path / "new/judge.npz") < 1
    moves2, lp2, v2, d2 = (np.asarray(x) for x in C.likeliest(C.p, C.m.other(tmp_path / "new/judge.npz", True), b["tokens"], b["moves"]))
    k = 1 + KINDS.index("optimist")
    np.testing.assert_array_equal(moves2[:, :, 0], moves[:, :, k])
    np.testing.assert_allclose(np.where(moves2[:, :, 0] >= 0, lp2[:, :, 0], 0), np.where(moves[:, :, k] >= 0, lp[:, :, k], 0), atol=1e-4)
    np.testing.assert_array_equal(v2, v)
    np.testing.assert_array_equal(d2, d)
    assert (moves[:, :, 0] != moves[:, :, k]).any()
