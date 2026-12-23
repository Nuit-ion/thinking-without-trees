"""Step 7: the eleven boards of a position are the ones the network sees, and it learns from them, on one device as on two."""
import os
import subprocess
import sys

import chess
import numpy as np
import pytest

from chessr import encoding as enc, paths
from chessr.baselearn import AHEAD, BOARDS, FLIP, FLIP_MOVE, LINE

sys.path.insert(0, str(paths.ROOT / "scripts") if hasattr(paths, "ROOT") else "scripts")
BASE, IMAGINE, RULES = paths.RUNS / "rl_long/last.keras", paths.RUNS / "imagine_gpu/winner", paths.RUNS / "fair_rules/rules.npz"
needs_model = pytest.mark.skipif(not RULES.exists(), reason="needs the trained imagination")


def somewhere(rng, plies):
    b = chess.Board()
    for _ in range(plies):
        ms = list(b.legal_moves)
        if not ms:
            return somewhere(rng, plies)
        b.push(ms[rng.integers(len(ms))])
    return b if any(b.legal_moves) else somewhere(rng, plies)


def test_a_board_comes_back_from_its_tokens():
    rng = np.random.default_rng(0)
    for i in range(300):
        b = somewhere(rng, int(rng.integers(0, 120)))
        if i % 3 == 0 and any(m for m in b.legal_moves if b.piece_type_at(m.from_square) == chess.PAWN and abs(m.from_square - m.to_square) == 16):
            b.push(next(m for m in b.legal_moves if b.piece_type_at(m.from_square) == chess.PAWN and abs(m.from_square - m.to_square) == 16))
        t = enc.encode_board(b)
        c = enc.decode_board(t)
        assert enc.fen_key(c) == enc.fen_key(b) and np.array_equal(enc.encode_board(c), t)


def test_left_and_right_swapped():
    rng, seen = np.random.default_rng(1), 0
    assert np.array_equal(FLIP_MOVE[FLIP_MOVE[:-1]], np.arange(enc.N_MOVES)) and FLIP_MOVE[-1] == -1
    while seen < 60:
        b = somewhere(rng, int(rng.integers(30, 150)))
        t = enc.encode_board(b)
        if t[64]:                                                    # somebody may still castle: no mirror image
            continue
        seen += 1
        x = t[FLIP]
        x[65] = 9 - x[65] if x[65] else 0
        c = b.transform(chess.flip_horizontal)
        c.halfmove_clock = b.halfmove_clock
        assert np.array_equal(enc.encode_board(c), x)
        assert set(FLIP_MOVE[enc.legal_move_indices(b)]) == set(enc.legal_move_indices(c))


def practice(rng, n):
    """Roots with made-up moves, values and lines, in the form scripts/make_practice.py writes."""
    from make_practice import boards_of
    d = {k: [] for k in ("tokens", "moves", "value", "over", "line", "ahead")}
    while len(d["tokens"]) < n:
        root, moves, b = somewhere(rng, int(rng.integers(4, 90))), np.full(12, -1, np.int16), None
        b, moves[10:] = root.copy(), 0
        for i, (at, k) in enumerate(((0, 4), (4, 3), (7, 3))):
            ms = [enc.move_to_index(m, b.turn) for m in b.legal_moves]
            if not ms:
                break
            pick = rng.permutation(ms)[:k]
            moves[at:at + len(pick)] = pick
            if i < 2:
                moves[10 + i] = rng.integers(len(pick))
                b.push(enc.index_to_move(int(pick[moves[10 + i]]), b.turn))
        t = enc.encode_board(root)
        bs = boards_of(t, moves)
        value, over = np.full(BOARDS, np.nan, np.float32), np.zeros(BOARDS, bool)
        line, ahead = np.full((BOARDS, LINE), -1, np.int16), np.zeros((BOARDS, len(AHEAD), 68), np.uint8)
        for i, c in enumerate(bs):
            if c is None:
                continue
            over[i] = not any(c.legal_moves)
            men = sum({1: 1, 2: 3, 3: 3, 4: 5, 5: 9, 6: 0}[p.piece_type] * (1 if p.color == c.turn else -1) for p in c.piece_map().values())
            value[i] = 1 / (1 + 10 ** (-men / 4))
            for p in range(LINE):
                ms = sorted(c.legal_moves, key=lambda m: m.uci())
                if not ms:
                    break
                line[i, p] = enc.move_to_index(ms[0], c.turn)
                c.push(ms[0])
                if p + 1 in AHEAD:
                    ahead[i, AHEAD.index(p + 1)] = enc.encode_board(c)
        for k, x in zip(d, (t, moves, value, over, line, ahead)):
            d[k].append(x)
    return {k: np.stack(v) for k, v in d.items()}


LEARN = """
import sys
sys.path[:0] = [r"{scripts}", r"{tests}"]
import numpy as np, jax
from chessr.baselearn import BaseLearner
import test_baselearn as T
b = T.practice(np.random.default_rng(3), 8)
b["flip"] = b["tokens"][:, 64] == 0
L = BaseLearner(T.BASE, T.IMAGINE, T.RULES, jump=1.0)
log = [L.update(b, r) for r in (3e-4, 3e-4)]
np.savez(r"{out}", n=len(jax.devices()), apart=L.apart(), **{{k: np.float32([float(x[k]) for x in log]) for k in log[0]}},
         **{{f"w{{i}}": np.asarray(x) for i, x in enumerate(jax.tree.leaves(L.p)) if i % 9 == 0 or i > 118}})
"""


@needs_model
def test_the_network_sees_the_boards_that_were_valued_and_learns():
    import jax
    from chessr.baselearn import BaseLearner
    from make_practice import boards_of
    L, b = BaseLearner(BASE, IMAGINE, RULES, jump=1.0), practice(np.random.default_rng(2), 8)
    look_at = jax.jit(L._seen)
    for flip in (np.zeros(8, bool), b["tokens"][:, 64] == 0):
        _, z, now, _, t, ok, best, known = look_at(L.p, L.m.fz, {**b, "flip": flip})
        look = np.asarray(now).reshape(8, BOARDS, 64)
        for i in range(8):
            for j, c in enumerate(boards_of(b["tokens"][i], b["moves"][i])):
                if c is not None:
                    x = enc.encode_board(c)[:64]
                    assert np.array_equal(look[i, j], x[FLIP[:64]] if flip[i] else x)
        there = np.array([[c is not None for c in boards_of(b["tokens"][i], b["moves"][i])] for i in range(8)])
        assert np.array_equal(np.asarray(ok).reshape(8, BOARDS), there & ~b["over"])
        assert np.asarray(known).mean() > 0.95 * np.asarray(ok).mean()                    # the picture allows the moves of the line
    b["flip"] = b["tokens"][:, 64] == 0
    g = L.grade(b)
    real = np.array([[[np.sum(b["ahead"][i, j, k, :64] != enc.encode_board(c)[:64]) if c is not None and b["ahead"][i, j, k].any() and not b["over"][i, j] else -1
                       for k in range(3)] for j, c in enumerate(boards_of(b["tokens"][i], b["moves"][i]))] for i in range(8)])
    assert np.array_equal(g["moved"], real)                                               # the later boards are seen from the same side
    assert np.array_equal(g["off"], g["moved"]) and np.allclose(g["state"], g["still"])   # the jump starts from "nothing changes"
    first = {k: float(v) for k, v in L.update(b, 3e-4).items()}
    for _ in range(25):
        last = L.update(b, 3e-4)
    last = {k: float(v) for k, v in last.items()}
    print(first, last)
    assert all(last[k] < 0.8 * first[k] for k in ("between", "policy", "state", "board", "error")) and last["value"] < first["value"]


@needs_model
def test_two_devices_learn_the_same_as_one(tmp_path):
    here, res = os.path.dirname(os.path.abspath(__file__)), []
    for n in (1, 2):
        code = LEARN.format(scripts=os.path.join(os.path.dirname(here), "scripts"), tests=here, out=tmp_path / f"{n}.npz")
        env = {**os.environ, "XLA_FLAGS": f"--xla_force_host_platform_device_count={n}", "JAX_PLATFORMS": "cpu",
               "PYTHONPATH": os.path.dirname(here), "KERAS_BACKEND": "jax"}
        subprocess.run([sys.executable, "-c", code], env=env, check=True, stdin=subprocess.DEVNULL)
        res.append(dict(np.load(tmp_path / f"{n}.npz")))
    one, two = res
    assert int(one["n"]) == 1 and int(two["n"]) == 2 and float(two["apart"]) < 1e-6
    for k in one:
        if k not in ("n", "apart"):
            np.testing.assert_allclose(one[k], two[k], atol=2e-4, rtol=2e-3, err_msg=k)
