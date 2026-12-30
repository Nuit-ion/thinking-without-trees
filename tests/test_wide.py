"""Step 9: a judge twice as wide begins by saying exactly what the narrow one says, and all of its new half can learn."""
import os

os.environ.setdefault("KERAS_BACKEND", "jax")

import chess
import numpy as np
import pytest

from chessr import encoding as enc, paths
from chessr.imagine import has_relations, is_wide, judge_arrays, room_for, save_judge, split

BASE, IMAGINE, RULES = paths.RUNS / "rl_long/last.keras", paths.RUNS / "imagine_gpu/winner", paths.RUNS / "fair_rules/rules.npz"
OLD, SCHOOL = paths.RUNS / "practised/winner.npz", paths.RUNS / "school/school.npz"            # step 7's judge, without relations, and step 8's
needs_model = pytest.mark.skipif(not (BASE.exists() and OLD.exists() and SCHOOL.exists()), reason="needs the trained networks")


def positions(n, seed=0):
    """Boards from random games: tokens and which moves are allowed."""
    rng, t, legal = np.random.default_rng(seed), [], np.zeros((n, enc.N_MOVES), np.float32)
    for i in range(n):
        b = chess.Board()
        for _ in range(int(rng.integers(0, 80))):
            b.push(list(b.legal_moves)[int(rng.integers(b.legal_moves.count()))])
            if b.is_game_over():
                b.pop()
                break
        t.append(enc.encode_board(b))
        legal[i, enc.legal_move_indices(b)] = 1
    return np.stack(t), legal


@needs_model
@pytest.mark.parametrize("precision", ["float32", "mixed_bfloat16"])
def test_twice_as_wide_it_says_the_same(tmp_path, precision):
    from chessr.rl import load_for_rl
    model = load_for_rl(BASE, precision)
    encode, narrow = split(model, 2, related=True)
    _, wide = split(model, 2, wide=True)
    t, legal = positions(12)
    z = np.asarray(encode(t.astype(np.int32)))
    assert 3.5 < wide.count_params() / narrow.count_params() < 4

    def say(net, path, seed=None):
        for v, x in zip(net.variables, judge_arrays(net, path, seed) if seed is not None else judge_arrays(net, path)):
            v.assign(x)
        return {k: np.asarray(v, np.float32) for k, v in net([z, legal]).items()}
    exact = precision == "float32"
    for path in (OLD, SCHOOL):
        want = say(narrow, path)
        for seed in (None, 9):                                        # to play; to learn
            got = say(wide, path, seed)
            for k in ("value", "policy"):
                there = want[k] > -1e8
                assert np.array_equal(there, got[k] > -1e8)
                np.testing.assert_allclose(got[k][there], want[k][there], atol=2e-4 if exact else 0.15, err_msg=f"{path.parent.name} {k} {seed}")
            np.testing.assert_allclose(got["feat"][..., :256], want["feat"], atol=5e-4 if exact else 0.3)
            new = got["feat"][..., 256:]
            assert np.abs(new).max() == 0 if seed is None else new.std() > 0.1 and new.std(0).mean() > 0.05     # it differs from board to board
    if not exact:
        return
    save_judge(wide, [v.value for v in wide.variables], tmp_path / "wide.npz")
    save_judge(narrow, [v.value for v in narrow.variables], tmp_path / "narrow.npz")
    assert is_wide(tmp_path / "wide.npz") and has_relations(tmp_path / "wide.npz") and not is_wide(tmp_path / "narrow.npz")
    assert room_for(OLD, tmp_path / "wide.npz") == {"related": True, "wide": True} and room_for(OLD) == {"related": False, "wide": False}
    again = judge_arrays(wide, tmp_path / "wide.npz", 5)                # a wide file is taken as it is
    assert all(np.array_equal(x, np.asarray(v.value)) for x, v in zip(again, wide.variables))
    with np.load(tmp_path / "narrow.npz") as x, np.load(SCHOOL) as y:
        assert x.files == y.files and all(np.array_equal(x[k], y[k]) for k in x.files)
    with pytest.raises(ValueError):
        judge_arrays(narrow, tmp_path / "wide.npz")


@needs_model
def test_all_of_the_wide_network_learns():
    """It begins with the narrow one's answers; then it learns, several steps in one go like one after the other, and no part of it stays as it was."""
    import sys
    sys.path.insert(0, str(paths.ROOT / "scripts"))
    import jax
    from chessr.schooldata import KIDS
    from chessr.schoollearn import SchoolLearner
    from test_baselearn import practice
    from test_schoollearn import batch
    rng = np.random.default_rng(28)
    p, (b, boards) = practice(rng, 4), batch(rng, 6, 1, 2)
    assert sum(any(m.promotion for m in x.legal_moves) for x in boards[-22:] if x) >= 4                  # else nothing teaches the weights for promotions
    b |= {"f_tokens": np.zeros((0, 68), np.uint8), "f_legal": np.zeros((0, 235), np.uint8), "f_moves": np.zeros((0, KIDS), np.int16),       # step 9 has no families
          "f_value": np.zeros((0, 1 + KIDS), np.float32), "f_flip": np.zeros(0, bool)}
    rows, seen = (p["tokens"], p["moves"], p["line"][..., 0]), []
    for wide in (False, True):
        L = SchoolLearner(BASE, IMAGINE, SCHOOL, RULES, wide=wide, portions=1 + wide)
        L.prepare("grade", *rows)
        seen.append(L.look("grade", rows, 4))
    np.testing.assert_allclose(seen[1][0], seen[0][0], atol=5e-5)
    np.testing.assert_array_equal(seen[1][1], seen[0][1])
    start = p0, o0 = L.p, L.opt
    one = [L.update(L.spread(b), 2e-4) for _ in range(2)]
    first = jax.device_get(L.p)
    L.p, L.opt = start
    two = L.update(L.spread({k: np.repeat(v, 2, 0) for k, v in b.items()}, 2), np.full(2, 2e-4))          # every row twice, dealt out to two steps
    for k in one[0]:
        np.testing.assert_allclose(np.asarray(two[k]), [float(x[k]) for x in one], rtol=2e-3, atol=1e-4, err_msg=k)
    assert max(float(np.abs(x - y).max()) for x, y in zip(first, jax.device_get(L.p))) < 3e-5
    for _ in range(12):
        last = L.update(L.spread({k: np.repeat(v, 2, 0) for k, v in b.items()}, 2), np.full(2, 2e-4))
    got = {k: float(np.asarray(v)[-1]) for k, v in last.items()}
    print({k: float(v) for k, v in one[0].items()}, got)
    assert all(got[k] < 0.8 * float(one[0][k]) for k in ("between", "error singles", "error practice")) and got["policy"] < float(one[0]["policy"])
    for v, x, y in zip(L.m.judge_net.variables, jax.device_get(p0), jax.device_get(L.p)):
        assert (x != y).mean() > 0.98, v.path                          # also what was zero: out of the new half into the old one


@needs_model
def test_in_the_dream_it_is_the_same_player(tmp_path):
    """A dream made for a judge twice as wide serves both sides of a match: with the narrow judge in it, it is the dream of today's player."""
    import jax
    from chessr.dreamlearn import DreamLearner
    from test_dreamlearn import boards, row
    t, l = (np.stack(x) for x in zip(*(row(b) for b in boards(4))))
    twice, seen = np.zeros((len(t), 8, 2), np.uint32), {}
    for name, room in (("today", {}), ("room", {"wide": True})):
        m = DreamLearner(BASE, IMAGINE, valuer=SCHOOL, replies=2, answers=2, rules=RULES, lead=True, **room)
        dream = jax.jit(m.tree)
        seen[name] = jax.device_get(dream(m.tv, m.fz, t, l, twice))
    save_judge(m.valuer_net, judge_arrays(m.valuer_net, SCHOOL, 4), tmp_path / "wide.npz")
    seen["wide"] = jax.device_get(dream(m.tv, m.other(tmp_path / "wide.npz", True), t, l, twice))
    seen["step 7"] = jax.device_get(dream(m.tv, m.other(OLD, True), t, l, twice))
    assert dream._cache_size() == 1                                    # the same program for all of them
    for name in ("room", "wide"):
        for k, want in seen["today"].items():
            np.testing.assert_allclose(np.asarray(seen[name][k], np.float64), np.asarray(want, np.float64), atol=2e-3, err_msg=f"{name} {k}")
    assert not np.allclose(seen["step 7"]["value"], seen["today"]["value"], atol=1e-2)
