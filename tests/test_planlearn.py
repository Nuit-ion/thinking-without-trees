"""Learning from wins: the stored lessons must replay exactly, notes included, and learning must follow the reward."""
import chess
import numpy as np
import pytest

from chessr import encoding as enc, paths
from chessr.arena import MAX_LEGAL
from chessr.dreamlearn import N_TWICE
from chessr.planlearn import PlanLearner, PlanRecorder

BASE, IMAGINE, PLAN = paths.RUNS / "rl_long/last.keras", paths.RUNS / "imagine_gpu/winner", paths.RUNS / "planner"
needs_model = pytest.mark.skipif(not (PLAN / "kept.npz").exists(), reason="needs the trained planners")


@needs_model
def test_lessons_replay_and_learning_follows_the_reward(tmp_path):
    L = PlanLearner(BASE, IMAGINE, {"A": (0, False, PLAN / "none.npz"), "C": (8, True, PLAN / "kept.npz")}, lr=1e-3, warmup=1)
    rec, rng = PlanRecorder(4), np.random.default_rng(0)
    G, boards = 4, [chess.Board() for _ in range(4)]                  # game g: White is arm g % 2, Black the other
    notes = {(g, s): L.start["AC"[(g + s) % 2]] for g in range(G) for s in (0, 1)}
    for ply in range(12):
        s = ply % 2
        t = np.stack([enc.encode_board(b) for b in boards])
        l = np.stack([np.r_[x, np.full(MAX_LEGAL - len(x), -1)] for x in (enc.legal_move_indices(b) for b in boards)]).astype(np.int16)
        arm, mine = np.array([(g + s) % 2 for g in range(G)], np.int32), np.stack([notes[g, s] for g in range(G)])
        move, slot, lp, v, new, ent, after, read = L.act(t, l, np.zeros((G, N_TWICE, 2), np.uint32), mine, arm)
        rec.add(np.arange(G), np.full(G, s), arm, {**read, "act": slot, "lp": lp, "v": v, "notes": mine.astype(np.float16)})
        for g, b in enumerate(boards):
            notes[g, s] = new[g]
            assert np.allclose(new[g], mine[g]) == (arm[g] == 0)     # only C writes notes
            b.push(enc.index_to_move(int(move[g]), b.turn))
            assert b.is_valid()
    for g in range(G):
        rec.game_over({"uid": g, "nodes": 0, "white": True, "score": 1.0 if g % 2 == 0 else 0.0})        # arm A always wins
    for i, n in enumerate("AC"):
        s = rec.windows(i, 1.0)
        assert s["real"].sum() == 24 and len(s["real"]) == 8                                           # 4 x 6 moves, in fours
        np.testing.assert_allclose(s["ret"][s["real"]], 1.0 if n == "A" else 0.0, atol=1e-6)
        probe = {**s, "adv": np.where(s["act"] == 0, 1.0, -1.0).astype(np.float32)}                  # reward the favourite
        first = L.update(n, probe, 8, 1, rng, max_kl=9)
        assert abs(first["kl"]) < 2e-4 and first["clipped"] < 0.05                                   # the same policy as when played
        before = [np.asarray(x) for x in L.params[n]]
        for _ in range(12):
            last = L.update(n, probe, 8, 1, rng, max_kl=9)
        assert last["pg"] < first["pg"] - 0.02 and last["critic"] < first["critic"]
        same = [np.array_equal(x, np.asarray(y)) for x, y in zip(before, L.params[n])]
        assert all(x for x, own in zip(same, L.learns[n]) if not own) and not all(same)
        L.save(n, tmp_path / f"{n}.npz")
    M = PlanLearner(BASE, IMAGINE, {"A": (0, False, tmp_path / "A.npz"), "C": (8, True, tmp_path / "C.npz")})
    assert all(np.allclose(x, y) for n in "AC" for x, y in zip(L.params[n], M.params[n]))
