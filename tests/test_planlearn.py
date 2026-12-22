"""Learning from wins: the stored lessons must replay exactly, notes included, and learning must follow the reward."""
import os
import subprocess
import sys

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


LEARN = """
import sys
import jax, numpy as np
from jax.sharding import Mesh, NamedSharding, PartitionSpec
from chessr import planlearn
from chessr.dreamlearn import DreamLearner
from chessr.planner import Plan

class NoDream:                                                        # learning reads what was stored: no dream needed
    split, mapped, tv, fz, tree = DreamLearner.split, DreamLearner.mapped, [], {}, None
    def __init__(self, *a, **k):
        self._jax, self.n_dev, self.mesh = jax, len(jax.devices()), Mesh(np.array(jax.devices()), ("b",))
        self.spread, self.same = NamedSharding(self.mesh, PartitionSpec("b")), NamedSharding(self.mesh, PartitionSpec())

planlearn.DreamLearner = NoDream
folder, share, rng = sys.argv[1], sys.argv[2] == "share", np.random.default_rng(0)
L = planlearn.PlanLearner(None, None, {"A": (0, False, folder + "/start.npz")}, lr=1e-3, warmup=1, replies=3, answers=3, share=share)
n, T, B = 7, 2, 53                                                    # 7 windows: the last one is left out, or repeated
s = {"seen": rng.normal(size=(n, T, B, 4, 256)), "value": rng.random((n, T, B)), "there": rng.random((n, T, B)) < 0.9, "over": rng.random((n, T, B)) < 0.1,
     "logp": -rng.random((n, T, 4)), "q": rng.random((n, T, 4)), "ok": np.ones((n, T, 4), bool), "line": rng.normal(size=(n, T, B, 3)),
     "act": rng.integers(0, 4, (n, T)), "lp": np.full((n, T), -1.4), "v": rng.random((n, T)), "adv": rng.normal(size=(n, T)), "ret": rng.random((n, T)),
     "real": np.arange(n * T).reshape(n, T) % 5 != 4, "notes": np.zeros((n, 0, 256))}
s = {k: v.astype(np.float32) if v.dtype == np.float64 else v for k, v in s.items()}
log = L.update("A", s, 4, 3, rng, max_kl=1e9)
assert log["updates"] == 3 and log["apart"] == 0
b = jax.device_put({k: v[:4] for k, v in s.items()}, L.m.spread)
text = L._train.lower(L.params["A"], L.opt["A"], "A", b).compile().as_text()
np.savez(folder + f"/{len(jax.devices())}{sys.argv[2]}.npz", *[np.asarray(x) for x in L.params["A"]], log=[log[k] for k in ("pg", "critic", "kl", "critic_error", "grad")],
         whole="[8,216,256]" in text, half="[4,216,256]" in text)
"""


def test_two_devices_learn_as_one(tmp_path):
    """Each device does its share of a learning step, and all end with the planner a single device would have. Unshared, each did
    everything: their copies drifted apart on real graphics cards (docs/IMAGINATION.md, step 6)."""
    from chessr.planner import Plan
    p = Plan(0, replies=3, answers=3)
    p.build()
    np.savez(tmp_path / "start.npz", **{f"a{i}": np.asarray(v) for i, v in enumerate(p.trainable_variables)})
    run = [subprocess.Popen([sys.executable, "-c", LEARN, str(tmp_path), how], stdin=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, cwd=paths.ROOT,
                            env={**os.environ, "KERAS_BACKEND": "jax", "JAX_PLATFORMS": "cpu", "XLA_FLAGS": f"--xla_force_host_platform_device_count={n}"})
           for n, how in ((1, "share"), (2, "share"), (2, "alone"))]
    for r in run:
        err = r.communicate(timeout=300)[1]
        assert r.returncode == 0, err[-3000:]
    one, two, alone = (np.load(tmp_path / f"{x}.npz") for x in ("1share", "2share", "2alone"))
    assert one["whole"] and two["half"] and not two["whole"] and alone["whole"]                      # who does how much
    for k in one.files:
        if k not in ("whole", "half"):
            np.testing.assert_allclose(two[k], one[k], atol=3e-5, rtol=1e-3)
