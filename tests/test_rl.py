import chess
import keras
import numpy as np
import pytest

from chessr import encoding as enc, paths
from chessr.arena import MAX_LEGAL, Arena, Game
from chessr.model import build_baseline
from chessr.retrofit import add_repetition_input, build_retrofit, load_baseline_weights
from chessr.rl import Learner, Recorder, gae

CFG = dict(d_model=32, n_heads=4, d_policy=16, value_bins=16, n_prelude=1, n_core=1, n_coda=1, n_notes=3,
           full_steps=True, max_loops=3, rep=True)


def test_gae_is_the_bare_result_at_lam_1_and_one_step_at_lam_0():
    v = np.array([0.5, 0.6, 0.4])
    np.testing.assert_allclose(gae(v, 1.0, 1.0), 1.0 - v, atol=1e-6)
    np.testing.assert_allclose(gae(v, 1.0, 0.0), [0.1, -0.2, 0.6], atol=1e-6)


def test_recorder_gives_each_side_its_own_result_and_keeps_unfinished_games():
    rec = Recorder()

    def moves(uids, sides, values):
        t = np.zeros((len(uids), 68), np.uint8)
        t[:, 67] = sides
        z = np.zeros(len(uids), np.float32)
        rec.on_batch(np.array(uids), t, np.zeros((len(uids), MAX_LEGAL), np.int16), np.arange(len(uids)), z,
                     np.array(values, np.float32))
    moves([1, 2, 3], [0, 1, 0], [0.5, 0.5, 0.5])
    moves([1, 2, 3], [1, 3, 0], [0.4, 0.7, 0.5])           # game 1 is self-play; 3 = black, position seen before
    rec.on_game({"uid": 1, "nodes": 0, "white": True, "score": 1.0})       # White won
    rec.on_game({"uid": 2, "nodes": 100, "white": False, "score": 1.0})    # the model won as Black
    s = rec.samples(lam=1.0)
    assert len(s["adv"]) == 4
    np.testing.assert_allclose(s["ret"], [1, 0, 1, 1], atol=1e-6)
    rec.on_game({"uid": 3, "nodes": 30, "white": True, "score": 0.0})
    np.testing.assert_allclose(rec.samples(1.0)["adv"], [-0.5, -0.5], atol=1e-6)


def test_repetition_input_changes_nothing_until_trained():
    plain = build_retrofit({**CFG, "rep": False})
    rep = add_repetition_input(plain)
    t = np.random.default_rng(0).integers(0, 13, (4, 68)).astype("int32")
    t[:, 64:] = 0
    x = {"tokens": t, "legal": np.ones((4, enc.N_MOVES), "float32"), "k": np.full((4, 1), 2, "int32")}
    want = plain.predict_on_batch(x)["policy"]
    np.testing.assert_allclose(rep.predict_on_batch(x)["policy"], want, atol=1e-5)
    x["tokens"] = t + 2 * (np.arange(68) == 67)
    np.testing.assert_allclose(rep.predict_on_batch(x)["policy"], want, atol=1e-5)
    again = build_retrofit(CFG)                        # from a checkpoint without the input
    load_baseline_weights(again, plain)
    g = Game({"fen": chess.STARTING_FEN, "white": True, "nodes": 0})
    for u in ("g1f3", "g8f6", "f3g1", "f6g8"):
        assert not g.repeated() and g.models_turn()
        g.push(chess.Move.from_uci(u))
    assert g.repeated() and enc.encode_board(g.board, True)[67] == 2


# White to move, one move mates; any other move and the game is cut off as a draw
MATES = ["6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - -", "7k/5K2/8/6Q1/8/8/8/8 w - -", "k7/8/1K6/8/8/8/8/7R w - -",
         "r5k1/5ppp/8/8/8/8/5PPP/6K1 b - -"]


@pytest.mark.parametrize("k", [1, 3])
def test_learns_to_win_from_results_alone(k):
    """Real games through the arena: the model is never told the mating move, only who won."""
    try:
        sf = str(paths.stockfish_path())
    except FileNotFoundError:
        pytest.skip("no Stockfish here")
    keras.utils.set_random_seed(0)
    learner = Learner(build_retrofit(CFG), lr=2e-3, temperature=1.0, warmup=5, value_weight=0.02)
    rng, n = np.random.default_rng(0), [0]

    def spec():
        n[0] += 1
        return {"fen": MATES[n[0] % len(MATES)], "white": True, "nodes": 0}
    arena = Arena(spec, sf, workers=1, group=32, max_groups=2, max_plies=1, rep=True)
    won = []
    try:
        for _ in range(20):
            rec, games = Recorder(), []
            arena.run(learner.picker(k), 256, rec.on_batch, lambda r: (rec.on_game(r), games.append(r)))
            s = rec.samples(1.0)
            learner.update(s, k, 64, rng, epochs=2, max_kl=1.0)
            won.append(np.mean([g["reason"] == "checkmate" for g in games]))
    finally:
        arena.close()
    print(won)
    assert won[0] < 0.25 and np.mean(won[-4:]) > 0.85


def test_forecast_only_rounds_leave_the_play_alone():
    learner = Learner(build_retrofit(CFG), lr=1e-2, warmup=1)
    rng = np.random.default_rng(0)
    n = 64
    legal = np.full((n, MAX_LEGAL), -1, np.int16)
    legal[:, :20] = np.sort(rng.integers(0, enc.N_MOVES, (n, 20)), axis=1)
    t = rng.integers(0, 13, (n, 68)).astype(np.uint8)
    t[:, 64:] = 0
    a, logp, v = (np.asarray(x) for x in learner.picker(3)(t, legal))
    s = dict(tokens=t, legal=legal, action=a, logp=logp, value=v, adv=rng.normal(size=n).astype("float32"),
             ret=np.ones(n, "float32"))
    up = [learner.update(s, 3, 32, rng, epochs=4, policy_on=False) for _ in range(3)]
    assert abs(up[0]["kl"]) < 1e-5 and abs(up[-1]["kl"]) < 1e-5 and up[-1]["clipped"] == 0   # playing = training pass
    assert up[-1]["value"] < up[0]["value"]
    assert learner.update(s, 3, 32, rng, epochs=4)["kl"] > 1e-4                              # now the policy moves


def test_gradients_in_parts_equal_the_whole_batch():
    keras.utils.set_random_seed(0)
    m = build_retrofit(CFG)
    rng = np.random.default_rng(0)
    n = 32
    legal = np.full((n, MAX_LEGAL), -1, np.int16)
    legal[:, :20] = np.sort(rng.integers(0, enc.N_MOVES, (n, 20)), axis=1)
    t = np.zeros((n, 68), np.uint8)
    t[:, :64] = rng.integers(0, 13, (n, 64))
    after = []
    for micro in (1, 4):
        le = Learner(m, lr=1e-3, warmup=1, micro=micro)
        a, logp, v = (np.asarray(x) for x in le.picker(2)(t, legal))
        s = dict(tokens=t, legal=legal, action=np.sort(legal[:, :20])[:, 3], logp=np.full(n, -3.0, "float32"),
                 adv=np.linspace(-1, 1, n, dtype="float32"), ret=np.linspace(0, 1, n, dtype="float32"))
        for _ in range(3):
            le.update(s, 2, n, np.random.default_rng(1))
        after.append([np.asarray(x) for x in le.tv])
    moved = max(np.abs(x - np.asarray(v.value)).max() for x, v in zip(after[0], m.trainable_variables))
    assert moved > 1e-4
    for x, y in zip(*after):
        np.testing.assert_allclose(x, y, atol=moved / 20)


def test_positions_are_really_mate_in_one():
    for f in MATES:
        b = enc.board_from_fen(f)
        mates = 0
        for m in list(b.legal_moves):
            b.push(m)
            mates += b.is_checkmate()
            b.pop()
        assert mates >= 1


def test_tactical_games_give_the_model_the_move_and_do_not_set_the_opponent():
    from scripts.train_rl import DEFAULTS, Opponents
    w, b = "8/8/8/4k3/8/8/4P3/4K3 w - -", "8/8/8/4k3/8/8/4P3/4K3 b - -"
    starts = [["opening w - -"], ["position w - -"], [w, b]]
    o = Opponents({**DEFAULTS, "tactics": 0.25, "sf_scores": {"30": 0.7}}, starts, np.random.default_rng(0))
    games = [o() for _ in range(4000)]
    sharp = [g for g in games if g["tactic"]]
    assert 0.22 < len(sharp) / len(games) < 0.28 and {g["fen"] for g in sharp} == {w, b}
    assert all(g["white"] == (g["fen"] == w) for g in sharp)
    assert all(not g["tactic"] for g in games if g["fen"] not in (w, b))
    before = dict(o.score)
    assert before[30] == 0.7
    o.seen({"nodes": 100, "tactic": True, "score": 1.0})
    assert o.score == before
    o.seen({"nodes": 100, "tactic": False, "score": 1.0})
    assert o.score[100] > before[100]
