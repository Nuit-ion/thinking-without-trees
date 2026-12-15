import numpy as np
import keras

from chessr import encoding as enc
from chessr.scratchpad import PlyAccuracy, build_scratch_thinker
from chessr.thinker import ReadoutPolicyLoss, play_model

TINY = dict(d_model=32, n_heads=4, n_core=1, d_policy=16, value_bins=16, init_noise=0.5,
            readouts=[2, 4, 6, 8], pad_plies=4, loops_per_ply=2)
B = 4


def _batch(rng):
    legal = (rng.random((B, enc.N_MOVES)) < 0.02).astype("float32")
    legal[:, 0] = 1
    tokens = rng.integers(0, 13, (B, enc.N_TOKENS)).astype("int32")
    tokens[:, 64:] = 0
    x = {"tokens": tokens, "legal": legal}
    y = {"policy": np.zeros((B, 5), "int32"), "value": np.full((B, 4, 16), 1 / 16, "float32"),
         "pv": np.array([[0, 7, 9, -1]] * B, "int32")}
    return x, y


def _compiled(pv_weight=1.0):
    m = build_scratch_thinker(TINY)
    m.compile(optimizer=keras.optimizers.AdamW(1e-3),
              loss={"policy": ReadoutPolicyLoss(), "value": keras.losses.CategoricalCrossentropy(from_logits=True),
                    "pv": keras.losses.SparseCategoricalCrossentropy(from_logits=True, ignore_class=-1)},
              loss_weights={"policy": 1.0, "value": 1.0, "pv": pv_weight},
              metrics={"pv": [PlyAccuracy(p, name=f"ply{p}") for p in range(4)]})
    return m


def test_every_weight_trains_including_the_notes():
    """The written notes feed later loops: the move table and slot embeddings get gradients."""
    for w in (1.0, 0.0):        # supervised line, and the control (line unsupervised)
        m = _compiled(w)
        x, y = _batch(np.random.default_rng(0))
        before = [np.array(v) for v in m.trainable_variables]
        out = m.train_on_batch(x, y, return_dict=True)
        assert np.isfinite(out["loss"])
        stuck = [v.path for v, b in zip(m.trainable_variables, before) if np.array_equal(np.array(v), b)]
        assert not stuck, (w, stuck)


def test_shapes_masks_and_ply_accuracy_skips_missing_plies():
    m = _compiled()
    x, y = _batch(np.random.default_rng(1))
    out = m.predict_on_batch(x)
    assert out["policy"].shape == (B, 4, enc.N_MOVES) and out["pv"].shape == (B, 4, enc.N_MOVES)
    legal = x["legal"] > 0
    assert np.all(out["pv"][:, 0][~legal] < -1e8)          # ply 0: the real position, legal moves only
    assert np.all(out["pv"][:, 1] > -1e8)                  # later plies are imagined: no mask
    metric = PlyAccuracy(3)
    metric.update_state(y["pv"], out["pv"])
    assert float(metric.result()) == 0.0 and float(metric.count) == 0   # ply 3 is missing everywhere


def test_play_model_matches_the_training_model_after_save_load(tmp_path):
    m = _compiled()
    x, y = _batch(np.random.default_rng(2))
    m.train_on_batch(x, y)
    m.save(tmp_path / "s.keras")
    m2 = keras.saving.load_model(tmp_path / "s.keras")
    ro = m2.predict_on_batch(x)
    pm = play_model(m2)
    mask = x["legal"] > 0
    for i, k in enumerate([2, 4, 6, 8]):
        p = pm.predict_on_batch({**x, "k": np.full((B, 1), k, "int32")})
        np.testing.assert_allclose(np.where(mask, p["policy"], 0), np.where(mask, ro["policy"][:, i], 0), atol=1e-4)
        np.testing.assert_allclose(p["value"], ro["value"][:, i], atol=1e-4)
        written = k // 2                                   # plies written after k loops
        np.testing.assert_allclose(p["pv"][:, :written], ro["pv"][:, :written], atol=1e-3)
        assert np.all(p["pv"][:, written:] == 0)
    # past the last ply the loop keeps running without writing
    p = pm.predict_on_batch({**x, "k": np.full((B, 1), 13, "int32")})
    np.testing.assert_allclose(p["pv"], ro["pv"], atol=1e-3)
    assert np.all(np.isfinite(p["policy"][mask]))


def test_the_notes_change_the_answer():
    """Later loops read the scratchpad: zeroing the move table changes the final policy."""
    m = _compiled()
    x, _ = _batch(np.random.default_rng(3))
    a = m.predict_on_batch(x)["policy"][:, -1]
    core = m.get_layer("core")
    core.move_table.assign(np.zeros(core.move_table.shape, "float32"))
    b = m.predict_on_batch(x)["policy"][:, -1]
    mask = x["legal"] > 0
    assert not np.allclose(a[mask], b[mask])


# --------------------------------------------------------------------------- board tracking (probe 5)
def _board_model(lr=1e-3, others=1.0):
    from chessr.scratchpad import BoardMetric
    from chessr.thinker import mean_of_pred
    m = build_scratch_thinker({**TINY, "board_track": True})
    m.compile(optimizer=keras.optimizers.AdamW(lr),
              loss={"policy": ReadoutPolicyLoss(), "value": keras.losses.CategoricalCrossentropy(from_logits=True),
                    "pv": keras.losses.SparseCategoricalCrossentropy(from_logits=True, ignore_class=-1),
                    "board": mean_of_pred},
              loss_weights={"policy": others, "value": others, "pv": others, "board": 1.0},
              metrics={"board_acc": [BoardMetric(j, k) for j in range(4) for k in ("exact", "graded")]})
    return m


def _real_batch():
    import chess
    rng = np.random.default_rng(5)
    fens = ["rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1",
            "r3k2r/pppq1ppp/2npbn2/2b1p3/2B1P3/2NPBN2/PPPQ1PPP/R3K2R w KQkq - 4 9",
            "8/1P4k1/8/8/8/8/5Kp1/8 w - - 0 1", chess.STARTING_FEN]
    boards = [chess.Board(f) for f in fens]
    tokens = np.stack([enc.encode_board(b) for b in boards]).astype("int32")
    legal = np.zeros((B, enc.N_MOVES), "float32")
    for i, b in enumerate(boards):
        legal[i, enc.legal_move_indices(b)] = 1
    x = {"tokens": tokens, "legal": legal}
    y = {"policy": np.zeros((B, 5), "int32"), "value": np.full((B, 4, 16), 1 / 16, "float32"),
         "pv": rng.integers(0, enc.N_MOVES, (B, 4)).astype("int32"),
         "board": np.zeros(B, "float32"), "board_acc": np.zeros((B, 4), "float32")}
    return x, y


def test_board_tracking_trains_every_weight_and_grades_the_real_board():
    m = _board_model()
    assert m.get_layer("core").board_loops() == [1, 3, 5, 7]
    x, y = _real_batch()
    before = [np.array(v) for v in m.trainable_variables]
    out = m.train_on_batch(x, y, return_dict=True)
    assert np.isfinite(out["loss"]) and out["board_loss"] > 0
    stuck = [v.path for v, b in zip(m.trainable_variables, before) if np.array_equal(np.array(v), b)]
    assert not stuck, stuck
    acc = m.predict_on_batch(x)["board_acc"]
    assert acc.shape == (B, 4)
    assert np.all(acc[:, 0] >= 0)                     # the real board is always graded
    assert np.all(acc[:, 1] >= 0)                     # ply 0 is legal-masked, so always plausible
    assert out["board_acc_graded0"] == 1.0


def test_board_tracking_learns_the_real_board_and_saves(tmp_path):
    """Trained on the board loss alone, the readout learns the real position (board 0) exactly
    within a few hundred steps on one batch; the model survives save / load with the play model
    still working."""
    m = _board_model(lr=3e-3, others=0.0)
    x, y = _real_batch()
    for _ in range(400):
        m.train_on_batch(x, y)
    acc = m.predict_on_batch(x)["board_acc"]
    assert np.all(acc[:, 0] == 1.0), acc[:, 0]
    m.save(tmp_path / "b.keras")
    m2 = keras.saving.load_model(tmp_path / "b.keras")
    np.testing.assert_allclose(m2.predict_on_batch(x)["board_acc"], acc)
    p = play_model(m2).predict_on_batch({**x, "k": np.full((B, 1), 8, "int32")})
    np.testing.assert_allclose(np.where(x["legal"] > 0, p["policy"], 0),
                               np.where(x["legal"] > 0, m2.predict_on_batch(x)["policy"][:, -1], 0), atol=1e-4)
