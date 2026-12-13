import numpy as np
import keras

from chessr import encoding as enc
from chessr.thinker import build_thinker, mean_of_pred

TINY = dict(d_model=32, n_heads=4, n_core=2, d_policy=16, value_bins=16, max_backprop=4, init_noise=0.1)
B = 4


def _batch(k, rng):
    legal = (rng.random((B, enc.N_MOVES)) < 0.02).astype("float32")
    legal[:, 0] = 1
    tokens = rng.integers(0, 13, (B, enc.N_TOKENS)).astype("int32")
    tokens[:, 64:] = 0
    x = {"tokens": tokens, "legal": legal, "k": np.full((B, 1), k, "int32")}
    y = {"policy": np.zeros(B, "int32"), "value": np.full((B, 16), 1 / 16, "float32"),
         "distill": np.zeros(B, "float32")}
    return x, y


def _compiled():
    m = build_thinker(TINY)
    m.compile(optimizer=keras.optimizers.AdamW(1e-3),
              loss={"policy": keras.losses.SparseCategoricalCrossentropy(from_logits=True),
                    "value": keras.losses.CategoricalCrossentropy(from_logits=True), "distill": mean_of_pred},
              loss_weights={"policy": 1.0, "value": 1.0, "distill": 0.5})
    return m


def test_every_weight_trains_for_short_and_long_loops():
    """k below and above the backprop window: the prelude, core and heads all get gradients
    (the warm-up loops run without gradient, the last loops with it)."""
    rng = np.random.default_rng(0)
    m = _compiled()
    before = [np.array(v) for v in m.trainable_variables]
    for k in (2, 9):
        out = m.train_on_batch(*_batch(k, rng), return_dict=True)
        assert np.isfinite(out["loss"])
    stuck = [v.path for v, b in zip(m.trainable_variables, before) if np.array_equal(np.array(v), b)]
    assert not stuck, stuck


def test_distillation_is_active_in_training_and_free_at_inference():
    rng = np.random.default_rng(1)
    m = build_thinker(TINY)
    x, _ = _batch(3, rng)
    train_out = m(x, training=True)
    assert float(np.max(np.array(train_out["distill"]))) > 0      # teacher (2k) differs from student (k)
    assert float(np.max(np.array(m(x, training=False)["distill"]))) == 0  # no teacher pass at inference


def test_loop_count_is_a_dial_and_survives_save_load(tmp_path):
    rng = np.random.default_rng(2)
    m = build_thinker(TINY)
    x, _ = _batch(1, rng)
    outs = []
    for k in (1, 2, 6):
        x["k"][:] = k
        outs.append(np.array(m(x, training=False)["policy"]))
    assert not np.allclose(outs[0], outs[2])
    legal = x["legal"] > 0
    assert np.all(outs[2][~legal] < -1e8)                          # illegal moves stay masked
    m.save(tmp_path / "t.keras")
    m2 = keras.saving.load_model(tmp_path / "t.keras")
    np.testing.assert_allclose(np.array(m2(x, training=False)["policy"])[legal], outs[2][legal], atol=1e-4)


def test_line_head_trains_and_ignores_hidden_plies():
    """pv_plies > 0 adds a (B, plies, 1880) line output; -1 targets (plies hidden for small k)
    add no loss, and every weight of the line head trains."""
    rng = np.random.default_rng(1)
    m = build_thinker({**TINY, "pv_plies": 4, "distill": False})
    m.compile(optimizer=keras.optimizers.AdamW(1e-3),
              loss={"policy": keras.losses.SparseCategoricalCrossentropy(from_logits=True),
                    "value": keras.losses.CategoricalCrossentropy(from_logits=True), "distill": mean_of_pred,
                    "pv": keras.losses.SparseCategoricalCrossentropy(from_logits=True, ignore_class=-1)},
              loss_weights={"policy": 1.0, "value": 1.0, "distill": 0.0, "pv": 0.5})
    x, y = _batch(3, rng)
    y["pv"] = np.array([[0, 5, -1, -1]] * B, "int32")
    out = m.predict_on_batch(x)
    assert out["pv"].shape == (B, 4, enc.N_MOVES)
    before = {v.path: np.array(v) for v in m.trainable_variables if "line_head" in v.path}
    assert m.train_on_batch(x, y, return_dict=True)["pv_loss"] > 0
    assert all(not np.array_equal(np.array(v), before[v.path])
               for v in m.trainable_variables if "line_head" in v.path)
    # all plies hidden -> zero line loss
    y["pv"] = np.full((B, 4), -1, "int32")
    assert m.evaluate(x, y, verbose=0, return_dict=True)["pv_loss"] == 0


def test_noise_start_is_repeatable_at_inference():
    m = build_thinker({**TINY, "init_noise": 1.0})
    x, _ = _batch(4, np.random.default_rng(2))
    a, b = m.predict_on_batch(x), m.predict_on_batch(x)
    np.testing.assert_allclose(a["policy"], b["policy"])


def test_readout_model_trains_and_matches_the_play_model(tmp_path):
    """Depth-matched variant: every weight trains from the multi-readout loss; after a
    save/load, the k-input play model built from the same layers gives each readout's answer."""
    from chessr.thinker import ReadoutAccuracy, ReadoutPolicyLoss, build_thinker_readouts, play_model
    cfg = dict(TINY, residual=True, readouts=[1, 2, 4, 6], max_backprop=2)
    m = build_thinker_readouts(cfg)
    m.compile(optimizer=keras.optimizers.AdamW(1e-3),
              loss={"policy": ReadoutPolicyLoss(), "value": keras.losses.CategoricalCrossentropy(from_logits=True)},
              metrics={"policy": [ReadoutAccuracy(3, -1, name="acc")]})
    rng = np.random.default_rng(0)
    x, _ = _batch(1, rng)
    x = {"tokens": x["tokens"], "legal": x["legal"]}
    y = {"policy": np.zeros((B, 5), "int32"), "value": np.full((B, 4, 16), 1 / 16, "float32")}
    before = [np.array(v) for v in m.trainable_variables]
    out = m.train_on_batch(x, y, return_dict=True)
    assert np.isfinite(out["loss"])
    stuck = [v.path for v, b in zip(m.trainable_variables, before) if np.array_equal(np.array(v), b)]
    assert not stuck, stuck
    assert m.get_layer("core").grad_loops() == {1, 2, 3, 4, 5, 6}
    m.save(tmp_path / "m.keras")
    m2 = keras.saving.load_model(tmp_path / "m.keras")
    ro = m2.predict_on_batch(x)
    pm = play_model(m2)
    for i, k in enumerate([1, 2, 4, 6]):
        p = pm.predict_on_batch({**x, "k": np.full((B, 1), k, "int32")})
        mask = x["legal"] > 0
        np.testing.assert_allclose(np.where(mask, p["policy"], 0), np.where(mask, ro["policy"][:, i], 0), atol=1e-4)
        np.testing.assert_allclose(p["value"], ro["value"][:, i], atol=1e-4)


def test_readout_gradient_window_skips_middle_loops():
    from chessr.thinker import RecurrentCore
    c = RecurrentCore(32, 4, 1, max_backprop=8, readouts=[1, 2, 4, 8, 16, 32])
    assert c.grad_loops() == set(range(1, 17)) | set(range(25, 33))
