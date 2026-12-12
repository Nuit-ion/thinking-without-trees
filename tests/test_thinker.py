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
