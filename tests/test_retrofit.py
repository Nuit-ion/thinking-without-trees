import keras
import numpy as np

from chessr import encoding as enc
from chessr.model import build_baseline
from chessr.retrofit import build_retrofit, load_baseline_weights
from chessr.thinker import ReadoutPolicyLoss, play_model

SIZE = dict(d_model=32, n_heads=4, d_policy=16, value_bins=16)
TINY = dict(SIZE, n_prelude=1, n_core=2, n_coda=1, readouts=[1, 2, 4], n_notes=3)
B = 4


def _x(seed=0):
    rng = np.random.default_rng(seed)
    legal = (rng.random((B, enc.N_MOVES)) < 0.02).astype("float32")
    legal[:, 0] = 1
    tokens = rng.integers(0, 13, (B, enc.N_TOKENS)).astype("int32")
    tokens[:, 64:] = 0
    return {"tokens": tokens, "legal": legal}


def _pair():
    base = build_baseline(dict(SIZE, n_layers=4))
    m = build_retrofit(TINY)
    load_baseline_weights(m, base)
    return base, m


def _train(m, steps):
    m.compile(optimizer=keras.optimizers.AdamW(1e-2),
              loss={"policy": ReadoutPolicyLoss(), "value": keras.losses.CategoricalCrossentropy(from_logits=True)})
    y = {"policy": np.zeros((B, 4), "int32"), "value": np.full((B, 3, 16), 1 / 16, "float32")}
    for _ in range(steps):
        out = m.train_on_batch(_x(), y, return_dict=True)
        assert np.isfinite(out["loss"])


def _k(m, k, x):
    return m.predict_on_batch({**x, "k": np.full((B, 1), k, "int32")})


def test_one_loop_is_exactly_the_baseline_before_training():
    base, m = _pair()
    x = _x()
    want, got = base.predict_on_batch(x), m.predict_on_batch(x)
    for name in ("policy", "value"):
        np.testing.assert_allclose(got[name][:, 0], want[name], atol=1e-4)
    assert not np.allclose(got["value"][:, 2], want["value"], atol=1e-4)      # later loops do something


def test_every_weight_trains_including_the_free_notes():
    _, m = _pair()
    before = [np.array(v) for v in m.trainable_variables]
    _train(m, 3)     # the zero-started outputs move first, what feeds them afterwards
    stuck = [v.path for v, b in zip(m.trainable_variables, before) if np.array_equal(np.array(v), b)]
    assert not stuck


def test_play_model_matches_each_readout_after_save_load_and_notes_matter(tmp_path):
    _, m = _pair()
    _train(m, 3)
    m.save(tmp_path / "m.keras")
    m = keras.saving.load_model(tmp_path / "m.keras", compile=False)
    x, play = _x(1), play_model(m)
    want = m.predict_on_batch(x)
    for r, k in enumerate(TINY["readouts"]):
        got = _k(play, k, x)
        for name in ("policy", "value"):
            np.testing.assert_allclose(got[name], want[name][:, r], atol=1e-3)
    m.get_layer("core").wipe_notes = True
    wiped = play_model(m)
    np.testing.assert_allclose(_k(wiped, 1, x)["value"], want["value"][:, 0], atol=1e-3)   # no read in loop 1
    assert np.abs(_k(wiped, 4, x)["value"] - want["value"][:, 2]).max() > 1e-4
