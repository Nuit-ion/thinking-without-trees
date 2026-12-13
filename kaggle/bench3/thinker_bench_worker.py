"""Thinker training speed, one configuration per process (shipped in the code dataset).

Same method as bench2/bench_worker.py (the baseline's round 4): samples (positions) per second,
a warm-up fit() call that absorbs XLA compilation, then a timed call ended by a device sync.
The Thinker's step cost depends on k: k loops forward, k more for the distillation teacher,
backpropagation through the last 8. So k is fixed per configuration, or "rand" for the real
training mix (log-normal, median 8). Prints a single line: BENCH {...json...}
"""
import argparse
import glob
import json
import os
import sys
import time

ap = argparse.ArgumentParser()
ap.add_argument("--gpus", type=int, default=2)
ap.add_argument("--per-gpu-batch", type=int, default=512)
ap.add_argument("--k", default="8", help="loop count, or 'rand' for the training distribution")
ap.add_argument("--no-distill", action="store_true")
ap.add_argument("--real", action="store_true", help="real shuffled training pipeline instead of a cached batch")
ap.add_argument("--warm", type=int, default=6)
ap.add_argument("--steps", type=int, default=30)
a = ap.parse_args()

os.environ["KERAS_BACKEND"] = "jax"
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.9")

import tensorflow as tf  # noqa: E402  (tf.data input pipeline)

tf.config.set_visible_devices([], "GPU")  # JAX owns the GPUs

code_dir = os.environ.get("CHESSR_CODE_DIR") or os.path.dirname(os.path.dirname(
    glob.glob("/kaggle/input/**/chessr/encoding.py", recursive=True)[0]))
sys.path.insert(0, code_dir)
import jax  # noqa: E402
import keras  # noqa: E402

from chessr import tfrecords  # noqa: E402
from chessr.model import expected_wp_error  # noqa: E402
from chessr.thinker import THINKER_CFG, build_thinker, mean_of_pred  # noqa: E402

shards = os.environ.get("CHESSR_SHARDS") or os.path.dirname(
    glob.glob("/kaggle/input/**/train-evals_0000.tfrecord*", recursive=True)[0])
cfg = dict(THINKER_CFG, distill=not a.no_distill)   # the pilot: d256, 2 prelude + 4 core, backprop 8
gb = a.per_gpu_batch * a.gpus
name = f"thinker_g{a.gpus}_b{a.per_gpu_batch}_k{a.k}{'_nodistill' if a.no_distill else ''}{'_real' if a.real else ''}"


def with_loops(ds, k_fixed):
    """As in train_baseline.py: one k per batch (log-normal around 8, clipped 1-64) or fixed."""
    def add(x, y):
        b = tf.shape(x["tokens"])[0]
        if k_fixed is None:
            k = tf.exp(tf.math.log(8.0) + 0.6 * tf.random.normal([]))
            k = tf.clip_by_value(tf.cast(tf.round(k), tf.int32), 1, 64)
        else:
            k = tf.constant(k_fixed, tf.int32)
        return {**x, "k": tf.fill([b, 1], k)}, {**y, "distill": tf.zeros([b])}
    return ds.map(add)


keras.mixed_precision.set_global_policy("mixed_float16")
if a.gpus > 1:
    keras.distribution.set_distribution(keras.distribution.DataParallel(devices=keras.distribution.list_devices("gpu")))

model = build_thinker(cfg)
losses = {"policy": keras.losses.SparseCategoricalCrossentropy(from_logits=True),
          "value": keras.losses.CategoricalCrossentropy(from_logits=True), "distill": mean_of_pred}
model.compile(optimizer=keras.optimizers.AdamW(3e-4, weight_decay=0.01, clipnorm=1.0), loss=losses,
              loss_weights={"policy": 1.0, "value": 1.0, "distill": 0.5 if not a.no_distill else 0.0},
              metrics={"policy": [keras.metrics.SparseCategoricalAccuracy(name="acc")],
                       "value": [keras.metrics.MeanMetricWrapper(expected_wp_error, name="wp_err")]})

bins = cfg["value_bins"]
k_fixed = None if a.k == "rand" else int(a.k)
if a.real:
    ds = tfrecords.dataset(f"{shards}/train-*.tfrecord*", gb, bins, shuffle_buffer=500_000, seed=0)
else:
    ds = tfrecords.dataset(f"{shards}/valid-*.tfrecord*", gb, bins, shuffle=False, repeat=False).take(1).cache().repeat()
ds = with_loops(ds, k_fixed)


class StepCounter(keras.callbacks.Callback):
    def __init__(self):
        super().__init__()
        self.n, self.times = 0, []

    def on_train_batch_end(self, batch, logs=None):
        self.n += 1


def sync():
    for v in model.trainable_variables[:2] + model.optimizer.variables[:1]:
        keras.ops.convert_to_numpy(v.value)


t0 = time.time()
model.fit(ds, steps_per_epoch=a.warm, epochs=1, verbose=0)
sync()
compile_s = time.time() - t0
counter = StepCounter()
t0 = time.time()
hist = model.fit(ds, steps_per_epoch=a.steps, epochs=1, verbose=0, callbacks=[counter])
sync()
dt = time.time() - t0
loss = float(hist.history["loss"][-1])
iterations = int(keras.ops.convert_to_numpy(model.optimizer.iterations))
peak = [round(d.memory_stats().get("peak_bytes_in_use", 0) / 2**30, 2) for d in jax.devices()
        if d.memory_stats()]
print("BENCH " + json.dumps({
    "name": name, "gpus": a.gpus, "per_gpu_batch": a.per_gpu_batch, "global_batch": gb, "k": a.k,
    "distill": not a.no_distill, "real_pipeline": a.real, "params": model.count_params(),
    "samples_per_s": round(gb * counter.n / dt), "ms_per_step": round(1000 * dt / max(counter.n, 1), 1),
    "compile_s": round(compile_s, 1), "timed_steps": counter.n, "requested_steps": a.steps,
    "optimizer_iterations": iterations, "expected_iterations": a.warm + a.steps, "loss": round(loss, 4),
    "valid": counter.n == a.steps and iterations >= a.warm + a.steps - 3 and loss == loss,
    "peak_gib_per_gpu": peak, "jax": jax.__version__, "keras": keras.__version__}), flush=True)
