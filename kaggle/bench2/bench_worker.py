"""One benchmark configuration per process (backends and GPU sets cannot be switched in-process).

Throughput is reported as samples (positions) per second. Steps run in two fit() calls: a
warm-up call that absorbs XLA compilation (reported separately as compile_s), then the timed
call. Prints a single line: BENCH {...json...}
"""
import argparse
import glob
import json
import os
import sys
import time

ap = argparse.ArgumentParser()
ap.add_argument("--backend", choices=["tensorflow", "jax"], required=True)
ap.add_argument("--gpus", type=int, default=1)
ap.add_argument("--per-gpu-batch", type=int, default=1024)
ap.add_argument("--pad", action="store_true", help="pad 68 tokens to 72")
ap.add_argument("--tanh", action="store_true", help="tanh-approximate GELU")
ap.add_argument("--real", action="store_true", help="real shuffled training pipeline instead of a cached batch")
ap.add_argument("--warm", type=int, default=10)
ap.add_argument("--steps", type=int, default=60)
a = ap.parse_args()

os.environ["KERAS_BACKEND"] = a.backend
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.9")

import tensorflow as tf  # noqa: E402  (tf.data input pipeline for both backends)

if a.backend == "jax":
    tf.config.set_visible_devices([], "GPU")  # keep TF off the GPUs; JAX owns them

code_dir = os.path.dirname(os.path.dirname(glob.glob("/kaggle/input/**/chessr/encoding.py", recursive=True)[0]))
sys.path.insert(0, code_dir)
import keras  # noqa: E402

from chessr import tfrecords  # noqa: E402
from chessr.model import build_baseline, expected_wp_error  # noqa: E402

shards = os.path.dirname(glob.glob("/kaggle/input/**/train-evals_0000.tfrecord*", recursive=True)[0])
cfg = dict(json.load(open(f"{code_dir}/configs/baseline_10m.json"))["model"])
cfg["pad_tokens"] = 4 if a.pad else 0
cfg["gelu_approximate"] = a.tanh
gb = a.per_gpu_batch * a.gpus
name = f"{a.backend}_g{a.gpus}_b{a.per_gpu_batch}{'_pad72' if a.pad else ''}{'_tanh' if a.tanh else ''}{'_real' if a.real else ''}"

keras.mixed_precision.set_global_policy("mixed_float16")
if a.backend == "jax" and a.gpus > 1:
    keras.distribution.set_distribution(keras.distribution.DataParallel(devices=keras.distribution.list_devices("gpu")))

model = build_baseline(cfg)
model.compile(optimizer=keras.optimizers.AdamW(3e-4, weight_decay=0.01, clipnorm=1.0),
              loss={"policy": keras.losses.SparseCategoricalCrossentropy(from_logits=True),
                    "value": keras.losses.CategoricalCrossentropy(from_logits=True)},
              metrics={"policy": [keras.metrics.SparseCategoricalAccuracy(name="acc")],
                       "value": [keras.metrics.MeanMetricWrapper(expected_wp_error, name="wp_err")]})

bins = cfg["value_bins"]
if a.real:
    ds = tfrecords.dataset(f"{shards}/train-*.tfrecord*", gb, bins, shuffle_buffer=500_000, seed=0)
else:
    ds = tfrecords.dataset(f"{shards}/valid-*.tfrecord*", gb, bins, shuffle=False, repeat=False).take(1).cache().repeat()

class StepCounter(keras.callbacks.Callback):
    def __init__(self):
        super().__init__()
        self.n = 0

    def on_train_batch_end(self, batch, logs=None):
        self.n += 1


def sync():
    """Block until the device has finished all queued work (JAX dispatches asynchronously)."""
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

if a.backend == "jax":
    import jax
    devices = [str(d) for d in jax.devices()]
else:
    devices = [d.name for d in tf.config.list_logical_devices("GPU")]
print("BENCH " + json.dumps({
    "name": name, "backend": a.backend, "gpus": a.gpus, "per_gpu_batch": a.per_gpu_batch, "global_batch": gb,
    "pad72": a.pad, "tanh_gelu": a.tanh, "real_pipeline": a.real,
    "samples_per_s": round(gb * counter.n / dt), "ms_per_step": round(1000 * dt / max(counter.n, 1), 1),
    "compile_s": round(compile_s, 1), "timed_steps": counter.n, "requested_steps": a.steps,
    "optimizer_iterations": iterations, "expected_iterations": a.warm + a.steps, "loss": round(loss, 4),
    # fp16 loss scaling legitimately skips a few overflowing steps early on
    "valid": counter.n == a.steps and iterations >= a.warm + a.steps - 3 and loss == loss, "devices": devices,
    "keras": keras.__version__}), flush=True)
