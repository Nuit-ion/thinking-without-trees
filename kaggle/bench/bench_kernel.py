"""Kaggle throughput benchmark for the baseline: where does the 864 ms/step go?

Measures, each in isolation:
  * the input pipeline alone (real shards, real shuffle buffer, Kaggle's CPUs)
  * the model step on one cached batch: fp32 vs mixed_float16, XLA on vs off, batch 1024 vs 2048
  * two T4s with MirroredStrategy (XLA forced on, since Keras' "auto" turns it off under tf.distribute)
  * the end-to-end step with the best single-GPU setting on the real pipeline
Every result is printed as a line starting with BENCH (JSON), so it can be read from the log.
"""
import gc
import glob
import json
import os
import subprocess
import sys
import time

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
code_dir = os.path.dirname(os.path.dirname(glob.glob("/kaggle/input/**/chessr/encoding.py", recursive=True)[0]))
sys.path.insert(0, code_dir)
try:
    import chess  # noqa: F401
except ImportError:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "chess"], check=True)

import keras  # noqa: E402
import tensorflow as tf  # noqa: E402

from chessr import tfrecords  # noqa: E402
from chessr.model import build_baseline, expected_wp_error  # noqa: E402

shards = os.path.dirname(glob.glob("/kaggle/input/**/train-evals_0000.tfrecord*", recursive=True)[0])
TRAIN, VALID = f"{shards}/train-*.tfrecord*", f"{shards}/valid-*.tfrecord*"
CFG = json.load(open(f"{code_dir}/configs/baseline_10m.json"))["model"]
BINS = CFG["value_bins"]
GPUS = tf.config.list_physical_devices("GPU")


def report(name, **kw):
    print("BENCH " + json.dumps({"name": name, **kw}), flush=True)


report("env", tf=tf.__version__, keras=keras.__version__, gpus=len(GPUS), cpus=os.cpu_count(),
       python=sys.version.split()[0])


def compiled_model(jit):
    m = build_baseline(CFG)
    m.compile(optimizer=keras.optimizers.AdamW(3e-4, weight_decay=0.01, clipnorm=1.0),
              loss={"policy": keras.losses.SparseCategoricalCrossentropy(from_logits=True),
                    "value": keras.losses.CategoricalCrossentropy(from_logits=True)},
              metrics={"policy": [keras.metrics.SparseCategoricalAccuracy(name="acc")],
                       "value": [keras.metrics.MeanMetricWrapper(expected_wp_error, name="wp_err")]},
              jit_compile=jit)
    return m


def time_fit(model, ds, steps=40, warm=10):
    t0 = time.time()
    model.fit(ds, steps_per_epoch=warm, epochs=1, verbose=0)
    warm_s = time.time() - t0
    t0 = time.time()
    model.fit(ds, steps_per_epoch=steps, epochs=1, verbose=0)
    return (time.time() - t0) / steps, warm_s


def cached_batch(batch):
    return tfrecords.dataset(VALID, batch, BINS, shuffle=False, repeat=False).take(1).cache().repeat()


def reset(policy):
    keras.backend.clear_session()
    gc.collect()
    keras.mixed_precision.set_global_policy(policy)


# 1. input pipeline alone (same settings as training)
try:
    ds = tfrecords.dataset(TRAIN, 1024, BINS, shuffle_buffer=500_000, seed=0)
    it = iter(ds)
    t0 = time.time()
    next(it)
    fill = time.time() - t0
    t0 = time.time()
    n = 100
    for _ in range(n):
        next(it)
    dt = (time.time() - t0) / n
    report("pipeline_only", ms_per_batch=round(dt * 1000, 1), examples_per_s=round(1024 / dt),
           first_batch_s=round(fill, 1))
    del it, ds
except Exception as e:  # keep going: every measurement is independent
    report("pipeline_only", error=repr(e))

# 2. model step on a cached batch, single GPU
for policy, jit, batch in [("float32", True, 1024), ("float32", False, 1024),
                           ("mixed_float16", True, 1024), ("mixed_float16", False, 1024),
                           ("mixed_float16", True, 2048)]:
    name = f"model_{policy}_xla{int(jit)}_b{batch}"
    try:
        reset(policy)
        with tf.device("/GPU:0"):
            m = compiled_model(jit)
            step, warm = time_fit(m, cached_batch(batch))
        report(name, ms_per_step=round(step * 1000, 1), examples_per_s=round(batch / step),
               jit_resolved=bool(m.jit_compile), compile_s=round(warm, 1))
        del m
    except Exception as e:
        report(name, error=repr(e)[:500])

# 3. both T4s, data parallel
if len(GPUS) > 1:
    for jit, gbatch in [(True, 2048), (False, 2048), (True, 1024)]:
        name = f"mirrored{len(GPUS)}_mixed_xla{int(jit)}_gb{gbatch}"
        try:
            reset("mixed_float16")
            strategy = tf.distribute.MirroredStrategy()
            with strategy.scope():
                m = compiled_model(jit)
            step, warm = time_fit(m, cached_batch(gbatch))
            report(name, ms_per_step=round(step * 1000, 1), examples_per_s=round(gbatch / step),
                   jit_resolved=bool(m.jit_compile), compile_s=round(warm, 1))
            del m, strategy
        except Exception as e:
            report(name, error=repr(e)[:500])

# 4. end to end on the real pipeline, best single-GPU setting
try:
    reset("mixed_float16")
    m = compiled_model("auto")
    step, warm = time_fit(m, tfrecords.dataset(TRAIN, 1024, BINS, shuffle_buffer=500_000, seed=0), steps=60)
    report("end_to_end_mixed_auto_b1024", ms_per_step=round(step * 1000, 1),
           examples_per_s=round(1024 / step), jit_resolved=bool(m.jit_compile))
except Exception as e:
    report("end_to_end_mixed_auto_b1024", error=repr(e)[:500])

report("done")
