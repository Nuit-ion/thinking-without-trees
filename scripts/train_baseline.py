"""Train the plain (non-looped) transformer baseline, or (config "arch": "thinker") the
Phase 1 recurrent-depth Thinker with random loop counts and self-distillation.

Usage (local smoke test):
    python scripts/train_baseline.py --config configs/smoke.json --run smoke
Kaggle / Colab (GPU):
    python scripts/train_baseline.py --config configs/baseline_10m.json --run baseline_v0 --mixed
Depth-matched Thinker (model config "readouts", train config "readout_targets", depth-labelled
shards): one pass runs max(readouts) loops and grades each readout against its own target;
"val_policy_acc" is then the last readout's accuracy against the database's best move.
Scratchpad Thinker (probe 4, model config "pad_plies"): the same readout pass, plus the line the
model writes into its scratchpad as a "pv" output, graded against Stockfish's line (pv_weight).
Loops added to the trained baseline (config "arch": "retrofit", train config "init_from": the
baseline's checkpoint, relative to the runs directory): chessr/retrofit.py, one graded readout
per entry of "readouts". With model config "max_loops" (probe 7): one loop count per batch, graded
after the last loop only (with_loop_curriculum).
With model config "board_track" (probe 5) the imagined board after each written move is graded
too ("board" output, weight board_weight).
Several GPUs: run with KERAS_BACKEND=jax; the global batch_size from the config is split evenly
across all visible accelerators (keras.distribution.DataParallel). Checkpoints are backend-neutral
.keras files, so a run started on TensorFlow can be resumed on JAX and vice versa.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import sys
import time
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import tensorflow as tf  # noqa: E402  (tf.data input pipeline, for every backend)

if os.environ.get("KERAS_BACKEND") == "jax":
    tf.config.set_visible_devices([], "GPU")  # JAX owns the GPUs; TF only feeds data

import keras  # noqa: E402

from chessr import paths, tfrecords  # noqa: E402
from chessr.model import DEFAULT_CFG, build_baseline, expected_wp_error  # noqa: E402
from chessr.retrofit import RETROFIT_CFG, build_retrofit, load_baseline_weights  # noqa: E402
from chessr.thinker import (THINKER_CFG, ReadoutAccuracy, ReadoutPolicyLoss, build_thinker,  # noqa: E402
                            build_thinker_readouts, mean_of_pred)
from chessr.scratchpad import (SCRATCH_CFG, BoardMetric, PlyAccuracy, board_loops,  # noqa: E402
                               build_scratch_thinker)


def with_loops(ds, k_fixed=None, median=8.0, sigma=0.6, k_min=1, k_max=64, loops_per_ply=None):
    """Add the Thinker's loop count: one k per batch, log-normal around `median`
    (mostly 4-16 with a tail to k_max), or fixed (validation). Also a dummy distill target.
    With loops_per_ply, the line-of-play target keeps only its first ceil(k / loops_per_ply)
    plies (the rest become -1, ignored by the loss): more loops, further ahead."""
    import tensorflow as tf

    def add(x, y):
        b = tf.shape(x["tokens"])[0]
        if k_fixed is None:
            k = tf.exp(tf.math.log(float(median)) + sigma * tf.random.normal([]))
            k = tf.clip_by_value(tf.cast(tf.round(k), tf.int32), k_min, k_max)
        else:
            k = tf.constant(k_fixed, tf.int32)
        y = {**y, "distill": tf.zeros([b])}
        if loops_per_ply and "pv" in y:
            depth = (k + loops_per_ply - 1) // loops_per_ply
            keep = tf.range(tf.shape(y["pv"])[1]) < depth
            y["pv"] = tf.where(keep[None, :], y["pv"], -1)
        return {**x, "k": tf.fill([b, 1], k)}, y
    return ds.map(add)


def loop_range(step, total, k_start=2, k_final=12, ramp=0.4):
    """Loop counts drawn at a step: hi grows from k_start to k_final over the first `ramp` of the
    run, lo is half of it, and never below 2 unless k_final is 1 (the no-loop control)."""
    f = tf.minimum(tf.cast(step, tf.float32) / (ramp * float(total)), 1.0)
    hi = tf.cast(tf.round(k_start + (k_final - k_start) * f), tf.int32)
    return tf.minimum(tf.maximum((hi + 1) // 2, 2), hi), hi


def with_loop_curriculum(ds, first_step, total, seed=0, **kw):
    """Add the loop count k, one per batch, uniform in loop_range. The model is graded after loop
    k only, so early loops are free to prepare instead of having to answer."""
    def add(step, xy):
        x, y = xy
        lo, hi = loop_range(step + first_step, total, **kw)
        k = tf.random.stateless_uniform([], [seed, tf.cast(step, tf.int32) + first_step], lo, hi + 1, tf.int32)
        return {**x, "k": tf.fill([tf.shape(x["tokens"])[0], 1], k)}, y
    return ds.enumerate().map(add)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--run", required=True, help="run name; outputs go to data/runs/<run>")
    ap.add_argument("--shards", default=str(paths.SHARDS),
                    help="shard directory, or several separated by commas (e.g. v1 = data/shards,data/shards_v1)")
    ap.add_argument("--mixed", action="store_true", help="mixed_float16 (GPU) ")
    ap.add_argument("--resume", action="store_true", help="continue from data/runs/<run>/last.keras")
    ap.add_argument("--resume-from", help="copy a previous session's run dir (e.g. a Kaggle input) first, then resume")
    ap.add_argument("--max-hours", type=float, default=None,
                    help="stop cleanly (after a checkpoint) before this wall-clock budget runs out")
    ap.add_argument("--epoch-steps", type=int, default=None,
                    help="steps per epoch, i.e. between checkpoints and validation (default: the config's "
                         "eval_every). Shorter epochs lose less work when a session is cut off. Changing it "
                         "between sessions is fine: resuming uses the checkpoint's step, not its epoch.")
    a = ap.parse_args()
    t_start = time.time()

    cfg = json.loads(Path(a.config).read_text())
    retrofit = cfg.get("arch") == "retrofit"
    thinker = retrofit or cfg.get("arch", "baseline") == "thinker"
    scratch = thinker and bool(cfg.get("model", {}).get("pad_plies"))   # probe 4: line scratchpad
    base_cfg = RETROFIT_CFG if retrofit else SCRATCH_CFG if scratch else THINKER_CFG if thinker else DEFAULT_CFG
    model_cfg = {**base_cfg, **cfg.get("model", {})}
    tr = cfg["train"]
    run_dir = paths.RUNS / a.run
    run_dir.mkdir(parents=True, exist_ok=True)
    if a.resume_from:
        for name in ("last.keras", "best.keras", "state.json", "log.csv"):
            src = Path(a.resume_from) / name
            if src.exists():
                shutil.copy(src, run_dir / name)
        a.resume = True
    (run_dir / "config.json").write_text(json.dumps(
        {"arch": cfg.get("arch", "baseline"), "model": model_cfg, "train": tr}, indent=2))

    # a resumed run must not replay the data order from step 0: offset the seeds by the step
    resume_step = 0
    if a.resume and (run_dir / "state.json").exists() and (run_dir / "last.keras").exists():
        st = json.loads((run_dir / "state.json").read_text())
        resume_step = int(st.get("step", st["epoch"] * tr["eval_every"]))
    data_seed = tr.get("seed", 0) + resume_step
    keras.utils.set_random_seed(data_seed)
    if a.mixed:
        keras.mixed_precision.set_global_policy("mixed_float16")
    backend = keras.backend.backend()
    devices = keras.distribution.list_devices() if backend == "jax" else []
    if backend == "jax" and len(devices) > 1:
        if tr["batch_size"] % len(devices):
            sys.exit(f"batch_size {tr['batch_size']} not divisible by {len(devices)} devices")
        keras.distribution.set_distribution(keras.distribution.DataParallel(devices=devices))
    print(f"backend: {backend}  devices: {devices or 'default'}  global batch: {tr['batch_size']}", flush=True)

    bins = model_cfg["value_bins"]
    with_pv = bool(thinker and (model_cfg.get("pv_plies") or scratch))
    soft_tau = tr.get("soft_policy_tau")   # None: one-hot best move; else multi-PV soft targets
    readouts = model_cfg.get("readouts") if thinker and not model_cfg.get("max_loops") else None
    targets = tr.get("readout_targets") if readouts else None
    if readouts and len(targets or []) != len(readouts):
        sys.exit(f"readout_targets needs one target per readout {readouts}")
    shard_dirs = [d for d in a.shards.split(",") if d]
    train_ds = tfrecords.dataset([f"{d}/train-*.tfrecord*" for d in shard_dirs], tr["batch_size"], bins,
                                 shuffle_buffer=tr.get("shuffle_buffer", 200_000), seed=data_seed,
                                 with_pv=with_pv, soft_tau=soft_tau, readouts=targets)
    # validation always uses the first directory, so runs on bigger data stay comparable
    valid_ds = (tfrecords.dataset(f"{shard_dirs[0]}/valid-*.tfrecord*", tr["batch_size"], bins,
                                  shuffle=False, repeat=False, with_pv=with_pv, soft_tau=soft_tau,
                                  readouts=targets)
                .take(tr.get("valid_batches", 50)).cache())
    if scratch:   # the shards keep PV_PLIES plies of the line; the scratchpad may use fewer
        n_pad = model_cfg["pad_plies"]
        if n_pad > tfrecords.PV_PLIES:
            sys.exit(f"pad_plies {n_pad} > the {tfrecords.PV_PLIES} plies the shards keep")
        cut = lambda x, y: (x, {**y, "pv": y["pv"][:, :n_pad]})  # noqa: E731
        train_ds, valid_ds = train_ds.map(cut), valid_ds.map(cut)
        if model_cfg.get("board_track"):   # the board targets are made inside the model: dummies here
            n_boards = len(board_loops(readouts[-1], model_cfg["loops_per_ply"], n_pad))

            def dummies(x, y):
                b = tf.shape(x["tokens"])[0]
                return x, {**y, "board": tf.zeros([b]), "board_acc": tf.zeros([b, n_boards])}
            train_ds, valid_ds = train_ds.map(dummies), valid_ds.map(dummies)
    loop_k = retrofit and bool(model_cfg.get("max_loops"))   # probe 7: graded on the last loop only
    if loop_k:
        loops = tr["loops"]
        if loops["k_final"] > model_cfg["max_loops"]:
            sys.exit("loops.k_final is more than the model's max_loops")
        train_ds = with_loop_curriculum(train_ds, resume_step, tr["steps"], tr.get("seed", 0),
                                        k_start=loops.get("k_start", 2), k_final=loops["k_final"],
                                        ramp=loops.get("ramp", 0.4))
        fixed = loops.get("valid_k", loops["k_final"])
        valid_ds = valid_ds.map(lambda x, y: ({**x, "k": tf.fill([tf.shape(x["tokens"])[0], 1], fixed)}, y))
    elif thinker and not readouts:
        loops = tr.get("loops", {})
        lpp = tr.get("pv_loops_per_ply", 2) if with_pv else None
        train_ds = with_loops(train_ds, None, loops.get("median", 8), loops.get("sigma", 0.6),
                              loops.get("min", 1), loops.get("max", 64), loops_per_ply=lpp)
        valid_ds = with_loops(valid_ds, loops.get("valid_k", 8), loops_per_ply=lpp)

    total, every = tr["steps"], a.epoch_steps or tr["eval_every"]
    if total % every:
        sys.exit(f"total steps {total} is not a multiple of {every} steps per epoch")
    sched = keras.optimizers.schedules.CosineDecay(
        initial_learning_rate=0.0, decay_steps=total - tr["warmup_steps"], alpha=0.05,
        warmup_target=tr["lr"], warmup_steps=tr["warmup_steps"])
    opt = keras.optimizers.AdamW(sched, weight_decay=tr.get("weight_decay", 0.01), beta_2=0.98,
                                 clipnorm=tr.get("clipnorm", 1.0))
    opt.exclude_from_weight_decay(var_names=["bias", "gamma", "beta", "embeddings", "step_size"])

    ckpt = run_dir / "last.keras"
    if a.resume and ckpt.exists():
        model = keras.saving.load_model(ckpt)
        state = json.loads((run_dir / "state.json").read_text())
        step = int(state.get("step", state["epoch"] * tr["eval_every"]))
        if step % every:
            sys.exit(f"checkpoint is at step {step}, not a multiple of {every} steps per epoch; "
                     f"pick --epoch-steps that divides it")
        initial_epoch = step // every
        inner = getattr(model.optimizer, "inner_optimizer", model.optimizer)
        restored = int(keras.ops.convert_to_numpy(inner.iterations))
        print(f"resumed: optimizer {type(model.optimizer).__name__}, {restored:,} applied updates "
              f"(checkpoint at step {step:,})", flush=True)
        if step > 0 and restored == 0:
            # e.g. a mixed-precision checkpoint loaded without --mixed: the LR schedule would restart
            sys.exit("optimizer state was not restored; pass the same --mixed setting as the run that saved it")
    elif readouts:
        model = (build_retrofit(model_cfg) if retrofit else build_scratch_thinker(model_cfg) if scratch
                 else build_thinker_readouts(model_cfg))
        if retrofit and tr.get("init_from"):
            src = paths.RUNS / tr["init_from"]
            load_baseline_weights(model, keras.saving.load_model(src, compile=False))
            print(f"weights loaded from {src}", flush=True)
        last = len(readouts) - 1
        # per readout: accuracy against its own target, and against the database's best move;
        # "acc" (-> val_policy_acc, for best.keras) is the last readout against the database
        metrics = [ReadoutAccuracy(last, -1, name="acc")]
        for i, r in enumerate(readouts):
            metrics += [ReadoutAccuracy(i, i, name=f"k{r}_own"), ReadoutAccuracy(i, -1, name=f"k{r}_db")]
        losses = {"policy": ReadoutPolicyLoss(), "value": keras.losses.CategoricalCrossentropy(from_logits=True)}
        weights = {"policy": 1.0, "value": tr.get("value_weight", 1.0)}
        all_metrics = {"policy": metrics}
        if scratch:   # the written line, graded against Stockfish's (pv_weight 0: the control)
            losses["pv"] = keras.losses.SparseCategoricalCrossentropy(from_logits=True, ignore_class=-1)
            weights["pv"] = tr.get("pv_weight", 1.0)
            all_metrics["pv"] = [PlyAccuracy(p, name=f"ply{p}") for p in range(model_cfg["pad_plies"])]
        if scratch and model_cfg.get("board_track"):
            losses["board"], weights["board"] = mean_of_pred, tr.get("board_weight", 1.0)
            n_boards = len(model.get_layer("core").board_loops())
            all_metrics["board_acc"] = [BoardMetric(j, kind, name=f"{kind}{j}")
                                        for j in range(n_boards) for kind in ("exact", "graded")]
        model.compile(optimizer=opt, loss=losses, loss_weights=weights, metrics=all_metrics)
        initial_epoch = 0
    else:
        model = (build_retrofit(model_cfg) if loop_k else build_thinker(model_cfg) if thinker
                 else build_baseline(model_cfg))
        if loop_k and tr.get("init_from"):
            src = paths.RUNS / tr["init_from"]
            load_baseline_weights(model, keras.saving.load_model(src, compile=False))
            print(f"weights loaded from {src}", flush=True)
        policy_loss = (keras.losses.CategoricalCrossentropy(from_logits=True) if soft_tau
                       else keras.losses.SparseCategoricalCrossentropy(from_logits=True))
        losses = {"policy": policy_loss,
                  "value": keras.losses.CategoricalCrossentropy(from_logits=True)}
        weights = {"policy": 1.0, "value": tr.get("value_weight", 1.0)}
        if thinker and not loop_k:
            losses["distill"], weights["distill"] = mean_of_pred, tr.get("distill_weight", 0.5)
        if with_pv:
            losses["pv"] = keras.losses.SparseCategoricalCrossentropy(from_logits=True, ignore_class=-1)
            weights["pv"] = tr.get("pv_weight", 0.5)
        model.compile(
            optimizer=opt,
            loss=losses,
            loss_weights=weights,
            metrics={"policy": [keras.metrics.CategoricalAccuracy(name="acc") if soft_tau
                                else keras.metrics.SparseCategoricalAccuracy(name="acc")],
                     "value": [keras.metrics.MeanMetricWrapper(expected_wp_error, name="wp_err")]},
        )
        initial_epoch = 0
    print(f"params: {model.count_params():,}  starting at step {initial_epoch * every:,} of {total:,}")

    best_so_far = None
    if a.resume and (run_dir / "log.csv").exists():
        accs = [float(r["val_policy_acc"]) for r in csv.DictReader(open(run_dir / "log.csv")) if r.get("val_policy_acc")]
        best_so_far = max(accs) if accs else None

    class State(keras.callbacks.Callback):
        """Records progress after every checkpoint; stops before the time budget runs out."""

        def __init__(self):
            super().__init__()
            self.t_epoch = time.time()
            self.longest = 0.0

        def on_epoch_end(self, epoch, logs=None):
            now = time.time()
            self.longest = max(self.longest, now - self.t_epoch)
            self.t_epoch = now
            done = epoch + 1 >= total // every
            if a.max_hours and not done and (now - t_start) + 1.3 * self.longest > a.max_hours * 3600:
                print(f"time budget: stopping after epoch {epoch + 1}; resume with --resume / --resume-from")
                self.model.stop_training = True
            (run_dir / "state.json").write_text(json.dumps(
                {"epoch": epoch + 1, "epoch_steps": every, "step": (epoch + 1) * every, "total_steps": total,
                 "finished": done, "time": now}))

    model.fit(
        train_ds,
        steps_per_epoch=every,
        epochs=total // every,
        initial_epoch=initial_epoch,
        validation_data=valid_ds,
        callbacks=[
            keras.callbacks.ModelCheckpoint(str(ckpt)),
            keras.callbacks.ModelCheckpoint(str(run_dir / "best.keras"), monitor="val_policy_acc",
                                            mode="max", save_best_only=True,
                                            initial_value_threshold=best_so_far),
            keras.callbacks.CSVLogger(str(run_dir / "log.csv"), append=a.resume),
            State(),
        ],
        verbose=tr.get("verbose", 2),
    )
    print(f"done -> {run_dir}")


if __name__ == "__main__":
    main()
