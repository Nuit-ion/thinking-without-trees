# Training sessions outside Kaggle

When the Kaggle weekly GPU quota runs out, the run continues on Google Colab, SageMaker Studio
Lab or Lightning AI with the same code and checkpoints. Sessions can hop between platforms in
any order, including back to Kaggle.

## How it fits together

* `chessr_session.ipynb`: upload it to the platform and run it. It gets Kaggle credentials,
  downloads the latest code (private dataset `yousifion/chessr-code`) and runs
  `run_session.py`.
* `run_session.py` does one session:
  1. It looks for the newest checkpoint of the run in three places: this machine's persistent
     storage; the outputs of the Kaggle session notebooks (`chessr-baseline-v0`, `-s2`, `-s3`,
     ...); and the run's private dataset `yousifion/chessr-run-baseline-v0`.
  2. It refuses to start while a Kaggle session notebook is queued or running, because two
     sessions resuming the same checkpoint would fork the run. `--ignore-running` overrides
     this.
  3. It installs what is missing (chess, Keras ≥ 3.13, TensorFlow or JAX with CUDA) and
     downloads the shards (about 2 GB) once per machine.
  4. It trains, saving a checkpoint every 1,000 steps (about 15 minutes on one T4) to
     persistent storage, and stops before the time budget runs out.
  5. It uploads the checkpoint to `yousifion/chessr-run-baseline-v0`, a private dataset
     created on first use. That is how the next session on any platform finds it.
     `--no-upload` skips this step.
* On Kaggle, `kaggle/train_kernel.py` resumes from whichever attached input is newest. To go
  back to Kaggle after an outside session, attach `chessr-run-baseline-v0` as an input.

Backend: on 2+ GPUs it uses JAX data-parallel; on one GPU it uses TensorFlow (XLA, mixed
precision). Checkpoints move between the two freely. The global batch stays at 1024
whatever the hardware, so the learning-rate schedule is unchanged.

## Platforms

| | Colab (free) | Studio Lab | Lightning AI |
|---|---|---|---|
| GPU | usually 1 × T4 | 1 × T4 | depends on plan/credits (T4, L4, A10G, ...) |
| Checkpoints kept in | Google Drive `MyDrive/chessr` | `~/chessr` | `/teamspace/studios/this_studio/chessr` |
| Shards kept | no (re-downloaded each session) | yes | yes |
| Default budget (`HOURS`) | 11 h | 3.5 h | 11 h |
| Credentials | secret `KAGGLE_API_TOKEN` | `~/.kaggle/kaggle.json` or prompt | `~/.kaggle/kaggle.json` or prompt |

Check each platform's current GPU session limit and set `HOURS` a little below it. Free tiers
change their limits, and Colab can disconnect early. A disconnect loses at most the current
1,000 steps; the next session resumes from the last checkpoint. After a disconnect on Colab,
that checkpoint is on Drive but not yet on Kaggle. Run the next session on Colab again, or
upload `MyDrive/chessr/data/runs/baseline_v0` to the run dataset first.

Budget on one T4: about 0.85 s per step of 1024 positions, so 1,000 steps ≈ 14 minutes and
60,000 steps ≈ 14 hours.

## Steps

1. Wait until no Kaggle session notebook is running (`kaggle kernels status ...`), or the
   runner stops with a message.
2. Open `chessr_session.ipynb` on the platform with a GPU runtime and set up credentials (see
   the table).
3. Optional: set `EXTRA_ARGS = ["--dry-run"]` first; it lists every checkpoint it found
   and what it would do.
4. Run both cells. Expect, in order:
   * `checkpoint: step ...` lines;
   * `plan: download kernel ... and resume at step ...`;
   * from the trainer, `resumed: optimizer LossScaleOptimizer, N applied updates`, where N
     is close to the step;
   * one line per 1,000 steps.
5. At the end: `upload to yousifion/chessr-run-baseline-v0 at step ...`.

Locally: `python cloud/run_session.py --platform local --hours 2 --work D:/chessr_cloud`.
