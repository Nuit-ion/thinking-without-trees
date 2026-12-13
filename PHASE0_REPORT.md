# Phase 0 report — Foundations (2026-12-12)

## Gate: PASSED

The harness reproduces a sensible Elo ladder for Stockfish 19 at fixed node counts.
Round robin, 5 rungs, 80 games per pairing (800 games), 500-position balanced 8-ply book,
colours reversed per opening, Threads=1, Hash=16. Elo is a maximum-likelihood fit anchored
at 1k nodes = 0, with 95% CIs from 300 bootstrap resamples.

| Engine      | Elo  | 95% CI       |
|-------------|------|--------------|
| sf19-n1k    | 0    | anchor       |
| sf19-n3k    | 430  | [359, 534]   |
| sf19-n10k   | 724  | [633, 845]   |
| sf19-n30k   | 943  | [844, 1060]  |
| sf19-n100k  | 1107 | [999, 1232]  |

* 1k → 10k nodes: **+724** [633, 845]; 10k → 100k nodes: **+383** [336, 436].
* Gains per ~3× nodes shrink steadily (+430, +293, +220, +164): diminishing returns, as expected.
* Terminations: 455 adjudicated wins, 221 mates, 124 draws (adjudication, repetition,
  insufficient material, 50-move rule, stalemate). No crashes, illegal moves or time forfeits.
* Files: `data/matches/sf_ladder/{games.pgn, ladder.json, gate0.json, command.txt}`.

## Deliverables

| Plan item | Status |
|---|---|
| Lichess eval DB | Streamed the first **20,000,000** of 394M positions (the full file is 22.5 GB compressed) into 40 re-compressed parts (1.7 GB), keeping every depth of every eval for Phase 2 mining. |
| Rated puzzles | Downloaded (6,217,718 puzzles in the Dec 2026 dump). A stratified **9,999-puzzle eval set** is frozen in `data/eval/puzzles_eval.csv`: 9 rating buckets, ≥100 plays, RD ≤ 90. |
| Encoder + move labels → TFRecords | 68-token side-to-move encoder, 1880-move vocab. **19,798,563 train / 200,485 valid** positions in GZIP TFRecords (2.1 GB). 853 unusable records dropped; 99 positions that are also puzzle-eval positions removed. |
| Eval harness | `eval_puzzles.py` (model or Stockfish), `uci_engine.py` + `run_ladder.py` (cutechess-cli 1.5.1), `check_gate0.py`. Verified end to end with a smoke model playing through cutechess. |
| Plain transformer baseline | Model and training script done. The 9.9M-parameter config (`configs/baseline_10m.json`) builds, trains and saves/loads. **The full training run has not been done yet** (see below). |

Reference points on the first 1,000 puzzles of the eval set: Stockfish 19 at 1k nodes solves
82.7%; the 176k-parameter smoke model (600 CPU steps) solves 7.3%.

## Bug found and fixed during Phase 0

Lichess PV lines sometimes write castling as king-takes-rook (`e1h1`). python-chess accepts
that as a legal move, but it mapped to the wrong vocab entry, so about 2% of policy targets
pointed at masked-out moves. This showed up as a policy loss of about 2e7 in the first smoke
run. Fixed with `board.parse_uci` (normalises to `e1g1`), an assertion that every target is
legal, and a regression test.

## Things to know

* **Sample drift.** The eval DB is not shuffled: part 0 has deeper evals (median depth 33)
  and more endgames (17.5% with ≤7 pieces) than parts 20 and 39 (median depth 24, 8–10%).
  That is fine for the baseline. For the main Phase 1 data, stream the whole file with
  `--stride 20` (~7 h at the measured ~15k lines/s).
* **Where to train.** On this machine's CPU the 9.9M baseline runs at about 9 s per step at
  batch 256, so 200k steps at batch 1024 is out of reach. TensorFlow has no GPU support on
  native Windows. Options: Kaggle/Colab as planned (README has the commands; `--resume`
  survives session limits), or the local GTX 1650 (4 GB) through Keras' PyTorch backend,
  since the model uses only `keras.ops`.
* **Ladder cost.** 800 games took 25 min at concurrency 8.

## Kaggle T4 throughput (benchmark kernel `chessr-bench`, TF 2.21 / Keras 3.13)

| Setting | ms / step | positions / s |
|---|---|---|
| Input pipeline alone (4 CPUs) | 6.6 per batch | 156,116 |
| Model, fp32 + XLA, batch 1024 | 2089 | 490 |
| Model, mixed fp16 + XLA, batch 1024 | 805 | 1,272 |
| Model, mixed fp16 + XLA, batch 2048 | 1647 | 1,244 |
| Without XLA (fp32 or fp16), batch 1024 | out of memory | — |
| Two T4s, MirroredStrategy + XLA | fails (`merge_call` inside XLA with loss scaling) | — |
| End to end, real pipeline, the training setting | 825 | 1,241 |

Rounds 2–4 (`chessr-bench2`, JAX 0.11.1, timer synced to the device, steps counted):

| Setting | positions / s | Note |
|---|---|---|
| TF, 1 T4, 1024 (round 2) | 1,572 | 68→72 padding −10%, tanh GELU −4%: dropped |
| JAX, 1 T4, 1024 | 1,452 | one fp16 loss-scale step skipped, normal |
| JAX, 2 T4, 1024 per GPU, cached batch | 3,044 | 1.05× scaling efficiency vs 1 GPU |
| JAX, 2 T4, 1024 per GPU, real pipeline | **2,869** | 2.4× the live TF run (~1,200) |
| JAX, 2048 per GPU | — | out of memory on 1 GPU (needs 14 GB); NaN / no steps on 2 |
| JAX, 1 T4, 512 (round 4) | 1,556 | 329 ms/step |
| JAX, 2 T4, 512 per GPU, cached batch | 3,253 | 1.045× scaling efficiency vs 1 GPU |
| JAX, 2 T4, 512 per GPU, real pipeline | **2,801** | 366 ms/step; the session-2 setting |

Round 2's unsynced JAX numbers were inflated (3,458 at 1024/GPU) or meaningless (2048/GPU).
1024 per GPU is the largest batch that fits a T4 for this model.

Session 1 (TF, 1 T4) stopped on its time budget after epoch 8 (step 40k, 9.5 h): val move
accuracy 47.98%, val win-probability error 0.059. Session 2 (`chessr-baseline-v0-s2`) resumes
from its output.

Resume decision: sessions 2+ run JAX on 2 T4s at 512 per GPU, keeping the global batch
(1024) and the LR schedule of session 1. It costs only 2% against 1024 per GPU (2,801 vs
2,869/s), so there is no reason to change the recipe mid-run. At 366 ms/step the ~154k
steps left after session 1 take ~15.6 h plus validation: two more sessions.

The model step itself is the limit: the pipeline is ~125× faster than needed, and doubling
the batch doubles the time. The live run (`chessr-baseline-v0`) measures 864 ms/step, so
200k steps ≈ 48 h ≈ 5 Kaggle sessions. Effective throughput is ~5 TFLOPS, well under the
T4's fp16 peak; a 256-wide model with 68-token sequences is a poor fit for it.

## Baseline v0: final result (2026-12-13)

Three Kaggle sessions, 200,000 steps (TF on 1 T4 to 40k, then JAX on 2 T4s), dataset v0
(19.8M positions, ~10 passes). Session 3 resumed from 154,942 applied updates and finished
at step 200,000 (`state.json`: finished).

| Step | Train acc | Val acc | Val loss | Val win-prob error |
|------|-----------|---------|----------|--------------------|
| 40k  | 47.1% | 47.98% | 3.818 | 0.059 |
| 80k  | 51.5% | 51.46% | 3.550 | 0.049 |
| 120k | 54.8% | 53.06% | 3.430 | 0.044 |
| 155k | 56.3% | 54.05% | 3.368 | 0.042 |
| 188k (`best.keras`) | 58.0% | **54.11%** | **3.362** | 0.041 |
| 200k (`last.keras`) | 58.5% | 53.99% | 3.370 | **0.0405** |

Held-out move accuracy stopped rising at ~155k while train accuracy climbed on to 58.5%: the
last quarter of the run mostly memorised a dataset it had seen ~10 times. The value head kept
improving. Phase 1 trains on dataset v1 (99M positions, ~2 passes at the same budget).

**Puzzles** (`eval_puzzles.py`, full 9,999-puzzle set, searchless, one forward pass per move):
**56.6%** solved. By puzzle rating: <1000 96.6%, 1000–1250 91.0%, 1250–1500 85.3%,
1500–1750 74.2%, 1750–2000 59.7%, 2000–2250 46.1%, 2250–2500 31.2%, 2500–2750 16.5%,
2750+ 9.1%. File: `data/eval/results/puzzles_baseline_v0_best.json`.

**Games** (searchless, CPU float32, 50 games against each rung, same book and rules as the
gate). The baseline lost both trial games to sf19-n1k, so the ladder was extended down:
sf19-n100 and sf19-n300 played 80 games each against each other and sf19-n1k
(`data/matches/sf_ladder_low`), fitted together with the gate games.

| Opponent  | W–D–L    | Score |
|-----------|----------|-------|
| sf19-n100 | 17–16–17 | 50.0% |
| sf19-n300 | 10–21–19 | 41.0% |
| sf19-n1k  | 1–10–39  | 12.0% |

Joint fit (150 gauntlet games + 1,040 ladder games, sf19-n1k = 0):

| Player       | Elo  | 95% CI       |
|--------------|------|--------------|
| sf19-n100    | −476 | [−552, −420] |
| **baseline_v0** | **−416** | [−504, −345] |
| sf19-n300    | −325 | [−405, −261] |
| sf19-n1k     | 0    | anchor       |
| sf19-n10k    | 724  | [624, 839]   |

The searchless baseline plays at about Stockfish 19 with 100–300 nodes per move. This is
the row every Phase 1 result is measured against. Files:
`data/matches/baseline_v0_gauntlet/{games.pgn, ladder.json}`.

Harness fixes made for this: `uci_engine.py` answers `isready` at once (cutechess dropped
the engine while TensorFlow loaded), and `run_ladder.py --anchor-pgn` fits extra PGNs
together with a match.

## Dataset v1: 100M positions (built 2026-12-12)

The baseline's training accuracy began stepping up at each new pass over v0's 19.8M
positions (memorisation; held-out accuracy kept rising). Phase 1 therefore uses ~5× more data.

| | v0 (`data/shards`) | v1 extension (`data/shards_v1`) | v1 total |
|---|---|---|---|
| Source positions | eval DB 0–20M | eval DB 20M–100M | first 100M |
| Train | 19,798,563 | 79,196,246 | **98,994,809** |
| Valid | 200,485 | 799,990 | 1,000,475 |
| Dropped / excluded | 853 / 99 | 3,476 / 288 | |
| Size | 2.1 GB | 8.3 GB | 10.4 GB |

* Use v1 with `--shards data/shards,data/shards_v1`. Validation reads only the first directory,
  so every run is scored on the same v0 held-out set as the baseline.
* The split is a hash of the FEN, and puzzle-eval positions are excluded, as in v0.
* `download_data.py evals --resume` checked that line 20,000,000 of the live file is the last
  position of v0, so v1 continues v0 with no overlap.
* On Kaggle as the private dataset `yousifion/chessr-shards-v1` (uploaded 2026-12-13; all
  160 train and 160 valid shards present). Kaggle stores the shards decompressed (`.tfrecord`,
  30.3 GB), as with v0. Attach both datasets to a session and pass both directories.

## Phase 1 code (started)

`chessr/thinker.py`: a 2-block prelude, then a 4-block shared core looped k times (it re-reads
the prelude output each loop), then the baseline's heads. k is a model input, sampled per batch
by a log-normal around 8 and clipped to 1–64. Only the last 8 loops get gradients; earlier loops
run without gradients. Self-distillation trains the output at k toward the output at 2k,
which is computed without gradients. Trained with `train_baseline.py` and `"arch": "thinker"`
(see `configs/thinker_smoke.json`). `eval_puzzles.py --k 1,2,4,…` and `run_ladder.py --k`
measure strength against k. Tests: `tests/test_thinker.py`, on TF and JAX.

Estimated cost: about 3–4× a baseline step at the same width and batch. This is not yet
measured on GPU; benchmark it before a pilot run.

## Search: PUCT over the model, used as a control

The thesis is thinking *without* a tree: strength should come from the model's learned, latent
reasoning (its loops), not from brute-force search. Tree search is therefore the control the
Thinker has to beat, not the product. The key comparison is at equal compute: k loops of the
Thinker against a tree search over the same network. One Thinker move at k = 32 costs about
2 + 4 × 32 = 130 transformer-layer passes, about the cost of an 11-node search with the
12-layer baseline. If latent loops beat explicit search at equal FLOPs, that is the paper's
central result. Headline results against Stockfish are searchless.

`chessr/search.py` is a batched PUCT search in the style of AlphaZero and Leela Chess Zero:

* The policy head supplies the move priors and the value head supplies the evaluations.
* Positions are evaluated in batches, using virtual loss.
* A node is one playout, so `--search-nodes N` corresponds to Stockfish's `nodes=N`.

Playing: `uci_engine.py --search-nodes N [--gpu]`, which also honours `go nodes N`;
`run_ladder.py --search-nodes N`. Tests are in `tests/test_search.py`: mate in one,
preferring mate to stalemate, exact node budgets, batching, and a real model.

Uses: (1) calibration: how much a small search adds to the baseline, which sets the bar for
the loops; (2) the Phase 1 control: Thinker at k loops against baseline + PUCT at equal FLOPs.

## Next steps (finish Phase 0, then Phase 1)

1. ~~Train `baseline_v0`, score puzzles, play a gauntlet.~~ Done: 54.1% val move accuracy,
   56.6% puzzles, −416 Elo (≈ sf19 at 100–300 nodes). See "Baseline v0: final result".
2. Phase 1: the recurrent Thinker. It reuses `BoardEmbedding`, `TransformerBlock`,
   `PolicyHead` and `ValueHead`, adds the looped core with prelude re-injection, random k
   and truncated backprop, plus the self-distillation loss.
