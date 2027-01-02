# Thinking Without Trees — Phase 0: Foundations

Code for Phase 0 of the "Beyond Stockfish" research plan: data pipeline, evaluation harness,
and the plain (non-looped) transformer baseline that the Phase 1 recurrent Thinker will be
compared against.

## Layout

```
chessr/                 library
  encoding.py           board -> 68 tokens (side-to-move frame), 1880-move vocabulary
  labels.py             Lichess eval record -> targets (best move, win prob, multi-PV, per-depth evals)
  tfrecords.py          TFRecord writer + tf.data pipeline (HL-Gauss value targets, legal-move masks)
  model.py              Keras 3 baseline: embedding, pre-LN blocks, attention policy head, binned value head
  inference.py          run a saved model on python-chess boards
  elo.py                maximum-likelihood Elo + bootstrap CIs
  paths.py              data locations (override root with CHESSR_DATA)
scripts/
  download_data.py      puzzles (whole) and eval DB (streamed subset, re-split into parts)
  make_puzzle_set.py    freeze the 10k stratified puzzle eval set + training exclusion list
  build_shards.py       raw parts -> GZIP TFRecord shards (train / 1% valid by position hash)
  train_baseline.py     train the baseline (configs/*.json)
  eval_puzzles.py       puzzle accuracy for a model or for Stockfish at N nodes
  make_book.py          reproducible balanced 8-ply opening book (EPD)
  uci_engine.py         UCI wrapper so cutechess-cli can play a model
  run_ladder.py         cutechess-cli round robin / gauntlet + Elo fit
  arena.py              thousands of GPU-batched games against Stockfish, paired comparisons
  arena_gains.py        did one version gain more from training than another? paired by opening
  make_tactic_starts.py tactical start positions for learning from wins (test puzzles excluded)
  eval_lookahead.py     how much the model would gain from perfect imagination (docs/IMAGINATION.md)
  export_web.py         put a model on the browser chess page (scripts/play_web/)
  make_big_book.py      tens of thousands of different balanced openings for arena.py
  make_rl_starts.py     start positions for learning from wins, none from the evaluation openings
  train_rl.py           learning from wins: play, learn from the results, repeat
  check_gate0.py        the Phase 0 gate
  review_numbers.py     how well our judges tell the moves of one position apart (docs/REVIEW.md)
  check_search.py       tree search with our own network, as a measuring stick only (docs/REVIEW.md)
  standing.py           where a player stands on our ladder, from its games against several levels of Stockfish
  school.py             steps 8 and 9: the network, then one twice as wide, learns from about a billion boards (docs/IMAGINATION.md; on Kaggle: kaggle/push_school.py)
  exam.py               what does a network see at one look? For ours and for any program that speaks UCI (docs/IMAGINATION.md, "Who sees better?")
  leela.py              the same exam for the public networks of the Leela project, on a machine of Kaggle's
  deepmind.py           the same exam for DeepMind's networks, without their program
  how_fast.py           how fast does the player think on the graphics cards, and the same moves with either way of keeping its books?
  run_tests.py          the tests on another machine, where there is room for the networks
configs/                smoke.json (CPU test), baseline_10m.json (the real baseline)
tests/                  pytest suite (encoding, labels, model save/load, Elo)
data -> D:\chess_research_data   (junction; not in git)
```

## Design decisions

* **Side-to-move frame.** The board is mirrored when Black is to move, so the model always
  plays "up the board"; moves are mirrored the same way. Halves what the model has to learn.
* **Tokens.** 64 square tokens (13 values) + castling (16) + en-passant file (9, only when an
  ep capture is legal) + halfmove clock (0..100) + side to move. No hand-made features.
* **Moves.** 1880-entry vocabulary (1792 queen/knight-shaped from→to + 88 promotions).
  Castling is king-two-squares; Lichess' `e1h1` notation is normalised.
* **Policy head.** logit(from, to) = ⟨q_from, k_to⟩ plus a per-destination promotion offset,
  gathered into the vocab and masked to legal moves. Reusable by the Thinker's coda.
* **Value head.** 64-bin HL-Gauss classification over side-to-move win probability
  (Lichess' cp→win% curve; mate = 0/1), as in ChessBench.
* **Keras 3, `keras.ops` only.** Same model code on TensorFlow (Kaggle/Colab GPU), JAX (TPU
  Research Cloud) or PyTorch.
* **Data kept for later phases.** Each shard record stores every eval depth with its
  best-line win prob (Phase 2 depth-disagreement mining) and up to 5 multi-PV moves with
  values (action-value targets). Raw streamed parts are kept as `jsonl.zst`.
* **No eval leakage.** The 26,867 solver positions of the frozen puzzle set are removed
  from training shards; the valid split is chosen by a hash of the position.

## Runbook

```powershell
python -m venv .venv; .venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m pytest -q tests
.venv\Scripts\python scripts\download_data.py puzzles
.venv\Scripts\python scripts\download_data.py evals --limit 20000000
.venv\Scripts\python scripts\make_puzzle_set.py
.venv\Scripts\python scripts\build_shards.py --workers 10
.venv\Scripts\python scripts\make_book.py --n 500
.venv\Scripts\python scripts\run_ladder.py --name sf_ladder --sf-nodes 1000 3000 10000 30000 100000 --rounds 40
.venv\Scripts\python scripts\check_gate0.py
.venv\Scripts\python scripts\train_baseline.py --config configs\baseline_10m.json --run baseline_v0 --mixed
.venv\Scripts\python scripts\eval_puzzles.py --model data\runs\baseline_v0\best.keras
.venv\Scripts\python scripts\run_ladder.py --name baseline_v0 --model data\runs\baseline_v0\best.keras --sf-nodes 1000 3000 10000 --mode gauntlet --rounds 50
```

Engines (official releases, unpacked under `data/engines/`): Stockfish 19
(`stockfish-windows-x86-64-universal`) and cutechess-cli 1.5.1. Override with the
`STOCKFISH` / `CUTECHESS` environment variables (e.g. Linux binaries on Kaggle).

### Training the 10M baseline on Kaggle / Colab

TensorFlow has no native-Windows GPU support, so the real run goes to a free GPU:

```bash
git clone <this repo> && cd Chess_research && pip install -r requirements.txt
export CHESSR_DATA=/kaggle/working/data
python scripts/download_data.py puzzles && python scripts/make_puzzle_set.py
python scripts/download_data.py evals --limit 20000000
python scripts/build_shards.py --workers 4
python scripts/train_baseline.py --config configs/baseline_10m.json --run baseline_v0 --mixed
# --resume continues from data/runs/<run>/last.keras after a session timeout
```

In practice the run is split into sessions. On Kaggle, `kaggle/push_session.py --session N`
creates notebook N from notebook N-1's output. On Colab, SageMaker Studio Lab or Lightning AI,
`cloud/chessr_session.ipynb` resumes from the newest checkpoint anywhere and uploads its own
result to a private Kaggle dataset. See [cloud/README.md](cloud/README.md).

## Where the project stands

The player never calls a search program. It looks at the board once and names eight moves. Then it pictures inside itself what may follow (no board is set up for that; it has learned the rules too), judges its own pictures, asks what else could be played there, and thinks on at the places where it is least
sure and where that could change its mind: 352 pictured boards a move on average, half of the time between 149 and 441.

| Player | Elo (Stockfish 19 with 1,000 nodes a move = 0) |
|---|---|
| The network alone, one look, after the first training | -416 |
| The best player of December 2026, a short dream | +343 [+321, +363], from 1,200 games against Stockfish 19 |
| 1 January 2027: the same networks, thinking on | +509 [+481, +536], from 400 games against Stockfish 19 with 3,000 nodes a move: 61% |
| **2 January 2027: the same networks, a new way of thinking** | **+658 [+641, +677]**, from 800 games: 78.5% against 3,000 nodes a move (245 won, 138 drawn, 17 lost), 41.0% against 10,000 (64 won, 200 drawn, 136 lost) |
| Stockfish 19 with 3,000 / 10,000 / 30,000 / 100,000 nodes a move | +430 / +724 / +943 / +1107 |

Each of the last two beat the one before it in 1,000 games, by +191 Elo [+174, +209] and by +222 [+206, +239]; against Stockfish two thirds of that show. Today's player is about as strong as a Stockfish 19 that may look at 7,600 positions a move. Stockfish at full strength, which looks at millions, is still far away.

[docs/REVIEW.md](docs/REVIEW.md) is the shortest summary: what worked, what did not, why, and what comes next (2026-12-22, with what has happened since).
[docs/IMAGINATION.md](docs/IMAGINATION.md) has the plan, marks and result of every step of the dreaming player.

## Data from others

* **[Lichess' database of evaluations and puzzles](https://database.lichess.org/)** (CC0): our own 99 million positions and the puzzles.
* **[ChessBench](https://github.com/google-deepmind/searchless_chess)** (Ruoss et al. 2024, *Amortized Planning with Large-Scale Transformers: A Case Study on Chess*, Google DeepMind;
  data under [CC-BY 4.0](https://creativecommons.org/licenses/by/4.0/)): part of its "action_value" training data teaches the network in steps 8 and 9 (`chessr/schooldata.py`; the win chances are bent to our curve,
  nothing else is changed). Its networks serve as a yardstick.

## Phase 0 status

See `PHASE0_REPORT.md`.

## Phase 1 plan

The Thinker learns to think longer, with no search tree. See
[docs/PHASE1_PLAN.md](docs/PHASE1_PLAN.md) for the training runs and the six-part evaluation suite:
loop scaling, latent thinking against tree search at equal FLOPs, adaptive compute,
generalisation (Chess960, studies, fortresses), concept probes and learning efficiency.
It also adds a memory track: the model cannot see that a position has occurred before, so it
can walk into a draw by repetition. The track compares ways to give it memory of the game, up
to carrying the Thinker's latent state from one move to the next. A second track gives the Thinker a
private, persistent scratchpad: it writes notes after each move and reads them on its next
turn, trained across several moves at once so the notes are worth keeping.
