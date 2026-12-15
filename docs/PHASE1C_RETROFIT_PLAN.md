# Phase 1c: add thinking loops to the trained baseline

Status: probe 6 trained and tested, 2026-12-15. The model got a little stronger; loops still do not help.
Matches against Stockfish are next.

## Why

Every Phase 1 probe trained a looping model from zero, and stopped at about 37% move accuracy.
The plain 12-layer baseline is already at 54%. So instead of teaching a new model chess and
looping at once, keep the baseline and teach it only to loop. McLeish, Geiping et al. (2025,
arXiv 2511.07384) do this with language models ("retrofitted recurrence").

We first considered DeepMind's public 9M move-predicting checkpoint as the base. In our port it
is weaker than our baseline on every test, including DeepMind's own test positions (47.8%
against 52.8%). It also scores below the paper's figure for this kind of model (56.7%), for a
reason we did not find, so treat that comparison as provisional. DeepMind's move-scoring models
are reported to be much stronger, but need about 30 passes per move.

## Design (`chessr/retrofit.py`)

- **Cut the 12 blocks in three:** 0-3 read the board (prelude), 4-7 are looped (core), 8-11
  turn the result into a move and a value (coda). Every trained weight is kept.
- **Loop 1 is the baseline's own pass**, so one loop plays exactly like the baseline.
- **Later loops are small steps:** s <- s + step_size * (core(h) - h), step_size starting at 0.1
  per channel and learned. The board is fed back in at each loop, through a layer starting at 0.
- **A free scratchpad:** 16 private vectors, written after each loop and read before the next
  with cross-attention. Nothing grades them or says what to write; the only losses are on the
  move and the value. The read starts at 0 too, so the notes cannot hurt at the start.
- Size: 10.55M parameters, against the baseline's 9.9M.

## Before any training

Running a middle section of the untouched baseline twice (2,048 held-out positions; the
baseline scores 55.2% all / 42.3% depth matters on them):

| Looped blocks | Full second pass | Second pass at 0.3 strength |
|---|---|---|
| 2-3 | 52.2 / 38.4 | |
| 4-5 | 53.3 / 40.8 | 55.3 / 42.1 |
| 5-6 | 52.4 / 40.1 | 54.7 / 41.7 |
| 6-7 | 52.1 / 39.9 | |
| 8-9 | 53.5 / 40.0 | |
| 3-8 | 52.3 / 39.4 | |
| **4-7** | 52.6 / 40.5 | 55.0 / 42.1 |

The trained blocks tolerate being looped: a full extra pass costs 2 to 3 points. Blocks 4-7 lose
no more than most, and give each loop four layers to work with.

The built model, untrained, by loop count (4,096 held-out positions):

| k | 1 | 2 | 4 | 8 | 16 | 32 |
|---|---|---|---|---|---|---|
| All | 54.30% | 54.08% | 53.83% | 52.51% | 48.90% | 40.62% |
| Depth matters | 41.19% | 40.93% | 40.45% | 39.09% | 36.28% | 29.51% |

More loops start out harmful. Training has to turn this curve around.

## Probe 6 (`configs/retrofit_probe.json`)

One pass runs 8 loops, all with gradient, and grades the move and value at 1, 2, 4 and 8 loops
against the database's best move. Learning rate 1e-4 (a quarter of the baseline's), 8,000 steps.
The run must finish: the learning rate only comes down at the end, and
accuracy is expected to dip first.

**No overfitting this time.** The baseline overfitted: it saw its 19.8M positions about 10 times
and ended at 57.8% on training positions against 53.9% on new ones. This run trains only on
`shards_v1`, 79.2M newer positions, and needs 8.2M, so it sees each record at most once. In a
sample, about 0.1% of those positions were also in the baseline's data, and none of the test
positions were. Training accuracy is therefore itself close to accuracy on new positions; a gap
of more than about 1 point to validation would be a warning sign.

**Pass marks, set before training** (8,192 held-out positions, depth-matters slice):

1. **Nothing lost:** k = 8 is at least level with the baseline (40.6%).
2. **Loops pay:** k = 8 beats the same model's k = 1 by at least 2 points. This is the fair
   comparison: both had the same extra training, which the original baseline did not.
3. **They keep paying:** k = 16, never trained, is at least as good as k = 8.

Also reported: the same model with its notes blanked before each read (`eval_depth.py
--wipe-notes`). If nothing drops, the scratchpad is not being used.

**Known risk.** The labels are still Stockfish's moves. If k = 1 rises as fast as k = 8, the loops
add nothing under this kind of training, and the next step is reinforcement learning on wins
(`PHASE1B_RL_PLAN.md`), starting from this much stronger model.

**Cost (estimate):** about 52 block passes per position against probe 4's 18, so roughly 0.4-0.8 s
a step: 1-2 hours on an A100, $3-5. The first 1,000 steps give the real figure.

### Result (2026-12-15)

8,000 steps, 382 ms a step, 53 minutes on an A100, about $2.40. No overfitting: 53.1% on training
positions and 53.5% on validation at the end. 8,192 held-out positions, all versions on the same
ones:

| | All | Depth matters |
|---|---|---|
| Baseline | 54.17% | 40.59% |
| k = 1 | 54.87% | 41.03% |
| k = 2 | 54.76% | 40.87% |
| k = 4 | 54.77% | 40.94% |
| k = 8 | 54.80% | 41.03% |
| k = 16 | 54.81% | 41.01% |
| k = 32 | 54.87% | 41.05% |
| k = 8, notes blanked | 53.76% | 39.97% |

| Puzzles | Baseline | k = 1 | k = 8 |
|---|---|---|---|
| Ours (9,999) | 56.6% | 58.1% | 58.1% |
| DeepMind's (10,000) | 74.4% | 76.4% | 76.3% |

1. **Nothing lost: passes.** Depth matters +0.44 +- 0.46 (standard error) over the baseline, all
   positions +0.62 +- 0.31. Puzzles improve by 1.5 and 2 points. The gain is there at k = 1, so it
   comes from training on new positions, not from looping.
2. **Loops pay: fails.** k = 8 against k = 1 on depth matters: +0.00 +- 0.15. The extra loops
   change 1.8% of the moves there, fixing 23 and breaking 23.
3. **They keep paying: level** (-0.02 +- 0.14), which means nothing without 2.

**Why.** Training turned the loops down instead of using them. At step 2,000, 8 loops moved the
state by 7% of its size, against 32% before training, and the mean step size ended at 0.065 from
0.1. Two design choices allowed it: later loops were small steps the model could shrink, and the
k = 1 readout was graded too, so the first loop was pushed to do everything.

**Notes.** Blanking them costs about 1 point at k = 8, so the model relies on them. With them,
8 loops only match 1 loop: they seem to keep the state steady rather than improve the move.
(Blank notes are also an input it never saw at that stage, so part of the loss may be that.)

**Next.** Grade only the last loop, at a random k; make every loop a full pass; then reward wins.

### DeepMind's move-scoring 9M model

Run with DeepMind's own model code and weights (`scripts/eval_dm9m_av.py`): **86.2%** on their
10,000 puzzles. Their paper reports 88.9%; the cause of the difference is not known. It scores
every legal move, about 30 passes per move against our one.

## Matches (`scripts/arena.py`)

A few hundred games cannot separate close versions (240 games: about +-40 Elo). The arena plays
hundreds of games at once on one GPU: every version plays the same 12,500 openings, with both
colours, against Stockfish 19 at 100 and 300 nodes, 50,000 games each, for about +-3 Elo. The
openings must differ, because both sides play almost deterministically. Games end only by the
rules. In the baseline's earlier 150 games, 27 of its 47 draws were by the 50-move rule and 17 by
repetition; the arena records how every game ends.

## If it passes

RL on game results from this checkpoint instead of probe 4's, with the notes as they are: free
vectors (option B of the RL draft).
