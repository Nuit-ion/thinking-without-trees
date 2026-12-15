# Phase 1c: add thinking loops to the trained baseline

Status: probes 6 and 7 trained and tested, 2026-12-15. The model got a little stronger, but loops still do
not help: full-strength loops do real work, yet lose to the same model without loops.
150,000 games against limited Stockfish 19 agree.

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

| | Our puzzles (9,999) | DeepMind's puzzles | Our positions, all | Depth matters |
|---|---|---|---|---|
| DeepMind 9M, move-scoring | 73.3% | 86.2% | 57.5% | 43.8% |
| Ours, k = 1 | 58.1% | 76.4% | 54.9% | 41.0% |

## Matches (`scripts/arena.py`)

A few hundred games cannot separate close versions (240 games: about +-40 Elo). The arena plays
hundreds of games at once on one GPU: every version plays the same 12,500 openings, with both
colours, against Stockfish 19 at 100 and 300 nodes, 50,000 games each, for about +-3 Elo. The
openings must differ, because both sides play almost deterministically. Games end only by the
rules, or as a draw after 300 moves (2 or fewer games in 50,000).

### Result (2026-12-15): 150,000 games in 18 minutes, about $1

Elo relative to each opponent, with 95% intervals:

| | vs Stockfish, 100 nodes | vs Stockfish, 300 nodes | Wins / draws, both |
|---|---|---|---|
| Baseline | +24 [+21, +28] | -92 [-95, -88] | 30.0% / 30.6% |
| k = 1 | +45 [+41, +48] | -71 [-75, -67] | 31.9% / 32.6% |
| k = 8 | +48 [+44, +52] | -71 [-74, -67] | 32.6% / 31.7% |

Paired by opening, over both opponents: k = 1 is **+20.6 Elo** [+17.1, +24.2] above the baseline,
and k = 8 is **+1.6** [-2.1, +5.3] above k = 1. The extra training made a stronger player; the loops
add nothing measurable.

**Draws** (`scripts/arena_draws.py`; "clearly ahead" is 5 or more points of material). About a third
of the games are drawn. For k = 8:

| Drawn by | Games | Model clearly ahead | Close | Model clearly behind |
|---|---|---|---|---|
| 50-move rule | 7,852 | 0.0% | 1.3% | 98.7% |
| Repetition | 6,394 | 18.9% | 76.0% | 5.1% |
| Insufficient material | 1,098 | 0.0% | 100.0% | 0.0% |
| Stalemate | 493 | 81.7% | 11.2% | 7.1% |

The 50-move draws are Stockfish's failures, not the model's: at 100 to 300 nodes it often cannot
mate a bare king, even with a queen. The model's own waste is repetition and stalemate while
clearly ahead: about 1,600 games, 3.2% of all it played. Another 4,900 games were repeated in
roughly level positions; nothing has ever told the model that playing on is worth more.

Two consequences for learning from wins: opponents this weak in endgames hand out draws the model
did not earn, and the arena plays 120 to 160 games a second over a whole match (about 300 at its
peak), more than the 50 to 100 the RL draft assumed.

## Probe 7: full-strength loops, graded on the last one (trained, fails)

Probe 6 let the model win by shrinking its later loops. Three changes (`configs/fullloop_probe.json`):

1. **Full passes.** Every loop is s <- core(h). There is no step size left to shrink.
2. **Early loops are never graded.** Each batch draws one loop count k and grades the answer after
   loop k only. k starts at 2 and grows to 6-12 over the first 40% of the run, so loops 1-5 end
   up free to prepare instead of having to answer.
3. **Fresh loop connections.** It starts from probe 6's trained blocks, with new board feed-in and
   notes: they start better than the ones probe 6 had learned to keep quiet.

Drawing k at random is not what makes the difference. On average it gives the same training signal
as grading every loop count, which is what probe 6 did. The difference is that small k are left
out, and that a loop can no longer be turned down by one number.

Before training, the current model with full-strength loops (2,048 positions, all / depth matters):

| k | 1 | 2 | 3 | 4 | 8 |
|---|---|---|---|---|---|
| New connections | 55.7 / 41.9 | 53.7 / 39.7 | 50.4 / 37.5 | 47.0 / 34.1 | 34.0 / 24.5 |
| Probe 6's connections | | 50.6 / 36.9 | 43.2 / 32.6 | 40.3 / 30.8 | 36.4 / 28.0 |

**The comparison has to change.** This model's k = 1 will get worse, because it is never graded, so
"k = 8 beats its own k = 1" would pass without meaning anything. The control
(`configs/fullloop_control.json`) is the same model with the same 8,000 extra steps on the same
data and no loops: an ordinary 12-layer network.

**Pass marks, set before training:**
1. **Games (the main test):** at k = 8, at least 20 Elo above the control over 50,000 games each.
2. **Positions:** at k = 8, at least 2 points above the control where depth matters.
3. **More is better:** k = 12 at least level with k = 8 in games.

k = 8 uses 40 layer passes against the control's 12, so even a pass only says that thinking helps,
not that it is the cheapest way to spend the compute.

**Known risk.** The target is still Stockfish's move. If full-strength loops only draw level with
the control, more imitation is unlikely to help, and learning from wins is the next test.

**Cost (estimate):** main run about 0.3 s a step, 40-50 minutes; control 15-20 minutes; 200,000
games about 25 minutes. $4-5 in all.

### Result (2026-12-15)

Main run 45 minutes, control 13, 200,000 games 27; about $4. No overfitting in either run.

Games against Stockfish 19, 50,000 per version, same openings as before:

| | 100 nodes | 300 nodes | Elo against the control, both |
|---|---|---|---|
| Control, no loops | +56 | -67 | |
| k = 4 | +31 | -88 | -22.8 [-25.9, -19.3] |
| k = 8 | +39 | -80 | **-14.8** [-18.1, -11.1] |
| k = 12 | +33 | -88 | -22.1 [-25.9, -18.5] |

Positions (8,192 held-out):

| k | 1 | 2 | 4 | 6 | 8 | 12 | 16 | 24 | 32 | Control |
|---|---|---|---|---|---|---|---|---|---|---|
| All | 49.76 | 52.34 | 54.42 | 54.64 | 54.42 | 54.19 | 53.41 | 49.50 | 45.52 | **55.03** |
| Depth matters | 35.93 | 38.31 | 40.57 | 40.92 | 40.72 | 40.46 | 39.86 | 36.01 | 32.85 | 40.72 |

Our puzzles: k = 8 57.6%, k = 12 57.0%, control 58.2%. With the notes blanked, k = 8 falls from 54.42%
to 46.84% (partly because blank notes are an input it never saw that late).

**All three pass marks fail.**
1. Games: 15 Elo below the control, not 20 above.
2. Depth matters: level (+0.00 +- 0.41), not 2 points above.
3. k = 12 is 7.4 Elo [4.0, 11.0] below k = 8.

**What is new.** The loops now do real work: accuracy rises by about 5 points from k = 1 to 6, games
by 8 Elo [4.4, 11.4] from k = 4 to 8, and the notes matter a great deal. But the work rebuilds what
12 ordinary layers already do in one pass, at 3.3 times the compute, and past the trained range it
decays. One caveat: the gap to the control was still closing slowly when training ended, so a longer
run might reach level. Nothing here suggests it would pull ahead.

**The control is the strongest model so far:** +7.3 Elo [3.9, 10.9] above probe 6 at k = 1, so about
28 above the baseline.

**Reading.** Seven runs have now trained loops to imitate Stockfish. In all of them extra loops
stopped helping by about 8, and in both that could be compared fairly with a single pass (probes 6
and 7) loops did not beat it. Imitation does not seem to reward thinking here. The next test changes the
target: learning from wins (`PHASE1B_RL_PLAN.md`), again with a no-loop control.

## Not used: the route if probe 6 had passed

RL on game results from this checkpoint instead of probe 4's, with the notes as they are: free
vectors (option B of the RL draft).
