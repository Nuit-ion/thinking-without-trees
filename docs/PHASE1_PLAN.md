# Phase 1 plan: the Thinker learns to think longer

**Goal.** Show that a recurrent-depth transformer gets stronger by *thinking*: looping its
core in latent space, with no search tree. Elo against Stockfish cannot tell reasoning from
calculation, so Phase 1 measures reasoning directly with a six-part evaluation suite (below).

**Gate** (from the research plan): Elo rises steadily from k = 4 to k = 32. The suite adds the
evidence that this rise comes from reasoning rather than memorised patterns or hidden search.

## Training runs

| Run | What | Data | Steps | Cost (Kaggle h, 2× T4) |
|---|---|---|---|---|
| GPU benchmark | Measured Thinker speed (done, below) | — | ~300 | 0.3 |
| Pilot | `d_model` 256, 2 prelude + 4 core layers, k ~ log-normal(median 8), backprop through last 8 loops, distillation weight 0.5 | v1 (99M positions) | 40k | ~18 |
| Variants | Distillation weight, loop range, core width; the best goes on | v1 | 40k each | ~18 each |
| Main run | Best variant | v1 | 200k | ~91 |
| Seeds | Best variant, 2 more seeds | v1 | 40k each | ~37 |

### Measured speed (benchmark `chessr-bench-thinker`, 2026-12-13)

JAX, mixed precision, 2 T4s, global batch 1024 (512 per GPU), same method as the baseline's
round-4 benchmark. The pilot Thinker has 5.3M parameters (shared core) against the baseline's 9.9M.

| Setting | Positions/s | ms per step | Note |
|---|---|---|---|
| k = 4 | 1,016 | 1,008 | |
| k = 8 | 744 | 1,377 | |
| k = 16 | 474 | 2,160 | |
| k = 32 | 285 | 3,598 | |
| k = 8, no distillation | 933 | 1,097 | the teacher costs 25% at k = 8 |
| **random k (median 8), real data** | **623** | **1,644** | the pilot setting |
| k = 8, 256 per GPU | 728 | 704 | same throughput at half the memory |
| baseline_v0, real data | 2,801 | 366 | reference |

* Step time is linear in k: about 0.64 s plus 0.093 s per loop (forward loops of the student
  past the backprop window, and of the teacher). The random-k mix has mean k 9.6, which
  predicts 1.52 s on a cached batch; the real pipeline adds 8%. So varying k per batch does
  not trigger recompilation.
* The pilot setting is **4.5× slower than the baseline** per position (the estimate was 3–4×).
  40k steps take 18.3 h (two Kaggle sessions); 200k steps take 91 h, three weeks of Kaggle quota.
* Memory: 12.6 GiB peak of 15 GiB per T4 at 512 per GPU; 8.1 GiB at 256. Two GPUs give 0.90 of
  twice one GPU's throughput.
* **Modal, one GPU, global batch 1024** (`cloud/modal_app.py --mode bench`, same worker):

  | GPU | k = 8, cached batch | Pilot setting (random k, real data) | 40k steps |
  |---|---|---|---|
  | A100 40GB | 3,701/s (277 ms) | 2,718/s (377 ms) | 4.2 h |
  | H100 | 8,159/s (125 ms) | 4,438/s (231 ms) | 2.6 h |

  On the H100 the pilot setting is 1.8× slower than fixed k = 8, against 1.1× on T4s. Doubling the
  CPU cores (8 to 16) changed nothing, so the input pipeline is not the limit; fixed per-loop
  overheads of the varying loop count are the likely cause.
* Cheaper options for later runs: distil on a fraction of steps, cap k at 32 in training
  (1% of batches exceed it), or run the main run on rented A100/H100 time.

The baseline (`baseline_v0`, 10M parameters, 200k steps on v0) is the reference throughout.
Its validation log gives held-out accuracy every 5k steps.

### Pilot 1 result (stopped at step ~11k, 2026-12-13)

Modal A100, 310 ms/step. `eval_loops.py` on 4,096 held-out positions at step 10k:

| k | 1 | 2 | 4 | 8 | 16 | 32 |
|---|---|---|---|---|---|---|
| Move accuracy | 37.94% | 38.48% | 38.40% | 38.28% | 38.28% | 38.28% |
| Agrees with k = 32 | 86.6% | 97.8% | 99.7% | 100% | 100% | 100% |

The loops settle on a fixed answer within about 4 loops; beyond that nothing changes (KL 0),
so the gate (k = 4 to 32) cannot be met. Step 7k looked the same. The pilot was stopped to save
credit. Causes in this recipe: every k is graded alike, so converging fast is optimal;
distillation toward 2k loops is satisfied by a fixed point; the state starts at zero. Published
recurrent-depth models show the same weakness (only marginal gains from more loops).
**Next variant:** state starts from noise, no distillation, and loop-indexed supervision from
Stockfish's principal variation (later loops must see further down the line), measured on
hard puzzles by rating band.

### Probe 2: a 1-layer core (stopped at step 10k as planned, 2026-12-13)

Same as pilot 1 except: 1 shared layer per loop (2.9M parameters), loops median 16, backprop
through 16 loops, state starts from noise, no distillation. 143 ms/step on an A100, ~$1.10.

| k | 1 | 2 | 4 | 8 | 16 | 32 | 64 |
|---|---|---|---|---|---|---|---|
| Move accuracy | 34.25% | 37.45% | **38.57%** | 38.45% | 38.45% | 38.45% | 38.45% |
| Value error | 11.98 | 9.26 | 8.65 | 8.66 | 8.66 | 8.66 | 8.66 |

State change per loop: 64% at loop 2, 8.5% at 4, 1.0% at 8, 0.6% from loop 12 on. Loops now
help up to k = 4 (+4.3 points from k = 1), against k = 2 for pilot 1, and the plateau equals
pilot 1's accuracy with half the parameters. But the model still settles by about 6 layer
passes (2 prelude + 4 loops), even though it trained mostly at k = 8-32. Both runs settle at
roughly the same depth, so the cause is the objective, not the core size: every k has the same
target, and a converged answer is optimal for all of them.

**Implication.** Loops will keep improving the answer only if their targets differ with depth:
the answer after few loops should match a shallow search, after many loops a deep one. The
Lichess eval data has several depths for only 12.7% of positions, and their shallowest depth
(median 20) already agrees with the deepest on 78% of those. Depth-indexed targets would
need local labelling with Stockfish at low depths (1-10), where answers differ more often.

### Probe 3: depth-matched targets, with a control (stopped at step 5k, 2026-12-14)

Data: 989,571 training positions (every 20th of dataset v0) and 20,060 held-out ones, each
labelled with Stockfish 19's best move at depths 1, 2, 3, 4, 6, 8, 10 and 12
(`scripts/label_depths.py`, ~4 h on the local CPU). Model: probe 2's 1-layer core, made
residual (each loop adds to the state), 2.98M parameters. One training pass runs 32 loops and
reads the heads out at 1, 2, 4, 8, 16 and 32 loops (backprop through loops 1-16 and 25-32).
The **probe** grades those readouts against Stockfish depth 1, 2, 4, 8, 12 and the database's
deepest answer; the **control** grades all six against the deepest answer. Both: same data,
seed and compute, 228 ms/step on an A100, stopped at step 5k (~$2.20 for the pair).

Move accuracy against the deepest answer, 8,192 held-out positions (`scripts/eval_depth.py`);
"depth matters" = the 4,526 of them where Stockfish's depth-1 and depth-12 moves differ:

| k | 1 | 2 | 4 | 8 | 16 | 32 | 64 |
|---|---|---|---|---|---|---|---|
| Probe, all | 33.81% | 34.31% | 34.64% | 34.64% | 34.77% | 34.80% | **34.90%** |
| Control, all | 33.69% | 33.57% | 33.74% | 33.75% | 33.79% | 33.76% | 33.74% |
| Probe, depth matters | 22.62% | 23.35% | 23.88% | 23.86% | 23.99% | 24.11% | 24.26% |
| Control, depth matters | 24.72% | 24.57% | 24.70% | 24.68% | 24.72% | 24.70% | 24.70% |

For reference, Stockfish itself against the deepest answer, all / depth matters: depth 1
43.0% / 13.5%, depth 4 49.2% / 32.8%, depth 12 64.3% / 52.0%.

**Result: the gate fails.** On the positions where depth matters, the probe gains 0.1 points
from k = 4 to k = 16 (the pass mark was 2) and stays below the control at every k. Its 1-point
overall lead comes from the other positions, where all depths agree: the extra labels act as
extra supervision, not as a reason to think. The control is flat from k = 1: with a residual
core and no depth signal, one loop does all the work. The probe still drifts up slowly past
the last trained readout (+0.26 points from k = 4 to 64), the only sign so far of loops
improving an answer, but it is within noise.

**Implication.** Three designs (4-layer core, 1-layer core, residual core with depth-matched
targets) all settle by about 4 loops. Supervising each loop count with a matching search
depth teaches the readouts to imitate weaker answers, not to compute stronger ones. A loop
that only rewrites a hidden state, graded on its final move, has no step-by-step structure to
learn. The next design should give each loop something checkable to do: write a move of the
line and read it back (Track S, the scratchpad), or be trained on outcomes rather than
imitation.

### Probe 4: write the line into a scratchpad and read it back (stopped at step 5k, 2026-12-15)

Within one move, not across moves: Track S below keeps notes between moves, this probe keeps
them between loops. Model (`chessr/scratchpad.py`): probe 3's residual 1-layer core, plus 8
scratchpad slots that sit beside the 68 board tokens as extra input. Every 2 loops the model
reads one move of its line from the board tokens (ply 0 after loop 2, ply 1 after loop 4, ...)
and writes it into the next slot as a probability-weighted move embedding. Every later loop
sees the notes written so far. Odd plies are the opponent's replies; only ply 0 is masked to
legal moves, since the later positions are imagined. One training pass runs 16 loops, all
with gradient, and reads the move and value out at 2, 4, 8 and 16 loops, each graded against
the database's best move, as in probe 3's control.

- **Probe** (`configs/thinker_scratch_probe.json`): ply p is also graded against move p of
  Stockfish's line (`pv_weight` 1). The model is never fed the true line: it reads back only
  what it wrote, so the final answer cannot copy the label.
- **Control** (`configs/thinker_scratch_control.json`): the same model and compute, with the
  line unsupervised (`pv_weight` 0). The scratchpad is still written, but nothing says what
  to write.

Same data, seed and evaluation as probe 3 (`shards_depth`, `scripts/eval_depth.py`, which now
also reports the first guess and each ply's agreement with Stockfish's line).
**Pass mark:** on the depth-matters slice, accuracy rises by at least 2 points from k = 4 to
k = 16, the final answer beats the probe's own first guess (ply 0), and the probe beats the
control. If the line's later plies stay near chance, the model is not tracking the imagined
position; the next step would then be to also grade the board after each written move.

**Result.** Both runs: 3.53M parameters, 258-289 ms/step on an A100, stopped at step 5k like
probe 3. Move accuracy against the deepest answer, 8,192 held-out positions:

| k | 1 | 2 | 4 | 8 | 16 | 32 |
|---|---|---|---|---|---|---|
| Probe, all | 35.34% | 36.96% | 37.22% | **37.41%** | 37.35% | 37.30% |
| Control, all | 33.26% | 34.44% | 34.40% | 34.57% | 34.59% | 34.53% |
| Probe, depth matters | 25.39% | 27.18% | 27.51% | **27.84%** | 27.68% | 27.71% |
| Control, depth matters | 24.57% | 25.14% | 25.08% | 25.32% | 25.45% | 25.34% |

The probe's first guess (ply 0, written after 2 loops): 36.17% all, 26.16% depth matters.
Its written line against Stockfish's, ply 0 to 7: 36.2, 18.6, 10.0, 9.0, 6.9, 6.4, 5.2, 5.1%.
The control's notes never match a move after ply 0 (0.0-0.1%).

- **Gate (k = 4 to 16, +2 points on depth matters): fails**, +0.17. The loops settle by k = 8.
- **Final answer beats the first guess:** yes, +1.5 points on depth matters. But the readout
  at k = 2 already scores 27.18% from the same state, so most of that gap is the heads.
- **Probe beats control:** yes, by 2.1-2.8 points at every k, including k = 1, before any
  note exists. Much of the lead is the line acting as extra supervision.
- **New:** from k = 1 to 8 the probe gains 2.45 points on depth matters (control 0.88,
  probe 3's control 0). Loops now help until about 8 instead of 4, and the probe is the
  strongest Phase 1 model so far (37.4% overall against probe 3's 34.9%).

**Reading.** The plateau at k = 8 coincides with the line turning to noise: from ply 4 on
(loops 8-16) the written moves are 5-7% accurate, so later notes carry little. Two ways to
extend the useful range: make the imagined line more accurate (grade the board after each
written move, so the model must track the imagined position), or train on outcomes (RL), so
the target is winning rather than imitating a label the model already reaches at k = 8.

### Probe 5: grade the imagined board after each written move (stopped at step 5k, 2026-12-15)

Probe 4 plus board tracking (`configs/thinker_scratch_board.json`). With 2 loops per ply,
loop 1 is graded on the real board, loop 3 on the board after the model's own ply 0, loop 5
after its ply 1, and so on: one loop to apply the move just written, one to choose the next.
A per-square readout (13 classes) reads the 64 square tokens at those loops. The targets come
from `chessr/rules.py`, which plays the model's own written moves from the real position
(castling, en passant, promotions; checks not tested) and stops grading at its first
implausible move. The rules match python-chess on random legal lines and on every vocab move.
Probe 4 is the comparison (same data, seed, steps and model, no board loss). 287 ms/step on an
A100, ~$1.20.

| k | 1 | 2 | 4 | 8 | 16 | 32 |
|---|---|---|---|---|---|---|
| Board, all | 35.42% | 36.82% | 37.11% | 37.19% | **37.41%** | 37.26% |
| Probe 4, all | 35.34% | 36.96% | 37.22% | **37.41%** | 37.35% | 37.30% |
| Board, depth matters | 25.08% | 26.76% | 27.13% | 27.18% | **27.26%** | 27.15% |
| Probe 4, depth matters | 25.39% | 27.18% | 27.51% | **27.84%** | 27.68% | 27.71% |

Share of written lines still plausible after each ply (k = 16), and the imagined board:

| Ply | 0 | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|---|
| Probe 4, line plausible | 100% | 90.5% | 50.2% | 16.6% | 2.9% | 0.3% |
| Board, line plausible | 100% | 90.5% | 57.1% | 20.3% | 3.8% | 0.6% |
| Board, all 64 squares right after this ply | 19.7% | 2.5% | 0.5% | 0.0% | 0.0% | 0.0% |

The real position (loop 1) is read back 97.8% exactly.

**Result: no gain.** The gate fails (+0.13 points from k = 4 to 16 on depth matters), and the
board run is level with probe 4 overall and 0.3-0.7 points below it on depth matters (the
standard error there is about 0.7 points, so this is a tie, not a loss). The written line
stays plausible a little longer, but the imagined board is still mostly wrong: one ply ahead
it is fully right a fifth of the time, two plies ahead almost never. Notes about a position
the model cannot picture do not help later loops. Board-1 accuracy was still climbing fast
when the run stopped (0.2% at 1k steps, 6.7% at 3k, 19.6% at 5k), so 5k steps may be too
short to learn the moves' consequences; and a 1-layer core gets only one loop to apply a
move. Both are cheap to test: train longer, or give each ply more loops.

**Next (draft):** train on winning with a free, ungraded scratchpad: `docs/PHASE1B_RL_PLAN.md`.
Before that (probe 6): add the loops and a free scratchpad to the trained baseline instead of
training from zero: `docs/PHASE1C_RETROFIT_PLAN.md`.

## The evaluation suite: is it reasoning?

### E1. Thinking that scales (the gate)
- **Measure:** held-out move accuracy, puzzle accuracy (10k frozen set, by rating band) and
  Elo against the Stockfish 19 ladder, at k = 1, 2, 4, 8, 16, 32, 64.
- **Evidence of reasoning:** a steady rise from k = 4 to k = 32, largest on hard puzzles.
- **Tools:** `eval_puzzles.py --k 1,2,4,8,16,32,64`; `run_ladder.py --k K` (built).
- **Cost:** CPU only (float32 inference). The ladder needs about 400 games per k.

### E2. Latent thinking versus explicit search, at equal compute
- **Measure:** the Thinker at k loops against tree search over a network of the same family,
  with compute matched in transformer-layer passes per move. Thinker: 2 + 4k passes. Baseline
  + PUCT with N nodes: 12N passes (prelude and heads are small and counted alike).

  | Thinker k | Layer passes | Matched PUCT nodes (12-layer baseline) |
  |---|---|---|
  | 4 | 18 | ~1.5 |
  | 16 | 66 | ~5.5 |
  | 32 | 130 | ~11 |
  | 64 | 258 | ~21 |

- **Evidence of reasoning:** at equal FLOPs the loops beat explicit search, on puzzle accuracy
  and in head-to-head games. That means the model reasons internally better than it calculates.
- **Calibration first:** baseline + PUCT at 10–1,000 nodes against the Stockfish ladder shows
  how much a small search adds, which is the bar the loops must clear.
- **Tools:** `chessr/search.py`, `uci_engine.py --search-nodes N` (built). Still to build:
  FLOP accounting in the match report.

### E3. Thinking where it is needed (adaptive compute)
- **Measure:** for each position, the smallest k at which the answer stops changing (the move
  at k equals the move at k = 64), set against position difficulty: puzzle rating, and how
  much Stockfish's own evaluation shifts between depths (the eval DB stores several depths).
- **Evidence of reasoning:** hard positions need more loops and easy ones settle fast. Search
  spends the same effort everywhere; an intelligent player should not. A learned halt head
  (research plan) is the later step: it predicts the k at which to stop.
- **Tools to build:** `scripts/eval_loops.py`, which saves per-position outputs across k and
  then correlates them with difficulty. CPU only.

### E4. Generalising beyond the training data
- **Measure:** move agreement with Stockfish 19 (fixed depth, labelled locally on CPU) on
  positions the model never trained on, compared with the same measure on ordinary held-out
  positions:
  - **Chess960 middlegames:** same rules, but every opening is unfamiliar, so memorised
    patterns fail and understanding has to carry over. Only positions where both sides have
    lost their castling rights are used: Chess960 castling ("king takes own rook") is outside
    the move vocabulary, while everything else encodes as normal.
  - **Composed endgame studies,** and the **fortress set** from Phase 2.
- **Evidence of reasoning:** the Thinker loses less accuracy off-distribution than the
  baseline, and more loops help more there.
- **To build:** `scripts/make_960_set.py`. It plays out Chess960 starts with Stockfish at low
  nodes plus random openings, keeps positions without castling rights, labels them with
  Stockfish at fixed depth, and freezes the set (like `puzzles_eval.csv`). CPU only.

### E5. Concepts inside the latent state
- **Measure:** linear probes trained on the core's state after each loop, for concepts
  computed exactly by python-chess: side in check, hanging pieces (attacked and undefended),
  material balance, passed pawns, a mate in one available, attackers near each king. Probe
  accuracy against loop index, compared with probes on the baseline's layers.
- **Evidence of reasoning:** concepts that need lookahead (a mate available, a piece that will
  hang) become decodable over loops, rather than being there from the first loop or never.
  This is direct evidence of computation happening in latent space.
- **To build:** a debug output on `RecurrentCore` that returns the per-loop states, and
  `scripts/probe_latents.py` (scikit-learn logistic regression on ~50k positions). CPU only.

### E6. Learning efficiency
- **Measure:** held-out accuracy against positions seen, and against training FLOPs, for the
  Thinker and the baseline (from their training logs). Also the train–validation gap.
- **Evidence of reasoning:** equal or better accuracy from less data or compute, with a
  smaller memorisation gap. The baseline's training accuracy pulled 1.5–2 points ahead after
  repeated passes over 20M positions; the v1 data makes this a fair test.
- **Tools:** training logs (built); a plotting script to build.

## Track M: memory of the game

**Why.** The model sees only the current position: pieces, side to move, castling, en passant
and the 50-move clock. It cannot know that a position has occurred before. In a test game on
the play page (`scripts/play_server.py`) the baseline rated itself 99% to win, then repeated
the same check (Qe3+) until its opponent claimed a draw by threefold repetition. Every time the
position came back, it was new to the model. Search engines avoid this by tracking the game
history inside the search; a searchless model has to *remember*.

**Kept separate from the Thinker experiment.** The gate tests one claim: more loops, more
strength. Adding memory to the same runs would make any gain impossible to attribute. Track M
starts after the pilot passes the gate, uses the pilot's architecture, and changes only the
input.

### Memory levels compared

| Level | The model also sees | Extra cost per position | Risk |
|---|---|---|---|
| M0 (today) | nothing | — | blind to repetition |
| M1. Repetition count | one token: how often this position has already occurred (0, 1, 2+) | ~none | none expected |
| M2. Recent history | the previous 8 positions, as in Leela Chess Zero | several × compute | mild shortcut risk |
| M3. Full game | every move so far, as tokens after the board (up to ~300) | large; attention over the whole game | shortcut learning (below) |
| M4. Carried thought | the Thinker's latent state from its previous move, as the starting state instead of the prelude output | ~none at inference | training needs whole games |

**M4 is the most interesting.** The Thinker already refines a latent state loop by loop. M4
keeps that state between moves instead of discarding it, so a plan formed on one move is still
there on the next: memory of *what it was thinking*, not just of what happened. It is also a
form of pondering: work done on earlier moves is not thrown away, so fewer loops may be needed
per move. Training uses truncated backpropagation across consecutive moves of a game. We know of
no published chess model that does this.

### The shortcut risk
With the whole move list, a model can predict moves from the history instead of the board:
human opening habits, the opponent's earlier choices, typical game arcs. It then looks strong
on games and gets worse on puzzles and unusual positions. Chess barely depends on history
(repetition, the 50-move rule, castling and en passant rights), so any large gain that does not
come from those is suspect. The **history-scramble test** measures it: the same positions with
the true history, with no history, and with the history of a different game that reaches the
same position. A model that understands the board should barely change; a model leaning on
history will.

### Data
History needs whole games; the current v1 data is single positions from the Lichess eval
database. Options, cheapest first:
1. **Match by position.** The eval database positions come from Lichess play. Look up
   positions from the Lichess game database in it by FEN; games whose positions are mostly found
   get the database's Stockfish labels. Coverage is unknown and must be measured first.
2. **Label locally.** Stockfish 19 at a fixed node count on CPU, for a few million positions
   from complete games (hours to a day of local CPU, not GPU quota).
3. **Lichess `[%eval]` comments.** Some games carry engine evaluations for every move: value
   labels only, no best move.

### Measurements
- **Repetition test set:** positions where the side to move is winning and the most natural
  move allows a repetition draw (taken from real games and from the play page). Score: how
  often the model keeps the win. M0 should fail it; every other level should pass.
- **History-scramble test** (above).
- **The usual suite:** held-out accuracy, the 10k puzzles (no history, so M1–M4 must not get
  worse) and Elo on the Stockfish ladder. Elo should rise a little from avoided repetition
  draws alone.
- **For M4:** strength at small k with and without the carried state. If the carried state
  lets k = 4 play like k = 8, the model is reusing earlier thought.

### Order
M1 first: a one-token change that fixes the known blind spot. Then M4, the research question.
M2 and M3 are run as comparisons, to show whether a longer explicit history adds anything that
a compact memory does not.

## Track S: a private, persistent scratchpad

**Idea.** Today the Thinker loops, plays its move and throws its thinking away. With a
scratchpad it plays its move *and* writes notes into a small private memory. On its next turn it
sees the board and its own notes, so it can keep a plan across moves instead of rebuilding one
from scratch each time. The scratchpad is never supervised and never shown to anyone: the model
decides what to write.

**How it differs from M4.** M4 carries the whole latent state over: implicit, as large as the
board representation, and always on. The scratchpad is a separate, small memory (for example
16 slots of width `d_model`) that the model reads and writes on purpose, can partly overwrite,
and can probe on its own. M4 is the simple baseline the scratchpad must beat.

### Design
- **Slots:** S learned vectors at the start of each game; S around 16.
- **Read:** the board tokens *cross-attend* to the scratchpad inside the core loops, rather
  than the scratchpad being concatenated to the input. When the notes no longer fit the board,
  the model can attend away from them.
- **Write:** after the last loop, each slot attends to the final latent state and proposes new
  contents. A per-slot gate mixes old and new: `slot ← g · new + (1 − g) · old`. A gate near 1
  throws the old plan away; near 0 keeps it. This is the guard against tunnel vision, where a
  plan survives after the opponent's move has wrecked it.
- **Private:** no loss on the scratchpad's contents. Only the moves and values it helps produce
  are graded.

### Training: gradients across turns
If each move is trained on its own, the model has no reason to write anything useful: the notes
are never graded, so they become noise that it learns to ignore. Training therefore unrolls
whole stretches of games: 4–8 of the model's own moves (8–16 plies), with backpropagation
through the scratchpad across them, truncated at the window's start. The notes written at move
*t* are graded by whether they improve the moves at *t + 2*, *t + 4* and so on.

One caveat shapes what we can expect. With supervised labels (Stockfish's best move for each
position), the correct answer at *t + 2* depends only on the board at *t + 2*. The notes cannot
carry information the board lacks; they can only carry *finished thinking*, so less work is
needed on later moves. Supervised training therefore tests "does the scratchpad let it reuse
earlier thought?". Real planning, where a plan's worth only shows several moves later, needs
reinforcement learning or self-play, which is where Phase 3 (the Hunter league) comes in. Track S
is designed so the same scratchpad can be trained further with RL later.

Data: whole games with labels, the same data as Track M.

### Measurements
- **Reuse at fixed compute:** strength at k = 2, 4, 8 with the scratchpad against the same
  weights with the scratchpad cleared every move. If k = 4 with notes plays like k = 8 without,
  the notes carry real thought.
- **Planning probe:** linear probes on the scratchpad written at move *t*, predicting the move
  the model actually plays at *t + 2* and the piece it will move next. A probe that beats one
  trained on the board alone shows the notes hold a plan, not just a summary.
- **Plan-break test:** game stretches where the opponent's reply refutes the model's evident
  plan (taken from games where the evaluation swings). Compare accuracy on the move after the
  refutation with notes, with notes cleared, and for M4. The scratchpad must not do worse than
  cleared notes; the write gates should open, which can be measured directly.
- **Foreign-notes test:** start a game stretch with the notes from a different game. Count how
  many moves until play is back to normal. A model that checks its notes against the board
  recovers in one or two moves.
- **Side effect:** the repetition test set from Track M. Notes can record "we have been here
  before", so the scratchpad may fix the repetition blind spot without being told to.

### Order
After the M1 and M4 runs, on the same game data and the pilot architecture. S = 16 slots, a
4-move window first, then 8 if gradients stay stable.

## Order of work

1. ~~Finish the baseline and evaluate it searchless~~ (done: −416 Elo, 56.6% puzzles). Calibrate search (E2).
2. ~~Upload dataset v1 to Kaggle~~ (done: `yousifion/chessr-shards-v1`); run the GPU benchmark; train the pilot.
3. Run E1 and E6 on the pilot. Gate check on the pilot curve before spending on variants.
4. Build and run E3, E4 and E5 on the pilot (all CPU).
5. Variants, then the main run and seeds. Repeat the suite on the final model.
6. Track M (memory): build the game data, then M1, then M4, with M2 and M3 as comparisons.
   It can start once the pilot has passed the gate, in parallel with step 5.
7. Track S (scratchpad), after M4, on the same game data. Later trained further with RL in
   Phase 3.

If the pilot curve is flat beyond k = 8, apply the research plan's fallbacks before scaling up:
more distillation weight, a wider core, input re-injection variants. E3 and E5 then help show
*where* the loops stop helping.
