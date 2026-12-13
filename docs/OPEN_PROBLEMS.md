# Open problems: brief for an outside research review (2026-12-13)

This document is self-contained. It describes a chess research project, what has been built,
what was measured, and every problem currently open. The request to the reviewer is at the end.

---

## 1. The project in one paragraph

Goal: a chess model that eventually beats Stockfish **by reasoning, not by brute-force search**.
The model is a transformer that reads a chess position as tokens (chess is its "language") and
outputs a move and a win probability in a single forward pass, with **no search tree at play
time**. Phase 1 adds a **recurrent-depth "Thinker"**: a shared block of layers is looped k times
in latent space, so test-time thinking is a dial (more loops = more thought). Tree search (PUCT
over the same network) exists only as a control: the claim to test is that latent loops beat
explicit search at equal compute. The Phase 1 gate: **Elo must rise steadily from k = 4 to
k = 32 loops.** Later phases: a blind-spot benchmark, a self-play "Hunter" league (reinforcement
learning), and matches. It is a solo undergraduate project on free or cheap compute.

## 2. Setup (what exists and works)

**Encoding.** 68 tokens, always in the side-to-move frame (board mirrored for Black):
64 squares (empty, own P N B R Q K, opponent P N B R Q K), castling rights (4-bit), en passant
file, halfmove clock (capped at 100), absolute side to move. Moves: a fixed vocabulary of 1,880
(from, to, promotion) moves in the mover's frame; illegal moves are masked to -1e9.

**Data.** The Lichess evaluation database (Stockfish analyses of positions from Lichess play,
CC0): 100M positions downloaded, split by FEN hash into 98,994,809 training and 1,000,475
validation positions. Labels per position: the deepest stored analysis's best move (policy
target) and its win probability (value target, as an HL-Gauss distribution over 64 bins). Also
stored: up to 5 multi-PV first moves, every stored depth with its win probability, and (new,
being rebuilt) the first 8 plies of the best line. Puzzle positions from the evaluation set are
excluded from training.

**Baseline (`baseline_v0`).** Plain pre-LayerNorm transformer encoder: d_model 256, 12 layers,
8 heads, FFN 4x, attention-style policy head (logit(from, to) = <q_from, k_to>, plus promotion
offsets), value head on mean-pooled tokens. 9.9M parameters. Trained 200k steps at batch 1024 on
the first 19.8M training positions (about 10 passes), AdamW, LR 4e-4 with warm-up then cosine
decay, mixed float16, JAX on 2 T4 GPUs.

**Thinker.** Token embedding, then 2 "prelude" transformer blocks giving `e`, then a recurrent
core applied k times:

    s_0 = 0   (or Gaussian noise, std init_noise)
    s_i = LayerNorm( core_blocks( Dense([s_(i-1) ; e]) ) )      core = n_core shared blocks
    policy and value heads read s_k (the baseline's heads)

- k is a model input, sampled once per batch from a log-normal (median 8, sigma 0.6), rounded and
  clipped to [1, 64].
- Truncated backpropagation: only the last `max_backprop` loops get gradients; earlier loops run
  under stop_gradient.
- Optional self-distillation: the state is run k more loops without gradients (a "teacher" at
  2k), and the heads at k are trained toward the heads at 2k with KL (weight 0.5).
- Optional "line head" (built, not yet trained at scale): predicts Stockfish's best line ply by
  ply from s_k; plies beyond ceil(k / 2) are hidden (target -1, ignored by the loss).
- This follows Geiping et al. 2025, "Scaling up Test-Time Compute with Latent Reasoning: A
  Recurrent Depth Approach" (arXiv 2502.05171).

**Evaluation tools.** Held-out move accuracy and value error per k with convergence statistics
(`eval_loops.py`); a frozen 10k-puzzle set scored by rating band; Elo from cutechess-cli games
against Stockfish 19 at fixed node counts, fitted with Bradley-Terry and bootstrap CIs; a
browser page to play the model.

## 3. Results so far

**Stockfish 19 ladder** (Elo, anchored at 1k nodes = 0; 1,190 games): 100 nodes -476,
300 nodes -325, 1k 0, 3k +430, 10k +724, 30k +943, 100k +1107.

**Baseline, final (step 200k):** held-out move accuracy 54.1% (best checkpoint), value error
4.05 percentage points of win probability, puzzles 56.6% (97% under 1000 rating, 31% at
2250-2500, 9% above 2750), **Elo -416 [-504, -345]**: about Stockfish with 100-300 nodes per
move. It scored 50% against 100 nodes, 41% against 300 nodes and 12% against 1,000 nodes.

**Thinker pilot 1** (d256, 2 prelude + 4-layer core, 5.3M parameters, k median 8, backprop 8,
distillation 0.5, zero start, 99M-position data, A100): stopped at step ~11k. Loop check at
step 10k on 4,096 held-out positions:

| k | 1 | 2 | 4 | 8 | 16 | 32 |
|---|---|---|---|---|---|---|
| Move accuracy | 37.94% | 38.48% | 38.40% | 38.28% | 38.28% | 38.28% |
| Same move as at k = 32 | 86.6% | 97.8% | 99.7% | 100% | 100% | 100% |

Relative state change per loop (|s_i - s_(i-1)| / |s_i|): loop 2 22%, loop 3 6.6%, loop 4 2.6%,
loop 8 0.8%, loop 16 0.5%. The distillation loss fell to about 2e-4. Step 7k looked the same.

**Probe 2** (1-layer core, 2.9M parameters, k median 16, backprop 16, noise start std 1.0, no
distillation; stopped at step 10k as planned):

| k | 1 | 2 | 4 | 8 | 16 | 32 | 64 |
|---|---|---|---|---|---|---|---|
| Move accuracy | 34.25% | 37.45% | 38.57% | 38.45% | 38.45% | 38.45% | 38.45% |
| Value error | 11.98 | 9.26 | 8.65 | 8.66 | 8.66 | 8.66 | 8.66 |

State change per loop: loop 2 64%, loop 4 8.5%, loop 8 1.0%, loop 12 onwards about 0.6%.

**Untrained Thinker, for comparison** (4-layer core): state change loop 2 77%, loop 4 44%,
loop 8 12%, loop 16 1.6%. Training makes convergence much faster.

**Small CPU smoke test** (d64, 2-layer core, noise start, no distillation, line head, 800 steps):
also identical answers from k = 4 on.

**Stockfish best move by depth** (400 positions, agreement with the database's deep best move):
depth 1 47%, 2 50%, 3 52%, 4 53%, 6 56%, 8 59%, 10 62%, 12 63%. A depth-12 search takes about
60 ms per position on one CPU thread and yields the best move at every depth 1-12. In the
database itself, only 12.7% of positions store more than one depth; their shallowest depth
(median 20) agrees with the deepest on 78% of them.

---

## 4. The problems

### P1. The loops converge to a fixed point: thinking longer does not help (blocks the gate)
- **Evidence:** both trained Thinkers settle within about 6-10 layer passes. Answers are
  identical from k = 4 (pilot 1) or k = 8 (probe 2) up to 64. The gate (k = 4 to 32) cannot be
  met. Training actively learns this: the untrained network converges far more slowly.
- **Our diagnosis:** every k is trained toward the same target, so the optimum for all k is to
  reach the best answer as early as possible and then hold still. A smaller core (1 layer per
  loop) only moved the plateau from k = 2 to k = 4; both runs settle at about the same total
  depth.
- **Tried:** noise-initialised state (no effect on freezing), no distillation, 1-layer core,
  larger training k (median 16; it still settles by k = 8).
- **Related literature:** a follow-up analysis of Geiping et al.'s 3.5B model (Lu et al., arXiv
  2507.02199) found only marginal gains from more recurrence and no clear latent
  chain-of-thought. Work on looped transformers reports that random-depth training drives
  convergence to a fixed point (good for stability, bad for "more thinking helps").
- **Candidate fixes we have considered:**
  1. Depth-indexed targets: few loops learn a shallow Stockfish search's best move, many loops a
     deep one (k = 1 to depth 1, 2 to 2, 4 to 4, 8 to 8, 16 to 12, 32+ to the database's deep
     move). The depth table above shows the targets differ enough. Cost: local CPU labelling at
     about 60 ms per position.
  2. Train only at large k (removes the pressure to be good early, but may still converge).
  3. Reinforcement learning with an outcome reward (game results or puzzle success), so extra
     loops are paid for only if they change the result.
  4. Architectural: residual state updates (s_i = s_(i-1) + f(.)) instead of re-normalising the
     whole state, removing or rescaling the state LayerNorm, input-injection variants, halting
     heads.
  5. Curricula in the style of Meta's Coconut (latent steps replacing explicit reasoning steps
     stage by stage), with Stockfish's principal variation as the explicit "reasoning chain".
- **Open questions:** Which fix most plausibly gives a monotone accuracy-vs-k curve? Does a
  depth-imitation objective produce genuine latent computation, or only a model that is
  deliberately weaker at small k? How do we tell the two apart?

### P2. Self-distillation rewards freezing
The KL from the 2k-loop teacher to the k-loop student is trivially satisfied by a fixed point
(it fell to about 2e-4). It also costs 25% of training time. Is there a form of cross-depth
distillation that rewards improvement instead of agreement (for example, distilling only where
the teacher is more correct, or from a stronger external target)?

### P3. The line-of-play mask gives no pressure to keep thinking
The line head's mask hides far plies from small-k runs, but hiding a target does not penalise a
model that computes everything early. A converged state that encodes the whole line satisfies
every k. How should loop-indexed line supervision be designed so that loops must progress (for
example, a different target per loop rather than a growing visible window)?

### P4. All targets are Markovian and identical across thinking budgets
With supervised labels (the best move for this position), neither more loops nor a persistent
memory can add information. A planned "scratchpad" experiment (private notes carried between
moves, trained across 4-8 moves) and a "game memory" experiment (repetition counts, history,
carried latent state) face the same limit: they can only help by reusing computation. Which
training signals make extra compute and memory useful without moving to full reinforcement
learning?

### P5. Model strength is far from the goal
The baseline plays at about Stockfish with 100-300 nodes (-416 on our ladder) and scores 38% to
54% move accuracy against database labels; even Stockfish at depth 1 agrees with the deep best
move 47% of the time. Searchless models that reach grandmaster strength in the literature (for
example DeepMind's "Grandmaster-Level Chess Without Search", 2024) used about 270M parameters
and billions of labelled positions, against our 3-10M parameters and 100M positions. What is
the most compute-efficient path to large strength gains at our scale? Is the Thinker's
parameter sharing a real advantage here?

### P6. Memorisation on the baseline data
The baseline's held-out accuracy stopped rising at step ~155k while training accuracy climbed to
58.5% (about 10 passes over 19.8M positions; a staircase at each new pass). Phase 1 uses 99M
positions (about 2 passes). Is data scale the right fix, or should augmentation (board
symmetries are limited in chess), label smoothing, or multi-PV soft targets be used?

### P7. Repetition blindness (no game history)
The model sees only the current position, not how it arose. In a test game it was 99% sure it
was winning and repeated the same check (Qe3+) into a threefold-repetition draw. The training
data has no game history. Planned fixes: a repetition-count token (cheap) or history /
carried state (needs whole games and labels for their positions). What is the cheapest data
source that supports this?

### P8. Compute is very limited
- **Available:** Kaggle 30 GPU-hours per week on 2 T4s (4 hours left this week); Modal $30 per
  month (about $25 left); 25 Lightning AI credits; Google Colab free. Google Cloud is blocked in
  the user's country.
- **Costs measured:** the Thinker (4-layer core, k median 8, distillation) trains at 623
  positions/s on 2 T4s, 4.5 times slower than the baseline; 40k steps take 18 h on Kaggle, or
  4.2 h on a Modal A100 (about $9), or 2.6 h on an H100. The 1-layer core runs at 143 ms per
  step on an A100.
- **Inefficiency:** on an H100, a varying k is 1.8 times slower than a fixed k = 8 (1.1 times on
  T4s). Doubling CPU cores changed nothing, so the likely cause is per-iteration overhead of
  the dynamic loop. Bucketing k or unrolling may help.
- **Question:** what training design gets a meaningful scaling result within roughly 10-20 GPU
  hours a month?

### P9. Measurement problems
- Average held-out accuracy dilutes gains that may exist only on hard positions. The evaluation
  should split by difficulty (puzzle rating bands, positions where shallow and deep Stockfish
  disagree).
- Elo CIs are wide (about +/-70 with 50 games per opponent), and CPU evaluation at large k is
  slow.
- The labels are the database's deepest analysis, of variable depth and node count; the value
  target comes from a centipawn-to-win-probability conversion.
- How should "reasoning" be distinguished from memorised pattern lookup? Planned evaluations:
  loop scaling, latent loops against tree search at equal FLOPs, adaptive compute (hard
  positions should need more loops), Chess960 generalisation, linear probes on the latent state
  per loop, learning efficiency.

### P10. Smaller limitations
- Chess960 castling: *corrected after review* - "king takes own rook" moves along the first
  rank are already in the vocabulary (it holds every same-rank pair), so Chess960 castling can
  be encoded; the loader still needs `chess960=True` for Shredder-FEN castling rights.
- The line head has no legality mask (legal moves are only known for the current position, not for later plies).
- Grant eligibility: some compute grants exclude undergraduates or need a faculty lead.

---

## 5. What we are asking the reviewer

1. For P1 (the priority): survey how looped, recurrent-depth, universal and "deep equilibrium"
   transformers, and latent-reasoning language models (Coconut, pause tokens, Quiet-STaR,
   recurrent depth, reinforcement learning for reasoning), are made to **keep improving with
   more iterations instead of converging early**. Rank the candidate fixes for our setting by
   expected effect and cost, and say what each predicts we would see.
2. For P2-P4: propose training objectives that make extra compute (loops) and memory useful
   with supervised chess data, and say which require reinforcement learning.
3. For P5-P6: the most compute-efficient route to strength at 3-10M parameters and about 100M
   positions, with evidence from the literature (searchless chess models, AlphaZero and Leela
   distillation, policy-improvement targets).
4. For P8: practical training tricks for dynamic-depth loops on GPUs (bucketing, unrolling,
   memory) and for small budgets.
5. For P9: how to measure "reasoning" convincingly in a chess model.
6. Flag anything in our setup that looks like a mistake.

Please cite sources (paper titles, arXiv IDs) for each claim, and separate established results
from speculation.
