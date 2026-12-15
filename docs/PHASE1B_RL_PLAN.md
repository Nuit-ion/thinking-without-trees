# Phase 1b (draft): train the Thinker on winning, with a free scratchpad

Status: draft for review, 2026-12-15. Nothing here is built yet.
The starting model below (probe 4) may be replaced by the baseline with loops added:
`PHASE1C_RETROFIT_PLAN.md`.

## Why

Five Phase 1 runs graded the model on matching Stockfish's move. Under that grading, once
the model has its best guess, more loops earn nothing, so every design settled early:

| Run | What was added | Loops stop helping at | Best accuracy, depth matters |
|---|---|---|---|
| Pilot 1 | 4-layer core | k = 4 | (not measured) |
| Probe 2 | 1-layer core, noise start | k = 4 | (not measured) |
| Probe 3 | residual core, depth-matched targets | k = 4 | 24.7% (control) |
| Probe 4 | scratchpad, line graded vs Stockfish | k = 8 | 27.8% |
| Probe 5 | probe 4 + imagined board graded | k = 8 | 27.3% |

The model was always free to think as it liked: the loop state is 68 tokens of free working
memory, and probe 4's control had an ungraded scratchpad. Freedom was never missing; a reason
to keep thinking was. Supervising *how* it thinks (the line, the board) bought a little, at
the cost of deciding for the model what thinking should look like.

This phase does the opposite: no grading of the notes or the line at all, and a reward for
**winning**. That is how language models learned to reason (DeepSeek-R1-Zero: reward on the
final answer only, no grading of the reasoning). The reward has no ceiling: a label the model
already reaches by k = 8 stops paying, a won game does not.

## Design

### Model
Probe 4's architecture and weights (`data/runs/thinker_scratch_probe`, 3.53M parameters, our
best Phase 1 model): residual 1-layer core, 8 scratchpad slots, a note written every 2 loops.
The line loss is switched off (`pv_weight` 0): nothing says what the notes should contain, so
the model may keep, change or ignore their meaning. The notes stay differentiable, so the
reward's gradient reaches them through the move the model plays.

Option B (free notes): replace the move-shaped note (a mix of move embeddings) with a free
vector from a learned write head. Freer, but the write head starts from scratch.

### Games
- **Start positions:** half from the 8-ply opening book (`data/eval/book_8ply.epd`), half from
  middlegame positions in the training shards (more variety, shorter games). Both colours.
- **Loop count:** drawn per game from {2, 4, 8, 16, 32}, so every k is trained on its own
  games, and the result at each k can be compared.
- **Moves:** sampled from the policy over legal moves (temperature 1), so the model explores.
- **Opponents:** a pool of
  - earlier snapshots of the model itself (self-play league, refreshed every ~30 min);
  - Stockfish 19 at 30, 100 and 300 nodes, with the rung chosen so the model scores about
    30-70% (a game it always loses or always wins teaches nothing).
  Never full-strength Stockfish.
- **Ending a game:** only by the rules: checkmate, stalemate, repetition, the 50-move rule or
  too little material, plus a draw at 300 plies. Stockfish never scores a game. (Changed
  2026-12-15: the first draft had it judge positions after 60 plies, which would have brought
  back the bias this phase removes. A plan Stockfish dislikes must be allowed to play out and
  be paid if it wins.) Games are longer, so the games-per-hour figure below is too high.

### Learning (policy gradient with a baseline)
For each move t the model made, in a game with result z (1 win, 0.5 draw, 0 loss, from its
side) and loop count k:

    advantage   A_t = z - V(s_t, k)                    (V = the value head's win probability)
    loss        L   = -A_t * log pi(a_t | s_t, k)       (play moves that led to wins more often)
                      + c_v * CE(value head, z)         (learn to predict results)
                      + beta * KL(pi || pi_start)       (stay near the starting policy: optional)
                      - c_H * entropy(pi)               (keep exploring)

PPO-style clipping (ratio between the policy that played and the one being trained, clipped at
1 +- 0.2) keeps updates stable when the training weights are a little newer than the ones that
played. Training batches group moves by k. Up to 16 loops get gradient; for k = 32 the
earlier loops run without it (truncated backprop, as in pilot 1 and probe 2).

The KL term is a safety rail, not guidance about thinking: it only stops the policy drifting
into nonsense early on. It also pulls the model toward the Stockfish-taught moves it started
with, so beta starts small (0.01) and goes to zero during the pilot.

## How we will know

- **The gate (unchanged):** Elo rises steadily from k = 4 to k = 32. Measured as a gauntlet
  against Stockfish rungs (`scripts/run_ladder.py`, opening book, both colours, ~400 games per
  k), Elo with 95% intervals. Pass: k = 32 at least 50 Elo above k = 4, intervals not
  overlapping, and k = 16 in between.
- **Does it learn at all:** Elo at k = 8 against the starting model's.
- **Does it use the notes:** the same games with the scratchpad wiped at every write. If the
  score barely drops, the model is not using it.
- **Move quality:** `scripts/eval_depth.py` (accuracy against the deepest answer by k), to see
  whether winning also moves it toward or away from Stockfish's choices.

## Cost

Measured: Stockfish at 30-300 nodes takes 1.2-1.6 ms per move on one core, python-chess
included. Modal's A100 with 8 CPU cores and 32 GB costs about $2.75 an hour (from the probe
runs' bills).

Estimated, to be checked in the pilot:
- **GPU:** a training step (1,024 positions, 16 loops, forward and backward) took ~0.27 s,
  so forward-only play is ~11,000 positions/s at k = 16 and ~20,000 at the mixed k above.
- **CPU:** with 6 worker processes, ~4,000-5,000 Stockfish moves/s and ~30,000 python-chess
  moves/s.
- **Together:** roughly 50-100 games/s, i.e. 200,000-350,000 games an hour, about half the
  GPU time playing and half training.

How many games RL needs to show a k-effect is unknown; policy gradient without search is not
sample-efficient, which is why the plan starts with a pilot and has stop points.

| Step | What | Cost |
|---|---|---|
| 0 | Probe 4 on the Stockfish ladder at k = 2, 8, 32: the "before" curve. Local CPU with cutechess | $0 |
| 1 | Build: batched game generator (many games in parallel, Stockfish process pool, adjudication), RL trainer, Modal mode "rl", tests; a tiny local run | $0 (1-2 days of building) |
| 2 | Pilot, 1 hour on an A100: games/hour, stable training, any rise in score | ~$3 |
| 3 | Main run, up to 6 hours, checkpoint every hour, Elo-by-k every 2 hours; stop early if no k-effect appears by hour 4 | up to ~$17 |
| 4 | Evaluation: ladder by k, wiped-notes ablation, eval_depth. Local CPU | $0 |
| (1b) | Only if step 0 shows the base too weak to score against even 30-node Stockfish: train probe 4's architecture longer on the full line data first (~30k steps) | ~$8 |

Total: ~$20, or ~$28 with step 1b: most of a month's ~$30 Modal budget.

## Risks

- **Weak start.** R1-Zero started from a large pretrained model; ours plays at 37% move
  accuracy. Self-play still gives balanced games, and step 1b is the fallback.
- **No reason to think longer may still be found.** Winning removes the label's ceiling, but
  the model only benefits from more loops if loops can find better moves. If the Elo-by-k curve
  stays flat after the main run, the cause is the architecture's ability to compute with loops,
  not the objective: a clean answer either way.
- **Notes are continuous.** R1-Zero's reasoning was sampled text, which RL explores directly.
  Our notes are vectors that RL shapes only through the moves played. Option B does not change
  this; sampling discrete notes would, at the cost of a harder optimisation.
- **Instability:** collapse to one opening, draws by repetition, entropy collapse. Mitigated by
  clipping, the entropy bonus, the KL rail, varied start positions and the opponent pool.
- **Compute:** if throughput is far below the estimate, the pilot shows it for ~$3.

## Decisions for the user

1. Notes: probe 4's move-shaped notes, unsupervised (recommended: they start with a working
   channel), or option B, free vectors.
2. The KL safety rail: small (recommended), or none.
3. Opponents: self-play plus low Stockfish rungs (recommended), or Stockfish only.
4. Budget: pilot ~$3, main run up to ~$17, step 1b ~$8 only if needed.
