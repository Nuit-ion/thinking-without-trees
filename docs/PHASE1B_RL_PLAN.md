# Phase 1b: train the Thinker on winning, with a free scratchpad

Status: 2026-12-15, the twin's pilot is done (+31 Elo); the loop model's stopped at round 25 of 36 when
the Modal budget ran out, so the main question is still open. The section below is what was
built. The rest is the original draft, kept for its reasoning; where they differ, this section wins.

## What was built (`chessr/rl.py`, `scripts/train_rl.py`)

Two models get the same training: the loop model at 8 loops (`configs/rl_loops.json`, from probe 7)
and its no-loop twin (`configs/rl_twin.json`). Each round adds 2,048 finished games and trains once
on every move in them; the pilot is 36 rounds, about 74,000 games per model.

- **The only teacher is the result:** 1, 0.5 or 0, by the rules of chess. No Stockfish label, no pull
  toward the starting policy (the draft's KL rail is dropped), no loss on the notes. What limits
  each round is PPO's clip and an early stop when the policy has moved far enough.
- **Credit for moves:** a move is judged by how much better things then went than the model's own
  value head expected, fading over later moves (GAE, lambda 0.95). The value head started from
  Stockfish's evaluations but is now trained on what actually happened. The first two rounds train
  only the value head, with the rest of the network frozen.
- **Opponents:** half self-play (current model, both sides' moves are used), half Stockfish 19 at 30
  to 3,000 nodes, drawn mostly where the score is closest to even. No league of old snapshots yet.
- **Start positions:** half openings, half balanced positions from the training data. None is an
  opening from the evaluation book.
- **Variety:** moves are drawn at temperature 0.5: the top move about 75% of the time.
- **Repetition input:** the model is told when the current position has occurred before in the game.
  It starts with no effect on play. Nothing else about draws is hinted at.
- **Not built:** notes that last from move to move. They need training on stretches of games rather
  than single moves; worth it only if the pilot shows learning.

**Checked:** on four positions with a mate in one, playing real games and seeing only who won, a tiny
model goes from 8% to 100% wins within 14 rounds, at 1 and at 3 loops (`tests/test_rl.py`).

### Pilot: pass marks, set before training

50,000 games each with the best move always played, against Stockfish 19 at 100 and 300 nodes, same
openings as before. Starting point: the loop model is 14.8 Elo below the twin.

1. **It learns:** the twin gains at least 10 Elo over its own start.
2. **Winning rewards thinking (the main question):** the loop model gains at least 10 Elo more than
   the twin does, with the interval clear of zero.
3. **Not just tricks against weak Stockfish:** puzzle accuracy does not fall by more than 1 point for
   either model. These opponents also appear in training, so this is the guard against overfitting
   to them.

A pass on 2 would still leave the loop model near the twin, not above it: it says the direction is
right and a longer run is worth paying for. If 1 fails, the method or the amount of play is at
fault and 2 says nothing.

**Cost (estimate):** loops about an hour, twin about half an hour, 100,000 evaluation games about 12
minutes: $5 to $6.

### Pilot results (2026-12-15)

**The twin (no loops), 36 rounds, 73,824 games, 14 minutes on an A100:**

| | Before | After |
|---|---|---|
| Stockfish 19, 100 nodes | +56 Elo | +86 |
| Stockfish 19, 300 nodes | -67 | -35 |
| Both, paired by opening | | **+31.0** [27.2, 34.8] |
| Against its old self, 25,000 games | | **+34.7** [31.3, 38.0] |
| Our puzzles | 58.2% | 56.5% |
| DeepMind's puzzles | 76.7% | 74.6% |
| Held-out positions, all / depth matters | 55.0 / 40.7% | 54.3 / 40.5% |
| Draws by repetition or stalemate while clearly ahead | about 1,600 | 868 |

1. **It learns: passes** (+31, the mark was +10). All the supervised training of the same day had
   added about 28.
2. **Winning rewards thinking: fails.** The loop model gained 1.2 Elo more than the twin, not 10 (below).
3. **Puzzles: fails** (-1.7 and -2.1 points, the mark was 1). The match against its old self, an
   opponent it never trained on, shows the gain is not just a knack for weak Stockfish, so it looks
   like a trade: better ordinary play, slightly weaker tactics.

**The loop model (k = 8), 36 rounds, 73,848 games.** The first 25 rounds ran on Modal, the last 11 and
the test games on Lightning AI (`cloud/lightning.py`). 50,000 games per version, the same 12,500
openings for all four (`scripts/arena_gains.py`):

| | Before | After | Gain, 95% interval |
|---|---|---|---|
| Twin, no loops | -5.8 | +25.2 | +31.0 [27.3, 34.6] |
| Loops, k = 8 | -20.5 | +11.6 | +32.1 [28.5, 35.7] |
| Loops minus twin | -14.7 | **-13.6** [-17.2, -10.1] | **+1.2** [-3.9, +6.3] |

(Elo against Stockfish 19, the mean of 100 and 300 nodes.)

- Against its old self, 25,000 games: +30.5 [27.2, 33.8]; the twin's figure was +34.7 [31.3, 38.0].
- Draws by repetition or stalemate while clearly ahead: about 1,580 before, about 920 after. The twin improved
  as much, so this comes from learning from wins, not from the loops.

- Training scores of the last eleven rounds (26-30, then 31-36; moves sampled, so a rough guide): twin
  54.8 / 37.9%, then 56.2 / 39.0% at 100 / 300 nodes; loops 51.8 / 35.2%, then 52.7 / 36.5%. The twin
  had not levelled off.
- Puzzles (mark 3) were not measured for the loop model; mark 2 had already settled the question.

**Reading.** Learning from wins works, and works the same with and without loops. The interval rules
out the 10 Elo advantage that would have justified a longer run of the loops. It covers the luck of
the games, not of training: there is one training run per model. Together with probes 6 and 7, loops
have now failed to beat a single pass under both kinds of teaching, imitation and winning, in a
model of this size, at 3.3 times the compute. Keeping the notes from move to move was conditional on
this mark, so it is not being built.

**Changed during the pilot, before any counted round:** learning rate 1e-5 (3e-5 hit the safety stop
after 13 updates) and value weight 0.02 (at 0.25 the forecast's gradient in the shared layers was
twice the policy's).

**The overspend.** The pilot was priced at $5 to $6 and cost $13.8; about $9 of it was idle GPUs. At
exit Python waits for queued messages to be read, so every crashed or finished training job hung
with its GPU on. Fixed in `chessr/arena.py` and tested (`tests/test_arena.py`); the cloud job now also
kills a command that is over its time limit, silent for 15 minutes, or finished without exiting
(`tests/test_cloud_shutoff.py`).

### Long run of the twin: plan and pass marks, set before training (2026-12-15)

The no-loop model was still improving when the pilot ended, so it continues from there for about an
hour on one A100, up to 180 rounds (370,000 games, five times the pilot): `configs/rl_long.json`,
`cloud/lightning.py --job long`. Three things change:

- **A quarter of the games start at a tactic** (`scripts/make_tactic_starts.py`): 100,000 Lichess
  puzzle positions rated 1000-2400, the model to move, never told the solution. This is for the 2
  points the pilot lost on puzzles. No position from either puzzle test set is among them.
- **Other opponents than the test's:** Stockfish 19 at 60, 200, 500, 1,000 and 3,000 nodes; the test
  stays at 100 and 300. As before, most games go to the settings nearest an even score, so opponents
  get stronger as the model does.
- The optimizer starts fresh: the pilot did not keep the twin's.

Pass marks, against today's twin (`rl_twin`):

1. **Stronger:** at least +30 Elo on the 50,000 paired games, interval clear of zero.
2. **Puzzles:** neither set falls by more than half a point (56.5% ours, 74.6% DeepMind's). Training
   now includes positions of this kind, so a rise shows the tactical starts work on unseen puzzles of
   the same kind, not more than that.
3. **A 25,000-game match against today's twin** must agree with 1 in direction.

Cost: about 80 minutes of one A100, never more than 82.

**Results (same day).** 88 rounds, 180,413 games: rounds were slower than assumed and training was cut to
44 minutes to keep the cost limit. The A100 cost 5.68 credits an hour, not the 2.71 listed; about 6 credits.

| | Before (`rl_twin`) | After (`rl_long`) |
|---|---|---|
| Stockfish 19, 100 nodes | +85.7 Elo | +103.7 |
| Stockfish 19, 300 nodes | -35.3 | -12.6 |
| Both, paired by opening | | **+20.3** [16.7, 24.0] |
| Our puzzles | 56.5% | 57.6% |
| DeepMind's puzzles | 74.6% | 75.6% |

1. **Stronger: fails.** +20, the mark was +30. The gain is real but shrinking: 2.4 times the pilot's games
   brought two thirds of its Elo.
2. **Puzzles: passes.** Both sets rose by about a point. Tactical starts, new opponents and more games came
   together, so which one did it is not known.
3. **Not played:** the machine was stopped, on request, before the match against the old version.

More of the same training is not the best use of the remaining budget. What comes next: docs/IMAGINATION.md.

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
