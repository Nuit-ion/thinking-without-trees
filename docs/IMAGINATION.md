# Does the model need to see the future? A test with perfect imagination (2026-12-15)

## Why

Eight training runs have now given the model thinking loops, and wherever a fair comparison with a
single pass was possible, loops did not beat it (docs/PHASE1_PLAN.md, PHASE1B_RL_PLAN.md, PHASE1C_RETROFIT_PLAN.md). Probe 5 measured a
likely reason: asked to picture the board after its own moves, the model had all 64 squares right
19.7% of the time after one half-move, 2.5% after two and 0.5% after three. Loops gave it time to
think, with nothing new to think about.

Before building a part that learns to picture the board, this asks whether it would be worth it: what
does the *same* model gain if the picture is perfect?

## The test (`chessr/lookahead.py`, `scripts/eval_lookahead.py`)

The model (`rl_long`, 10.5M parameters, no further training) names its most likely moves. The real
rules show the board after each one; the same model supplies the opponent's likely replies and judges
what it sees. It plays the move with the best outcome after the worst of those replies, plus a little
trust in its first look.

This is a tiny explicit search, used as a measuring stick. It is not the design we are after, which
must do this inside the network, without the rules at play time.

## Results

Agreement with the deepest known move, 4,096 held-out positions. The trust setting was chosen on
the first half; these numbers are from the second half (1,158 of its positions are "depth matters").

| | All | Depth matters |
|---|---|---|
| One look | 53.5% | 40.4% |
| 4 candidates, only the board after its own move | 55.3% | 41.5% |
| 4 candidates, plus the likely reply | 57.1% | 43.4% |
| 4 candidates, 2 replies, 3 half-moves | 57.6% (+4.2 +- 0.8) | 44.9% (+4.5 +- 1.1) |

The best move is among its first 4 candidates 87% of the time, and is its first choice 53% of the time.

Games against itself with one look, 200 openings with both colours, best move always played:

| Look-ahead | Boards judged per move | Score | Elo, 95% interval |
|---|---|---|---|
| 3 candidates, 1 reply, 2 half-moves | up to 7 | 87.1% | **+332** [298, 372] |
| 4 candidates, 2 replies, 3 half-moves | up to 21 | 91.6% | **+416** [370, 470] |

All training since the baseline together added about 80 Elo.

**Limits.** Games between relatives exaggerate differences, so the gain against Stockfish may be
smaller; it has not been measured. The deeper setting was picked from the table of positions above, so its
position score is slightly flattering; its games are independent of that. The look-ahead also costs up
to 7 or 21 times the compute. And perfect pictures are the ceiling: a learned one will be worse.

**Reading.** The model's judgement is already good enough to profit from seeing a few boards ahead.
What is missing is the ability to see them, and one reply is most of the gain.

## Step 1: a part that learns to picture the board (plan, 2026-12-16)

**The part.** `rl_long` is cut in two and frozen: its first blocks turn a board into an inner state z,
the rest judge that state (move and win probability). Between them goes a new module

    z' = T(z, move)

which must turn the state before a move into the state the first blocks would have produced for the
board after it, seen from the other side. Nothing in it knows the rules: it gets the state, with marks on the
move's from and to squares, and a few transformer blocks. Applied to its own output it imagines several
half-moves ahead. A small readout, also trained, says what a state looks like: the 64 squares, castling,
en passant, the 50-move clock, and which moves are legal there (needed later, when the model must
choose replies without a chess program).

**Practice data.** Lines of 4 half-moves from real positions, made during training with python-chess: random
legal moves, with captures, promotions, castling and en passant oversampled. No Stockfish, no labels.

**Graded on**, after every half-move of its own imagined line: the readout against the true board, the
state against the true state, and the frozen judge's reading of both.

**Pass marks, set before training.** All 64 squares right, on held-out lines, imagining from its own
previous picture each time:

1. at least 99% after 1 half-move;
2. at least 95% after 3.

Measured on random lines and, separately, on lines of the model's own likely moves; both must pass. Probe 5
had 19.7% and 0.5%.

Step 2 (free, on the local computer) then repeats the games above with the learned pictures instead of the
rules: at least 200 of the 332 Elo must remain. Step 3, training the whole thing on winning so that it learns
what to imagine, comes only after both, with its own plan and price.

## Step 1: result (2026-12-16) — passed

Trained on two free Kaggle T4s: three 12-minute trials of where to cut the frozen model, then the best (after
2 of the 12 blocks) for 158 minutes: 13,356 steps of 512 lines, 6.8 million practice lines. The new module has
3.3M parameters.

All 64 squares right, imagining from its own previous picture (8,192 held-out lines per set):

| Half-moves ahead | 1 | 2 | 3 | 4 | 5 | 6 | Mark |
|---|---|---|---|---|---|---|---|
| Random lines | 100.00% | 100.00% | 100.00% | 100.00% | 99.99% | 100.00% | 99% at 1, 95% at 3 |
| The model's own likely moves | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 99% at 1, 95% at 3 |

Probe 5, before: 19.7% after 1, 0.5% after 3.

**Second opinion** (`scripts/check_imagination.py`, its own grading code, python-chess's boards): 512 lines of 30
random half-moves from real positions that were not practised on, and 512 from positions reached by random games:
every board right at every distance from 1 to 30, though training only went 4 deep. The old
board or another line's board would score 0%. One move of each kind: all 300 of 300 right for castling, captures,
quiet moves and each promotion; en passant 212 of 216.

**Where it is not perfect yet.** The picture's squares are right, but the frozen judge does not read it exactly
like the real board: after 3 imagined half-moves it picks the same best move 91% (random lines) / 88% (own likely
moves) of the time, and its win chance is off by 1.3 / 1.5 points on average. The list of legal moves is entirely
right in about 99% of the test positions, 91 to 99% in the second opinion. Whether this costs playing strength
is step 2's question. Not shown here: that the model gets stronger, or that it chooses for itself what to
imagine. One training run.

Trials after 12 minutes, whole board right after 3 half-moves (worse set): cut after 4 blocks 99.4%, 2 blocks
99.5%, 0 blocks 50.4%.

Copy of the module: `data/runs/imagine_gpu/winner` (not in git).

## Step 2: do the learned pictures win games? (plan, 2026-12-16, written before any game)

The games above again, with everything after the first candidate moves coming from the model itself
(`chessr/dreamer.py`): the module pictures each next board, its readout lists the possible replies, the frozen
judge evaluates the picture. Still from outside: the real board on the table and its legal moves (the one-look
opponent has those too), and a memory of the boards already seen in this game, compared with the picture to
notice a third repetition.

**One addition.** The judge never met a finished game and scores stalemate like checkmate (median 3% for the side
that cannot move). A small readout "is the side to move in check?" was trained on pictured boards (40,000
examples, this computer; 99.98% right on left-out ones). When the picture allows no reply: in check means lost,
otherwise a draw. On 200 checkmates it says lost 186 times and misses 14 (it pictures a reply that is not there);
on 200 stalemates it says draw 200 times.

**Games.** Same 200 openings, both colours, same opponent (itself with one look), same settings and trust as
before; nothing is tuned on games. Pass mark: 3 candidates, 1 reply, 2 half-moves must score at least +200 Elo
(with the rules: +332). The deeper setting, 4 candidates, 2 replies, 3 half-moves (with the rules: +416), is
played too, for information.

## Step 2: result (2026-12-16) — passed

3 candidates, 1 reply, 2 half-moves, 400 games (200 openings, both colours) against itself with one look:

| Who shows the next boards | Won | Drawn | Lost | Score | Elo, 95% interval |
|---|---|---|---|---|---|
| The rules (perfect) | | | | 87.1% | +332 [298, 370] |
| **The model itself** | 301 | 72 | 27 | 84.3% | **+291** [256, 330] |

Pass mark +200: even the low end is above it. On the same openings, the learned pictures come out 41 Elo behind the
rules, interval [-89, +7], so a small loss is likely but not certain. Positions agree: on 2,048 held-out ones the
best known move is found 53.5% of the time with one look, 56.7% with the rules and 56.2% with its own pictures.

**Limits.** The opponent is the same model, which exaggerates gains; nothing has been measured against Stockfish
yet. The look-ahead judges up to 7 boards per move against 1, so part of the gain is paid for in compute. And
the pattern of what to imagine is still fixed by hand: 3 moves, 1 reply each. That is step 3.

**The deeper setting**, played for information: 4 candidates, 2 replies, 3 half-moves, same 200 openings.

| Who shows the next boards | Won | Drawn | Lost | Score | Elo, 95% interval |
|---|---|---|---|---|---|
| The rules (perfect) | | | | 91.6% | +416 [372, 470] |
| **The model itself** | 343 | 50 | 7 | 92.0% | **+424** [379, 478] |

No loss from imagining is visible here (difference +9 [-59, +74]), and the deeper look is worth 133 Elo [77, 193]
more than the small one, for up to 21 judged boards per move instead of 7.

## The dreamer against Stockfish 19 (plan, 2026-12-16, written before the games)

Twins exaggerate gains, so the same dreamer (3 candidates, 1 reply, 2 half-moves, trust 0.03, nothing changed)
plays Stockfish 19 at 300, 100 and 1,000 nodes per move: 200 openings with both colours, 400 games per level.
`rl_long` with one look plays the same games in the same program, and its 50,000 earlier games check that this
program agrees with the fast arena (`scripts/play_stockfish.py`). No pass mark: the question is how much of
+291 is left against an unrelated opponent.

Added before any of these results were seen: the deeper dreamer (4 candidates, 2 replies, 3 half-moves, trust 0.02)
plays the 300-node level too.

### Result at 300 nodes (2026-12-16); the rest was stopped to work on improving the model

400 games each, same 200 openings (these are harder than average for us: in its 50,000 earlier games one look scored
48.2%, on these openings 40.8%).

| Player | Won | Drawn | Lost | Score | Elo against Stockfish 19 at 300 nodes |
|---|---|---|---|---|---|
| One look | 108 | 132 | 160 | 43.5% | -45 [-72, -19] |
| Small dreamer | 233 | 102 | 65 | 71.0% | **+156** [125, 187] |

Dreaming is worth **+201 Elo** [162, 242] against an unrelated opponent. Not played: 100 and 1,000 nodes, the
deeper dreamer, the rated levels (`scripts/rate_player.py`, ready).

**Where the dreamer still loses points** (its own turns, judged by Stockfish at 20,000 nodes): 79% of the win chance it gives
away goes in small slips of under 20 points, 21% in bigger blunders; 43% goes with 13 to 24 pieces on the board.
Draws by the 50-move rule are not thrown-away wins: 57 of 57 ended level, usually with 3 pieces left. Repetitions
partly are: 20 of 32 had been worth three pawns or more at some point.

## Step 3a: learning from its own dreams (plan, 2026-12-16, written before any training)

Dreaming picks better moves than the first look does (+201 to +424 Elo). So the dream can teach the first look, and a
better first look makes better dreams: repeat. Nothing comes from Stockfish's judgement; it is only an opponent.

**Each round** (`chessr/dreamlearn.py`, `scripts/train_dreams.py`)

1. *Play.* Games from the varied starts used before, half against itself, half against Stockfish 19 at levels near an
   even score. Every move of the model is dreamt: 4 candidates, 2 replies, 3 half-moves.
2. *What the dream found.* The choice rule so far, best of (worst outcome + trust x log policy), is the peak of the
   softened policy softmax(log policy + outcome / trust). That whole distribution is the lesson for the first look;
   moves not dreamt about count as average. Moves are drawn from it, so games vary.
3. *Who won.* The judge's win probability learns a mix of what the dreams along the game found and the game's result
   (the lambda-return used before, with the dream's value in place of the first look's).
4. *Imagined boards too.* Half of the lessons are given on the real board, half on the same board as pictured from up
   to 3 half-moves earlier, so that the judge reads pictures as well as it reads boards.

**What changes.** Only the judge: the last 10 blocks and the two heads. The eye (2 blocks), the imagination and its
readers stay frozen, so the pictures stay as accurate as they are.

**Pass mark.** One match, 400 games on the usual 200 openings, small dream on both sides: the new dreamer must
beat the old one by at least +50 Elo, with the whole 95% interval above 0.

**What could go wrong.** The first look may absorb the dream and the dream then adds less; the dream's own mistakes
are taught along with its finds; and the pattern of what to dream about is still fixed. Letting the model choose that
is the next step (3b).

**The run** (set before it started): one L4 on Lightning AI, 10 hours, about 8 credits; measured there: 400 dreamt moves
and 2,500 lessons per second. Rounds of 1,024 games, lessons of the last 4 rounds, each used about 1.5 times per round played.

### Step 3a: result (2026-12-17) — did not work, stopped after 24 of about 140 rounds

Check at round 20 (19,481 games, about 1.4 million lessons): 600 games with one look each, new against old: 47.3%,
**-19 Elo** [-40, +2]. Stopped there, about 1.7 of the planned 8 credits spent. The deciding match of dreamers was not
played, so the pass mark was not reached.

**Why**, on 1,536 held-out positions with a deep known best move:

| | Best move first | Probability on the best move | Uncertainty (entropy) |
|---|---|---|---|
| Old model, first look | 52.4% | 50.2% | 0.62 |
| The lesson (old model's dream) | **57.7%** | 55.7% | 0.42 |
| New model, first look | 53.0% | 46.8% | 0.87 |
| New model's dream | 57.3% | 55.2% | 0.49 |

The lessons were good, but they were not learned: on new positions the model is no closer to the dream's choice (76% the same,
79% before) and mostly became less sure of itself. A likely reason, not proven: this first look was already trained on
36 million positions with much better labels (about 100% right by the same measure, against the dream's 58%), so what
it still gets wrong it cannot see at a glance, and a dream finds it only by looking. More rounds or faster learning
might still change this; nothing here suggests it.

**A first try at a learned planner** (a small network choosing among the dream's outcomes instead of the fixed rule,
3,300 training positions, 5-fold): 57.4% against the rule's 58.0% (-0.6 +- 0.5). No gain from so little data and only
win chances as input. The best move is among the 4 candidates 88% of the time, so there is room.

## Step 3b: a planner that reads its dreams, with and without a scratchpad (plan, 2026-12-17, before any training)

**The part.** The dream stays as it is (4 candidates, 2 replies, 3 half-moves: 20 imagined boards). Today a fixed rule turns
it into a move: best of (worst outcome + trust x log policy). The planner, a small transformer, reads the real
board and the imagined ones as the judge sees them, with their win chances, and adds a correction to the rule's score of each
candidate. The correction starts at zero, so it starts out playing exactly by the rule. Everything else is frozen.

**Three versions, same size, trained side by side on the same positions in the same order:**

- A: no scratchpad;
- B: a scratchpad of 8 notes it writes and reads while deciding, wiped after every move;
- C: the same, but the notes stay for the model's next move, through the whole game. (Asked for by the project's
  owner: some moves only make sense some time later.)

**Lessons.** Stretches of 8 consecutive own moves from `rl_long`'s 50,000 saved games. Stockfish 19 (40,000 nodes, 5 best
moves) says what each move is worth. This is the same kind of knowledge the first look was trained on; learning from
winning comes after, if this works. Games from the first 1,000 openings, which include the match openings, are held out.

**Marks, on held-out games:**

1. *Planner:* the best of the three finds the best move at least 2 points more often than the rule does, with the 95%
   interval above 0. Otherwise no games are played and this stops.
2. *Scratchpad:* C beats A and B, interval above 0, overall or on the moves where a quick search (depth 6) and the
   full one disagree. Those are the moves that only make sense later.

Also reported: the average win chance given away per move. Limit: 2 credits.

**A caution.** The board itself holds everything the rules need, so in theory notes from earlier moves add nothing a
perfect thinker could not work out again. They can still help a small one, by saving it work. That is what C tests.

### Step 3b: result on held-out games (2026-12-17) — planner passed, scratchpad did not

800,000 positions, 8,231 steps, 110 minutes on an L4, about 1.5 credits. Graded on 1,984 stretches (15,872 positions)
from held-out openings:

| | Best move | Best move, "late" positions | Win chance given away per move |
|---|---|---|---|
| First look | 51.7% | 37.0% | 1.72 |
| The fixed rule | 54.9% | 38.1% | 1.34 |
| **A: no scratchpad** | **57.1%** | **39.8%** | 1.21 |
| B: scratchpad, wiped | 56.2% | 38.6% | 1.24 |
| C: scratchpad, kept | 56.9% | 39.5% | **1.20** |

- *Planner mark, passed:* A against the rule +2.18 points [+1.64, +2.74]. Barely over the 2 points asked for. (C: +1.99 [+1.43, +2.55].)
- *Scratchpad mark, failed:* C against A -0.19 [-0.61, +0.23]; late positions -0.35 [-1.07, +0.41]. Keeping notes is better
  than wiping them (+0.68 [+0.21, +1.12]), but no better than having none. The gap does not grow along the 8 moves either.
- Not tested: notes kept for longer than 8 moves, notes trained on winning instead of on single moves, other sizes; one
  training run each. The lessons here reward each move on its own, which gives a long plan little to be rewarded for.

**The one match** (set before it is played): A against the fixed rule, both choosing from the same dream (4 candidates, 2
replies, 3 half-moves), 600 games from the first 300 openings with both colours, on this computer. Passed if the planner
is ahead with the whole 95% interval above 0. Two points of best moves should be worth some tens of Elo at most.

The first attempt ran out of memory on this computer after 177 games and was thrown away unread; the match is played again from
the start, same 600 games, on the L4 (bfloat16 for both sides, which share every dream).

**The match: passed.** Planner against the fixed rule, same dreams, 600 games: 212 won, 226 drawn, 162 lost, 54.2%,
**+29 Elo** [+7, +50]. They chose differently in 23% of positions. A third of the games (194) ended by repetition. One match
between close relatives; not measured against Stockfish.

So the best player is now `rl_long` + imagination + planner A, with the deep dream.

## Step 3c: the planners learn from winning (plan, 2026-12-17, before any training)

Two planners continue from step 3b, side by side: A without a scratchpad and C with one that is kept through the game. The eye,
the imagination, the judge and the planners' way of reading a board stay frozen.

**Games.** Half of them A against C, half against Stockfish 19 at levels near an even score (A and C equally often). Every
move is dreamt (4 candidates, 2 replies, 3 half-moves); the planner draws one of its 4 candidates, mostly its favourite.

**Lessons.** The result of the game, nothing else from outside (PPO, as in the earlier learning from wins). A small critic in each
planner predicts the result, so that a move is credited with what changed after it, over some 30 own moves (lambda 0.97). C learns
on stretches of 8 own moves, starting from the notes it really had there, so notes can be rewarded for what they lead to; A gets
the same stretches.

**Marks** (best move always played, both sides choosing from the same dream, 1,000 games each):

1. *Learning from wins:* trained A or trained C beats the planner of step 3b (A before this training) by at least +20 Elo, with the
   95% interval above 0.
2. *Scratchpad:* trained C beats trained A, interval above 0.

**Limit:** 4 credits in all (about 5 hours of an L4). After the first hour or so both play 600 games against the planner they
started from. If neither is ahead there, the run ends.

**Expectation.** Learning from wins gave +20 to +31 Elo before, from 74,000 to 180,000 games. Here there are some 50,000 for two planners, so a
small gain or none is quite possible.

**Restarted once** (17 minutes in, before any match): at learning rate 2e-4 the policy moved past its limit (KL 0.02) after a dozen of some 200
updates per round, so most lessons went unused. Both planners start again from step 3b at 3e-5; the second part is shortened to stay
within 4 credits.

### Step 3c: the check after the first hour — both ahead, the run goes on

14 rounds, 10,424 games. 600 games each against the planner of step 3b, best move always, same dreams:

| | Won | Drawn | Lost | Score | Elo, 95% interval |
|---|---|---|---|---|---|
| A, no scratchpad | 37.0% | 38.2% | 24.8% | 56.1% | **+42** [+22, +63] |
| C, scratchpad kept | 36.0% | 41.7% | 22.3% | 56.8% | **+48** [+27, +69] |

### Step 3c: result (2026-12-17) — learning from winning passed, the scratchpad did not

51 rounds, 36,090 games, 3.1 million lessons, 3.2 hours of learning. Then 1,000 games per match (500 openings, both colours), best move
always, same dreams for both sides:

| Match | Won | Drawn | Lost | Score | Elo, 95% interval | Mark |
|---|---|---|---|---|---|---|
| A (no scratchpad) against the planner of step 3b | 381 | 379 | 240 | 57.1% | **+49** [+32, +66] | +20: passed |
| C (scratchpad kept) against the planner of step 3b | 389 | 385 | 226 | 58.2% | **+57** [+40, +75] | +20: passed |
| C against A | 355 | 285 | 360 | 49.8% | **-2** [-19, +15] | above 0: **failed** |

- **Winning teaches the planner.** Only its 3.2M to 3.5M weights learned; first look, imagination and judge stayed frozen.
- **Most of it came in the first hour** (+42 and +48 at the check). The gain since then is within the noise.
- **The scratchpad gives no measurable advantage.** In practice games, with random moves mixed in, C scored about 52% against A, but with best
  moves there is nothing. In games of 160 half-moves and more C scored 48.6% (182 games), so no sign of a long-game advantage either.
- A and C are equal; A is the simpler one and becomes the player to improve on.

**How they still lose** (Stockfish 19, 30,000 nodes a position, 100 lost games each of A and C; looked at after the matches, so a lead for the
next step and not a test; `scripts/find_collapses.py`):

- In 47% of the lost games a single move cost 0.3 or more of the expected score; in 79%, 0.2 or more.
- After these 94 collapses the model's own judge still sees an even game (median 0.48); Stockfish gives 0.07.
- The punishing reply was among the 2 dreamt replies in 67% of them, as often as after calm moves (69%). It is mostly dreamt and not recognised
  as dangerous: the dream ends after 3 half-moves, before the damage shows.
- The better move was among the 4 candidates in 61% (calm moves: 89%, where the played move is usually the best one, so not a fair comparison).

## Step 3d check: would longer dreams notice the danger? (plan, 2026-12-17, written before any numbers)

Nothing is trained. The frozen model dreams up to 9 half-moves ahead instead of 3 (`scripts/check_longer_dreams.py`).

1. **The 94 collapses, to understand them.** After the bad move, the model's judge looks at every position (a) along its own longer dream and
   (b) along Stockfish's best play (500,000 nodes). If it sees the damage in (b) but not in (a), the dream follows the wrong moves; if in neither,
   the judge is at fault and dreaming longer is the wrong idea. These moves were picked *because* the 3 half-move dream missed them, so they
   cannot show that longer dreams are better.
2. **Fresh positions, which decide.** One random own move of A from each of 2,000 games (1,000 against the start, 1,000 against C). Stockfish
   (60,000 nodes) values each of the 4 candidates. The fixed rule (worst reply, trust 0.02) chooses after 3 and after 7 half-moves, 2 replies.
   **Mark: after 7 half-moves it loses at least 10% less expected score per move, with the whole 95% interval of the difference above 0.**
   Other depths, and 4 replies instead of 2 (wider instead of longer), are shown for orientation only.

If the mark fails, longer dreams are not built as planned.

### Step 3d check: result (2026-12-18) — failed, longer dreams are not built as planned

**Fresh positions (2,000, one a game):** expected score given away per 100 moves, against the best of the 4 candidates.

| Choice | Given away | Better than now, 95% interval |
|---|---|---|
| First choice, no dream | 2.92 | -1.07 [-1.40, -0.75] |
| Fixed rule, 3 half-moves (now) | 1.86 | |
| Fixed rule, 5 half-moves | 1.94 | -0.09 [-0.31, +0.13] |
| **Fixed rule, 7 half-moves (the mark)** | 2.09 | **-0.24 [-0.50, +0.02]: failed** |
| Fixed rule, 9 half-moves | 2.33 | -0.48 [-0.78, -0.19] |
| Planner A, 3 half-moves | 1.53 | +0.33 [+0.19, +0.49] |

4 replies instead of 2 did not help either (3 half-moves: 1.92; 7: 2.16). Planner A gives away 18% less than the rule from the same dreams.

**The 94 collapses:** share of the bad moves the judge sees as bad (expected score 0.3 or less).

| Half-moves | Along its own dream | Along Stockfish's best play |
|---|---|---|
| 1 | 9% | 10% |
| 3 | 13% | 41% |
| 5 | 34% | 53% |
| 9 | 56% | 57% |
| 13 | | 65% |

- Longer dreams do show more danger, but also more false alarms: after 9 half-moves 32% of the bad candidates look clearly worse than at first,
  and 9% of the good ones, and there are almost five times as many good ones.
- The judge is a weak point: shown Stockfish's own punishing play, it still misses a third of the collapses 13 half-moves in.
- Looked at afterwards, a lead only: a small learned reader of the scores along the dream (cross-validated) gives away 1.58 with 3 half-moves
  and 1.51 with 7; the difference is within the noise (+0.07 [-0.11, +0.23]). It read scores, not the pictured boards.

So the dreams are not mainly too short; what is seen in them is judged too poorly. Next: a better judge.

## Step 4: a better judge for the dreams (plan, 2026-12-18, written before any training)

Step 3d showed that the dreams often reach the dangerous position but the judge does not see the danger there. Step 4
trains a **second judge that only scores dreamt boards**. Everything else stays as it is: the first look, the moves the dream
follows (the old judge's policy), what planner A reads (the old judge's last state). Only the win chances the planner gets
change.

- **Network:** a copy of the old judge (its 10 blocks and the value head), so at the start it judges exactly like the old one.
  It sees the board as the dream pictures it: the imagination's picture after 1 to 3 half-moves, or the real board at the root.
- **What it learns from:** positions from our own games (dreamers and planners, about 3,600 games) and from one-look games
  (`rl_long_50k`). From each, the dream is grown as in play (4 candidates, 2 replies, the best move after each reply: 21 boards),
  and Stockfish 19 values every board (30,000 nodes). The board the dream reaches is set up with the real rules, so the label
  is for the real board.
- **Kept apart:** every game behind the step 3d test (`wins_A_vs_start`, `wins_C_vs_A`), and any position that also appears in that
  test or among its 94 collapses. 3% of the remaining games are held out to stop training before it learns them by heart: the
  weights kept are those with the smallest error on them.
- **Where:** Kaggle's TPU (free hours); the same job also runs the test and the match.

**Marks:**
1. **Gate, on the 2,000 fresh positions of step 3d:** planner A choosing with the new judge gives away at least 10% less expected
   score per move than with the old one (1.52 per 100 moves), with the whole 95% interval of the difference above 0. If it fails,
   there is no match.
2. **Decides:** planner A with the new judge against planner A with the old one, same dreams otherwise, 1,000 games (500 openings,
   both colours, best move always): at least +20 Elo, with the whole 95% interval above 0.

Planner A learned with the old judge's win chances; if the new ones help in principle but confuse it, that shows as a gain for the
fixed rule but not for the planner. Then a short new round of learning from winning would be the next step, not part of this one.

### Step 4: result (2026-12-18) — the judge is far more accurate, but the gate failed

Run on one Lightning L4 instead (Kaggle's TPU queue did not move; about 2.2 credits, 165 minutes). Smaller than planned:
100,000 starting positions (all from our own dreaming games), dreams grown for all of them (2.0 million boards), and Stockfish
valued the boards of 20,000 of them in its 95 minutes (407,578 boards; 390,646 to learn from, 14,336 held out by game).

- **Accuracy:** squared error of the win chance on held-out games **0.0183 → 0.0085** (after 3 half-moves 0.0184 → 0.0083).
  The best weights came after 2.6 passes over the data; after that the held-out error rose while the training error kept
  falling (it began to learn the games by heart), and training stopped itself. More valued boards would help.
- **Mark 1, on the 2,000 fresh positions:** the judges disagree by 0.08 on average and planner A's move changes in 9.4% of positions.

| | gives away, old judge | new judge | gain (95% interval) |
|---|---|---|---|
| planner A | 1.56 per 100 moves | 1.62 | −0.07 [−0.19, +0.05] (−4%) |
| fixed rule | 1.91 | 1.76 | +0.15 [−0.04, +0.33] (+8%) |

**Mark 1 failed**, so no match was played. As the plan foresaw: the fixed rule leans the right way (not clearly beyond chance),
the planner does not. Planner A learned to read the old judge's numbers, quirks included; handed better numbers it reads them
less well. Next: let planner A learn from winning for a short while with the new judge, then the same gate.

## Step 4b: planner A relearns with the new judge (plan, 2026-12-18, written before any training)

Step 4's judge is twice as accurate, but planner A had learned the old judge's numbers. Here it learns from winning again, now
reading the new judge's win chances in every dream; nothing else changes.

- **Start:** planner A as step 3c left it (`plan_wins/A.npz`), and the new judge from step 4 (`judge.npz`, kept frozen).
- **Learning:** as in step 3c (same games against Stockfish at matched strength and against itself, same settings:
  temperature 0.15, learning rate 3e-5), one planner only, about 1.5 hours on one L4. The first round only re-fits its forecast of
  the result, since the numbers it reads have changed.
- **Mark 1 (gate), the same 2,000 fresh positions of step 3d:** the relearned planner with the new judge gives away at least 10%
  less expected score per move than planner A with the old judge, with the whole 95% interval of the difference above 0. If it
  fails, there is no match.
- **Mark 2 (decides):** relearned planner with the new judge against planner A with the old judge, 1,000 games (500 openings, both
  colours, best move always): at least +20 Elo, with the whole 95% interval above 0.

If it passes, the gain belongs to the pair (new judge and relearning together); this step does not split the two.

### Step 4b: result (2026-12-18) — failed, relearning did not make the planner use the better judge

One L4, 85 minutes in all (about 1.2 credits): 14 rounds of learning from winning (80 minutes, about 11,000 games), then the test.
The practice rating against Stockfish drifted from about 490 to about 525, within its usual noise.

| on the 2,000 fresh positions | gives away (per 100 moves) | gain over planner A with the old judge (95% interval) |
|---|---|---|
| planner A, old judge | 1.56 | |
| planner A, new judge (step 4) | 1.62 | −0.07 [−0.19, +0.05] |
| relearned planner, new judge | 1.69 | −0.12 [−0.29, +0.02] (−8%) |
| fixed rule: old judge → new judge | 1.91 → 1.76 | +0.15 [−0.04, +0.33] for the rule (+8%) |

**Mark 1 failed**; no match was played. The more accurate judge does not help the planner, not even after it relearns with it;
it leans the other way. A more accurate win chance on average is not the same as seeing the collapses: the next question is
whether the new judge sees the danger in step 3d's 94 collapses, which costs no training.

## Step 5: dream loops — the planner chooses where to dream next (plan, 2026-12-19, written before any training)

The user's design. Today the planner sees one dream of a fixed shape (4 candidates, 2 replies each, our best move after each
reply: 21 boards) and chooses. Now the dream runs in **loops**:

1. **Loop 0:** the dream as today; the judge values its boards, the planner reads them and scores the candidates.
2. **Each further loop:** the planner chooses one dream ending (a "leaf": a board at the end of a line, not yet continued)
   to dream further. From there the imagination plays the opponent's 2 most likely replies and our best move after each:
   4 new boards and 2 new leaves. The judge values them; the line's outcome is updated (the opponent picks the reply that is
   worst for us), so the candidate it belongs to may look better or worse now; the planner reads everything again.
3. After the chosen number of loops **k**, the planner picks the move.

What it can learn: where to look (which line is worth a closer look) and how to weigh what it found. The choice of where
to look starts as a plain habit: continue the line that currently decides the score of the candidate it likes best. A
small loop module (2 transformer blocks reading every board so far) learns corrections to that habit and to the candidate
scores; its outputs start at zero, so at the start the planner plays exactly as planner A, with the deeper outcomes.
It is a small learned look-ahead: k extensions of 4 boards, chosen by the network, all in its own pictures; no search
over the real rules.

- **Start:** planner A (`plan_wins/A.npz`), the old judge (step 4's did not help), the imagination as is, all frozen except
  the planner and the loop module.
- **Learning:** from winning, as in step 3c (games against Stockfish at matched strength and against itself); k drawn
  from 2, 4 and 8 per batch of moves, so it learns to use few and many loops. Where it looked and which move it played are
  both its choices and both learn from the result.
- **Where:** Kaggle's free GPU hours (reset 2026-12-19).

**Marks** (1,000 games each: 500 openings, both colours, best choice always):
1. **Decides:** the looped planner at k = 4 against planner A: at least +20 Elo, with the whole 95% interval above 0.
2. **More dreaming, more strength:** the same looped planner at k = 8 against itself at k = 2: at least +20 Elo, with the
   whole 95% interval above 0. Only this mark says that the loops themselves scale.

### Step 5 result (2026-12-20, Kaggle T4, free hours)

The first run stopped three times: one learning step over a batch of 512 moves needed about 30 GB (each move is reread
once per loop and once for the move). Learning now goes through the batch in pieces of 4 windows and adds them up (the
same step, checked: same gradient; peak 3.3 GB). The play speed is about 19 moves/s on one T4 (32 or 64 games per
group made no difference), so 4.8 hours of learning gave 7 rounds, 3,202 games, 282,410 moves learned from.

- **Practice:** practice Elo 494, 466, 510, 472, 504, 515, 514 per round: flat, about where planner A was in its own
  practice. The forecast error fell from 0.194 to 0.173; the policy entropy stayed at about 0.47.
- **Mark 1 FAILED:** looped planner at k = 4 against planner A, 1,000 games: **+3 Elo [-14, +20]**. Wins 32%, draws 37%.
- **Mark 2 not decided:** k = 8 against k = 2 ran out of the job's time after 593 of 1,000 games. No Elo is quoted.

Reading: with what it could learn in 7 rounds, dreaming further where the planner chooses does not make it stronger
than planner A, which reads the fixed dream once. Seven rounds is little (planner A's gain came in its first 14 rounds,
step 3c), and at 19 moves/s much more learning is not affordable on the free GPU.
Output: data/kaggle/loops_gpu_v3/ (not committed).

### Step 5, mark 2 (2026-12-21, Kaggle T4, match only)

The same trained looped planner at k = 8 against itself at k = 2, 1,000 games (500 openings, both colours):
**-73 Elo [-90, -55]**: mark 2 FAILED, and clearly the wrong way. Wins 20%, draws 40%.

Reading: more dreaming makes it weaker, not stronger. This agrees with step 3d (longer fixed dreams gave away more):
every extra loop adds dreamt boards that the judge values imperfectly, and the outcome backs up by the worst reply, so
the more lines it dreams the more likely one false alarm pushes it off a good move. The planner did not learn to
discount them in 7 rounds. Dreaming further only pays once the values of deep dreamt boards are trustworthy (or the
backup stops taking the single worst one at face value). Output: data/kaggle/loops_match/ (not committed).

### Step 5 check: where the loops lose (2026-12-21, Kaggle CPU, free)

Before any more GPU hours: the trained looped planner on the 2,000 fresh check positions of step 3d, greedy, with
how much win chance each version gives away per 100 moves (Stockfish values of the 4 candidates; lower is better),
under two ways to back up a dreamt-further line:

- **worst reply** (as trained and played): the line is worth its worse reply;
- **likely reply** (new, test only): the replies are weighted by how likely the dream thinks each is
  (`LoopLearner(..., rule="likely")`; loop 0 and lines with one reply keep the worst).

| player | worst reply | likely reply |
|---|---|---|
| planner A | 1.57 | |
| looped, 0 loops | 1.58 | |
| looped, 2 loops | 1.71 | 1.65 |
| looped, 4 loops | 1.82 | 1.63 |
| looped, 8 loops | 2.20 | 1.60 |

Differences per 100 moves, 95% bootstrap intervals:

- 0 loops vs planner A: +0.01 [-0.06, +0.10] (the same, as it should be);
- worst reply, 8 vs 0 loops: +0.62 [+0.35, +0.89]; 8 vs 2 loops: +0.49 [+0.24, +0.74] (what lost the -73 Elo match);
- likely vs worst reply at 8 loops: -0.60 [-0.86, -0.34]; at 4: -0.19 [-0.36, -0.00]; at 2: -0.06 [-0.19, +0.07];
- likely reply, 8 vs 0 loops: +0.02 [-0.15, +0.18]; 8 vs 2 loops: -0.05 [-0.16, +0.06].

Reading: the worst-reply backup is what makes more loops harmful: each extra dreamt line is one more chance for a
false alarm to win. Weighting replies by their likelihood removes the damage completely, with no retraining. But it
removes only the damage: with likely replies more loops are no better than none. The extra dreaming carries no new
information the planner can use yet, so the loops as built give no gain either way.
Code: scripts/test_loops.py. Output: data/eval/loops_test.json, data/kaggle/loops_test/ (not committed).

**Added 2026-12-22 (docs/REVIEW.md, check 1): why the worst reply did harm.** Every loop gave the opponent 2 replies, but us only one
answer to each, so a line could only look worse the further it was dreamt. With 2 or 3 answers the same worst-reply rule does no harm
any more, without any training. It was not the rule that was wrong but the shape of the dream.

## Step 6: a fair dream — our side may answer more than once (plan, 2026-12-22, written before any training)

Why: docs/REVIEW.md. The dream gives the opponent 2 replies but us only one answer to each, so the outcome of a good move is often
that of a slip of ours. With the simple rule and nothing trained, 3 replies and 3 answers with step 4's judge gave away 0.46 less per
100 moves than today's dream, on real boards.

1. **The dream:** 4 candidates, 3 replies to each, our 3 best answers to each reply: 52 imagined boards instead of 20. Same
   imagination, same depth, one dream of a fixed shape, no search and no rules from outside. A reply is worth what our best answer
   makes of it, a candidate what its worst reply leaves us (`DreamLearner(replies=3, answers=3)`).
2. **The judge:** step 4's (`data/judge_l4/judge/judge.npz`) values the dreamt boards. Which moves the dream follows stays the old judge's say.
3. **The planner** starts as planner A (`Plan(answers=3)`, `widen`) and reads all 53 boards. New for it: which answer a board shows,
   how likely the dream found the move that led there, how far the board is from deciding its candidate's outcome, and how much the
   two judges disagree about it (on real boards their error is three times as large where they disagree most). All of this starts
   without any influence. How it reads a single board stays as planner A learned it.
4. **It learns twice**, as planner A did: from Stockfish's values of 800,000 positions of our own games (as step 3b,
   `scripts/train_fair.py`), then from winning (as step 3c, `scripts/train_plan_wins.py --config configs/fair_wins.json`).

- **Held out:** the 2,000 positions of step 3d decide marks 1 and 2. The few of them that also occur in the lesson's material are left
  out of it. How long to learn and how fast is decided on step 3b's held-out windows, not on them.
- **Where:** Kaggle's free machines (`kaggle/push_fair.py`).

**Marks** (set in docs/REVIEW.md before anything was built):

1. **Before training:** in the imagination's own pictures the simple rule on the new dream gives away at least 0.25 less per 100 moves than
   on today's, with the whole 95% interval above 0 (`scripts/test_fair.py --mark 1`).
2. **After the first lesson:** the new planner gives away less than planner A, with the whole interval above 0. If not: no learning from
   wins, no match (`--mark 2`).
3. **Decides:** the new player against today's best, 1,000 games: at least +40 Elo, with the whole interval above 0
   (`scripts/duel_planners.py --dream 3,3`).

### Step 6, mark 1 (2026-12-22, Kaggle 2 x T4, 12 minutes): passed

Nothing trained yet. The 2,000 positions of step 3d, in the imagination's own pictures, win chance given away per 100 moves:

| | today's dream (2 replies, 1 answer) | fair dream (3 replies, 3 answers) |
|---|---|---|
| simple rule, today's judge | 1.86 | 1.64 |
| simple rule, step 4's judge | 1.76 | **1.50** |
| planner A, as it is | 1.52 | 1.35 |

- *Mark 1, passed:* the simple rule on the new dream gives away 0.35 less than on today's [+0.11, +0.59]. Asked for: 0.25.
- About a quarter of the gain on real boards (0.46) is lost in the pictures. The pictures themselves are good: on 6,374 dreamt boards from
  held-out games step 4's judge says the same as about the real board to within 0.014 on average and without a lean to either side, and
  the dream saw all 9 mates and one that was none.
- Planner A was put on the new dream without any training (its judge changed as well): 0.18 less than at home [-0.03, +0.38], and
  0.16 less than the rule there [+0.03, +0.29]. So what it learned carries over, and the lesson starts from there.
- Speed on the two cards: 100 positions a second in half precision (38 in full), against 221 with today's dream.

**The lesson, first try (2026-12-22):** stopped after 40 minutes by a mistake in the script (one name used twice; the trial run had been too
short to meet it). It goes on from the weights saved at 20 minutes, when the planner gave away 1.15 per 100 moves on step 3b's held-out
windows (planner A on the fair dream before the lesson 1.20, the simple rule there 1.27).

### Step 6b: a closer look at what is allowed (plan, 2026-12-22, written before its training)

`scripts/check_pictures.py` followed every dreamt move of the 2,000 test positions on a real board. Forbidden moves are rare (28 of 22,953
replies, 90 of 67,522 answers), but the dream misses **28 of 277 mates**: it believes in a reply that a pin or a check forbids. With the mates put
right the simple rule gives away 1.42 instead of 1.50 (0.09 less [0.01, 0.19]), as much as on real boards (1.41). Four positions make the
whole difference: rare mistakes, but each can cost a game.

- **What:** a small network (two blocks, `chessr/imagine.py: build_rules`) looks at every pictured state once more and corrects the list of
  allowed moves and "am I in check?". Everything else stays frozen; about 8% more work per dream. Learned like the imagination itself:
  python-chess gives the right answers in practice, the player never sees a rule book.
- **Practice** (`scripts/train_rules.py`): boards pictured after 1 to 3 half-moves of made-up lines with many checks and mates, from other
  people's positions and from our own games, about 40 minutes on Kaggle's free graphics cards. The 2,000 test positions are left out.
- **Mark 6b:** in the dreams of the 2,000 positions at most 7 mates are missed (now 28) and at most 40 dreamt moves are forbidden (now 118), and
  the simple rule gives away no more than before (1.50). If not, the player goes on without it.
- **Where it counts:** in the new player's dreams when it learns from wins, and in the deciding match. Today's best stays as it is. The 2,000
  positions showed the flaw, so what is gained on them proves little; the match decides about steps 6 and 6b together.

**Result, first round (2026-12-22, 45 minutes on Kaggle, 11 million boards): mark 6b not reached.** Output: data/kaggle/fair_rules/ (not committed).

| In the dreams of the 2,000 positions | before | after | allowed |
|---|---|---|---|
| mates missed | 28 of 277 | 5 of 279 | 7 |
| forbidden moves dreamt | 118 | **45** | 40 |
| given away per 100 moves, simple rule | 1.50 | 1.42 | 1.50 |

29 of the 45 are one harmless kind, a pawn that steps onto the last rank without naming the new piece, listed next to the proper promotion;
without them 91 became 16. The cause is not a lack of practice but how the list of moves is built: it adds up a score for from-square and to-square
and one for to-square and new piece. When another piece on the pawn's rank can move to the same square (true in all 29), it cannot say "the pawn
may promote here, the king may only step here".

**Second round (written before it runs, same mark):** every promotion gets a correction of its own, read from the square the pawn stands on; the
training goes on from the saved weights for 55 minutes, a fifth of the lines starting with a pawn one step from promotion. If the mark is
missed again, the player goes on without the closer look. (The job waiting for the TPU trains its own closer look, perhaps with the old list,
and has to reach the mark by itself.)

**Result, second round (57 minutes on Kaggle, 14.5 million more boards): mark 6b reached.** Output: data/kaggle/fair_rules2/ (not committed).

| In the dreams of the 2,000 positions | at the start | first round | second round | allowed |
|---|---|---|---|---|
| mates missed | 28 of 277 | 5 of 279 | **2 of 279** | 7 |
| forbidden moves dreamt | 118 | 45 | **5** | 40 |
| given away per 100 moves, simple rule | 1.50 | 1.42 | **1.42** | 1.50 |

The simple rule now does as well in the dream as on real boards (1.41). On held-out lines a mistake in the list of allowed moves is left on 0.07% of
ordinary boards (0.9% at the start), 0.24% in check (3.9%) and 0.26% with a pawn about to promote (4.5% after the first round). From here on
the new player dreams with this closer look; mark 2 is still measured without it.

**Two machines (written before either match):** the lesson, the games and the match run on Kaggle's graphics cards, and **that match decides about
step 6**. The same recipe with several times the practice also waits in the queue of Kaggle's TPU machine (plan `tpu` in `kaggle/push_fair.py`;
the queue took two days last time). Its player has to reach the same mark in a match of its own; if both do, a match between the two decides
which one becomes the best player.

**A change after the rehearsal:** a learning step of the wins stage takes 32 windows of 8 moves instead of 64. A planner that reads 53 boards needs
32 MB of memory per position, and 512 positions at once did not fit.

### Step 6, mark 2 (2026-12-22): missed by a hair

| 2,000 positions, given away per 100 moves | |
|---|---|
| today's best (planner A, today's dream) | 1.52 |
| simple rule, fair dream | 1.50 |
| planner A put on the fair dream, no lesson | 1.35 |
| new planner, after the lesson | 1.37 |

The new planner gives away 0.16 less than today's best, [-0.01, +0.34]. The interval touches 0, so **mark 2 failed** and learning from wins does
not start. Output: data/kaggle/fair_lesson2/ (not committed).

The lesson stopped bringing anything after its first 20 minutes. On step 3b's held-out windows: 1.203 before it, 1.149 after 20 minutes, 1.149 after
another 150 (464,640 dreams, 5,328 lessons, two learning rates). Planner A already had most of what this lesson can teach.

**A second look (written before it runs; it does not replace the mark).** `scripts/compare_players.py` puts the same players on the 15,872 held-out
positions of step 3b, eight times as many, and adds step 6b's closer look, as the new player would really play. These positions did not show the
flaw that step 6b repaired, so they also tell what the closer look is worth. Only if the new player gives away less than today's best there,
with the whole interval above 0, is it worth asking whether to go on to the wins and the match all the same.

**Result of the second look (2026-12-22, 13 minutes on Kaggle).** Win chance given away per 100 moves; data/kaggle/fair_compare2/ (not committed):

| | step 3b's held-out positions (all 16,000) | the 2,000 of the marks |
|---|---|---|
| today's best | 1.229 | 1.507 |
| new planner | 1.156 | 1.367 |
| **new planner + closer look** | **1.136** | 1.359 |
| planner A put on the fair dream + closer look, no lesson | 1.187 | **1.257** |
| simple rule + closer look | 1.259 | 1.418 |

- The new player gives away 0.092 less than today's best on the 16,000 [0.053, 0.131]: better beyond doubt there, but by less than the 2,000 had
  suggested. On the 2,000 the interval still touches 0, with the closer look too: 0.148 [-0.033, +0.331].
- The closer look is worth 0.020 [0.007, 0.036] on positions that had not shown the flaw it repairs.
- Did the lesson help? On the 16,000 yes, 0.051 [0.021, 0.081]. On the 2,000, which come from planner A's own games, rather not: -0.101 [-0.243, +0.037].
- **What this measure does not see:** learning from wins made planner A 49 Elo stronger (step 3c), yet on the same 16,000 positions it gives away
  1.229 where its predecessor gave away 1.21. What wins games beyond single good moves is invisible here, and a lesson that follows Stockfish's
  values may even undo some of it.

**Proposed, waiting for the author's yes** (mark 2 was missed, so nothing starts by itself): learning from wins and the deciding match all the same.
Two planners learn side by side, as in step 3c: the one after the lesson, and planner A put straight on the fair dream. The one that is ahead in
their games against each other over the last 6 rounds plays the match (`best.npz`). Mark 3 stays: at least +40 Elo over 1,000 games, with the whole
interval above 0. About 6 of this week's free GPU hours (plan `wins` in `kaggle/push_fair.py`).

**The author said yes (2026-12-22, 12:59).** Started as `chessr-fair-wins` on 2 x T4: learning until 4.8 hours after the job's start, then the match.
Nothing about mark 3 changes.

### Step 6, mark 3 (2026-12-22, Kaggle 2 x T4, 5.3 hours): passed, +77 Elo

| new player against today's best, 1,000 games | |
|---|---|
| won / drawn / lost | 45.2% / 31.4% / 23.4% |
| **Elo** | **+77 [+60, +95]** |
| asked for | at least +40, whole interval above 0 |

500 openings, each played once with either colour, all 1,000 games different. Read again from the raw games: no illegal move, every result as
python-chess gives it, 61.1% of the points as White and 60.7% as Black. The biggest gain of any single step since the imagination itself.

- **The player:** the fair dream (4 candidates, 3 replies, 3 answers, 53 boards), step 4's judge for the values, step 6b's closer look at what is
  allowed, and planner A put straight on that dream and trained on wins (`data/runs/fair_wins/straight.npz`).
- **The lesson from Stockfish's values did harm.** The version without it was ahead in the games of all 13 rounds against each other (51% to 58% of
  the points, 53.4% on average over 4,593 games). On the 16,000 positions of the second look it was the other way round. So a wider dream
  needs no lesson of its own: put the old planner on it and let it learn from wins. That would have saved 3.5 hours.
- **Most of the learning happened in the first five rounds.** From round 6 on each round was stopped after 10 of about 240 steps, by the limit on how far
  the player may move from the one that played the games (`max_kl`). See below.

### Two cards, two planners: a flaw in learning from wins (found and fixed 2026-12-22)

In the job above a learning step was meant to be shared between the two graphics cards. It was not: the way the moves of a window were put into rows
made the compiler gather all of them on both cards. Each card did the whole step on its own copy of the planner, and nothing kept the copies the same.
Half of the games were played by each copy.

- **What the log shows.** The limit `max_kl` compares how likely a move was when it was played with how likely the learner finds it. In round 13 the first ten
  steps gave 0.105 for the winner, and one move in six (17%) had changed by more than a fifth. Ten steps move this planner by 0.004 and 4% (measured
  afterwards on 160 positions of the match, with the weights and the optimizer the job ended with). On one device a move has the same probability
  when it is played and when it is learned from, to a thousandth. So the player was not the learner.
- **What it cost.** From round 6 on each round was stopped after 10 of about 250 steps. The match is not affected: both cards played it with the one
  saved planner.
- **Repaired:** the cards share each step and add up their gradients; after every round the copies are compared (`apart` in log.csv, has to stay at rounding
  error, far below 1e-6) and made equal. `tests/test_planlearn.py` checks that two devices end with the planner that one device ends with.
- **Step 3c is not affected** (one card), nor the lesson from Stockfish's values (its steps were shared).
- **Check on two real cards** (`scripts/check_copies.py`, plan `copies`): the same moves learned from in both ways. If the copies stay the same in the old
  way too, the cause is another one, and nothing below starts.
- **Result (19:59): confirmed.** 1,984 positions, two T4:

| steps | old way: moves on which the copies disagree by more than a fifth (kl between them) | shared |
|---|---|---|
| up to 206 | 0.00% (below 0.000001) | the same |
| 256 | 0.00% (0.000003) | the same |
| 306 | 0.27% (0.00032) | the same |

  In the old way the weights differ by up to 9e-4, shared by 7e-9 (rounding). From step 256 to 306 the disagreement grows a hundredfold; the job above made about
  1,000 steps. The random numbers behind it are rounding errors: where a weight gets next to no gradient, the optimizer turns them into full steps, and each
  card had its own. A shared step takes 0.32 seconds instead of 0.61.

### Step 6, learning on (plan, 2026-12-22, written before it runs; the author said yes)

The best player learns on where it was cut short: one planner alone, against itself and Stockfish, 30,000 moves a round, about 240 steps of 256 moves, for
2.4 hours (`configs/fair_wins2.json`, plan `wins2`). Nothing else changes: same dream, same judge, same closer look.

- **Decides:** 1,000 games against the player it started as, both with the same dream, so that only the planners differ (`duel_planners.py --same-dream`,
  plan `match2`). It becomes the best player if the whole 95% interval is above 0. Otherwise the best player stays, and learning from wins on this dream
  is finished.
- **What to expect:** in step 3c the first hour (1,700 steps) brought 42 of the 49 Elo. Here about 950 full steps were done, so perhaps 10 to 30 Elo more. A guess.
- **Learned (22:53).** 13 rounds, 4,434 games, 395,079 moves, 3,123 learning steps (1,028 in the job before), and the copies were the same after every round.
- **Changed before the match was played:** the week's free GPU hours are used up. 0.38 hours were left where I had estimated 1.7; Kaggle's own number
  (`kaggle quota`) is asked from now on. The match stays the same, 1,000 games and the same rule, but free CPUs play it, each its share of the openings
  (`duel_planners.py --part`), in float32 for both sides. `scripts/join_match.py` says a result only when every opening is there with both colours.
  Measured: a free CPU makes 0.5 moves a second, whatever the batch, and Kaggle runs five at once. The match started at 23:25: five parts of 100 games on
  CPUs, 250 games on the two graphics cards in the 20 minutes they have left, the other 250 on CPUs afterwards (all 500 if the graphics cards do not finish).

**Result (2026-12-24): +11 [-6, +28], not enough.** 1,000 games, all of them sound, the same two players in all eleven parts: 35.2% won, 32.8% drawn, score 51.6%.
The interval reaches below 0, so by the rule above the best player stays the one of mark 3 (`data/runs/fair_wins/straight.npz`). The gain is about what was
expected (10 to 30), but 1,000 games cannot tell it from nothing. More of the same for one or two hours is not worth it; whether ten times as much is, the TPU job
below shows (it started on 24 December at 00:41, after a day in the queue).

### The TPU machine: first try and second (2026-12-23, the plan written before it runs)

**First try** (handed in on 22 December at 03:31, ran from 22:38 to 00:08): stopped early, through the job's fault, not the machine's. This machine needs 12 to
14 minutes to compile the fair dream (the graphics cards: 45 seconds). Mark 1 ran into its limit of 25 minutes, a check that never finished counted as failed,
and lesson, wins and match were skipped. What it did show:

- **836 moves a second** once compiled (512 at a time, bfloat16), 13 times as many as on the two graphics cards.
- The closer look (step 6b) trained there on 65 million boards in 25 minutes passes its mark: no mate missed out of 279, 29 forbidden moves in 98,274.
- A job waiting in the queue keeps the code it was handed in with; what is uploaded later does not reach it.

**Second try** (plan `tpu2`), all in one job, because the queue takes about a day:

1. The planner of "learning on" against the one it started as, 1,000 games. Only a gate: if it is behind, the job stops. Who is the best player is decided by the
   match on the free CPUs.
2. Otherwise it learns on from wins until hour 7.6 (`configs/fair_wins3.json`): 100,000 moves a round, 512 moves a step. At the speed above some 10 million
   moves, more than ten times what this planner has learned from so far.
3. 1,000 games against the planner it started as. The new one is better if the whole 95% interval is above 0.

A check that does not finish stops nothing any more.

**Before it was handed in** (23 December, 00:39): all three steps rehearsed in miniature on a free machine with eight simulated chips, the gate tried with all
three outcomes, and the half precision used there (bfloat16 for the dream, the planner in full precision) compared with full precision: the same move in 95 of
96 positions, the values of the dreamt moves differ by 0.0007 on average.

**This softens the rule written above** ("otherwise the best player stays, and learning from wins on this dream is finished"), and it is changed now, while no
result is known: the job goes on unless the new planner is behind, also if the match on the CPUs shows no clear gain. The reason: one more hour of the same
practice would not have been worth it, ten times as much is a different question, and these free hours expire on Saturday. After this try the rule holds without
exception: if step 3 shows no gain, learning from wins on this dream is finished.

Expected: unknown. If learning from wins has already reached what this dream can give, ten times more of it will show that too.

**Result (2026-12-24): passed, +36 [+20, +54].** The job ran from 00:41 to 08:10, and every step came to its end.

| | won | drawn | score | Elo |
|---|---|---|---|---|
| 1. "learning on" (395,079 moves) against the planner it started as, once more, on this machine | 36.7% | 30.7% | 52.1% | +14 [-2, +30] |
| 3. after 10.9 million more moves, against the planner of step 1 | 37.6% | 35.2% | 55.2% | **+36 [+20, +54]** |

- **By the rule above it is better, and it is the best player from now on:** `rl_long` + the imagination + the fair dream + the planner `data/runs/fair_wins3/best.npz`.
- *Against the best player before it* there was no match. The two steps add up to about +49 [+26, +71], as far as ratings add up. The short lesson before it stays
  a small gain at best: its two matches (free CPUs and here, the same 500 openings) say +13 [-1, +27] together.
- *The lesson:* 119,370 games in 108 rounds, half against itself, half against Stockfish with 300 to 10,000 nodes. 36,639 learning steps, the eight copies of the planner the
  same after every round. In 26 of the first 41 rounds it had to stop early because the planner was changing too fast, later never.
- *Its practice rating against Stockfish* (300 nodes = 151, 1,000 = 476, 3,000 = 906; its moves are partly drawn by lot, so this understates it):

  | rounds | 1-5 | 6-15 | 16-30 | 31-45 | 46-60 | 61-75 | 76-90 | 91-108 |
  |---|---|---|---|---|---|---|---|---|
  | practice Elo | 516 | 538 | 562 | 570 | 583 | 591 | 605 | 608 |

  It is still rising, but ever more slowly. In these practice games it now scores 63% against Stockfish with 1,000 nodes.
- *Time:* this machine compiled one dream for 27, 26 and 16 minutes, 70 of the 449 in all. JAX itself needs 12 seconds of that, the rest is the TPU's compiler. The last
  match could have used the program stored by the first one, and probably did not; the next job says what happens there (`JAX_EXPLAIN_CACHE_MISSES`).

## Step 7: the base practises on the moves that tempt it, with and without a jump (plan, 2026-12-23, written before any training; the author said yes)

Why: docs/REVIEW.md, cause 2. A move is decided by how wrong the network is about the *differences* between the moves of one position: 0.075 of win
chance for our base, 0.068 for step 4's judge, 0.058 for DeepMind's network of the same size. Step 4's lesson (390,646 boards of our own dreams)
worked until its material ran out. So the same again with far more material, and this time the whole network learns, also which moves deserve a
dream: the best move of all is among the 4 candidates in 84% of positions, and no better judge can win back what the rest costs.

**New: the jump**, from the author's idea of trying [JEPA](https://openreview.net/forum?id=BZ5a1r-kVsf). Our imagination already is one: it predicts the next inner state, not
the next picture ([the same recipe](https://arxiv.org/abs/2512.24497) as other world models of that kind). What it lacks is distance. Stockfish's best line comes with every
value for free, so the network can be asked what the inner state and the board will be 2, 4 and 8 half-moves later, without being told the moves. The question
is whether such a lesson makes the network itself understand more.

- *For it:* [KataGo](https://arxiv.org/abs/1902.10565) needed 1.65 times the training without its lessons on the final score and on who ends up owning which
  point, 1.30 times without the lesson on the opponent's next move. In our own probe 4, learning Stockfish's line as an extra lesson brought 2 to 3
  points more best moves.
- *Against it:* in [a chess model of that kind](https://arxiv.org/abs/2606.11860) the JEPA lesson itself brought nothing, and a network that had to work out
  the whole future [in one go](https://arxiv.org/abs/2502.19805) found no more good moves than one that did not. Stockfish's value of the board may
  already contain all the lesson has to say.

1. **The material** (`scripts/make_practice.py`). 1,554,920 positions: every position from the games of our dreaming players, and up to 18 from each game of the
   one-look player. The dream names the moves it likes; Stockfish 19 values up to eleven boards of each: the position, the boards after the
   4 candidates, after 3 replies to one of these, after 3 answers of ours to one of those (which one is drawn by lot). Step 4 valued whole dreams of 20,000
   positions; this is a slice of the dream of many times more. A position that is as good as decided (win chance below 0.03 or above 0.99) gets
   all its boards only in one case of four: they are 18% of the positions and hold 1% of what our players give away.
2. **How long Stockfish looks:** 20,000 nodes a board. Measured on 1,682 boards against 400,000 nodes each:

   | nodes | time per board | error between moves | bad candidates (0.10 worse) that look bad | its own choice gives away |
   |---|---|---|---|---|
   | 5,000 | 21 ms | 0.032 | 98% | 0.44 |
   | 10,000 | 31 ms | 0.030 | 97% | 0.41 |
   | **20,000** | 42 ms | 0.025 | 97% | 0.25 |
   | 30,000 (step 4) | 62 ms | 0.023 | 98% | 0.22 |

3. **The lesson** (`chessr/baselearn.py`, `scripts/train_base.py`). Everything but the first 2 blocks learns; the imagination works in the state behind those. The boards
   are seen as the dream pictures them. Three lessons for both versions: who is winning, on every board; the differences between the boards that
   compete with each other (4 candidates, 3 replies, 3 answers); Stockfish's move, on every board. Three passes over the material, every
   other time with left and right swapped where nobody may castle (a second look at the same position that cannot be learned by heart).
   Kept are the weights that are least wrong about the differences between the candidates in the held-out openings.
4. **Two versions**, same start, same boards in the same order: *plain*, and *with the jump*. For the jump a small part reads the network's last state and says how
   the inner state, and what stands on every square, will have changed after 2, 4 and 8 half-moves of best play. The true state is what the
   frozen first blocks make of the true later board, so the lesson cannot be passed by making all states alike. Play does not use that part.
   Both versions make the same number of steps.
5. **Kept apart:** the 2,000 test positions of step 3d with their neighbours in every game, and all games of 6% of the openings.

**Marks:**

1. **Decides whether step 7 goes on** (`scripts/test_base.py`): on the 2,000 positions the simple rule on the fair dream gives away at least 0.2 less per 100 moves with the
   new network than with today's (1.42), whole 95% interval above 0. The new network then judges and also chooses which moves deserve a dream.
2. **Decides about the jump:** the same comparison between the two versions on 20,000 positions from the held-out openings. The 2,000 are too few to tell two similar
   networks apart. Neighbouring positions of a game are related, so the interval comes from drawing whole openings by lot. The jump helps if the version with it
   gives away less, whole interval above 0. The version that gives away less there goes on, and it is the one that has to reach mark 1.
3. **Decides whether it is the new best player:** the planner relearns on the new dream as in step 6 (Stockfish's values first, then wins; changed below: wins only), then
   1,000 games against the best player; better if the whole interval is above 0.

**Where:** the values on Kaggle's free processors (five at once) when the match of step 6 has ended, the two lessons and marks 1 and 2 on the graphics cards when the
week's hours are back (Saturday, 26 December), or on the TPU machine if it is free earlier.

**Changed on 24 December, while the boards are being valued and before anything is trained** (marks 1 and 2 stay as they are):

- *No lesson from Stockfish's values for the planner in mark 3.* In step 6 that lesson did harm: the planner that went onto the new dream without it was ahead in
  all 13 rounds. So the best player's planner gets the new network as it is and learns from wins at once (`configs/practised_wins.json`).
- *The planner keeps its eyes.* It goes on reading the last state of the network it grew up with. The new network says who is winning and which moves deserve a
  dream (`DreamLearner(lead=True)`). Two networks look at every dreamt board already today, so a dream costs the same, and the planner meets nothing it cannot
  read. The new network's own last state, where the jump's lesson sits, would need a lesson in reading first. That is a step for later, if this one succeeds.
- *One job for everything on the TPU machine* (plan `tpu` in `kaggle/push_practice.py`): its 224 processors value in about half an hour what the free ones have not
  valued yet; then both lessons, marks 1 and 2, and only if mark 1 is reached the wins and the match. If its queue has not let it in when the week's hours on the
  graphics cards come back, the same chain starts there. The marks count for whichever gets to them first; the other one is no second try.
- *The player to beat is a new one* (added at 08:30, when the TPU job of step 6 had ended, still before anything is trained): the planner after 10.9 million more moves of
  learning from wins. It is the one that goes onto the new network, and mark 3's match is against it.
- *Five passes over the material instead of three, if the TPU machine gives the lessons* (at most 65 minutes for each version; both the same number of steps). It should be
  several times as fast as the graphics cards the three were meant for. Step 4's judge began to learn its 390,646 boards by heart after 2.6 passes; our first
  network, of the same size and with 19.8 million positions, went on improving on new ones for about 8. Here there are 12.8 million boards, and every other
  time they are mirrored. The held-out openings still say which weights are kept.
- *The material is complete* (added in the afternoon): 14,033,269 values, every one of the 1,554,920 positions once. 262,610 positions that are as good as decided have only
  their own value and are left out. Without them and without the held-out openings, 1,205,576 positions with 12,824,565 boards remain to learn from.
- *The way over the graphics cards*, four jobs that hand their results on, was tried in miniature on free processors (`python kaggle/push_practice.py run <plan> small`). Its
  lessons get at most 460 minutes instead of 400, so that the three passes end them and never the clock: otherwise one version might learn for longer than the other.
- *A second way through the job.* If the new network misses mark 1, the hours that are left would expire unused. Then the best player learns on from wins as it is, with
  today's network (`configs/fair_wins4.json`), and plays 1,000 games against the planner it started as: better if the whole interval is above 0. Its practice
  rating had nearly stopped rising, so not much is expected of it.

**What to expect.** A fifth less error between moves would be about 0.055 and, by the review's estimate for the old dream, a third less given away. From the jump
a small gain at best; that is why it has to show it on ten times as many positions.

**Tried in small before** (free machine, the first 3,072 positions; it decides nothing, but it changed the lesson twice):

- *The jump first learned the wrong thing.* As the imagination once did, it had to guess one state in which the dream's reader recognises the later board. With the
  network frozen and only the small part learning, that state ended further from the truth than saying "nothing changes": error 0.39, 0.55
  and 0.77 for 2, 4 and 8 half-moves, against 0.20, 0.28 and 0.42. The reader is so sure of itself that the guess leaves the real states behind to make it less
  sure. Now state and board are two guesses, both starting from the board as it is: 0.18, 0.26 and 0.36, and 7.7 instead of 9.6 squares wrong after 8 half-moves
  (positions it had not learned from). That is what today's network already knows about where the game goes.
- *Its pull was far too weak.* Length of the gradient over 192 positions: value 1.22, moves 1.71, the differences 0.006, the jump's state 0.006, its board 0.025.
  With weights from an earlier guess the comparison would have been one between two nearly identical lessons. Now the differences count 60, the state 50 and the
  board 15: the differences pull a third as hard as the value, the jump a quarter as hard as value and moves together.
- *The lessons do not get in each other's way:* the jump's pull stands at right angles to that of the value (cosine -0.04 for the state, -0.01 for the
  board) and leans slightly towards that of the moves (+0.02 and +0.10). So no conflict, and no promise either.
- 804 of Stockfish's lines played out on a real board without a mistake. Lessons, marks and saving rehearsed in half precision on two make-believe devices; two
  devices learn the same as one (`tests/test_baselearn.py`).

### Step 7, result (2026-12-25, one job on the TPU machine, 478 minutes): passed, +80 Elo

| Given away per 100 moves, simple rule | today's network | *plain* | *with the jump* |
|---|---|---|---|
| the 2,000 positions | 1.55 | 1.31 | 1.31 |
| less than today | | **0.23 [0.03, 0.44]** | 0.24 [0.03, 0.45] |
| 20,000 positions of held-out openings | 1.44 | 1.24 | 1.29 |
| less than today | | 0.20 [0.14, 0.25] | 0.14 [0.09, 0.20] |
| there, if the new network only judges and today's names the moves | | 1.40 | 1.41 |
| there, today's planner, not retrained | 1.36 | 1.23 | 1.27 |

- *Mark 1, reached*, though narrowly: 0.23 less where 0.2 was asked, whole interval above 0.
- *Mark 2, the jump did not help:* with it the network gives away 0.05 more [0.00, 0.11] on the held-out openings. About the differences between the candidates both are equally
  wrong. It did learn something about the future: of the board after 2, 4 and 8 half-moves of best play it gets 21%, 18% and 23% fewer squares wrong than if it said that
  nothing changes. Knowing that does not make it choose better. So *plain* went on. (One training run of each: this says that the jump is no help here, not that it does harm.)
- *Mark 3, passed:* the planner learned from wins on the new network (95,361 games, 8.5 million moves), then played 1,000 games against the best player: 43.3% won, 35.9% drawn,
  **+80 [+62, +97]**. Replayed from the raw games: every move allowed, every opening with both colours, every result right.
- **The best player from now on:** the dream and the planner's eyes as before (`rl_long`, the imagination, 4 candidates, 3 replies, 3 answers, the closer look), the network that
  practised as the one that judges and names the moves (`data/runs/practised/winner.npz`), the planner `data/runs/practised_wins/best.npz`.

**What it teaches:**

- *The gain is in which moves get a dream, hardly in how they are judged.* As a judge alone the new network is worth 0.04 less given away [0.00, 0.07], naming the moves as well
  0.20. On average 0.65 of the 4 candidates are others than before.
- *A network of this size has learned what this lesson can teach.* Its error about the differences between the candidates (held-out openings) fell from 0.075 to 0.064 in the first
  pass and to 0.063 in the next four. On the boards it learned from it went on falling, to 0.053. More of the same boards would bring little.
- *Two yardsticks.* Today's network gives away 1.55 here and 1.42 in step 6b with the same rule on the same positions. There the measure was the best of its own 4 candidates;
  here also what the new networks found beside them, and some of that is better. The differences between two players do not depend on it.
- *Practice games against Stockfish* (moves partly drawn by lot, so this understates both): 71% against 1,000 nodes, 29% against 3,000, 8% against 10,000. The best player before
  it: 63%, 22% and 6%. Its practice rating rose from 583 to 677 and hardly any more in the last 25 rounds.
- *The TPU seems to compile everything twice.* After the compiler has reported the end (11 minutes for a dream) nothing happens for another 15 minutes, and then the first result
  comes; for the lessons it was 4 and 5 minutes. Together nearly an hour of this job. The next one will try it without the folder for stored programs, the likely cause: nothing was
  ever read back from it.

## Before step 8: which dream suits the new network? (2026-12-26, a measurement, nothing is trained)

In step 7 almost all of the gain came from *which* moves get a dream. So there are two ways on, and they cost very different amounts: give more moves a dream, or make
the network better. One hour on the graphics cards says how much there is in each (`scripts/test_shapes.py`), with the simple rule, on step 7's 2,000 fresh and 20,000 held-out
positions:

1. **More moves, more replies, more answers.** One big dream (8 candidates, 4 replies, 4 answers: 169 boards) contains every smaller one, so one pass answers for all of them.
   Stockfish values every candidate, so any other rule can be tried on the same dreams later.
2. **A better judge.** The two networks of step 7 answer with one voice. They are wrong equally often, in different places.
3. **Looking where it matters.** First a short look at 8 candidates, then a closer one at the best 2 to 4 of them. The boards for that lie inside the big dream too. If this
   finds as much as the big dream with half the boards, a dream that chooses for itself where to look next (the author's loops of step 5) is worth a second try,
   this time with a fair dream under it.

How it will be read, written before the numbers are there: a shape is worth a step of its own if it gives away at least 0.10 less than today's on the held-out positions, with the
whole interval above 0 (step 7's 0.20 were worth 80 Elo). What is chosen here is only the plan; a match decides, as always.

### Result (2026-12-26, Kaggle 2 x T4, 73 minutes): no shape reaches the mark; what holds the player back is how it judges

Given away per 100 moves on the 20,000 held-out positions, simple rule; in brackets how much less than on today's dream, with 95% interval:

| Dream: candidates, replies, answers | Boards | One network | Two networks with one voice |
|---|---|---|---|
| 4, 3, 3 (today's) | 53 | 1.53 | 1.51 (0.01 [-0.02, 0.05]) |
| 4, 4, 4 | 85 | 1.50 (0.03 [0.01, 0.05]) | 1.48 (0.04 [0.00, 0.08]) |
| 8, 3, 3 | 105 | 1.48 (0.04 [0.02, 0.07]) | 1.46 (0.07 [0.03, 0.10]) |
| 8, 4, 4 | 169 | **1.44 (0.09 [0.06, 0.12])** | **1.43 (0.10 [0.06, 0.14])** |
| 8, 2, 2, then 4, 4 for the best 3 of them | 99 | 1.45 (0.08 [0.05, 0.11]) | 1.43 (0.10 [0.06, 0.14]) |

- *More of everything brings little.* Three times the boards give away 0.09 less; asked for were 0.10. With two networks it is 0.0996: missed by a hair, with six times the work. (On the 2,000 fresh
  positions the biggest dream gives away 0.19 less [0.06, 0.32]. That fits both.)
- *Looking where it matters saves boards, but finds nothing more.* A short look at 8 candidates and a closer one at the best 3 brings at least nine tenths of what the biggest dream brings, with 99
  boards instead of 169. So the loops would make thinking cheaper. What they could reach at best is the biggest dream's 0.09.
- *The good moves are there.* The best of today's 4 candidates would give away 0.32, the best of 8 only 0.02, and what none of them named costs another 0.02 (Stockfish's own move is among
  the first 4 in 85% of the positions, among the first 8 in 95%). But the rule makes 1.53 and 1.44 of them.
- *So it is the judging.* If the errors in what the candidates are worth were smaller by so much, today's dream would give away:

  | as it is | 5% | 10% | 20% | 30% | 50% |
  |---|---|---|---|---|---|
  | 1.53 | 1.42 | 1.32 | 1.14 | 0.98 | 0.70 |

  Being 5% less wrong is worth more than three times the boards, 10% as much as all of step 7 (0.20 less, +80 Elo).
- *And the better it judges, the more a wider dream is worth.* Eight candidates instead of four bring 0.04 today, 0.10 with errors a fifth smaller, 0.18 with half the errors. So first the
  network, then the wider dream and the loops.
- *Two networks with one voice* are no better than one on today's dream. They come from the same start and the same boards and turned out to be wrong in the same places, not in different ones as
  assumed above. That says nothing about what a better network would bring.

**Is there room for a better network of this size? Yes.** One look at the board after each move, the same moves of the 2,000 positions for all (what is right or wrong about all moves of a position is taken out):

| | Error between moves | Gives away |
|---|---|---|
| `rl_long`, the base | 0.075 | 2.38 |
| step 4's judge | 0.068 | 1.91 |
| the network of step 7 | 0.066 | 1.81 |
| DeepMind's network of the same size | **0.058** | **1.37** |

DeepMind's is 12% less wrong than ours [8, 16]. Step 7's result says that a network of this size has learned what this lesson can teach. That holds for *these* boards: on those it learned from its
error fell to 0.053, on new ones it stayed at 0.063, so it began to learn them by heart. What it lacks first is not size but *different* boards: DeepMind's saw 26 billion, ours about 0.3 billion in all
its lessons together.

**What follows:** the next step is a much bigger school for the network, not a bigger dream.

Checked: today's dream found inside the big one is the same dream (the same candidates everywhere, their worth differs by 0.0001 on average), and a second program that shares no code with the first
gives the same numbers. `python scripts/read_shapes.py <folder with dreams_*.npz> --practice data/kaggle` prints everything here that the job's own log does not.

## Step 8: a much bigger school for the network (plan, 2026-12-26, written before any training; the author said yes)

The measurement above says where the player loses: the good moves are in its dream, it misjudges which of them is best. And there is room: DeepMind's network of the same size is 12% less wrong
about the same moves, after 26 billion boards. Ours has seen about 0.3 billion, and began to learn the boards of step 7 by heart. So the network goes to school, for one whole job on
the TPU machine (nearly nine hours), and sees more than a billion boards, most of them once.

**The network** stays the network of step 7: 12 blocks, the first two frozen, so that the imagination and the planner's eyes keep working. One thing is new: *relations between squares*. So far it knows
every square by a name, and had to find out from examples that c1 and g5 share a diagonal, and again for d1 and h5. Now every head of the ten blocks that learn has a vector for each way in which one
square can lie to another (15 x 15 of them, and 24 for the four tokens that are not squares), added to its queries, keys and values ([Shaw et al. 2018](https://arxiv.org/abs/1803.02155)). In
[Chessformer](https://arxiv.org/abs/2409.12272) this gave a network of 6 million weights 1.83 points more right moves, and doubling its size about 1.5. The vectors start at zero, so before the first lesson it is exactly the
network of step 7. They add 1.9 million weights to the 10 million (`chessr/model.py`, RelatedBlock).

**The school** (`scripts/school.py`, `chessr/schoollearn.py`, `chessr/schooldata.py`). Every step has rows of three kinds, and all boards are seen as the dream pictures them, as in step 7:

| | Boards in a step | What they are |
|---|---|---|
| singles | 66% | a position from a human game, any legal move, Stockfish's value of the board after it. [DeepMind's public data](https://github.com/google-deepmind/searchless_chess) (Ruoss et al. 2024, CC-BY 4.0), up to 72 GB of its 1.1 TB, 0.9 billion boards, read by Kaggle's machine while the lesson runs |
| families | 21% | our own positions with three to five moves valued side by side (about 37 of the 99 million) |
| practice | 13% | the eleven boards of step 7: moves that tempt the network, replies, answers. Step 7's 1.2 million positions, and new ones |

The new practice is made during the lesson: about once an hour the network, as it is by then, names the moves that tempt it in 1.7 million positions, and Stockfish values these boards on the machine's
200 idle processors (about 3,000 boards a second, 20,000 nodes each). What tempts it now is what it learns next. This time the true list of allowed moves counts in the position itself; in step 7 up to 2.8% of the
candidates were forbidden moves.

Lessons as in step 7: who is winning (every board), how the moves of one position compare (families and practice, times 60), Stockfish's move (families and practice). A step is 4,096 boards, the learning rate rises to
0.00028 and falls to zero with the clock.

**One scale for all three** (checked before any training, `scripts/check_school_data.py`). Our reader and python-chess agree on all of 20,000 of DeepMind's records: the board, the move, the value. But the
values are not on one scale. DeepMind's come from Stockfish 16, our own from many versions, and the practice, like every check here, from Stockfish 19. Asked about the same 10,000 boards, Stockfish 19 says 55
centipawns where Stockfish 16 says 60, and 470 where it says 325. The network would have got contradictory answers. A small table bends the two others to Stockfish 19's scale (`scripts/fit_curves.py`): DeepMind's
values are then 0.017 of win chance away from it on average, before it was 0.032.

**Kept apart:** the 2,000 positions of step 3d and all 93,000 of step 7's held-out openings. A position of the new material that is one of them is thrown out, whatever its clock says.

**First, while the TPU job waits in its queue:** two short lessons on the graphics cards (20 million boards each), with and without the relations. The one that is less wrong about the differences
between the candidates of the held-out positions is the one that goes to the TPU; if they are level, the one with relations. This also shows whether the lesson works at all before the big one starts.

**The first try of these two** ended at their second step, and showed three mistakes before they could cost the big lesson its day. A step had twice as many boards then (1,024 for each chip) and needed 9.3 GB
in one piece; after the first check the free memory of a card was no longer in one piece. One lesson ended with that message. The other one hung for four hours without a word, because one card waited for
the other. And a lesson that begins anew would have taken steps of the same size, and failed at the same place each time. Now a step is half as big (the learning rate falls with its square root), half as big again
after every failure, and a clock ends a lesson that has not moved for twenty minutes. All of it was rehearsed.

**What the lesson without relations said** (26 December, 2 x T4, 2 hours, 20.5 million boards). As soon as the learning rate was up, the error between the candidates of the held-out positions rose
from 0.0630 to 0.0667, and when the rate had fallen again it was back at 0.0636. A short lesson brings nothing; that alone would not be news. But it also shows what these boards teach: at the end the network
was 6% less wrong about new families and 2% about new singles, and not at all about the moves that tempt it. In step 7 the first pass over 10.6 million boards *of that kind* took the same error from 0.075 to
0.064, and four more passes over the same boards only to 0.063. What counts is new boards of that kind, and as planned above they would have been one in eight.

**So the mix changes, before anything is trained on the TPU machine** (the marks stay as they are):

- *Stockfish looks at a new board for 5,000 nodes instead of 20,000.* Measured on step 7's practice (`scripts/check_labels.py`, a free processor): the time on 480 positions, and on 160 of them the error
  between the moves of a position against a look of 200,000 nodes:

  | nodes | time per board | error between moves |
  |---|---|---|
  | 20,000 | 68 ms | 0.027 |
  | 10,000 | 36 ms | 0.032 |
  | **5,000** | **19 ms** | **0.036** |
  | 2,500 | 10 ms | 0.043 |

  The network itself is wrong by 0.063, so these values are still far better than its own, and there are 3.6 times as many. Every check goes on using the 20,000-node values.
- *Practice becomes 30% of the boards* (from 13%), singles 49% (from 66%), families stay at 21%. Seven in eight of the practice positions are new ones.
- *Every new position is shown once before any is shown again.* So far they would have been handed out in the order of a list that was only renewed when it was used up: what came in late, up to half of
  them, would never have had its turn.
- *New moves are named every 35 minutes, and sooner if Stockfish would run out of work.*

If the machine's processors are as fast as in step 7, this gives about 1,000 new positions a second, 25 to 30 million in all: some twenty times what step 7 had.

**With or without relations** (26 December, both lessons whole: 20,001 steps, 20.5 million boards, the same number from every source):

| million boards | error between candidates, with relations | without |
|---|---|---|
| 0 | 0.0630 | 0.0630 |
| 2.6 | 0.0659 | 0.0667 |
| 7.7 | 0.0647 | 0.0656 |
| 12.8 | 0.0639 | 0.0646 |
| 17.9 | 0.0634 | 0.0636 |
| **20.5** | **0.0632** | **0.0636** |

The network with relations is ahead at seven of the eight checks, the last one included, which is the one the rule above goes by. It is a small lead, from one run each. **The relations go to the TPU machine.** They cost
speed: 2,300 boards a second on two T4 instead of 2,975. For the boards that count most it does not matter, because there Stockfish sets the pace, not the network.

*The copies drifted.* With relations the two cards' copies of the network differed by up to 0.001 in single weights at the end, without them not at all. Graphics cards add up the gradient of the relations in
any order, so each card rounds in its own way, and over 20,000 steps that adds up. It did no visible harm here, but the lesson now gives all devices the first one's copy every 100 steps
(`first_copy` in `chessr/schoollearn.py`; the test starts from copies that differ on purpose).

**Marks:**
1. The simple rule on today's dream, on the 20,000 held-out positions: at least 0.20 less given away per 100 moves than with the network of step 7, the whole interval above 0, and not more on the 2,000 fresh ones.
   (0.20 less was +80 Elo in step 7.) If it is less than 0.20 but at least 0.10 with the whole interval above 0, the match is played all the same, and only mark 2 counts. Below that: no match, first the cause.
2. The planner learns from wins on the new network (second TPU job, as in step 7), then 1,000 games against today's best player. Better only if the whole 95% interval is above 0.

What I expect, a guess: DeepMind's level at this size would be 12% less wrong, about 0.25 less given away. The risk: 16 million boards more of the *old* lesson once changed nothing. This is another lesson and
sixty times as much, but it is not certain that it carries over to the positions our player gets into.

**The lesson** (27 December 23:40 to 28 December 08:16, TPU machine, 516 minutes, 228,422 steps, 936 million boards, no failure; 41 hours in the queue before that). On the 12,288 held-out positions:

| million boards | error | error between candidates | one look gives away per 100 moves | Stockfish's move among its first 4 | same move as Stockfish |
|---|---|---|---|---|---|
| 0 (step 7) | 0.0865 | 0.0630 | 1.71 | 83.2% | 53.4% |
| 53 | 0.0885 | 0.0631 | 1.69 | 83.4% | 53.3% |
| 163 | 0.0851 | 0.0607 | 1.56 | 84.0% | 54.4% |
| 273 | 0.0821 | 0.0591 | 1.46 | 85.1% | 55.1% |
| 383 | 0.0803 | 0.0581 | 1.43 | 85.2% | 55.9% |
| 492 | 0.0779 | 0.0568 | 1.35 | 85.8% | 56.2% |
| 609 | 0.0762 | 0.0559 | 1.35 | 86.0% | 56.6% |
| 735 | 0.0750 | 0.0555 | 1.33 | 86.2% | 56.7% |
| **936** | **0.0746** | **0.0553** | **1.30** | **86.1%** | **57.0%** |

- The network judges the moves that tempt it 12% more accurately than step 7's, with the same number of blocks and the same width, and with one look it gives away a quarter less. The 20 million boards of the trials
  could not show this: even after 53 million it was only level.
- Stockfish looked at 26.8 million new positions in 30 rounds, about 276 million boards at 10,000 a second. In 25.0 million of them the game was still open; 22.4 million of these were shown, each once. The
  others came faster than the lesson could take them in.
- The machine learned from 30,000 boards a second while Stockfish worked on 200 of its 224 processors, and from 47,000 in the last minutes, when Stockfish had stopped. The chips were waiting for the
  processors. A next lesson of this kind should leave more of them free.

**Mark 1: passed** (28 December, 2 x T4, 17 minutes). Today's dream (4 candidates, 3 replies, 3 answers), once with step 7's network as judge that also names the moves, once with the new one; expected score given away
per 100 moves, against Stockfish's values:

| chosen by | step 7's network | the new one | less [95% interval] |
|---|---|---|---|
| the simple rule, 20,000 held-out positions (**decides**, at least 0.20) | 1.30 | 0.98 | **0.31** [0.27, 0.36] |
| the simple rule, 2,000 fresh positions (must not be more) | 1.37 | 0.95 | 0.43 [0.26, 0.60] |
| today's planner, 20,000 held-out positions | 1.28 | 0.95 | 0.33 [0.29, 0.37] |
| today's planner, 2,000 fresh positions | 1.35 | 0.93 | 0.43 [0.27, 0.59] |

- It carries over from one look to the whole dream, and to positions the lessons had nothing to do with. In step 7 0.20 less was worth 80 Elo.
- Today's planner gains as much as the simple rule, although it has never seen the new network.
- **Against DeepMind's network of the same size** (their public 9M action-value model; one look after each of 7,765 moves in the 2,000 fresh positions): error between the moves 0.0596 against 0.0577 [difference -7.5% to
  +1.0%], given away 1.38 against 1.37. Step 7's network: 0.0665 and 1.88. Theirs learned from about 26 billion boards, ours from about 1.2 billion in all. No difference between the two can be shown any more.

**Two planners for mark 2.** The planner's lesson of the plan runs on the TPU machine and is in the queue (the last job waited 41 hours). Meanwhile the same lesson runs on two graphics cards, with about a fifth of the
moves, and ends with its own 1,000 games against today's best player. Both matches will be reported; the one on the TPU is mark 2 as planned.

**The first match: +175 Elo, the biggest step so far** (28 December, 2 x T4, 473 minutes). The planner learned from wins on the new network for 42 rounds (13,793 games, 1.28 million moves, a seventh of what
step 7's planner had), then played today's best player: 500 openings with both colours, always the best move, the same shape of dream for both sides.

| Won | Drawn | Lost | Score | Elo [95% interval] |
|---|---|---|---|---|
| 560 | 344 | 96 | 73.2% | **+175 [+156, +192]** |

- **Passed: this is the new best player.** Of the 500 openings it won 349 over both games, 113 were level, 38 were lost.
- *Checked:* a second program that shares no code with the first replayed all 1,000 games. Every move is allowed, every ending is what it is called, no game is there twice, and the score is the same.
- *Practice games against Stockfish 19* (moves partly drawn by lot, and from other starting positions than a match): 85% against 1,000 nodes, 43% against 3,000, 13% against 10,000. The best player before it: 71%, 29% and 8%. So the gain
  shows against a stranger as well.
- *Its practice rating* rose from 771 (rounds 1 to 6) to 854 (rounds 13 to 18) and then only to about 865. A longer practice of this kind would not bring much more.
- 302 of the 344 draws are repetitions.

### After the lesson: does a wider dream pay now? (2026-12-28, a measurement, nothing is trained; written before the numbers are there)

The measurement before step 8 said that a wider dream is worth more, the better the network judges: eight candidates instead of four brought 0.04 less given away then, and would bring 0.10 with errors a fifth
smaller. The errors are 10 to 12% smaller now. So the same measurement once more, with the new network: one big dream (8 candidates, 4 replies, 4 answers: 169 boards) that contains all smaller ones, the
simple rule, the same positions, less than an hour on the graphics cards (`scripts/test_shapes.py`, plan `shapes`).

The mark stays what it was: a shape is worth a step of its own if it gives away at least 0.10 less than today's on the 20,000 held-out positions, with the whole interval above 0. It holds also for looking where it
matters (a short look at 8 candidates, then a closer one at the best few). If that reaches the mark with about 100 boards, the author's loops are the next step, for they think as well as the big dream and cheaper. If
no shape reaches it, the network stays what is worth working on.

**Result (28 December, 2 x T4, 54 minutes): no shape reaches the mark, and a wider dream is worth less than before, not more.** Given away per 100 moves on the 20,000 held-out positions, simple rule; in brackets how
much less than on today's dream:

| Dream: candidates, replies, answers | Boards | Step 7's network (26 December) | The new network |
|---|---|---|---|
| 4, 3, 3 (today's) | 53 | 1.53 | **1.23** |
| 4, 4, 4 | 85 | 1.50 (0.03) | 1.22 (0.02 [0.00, 0.03]) |
| 8, 3, 3 | 105 | 1.48 (0.04) | 1.19 (0.04 [0.02, 0.06]) |
| 8, 4, 4 | 169 | 1.44 (0.09) | 1.18 (0.05 [0.03, 0.08]) |
| 8, 2, 2, then 4, 4 for the best 3 of them | 99 | 1.45 (0.08) | 1.18 (0.05 [0.03, 0.08]) |

- *What was predicted, and what came.* For errors 15% smaller the measurement of 26 December had predicted 1.23 for today's dream, and that is what came (the errors in what the candidates are worth fell from 0.052 to
  0.044). For eight candidates it had predicted 1.14; it is 1.19. The prediction forgot that a better network also *names* better: the best of its first four gives away 0.22 instead of 0.32, so the other four have less to
  offer (0.21 instead of 0.30). The dream finds a fifth of that now instead of a seventh, but a fifth of less.
- *The loops* (a short look at 8, a closer one at the best 3) still find all that the biggest dream finds, with 99 boards instead of 169. That is a way to think cheaper, not better: 0.05 is all there is.
- *It is still the judging.* With errors 5% smaller today's dream would give away 0.09 less, 10%: 0.17, 20%: 0.32. Of the 1.23 it gives away only 0.22 are moves it does not think of.

**What follows:** the network again. More boards for this one would bring little: the lesson flattened out, and DeepMind's network of this size stands at the same place after 26 billion. What is left is its size. In
DeepMind's comparison ([Ruoss et al. 2024](https://arxiv.org/abs/2402.04494), table 1) the network with 136 million weights, just as deep and four times as wide, plays 234 Elo better in one look than the one with 9 million, after
the same lesson.

### Where the new player stands against Stockfish 19 (2026-12-28, a measuring stick, not a mark)

The last match against Stockfish was on 16 December: the first small dream scored 71% against 300 nodes. Now the new best player, best move always, against Stockfish 19 with 1,000, 3,000 and 10,000 nodes a move: 200 openings with both
colours, 400 games each (`scripts/duel_planners.py --sf-nodes`, plan `stockfish`). On our ladder these levels stand at 0, +430 and +724 Elo.

| Stockfish 19 | Won | Drawn | Lost | Score | Elo against it [95% interval] |
|---|---|---|---|---|---|
| 1,000 nodes a move | 272 | 100 | 28 | 80.5% | **+246** [+217, +279] |
| 3,000 nodes | 91 | 158 | 151 | 42.5% | **-52** [-80, -28] |
| 10,000 nodes | 8 | 84 | 308 | 12.5% | **-338** [-377, -305] |

- **It stands a little below Stockfish with 3,000 nodes a move.** All three levels together put it at +343 [+321, +363] on our ladder. The network of Phase 0 stood at -416, the first small dream of 16 December at about -170.
- *For scale:* the player pictures 53 boards a move, each at far more computing than one node (two T4 cards play 54 moves a second). Stockfish does its 3,000 nodes in about 3 thousandths of a second on one laptop core.
  With 100,000 nodes it stands at +1107. There is a long way to go.
- *Checked* by the second program: 1,200 different games, every move allowed, every result right, each opening once with both colours at every level.
- *Repetitions cost it next to nothing.* 272 of the 342 draws are repetitions, and in 251 of those the last board was level (Stockfish, 150,000 nodes); 20 were better or won for the player, one was lost. All draws by
  repetition and by fifty moves together cost it about 9 points in 1,200 games. The points go in the games it loses.
- *Some half points are gifts.* In 32 of the 48 draws by the fifty-move rule the player stood lost, in 26 of them with a bare king against king and rook or king and queen. With so few nodes Stockfish 19 cannot mate there: driven by
  another program, against a king that moves by chance, it mated with the rook in 2 of 12 games with 1,000 nodes, in 10 with 3,000 and in all 12 with 10,000. Counted as lost, the scores would be 79.4%, 40.0% and 12.1%.
- *The practice games had said the same* (85%, 43% and 13%). I had taken them for an understatement, because their moves are partly drawn by lot. They are not: they start from other positions.

## Step 9: a network twice as wide (plan, 2026-12-29, written before any training; the author said yes)

Every measurement since step 7 points at the same place: the good moves are in the dream, the network misjudges which of them is best. More lessons for a network of this size would bring little (above). So the
network that judges becomes bigger. Twice as wide means 512 numbers for each square instead of 256, 16 heads instead of 8, and nearly four times the weights: 36 million instead of 10. The imagination, the planner and its
eyes stay as they are.

**It does not start from nothing.** Everything step 8 taught stays in it (`widened` in `chessr/imagine.py`):

- The 256 new numbers of a square begin as a random mixture of the old 256.
- In every layer the old weights keep their place. What would lead from the new half into the old one starts at zero, and so do the last weights before an answer. So before the first lesson the wide network says exactly
  what today's says.
- What leads *into* the new half is drawn by lot. The new half therefore computes something from the start, and the lesson can pick up from it what is of use.
- The two halves are normalised each on its own (`HalvesNorm`). With one normalisation for both, whatever the new half holds would change how the old one is read.

That a network can grow without losing what it computes is an old idea ([Net2Net, Chen et al. 2015](https://arxiv.org/abs/1511.05641); for Transformers for instance
[Yao et al. 2023](https://arxiv.org/abs/2305.02869)); this way of doing it is ours, made to fit a network that already plays.

**The lesson** is the one of step 8, one whole job on the TPU machine (nearly nine hours), about as many boards again:

| | Boards in a step | What they are |
|---|---|---|
| practice | 56% | eleven boards around a position, with the moves that tempt the network. New ones, named by the network as it is by then and valued by Stockfish (5,000 nodes) during the lesson, each shown once; and the 26.8 million positions of step 8's lesson |
| singles | 44% | DeepMind's public data, up to 49 GB of files that step 8 did not have |

Our own 99 million positions are missing this time, for a plain reason: a job for the TPU was already waiting in the queue (for a longer lesson of step 8's planner, which would have brought little: its practice rating had
levelled off). A waiting job cannot be given other material, and a new one would wait another day or two. What it had been given is what the table says. More practice takes their place: the trials of
step 8 showed that this is the kind of board that counts.

The learning rate rises to 0.0002 (step 8: 0.00028; a wider network wants smaller steps) and falls to zero with the clock. In step 8 the errors fell as the rate did.

**What it costs:** free hours only. A move will take about three times as long, because the judge looks at all 53 boards of a dream.

**Marks**, the same as in step 8:

1. The simple rule on today's dream, on the 20,000 held-out positions: at least 0.20 less given away per 100 moves than with step 8's network, the whole interval above 0, and not more on the 2,000 fresh ones. From 0.10 on,
   with the whole interval above 0, the match is played all the same, and only mark 2 counts. Below that no match: the lesson goes on for a second night, then with our own positions.
2. The planner learns from wins on the new network, then 1,000 games against today's best player. Better only if the whole 95% interval is above 0.

**The goal** is a measuring stick again: at least 50% against Stockfish 19 with 3,000 nodes a move (today 42.5%).

What I expect, a guess: 50 to 100 Elo after one or two nights. In DeepMind's comparison four times the width brought 234 Elo in one look, but after 41 billion boards; this lesson has one. The risk is that one night is too
short for the new half to become as good as the old one.

**The first night** (30 December, 12:02 to 20:39, TPU machine, 516 minutes, 141,720 steps, 580 million boards, no failure; 52 hours in the queue before that). On 12,288 held-out positions (others than in step 8's table,
so only the differences can be compared):

| million boards | error | error between candidates | one look gives away per 100 moves | Stockfish's move among its first 4 | same move as Stockfish |
|---|---|---|---|---|---|
| 0 (says what step 8's says) | 0.0737 | 0.0550 | 1.30 | 86.6% | 56.8% |
| 32 | 0.0768 | 0.0559 | 1.42 | 86.0% | 56.1% |
| 102 | 0.0763 | 0.0556 | 1.39 | 86.1% | 56.3% |
| 173 | 0.0751 | 0.0550 | 1.37 | 86.3% | 56.6% |
| 247 | 0.0732 | 0.0536 | 1.30 | 87.0% | 57.0% |
| 321 | 0.0715 | 0.0527 | 1.28 | 86.9% | 57.4% |
| 395 | 0.0706 | 0.0521 | 1.25 | 87.1% | 57.7% |
| 469 | 0.0696 | 0.0515 | 1.20 | 87.2% | 58.0% |
| **543 (kept)** | **0.0693** | **0.0513** | **1.21** | **87.4%** | **58.1%** |
| 580 | 0.0693 | 0.0513 | 1.20 | 87.4% | 58.1% |

- The wide network judges the moves that tempt it 7% more accurately than the one it grew out of. (Step 8's night: 12%.)
- *Fewer boards than planned:* 580 million instead of "about as many again" (936 million). The chips set the pace now, with 20,800 boards a second. That is about 18% of the arithmetic they are built for. 20 minutes went by before
  the first step was compiled, and naming new moves took another 9% of the night.
- Stockfish valued 188 million boards of 18.3 million new positions, 9,700 a second on 160 processors as long as there was work. 17.1 million of them were shown, each once, and 12.4 million of the 25.6 million of step 8's
  lesson. DeepMind's files gave 256 million singles (41.6 GB fetched).

**Mark 1 after the first night: better, but not by enough for a match** (30 December, 2 x T4, 22 minutes; plan `wide-mark`). Today's dream, once with step 8's network as judge that also names the moves, once with
the wide one. Given away per 100 moves:

| | step 8's network | the wide one | less |
|---|---|---|---|
| the simple rule, 20,000 held-out positions (**decides**, at least 0.20; from 0.10 on a match all the same) | 1.01 | 0.92 | **0.09** [0.05, 0.13] |
| the simple rule, 2,000 fresh positions (must not be more) | 1.00 | 0.91 | 0.10 [-0.00, 0.20] |
| today's planner, which has never seen the wide network, held-out | 0.98 | 0.89 | 0.09 [0.06, 0.13] |
| the same, fresh | 0.95 | 0.81 | 0.13 [0.05, 0.23] |

- The gain is there beyond doubt, but it is less than half of what the mark asks for, and a hair below what a match needs. So the rule written before the training holds: no match, the lesson goes on for a second night.
- *It fits what the errors promised.* 7% less error between candidates was worth 0.09. In step 8 it was 12% for 0.31, but there the network also learned to name better moves.
- *Counted again* from the raw choices by a separate program: 0.090 [0.053, 0.128]. The two networks choose differently in 17% of the positions. The wide one is better in 8.6% and worse in 7.5% of all.
- *Would both together be better?* No. In one look after each of 7,765 moves (step 3d's candidates) their mistakes are alike to 92% (correlation), and their average is no better than the wide one alone. What is missing is
  knowledge, as the review found.
- In that one look the wide network now chooses better than DeepMind's with 9 million weights: it gives away 1.14 per 100 moves, theirs 1.37, step 8's 1.39.
- *It costs hardly any time.* A dream with the wide network takes a tenth longer on the graphics cards, not three times as long: 40 positions a second instead of 44. Most of a dream's time goes into other parts.

**The second night** (plan, 30 December, written before it runs; plan `wide-more`). The wide network goes on from the first night's weights.

- *Boards:* 52% practice on moves that tempt it (44 million positions are there from two lessons, those first that it has not seen yet; new ones are made as it learns), 28% our own positions with Stockfish's values of five moves
  each, 20% DeepMind's, from files it has not had.
- *Learning rate:* up to 0.00015, then to zero with the clock.
- *A faster step.* A TPU multiplies large matrices very fast, but what is calculated in between has to go through its slow memory. So a chip now goes through its 512 boards in portions that fit into its fast memory, and takes the
  step with the sum. The network was written anew for that (`chessr/fastwide.py`). It is the same step: in full precision the gradients agree to a millionth, in half precision the new one is a little closer to the exact gradient
  than the old one. Which size of portions is fastest only the chips can tell, so the lesson times three of them at the beginning and stays with the best one. It also records what a chip does during one call, for the next lesson.
- *What its rehearsals found:* two mistakes, both in how the chips work together. In the first version the gradients of all chips would have been added up once in every portion and once more at the end, eight times too much; a test
  stopped it. In the second one the chips' copies of the weights slowly drifted apart, for after the adding up every chip still calculated something by itself (what the relations between the squares share) and did not always round it
  in the same way. Now the adding up comes last, and the copies are the same to the last bit, as they were in every earlier lesson on the TPU.
- *If the machine becomes free before the week's hours are new* (Saturday, 3 a.m.), only 2.8 hours are left. Then a first round ends after 150 minutes with everything kept. Tried out: a job that is cut off by its time limit does hand
  over the files it has written.
- *Then mark 1 again,* against step 8's network as before.
- *If one of the new ways of thinking has won its match by then* (added 2027-01-01, before the second night has run), the player as it will play is what counts. Both networks think on by the rule that has won (plans `more-mark-second`, `-four` and `-long`), and the wide one gets its match if it gives away
  at least 0.05 less in this way, the whole interval above 0. The bound is lower than the 0.10 for the short dream because there is less left to gain after thinking on: on the recordings the network of the first night gives away 0.05 less than step 8's when both think on, and 0.09 less in the short dream.
  Then 1,000 games, both sides thinking in the same way, neither with a planner, which has learned with the short dream only (`more-match-...`). Better only if the whole interval is above 0.

**The third night** (plan, 2027-01-01, written before the second one has run; plan `wide-third`). The author allowed 50 GB of DeepMind's files, and after the second night they are used up. So the third one fetches nothing. It waits for the second one only because the place in the queue takes 19 to 52 hours
and has to be taken at once.

- It goes on from the second night's network, for a full night; learning rate up to 0.00012, then to zero with the clock.
- *Boards:* 69% practice on moves that tempt it, 28% our own positions with Stockfish's values of five moves each, 3% single moves. In every step it glances at four times as many positions as there is room for, as in the second night.
- *New practice from our own positions.* Until now the network named its tempting moves in DeepMind's positions. Now it does so in our own 99 million (`--own-roots`), and Stockfish answers with 5,000 nodes for every board, as before.
- How it will be read is written down when the second night's numbers are there.

**What the second night did** (2027-01-02, 8.6 hours on the TPU machine): the network got better, but it was not the night that was planned. Twice, four minutes after its start, the machine ended the lesson from outside. After a failure the job tries again with half the rows a step and without what is new, so its third attempt, which
went through, had a quarter of the boards in a step (1,024 instead of 4,096), glanced at nothing, and found DeepMind's 8 GB already noted as fetched. Without those it had no positions in which to name tempting moves: **no new practice all night**, 448 million boards of what was there already.

| held-out positions, the same for both lines | error | between the candidates | replies | answers | one look gives away |
|---|---|---|---|---|---|
| at the beginning of the night | 0.0701 | 0.0519 | 0.0510 | 0.0505 | 1.18 |
| the network that was kept | 0.0676 | 0.0506 | 0.0488 | 0.0486 | 1.14 |
| better by | 3.6% | 2.5% | 4.3% | 3.8% | 3.1% |

- These are other positions than the first night's 12,288 (drawn anew, because more practice was there to draw from), on which the same network had 0.0513 between the candidates. So only the lines of this table may be compared. My guess of 0.049 belongs to the first night's positions; carried over it would be 0.0496 here, and it was missed.
- Measured by its 448 million boards the night brought what nights bring: three quarters more learning than before in all, 3.6% less error.
- Whether it pays to choose (`--pool 4`) this night cannot say. That question goes to the third one.
- *Small steps are slower.* A step with 128 boards a chip took 68 thousandths of a second, one with 512 the night before took 197. So some 25 thousandths of every step do not depend on the rows, more than a third of the small one. Cut into two portions the small step took 73. The idea of the portions, that it is faster if what is
  calculated in between fits into the chip's fast memory, is refuted: the third night goes through its 512 boards in one go.
- *Why it was stopped.* The first two attempts compiled six and five programs at the same time, three of them whole lessons; the third attempt four, two of them lessons, and smaller ones; the first wide night three, with one lesson. Nothing else differs that could fill the machine's 377 GB. So this is the likely cause and not a proven one, for
  nothing was written down about the machine's memory. From now on it is.
- *Repaired the same afternoon, before the third night's turn:* one version of the lesson, and the other programs one after the other. After a stop from outside everything extra goes first and the rows stay. If nothing is left of DeepMind's files, the network names its moves in our own positions. And Stockfish gets its first positions while
  the lesson is still being compiled, 12 minutes sooner.

**How the third night will be read** (2027-01-02, written while it waits for its TPU).

- *Steps:* both averages name the same size (6.3 and 7.2 hundred-thousandths, with 1,024 boards a step). Four times as many boards allow steps twice as large at the same jitter, so they are 1.3e-4, level for four fifths of the night, then falling to nothing.
- It is compared with its own beginning, on the same positions. By the rule of thumb (doubling all learning takes 4 to 5% of the error away) 600 million more boards are worth 3%. My guess is 3.5% less error between the candidates, because this night has new practice and chooses. If it is less than 3%, choosing is not worth its work,
  and a fourth night does without it.
- The mark of the wide network in the player waits for this night (plans `third-mark`, `third-match`, `third-stockfish`). It needs the same hours of the graphics cards, and two marks for two nights would be one too many. Only if the third night is not through by 7 January does the second night's network take the mark, before the week's hours are lost.

**Why not Muon.** Muon, another way of turning gradients into steps, needs about half the computing of AdamW when a network learns from the beginning ([Moonlight](https://arxiv.org/html/2502.16982v1)). Ours goes on from what AdamW has taught it, and for that two papers find nothing to gain: with both well tuned,
changing over ends where staying would have ended (a loss of 2.6580 instead of 2.6592, [The Ephemeral Cost of Switching Optimizers](https://arxiv.org/abs/2610.22650)), and a plain change is even a little worse ([Can Muon Fine-tune Adam-Pretrained Models?](https://arxiv.org/html/2605.10468v1)). The trial
that was prepared for it (plan `trial-muon`, 2.6 hours of the graphics cards) is not run.

**A machine of our own for two days** (2027-01-02, prepared before there is one). Kaggle's TPU machine is free, but it comes once in two or three days and stays for nine hours. Some fifty hours in one piece on a rented machine with one large card, AMD's MI300X with 192 GB, would be five or six nights without a queue. A rented
machine costs as much while it waits as while it works, so everything that can be got ready without it is got ready now.

- *The same job runs there.* `kaggle/links.py` lists a job's input with the links that Kaggle signs for our own files, so that no key goes to that machine. There `kaggle/elsewhere.py fetch` puts everything where Kaggle would have put it, and `kaggle/elsewhere.py run` starts the job with the public code.
  From home `kaggle/watch.sh` asks every five minutes how it is going, fetches what has been learned every hour, and raises the alarm when the job is over, has gone silent, or the machine no longer answers.
- *Rehearsed the same evening* on a free processor that knows nothing of Kaggle: a lesson in miniature (10 steps of 36 boards with the wide network, plan `own-small`) was through five and a half minutes after the start, and its network was back home a minute later.
- *First of all, forty minutes: how fast is the card?* (Plan `own-first`: a step of the wide night with 4,096 boards, in 8, 4, 2 and 1 portions, and a film of it.) At best the card does 1,307 trillion calculations a second with our 16-bit numbers and the TPU machine 1,576, of which our lesson gets 18%. In AMD's own example its card
  reaches 38%. So I expect between 17,000 and 36,000 boards a second; the TPU machine does 20,800.
- *How it will be read.* From 15,000 boards a second on, the hours go into the wide network's lesson: 45 hours would be at least 2.4 billion boards, more than its first three nights together (1.6 billion). Below that the film says where the time goes, and at most three hours go into a repair. If it stays below 5,000, the card takes over what
  waits for graphics cards instead, and the lesson stays on the TPU.

### Would it pay to think further ahead where it matters? (2026-12-30, a measurement, nothing is trained; written before the numbers are there)

While the network waits for its second night, the graphics cards have ten free hours left that end on Saturday. They go to the question of what comes after the network. Wider dreams bring little: 0.05 less given away with three times
the boards. But every one of those dreams ended after three half-moves. In the review, with a much worse judge, a tree search that goes deeper where it matters gave away 1.40 with 50 boards and 0.99 with 400. Is there still
as much to gain with today's networks?

The held-out positions of the marks in an order drawn by lot, as many of the 20,000 as 100 minutes (the wide network) and 70 minutes (step 8's) allow, 4 moves each whose values are known. Everybody chooses among these, looks at
real boards and asks the same network (`scripts/test_deeper.py`, plan `deeper`):

- *Today's dream:* 3 replies, 3 answers, 53 boards.
- *The loops:* the author's idea of step 5, this time with a fair dream under it. After the dream the line that decides what the favourite is worth is dreamt on from its end, up to 16 times. In a second version the runner-up's line
  as well, for what would change our mind may lie there. In a third one with 2 replies and 2 answers, so that the same number of boards goes deeper.
- *The search:* AlphaZero's tree search with up to 400 boards, as a measuring stick.

How it will be read:

- If the loops give away at least 0.15 less than today's dream with at most 250 boards, the whole interval above 0, a dream that goes on where it matters is the next step after this one, and the planner learns to decide where.
  (0.20 less were worth 80 Elo in step 7, 0.31 less 175 in step 8.)
- If only the search gets there, the idea is right and the loops look in the wrong places: then the choice of where to look is what has to be learned.
- If nothing reaches 0.10, the network stays what is worth working on.

What is chosen here is only the plan; a match decides, as always.

**Result (31 December, 2 x T4, 2.2 hours): it does pay, and the second case holds: the search gets there, the loops do not.** Three of the eight processes were killed without a word before their first position, probably for lack of memory, so there are 9,838
positions for the wide network and 14,757 for step 8's; they had been dealt out by lot. Given away per 100 moves, in brackets how much less than with today's dream:

| | Boards | The wide network | Step 8's network |
|---|---|---|---|
| The likeliest move, one look | 1 | 1.73 | 1.92 |
| **Today's dream** | 51 | **0.85** | **0.98** |
| Loops, the favourite's line, 4 times | 97 | 0.77 (0.08 [0.03, 0.12]) | 0.91 (0.06 [0.02, 0.11]) |
| the same, 16 times | 236 | 0.76 (0.09 [0.04, 0.14]) | 0.86 (0.12 [0.07, 0.17]) |
| Loops, the runner-up's line too, twice | 97 | 0.77 (0.08 [0.04, 0.12]) | 0.84 (0.14 [0.09, 0.18]) |
| the same, 8 times | 236 | 0.74 (0.11 [0.05, 0.16]) | 0.84 (0.13 [0.09, 0.18]) |
| the same with 2 replies and 2 answers, 16 times | 237 | 0.83 (0.02 [-0.03, 0.07]) | 0.94 (0.04 [-0.01, 0.09]) |
| Search, worst reply | 100 | 0.74 (0.11 [0.06, 0.17]) | 0.75 (0.23 [0.17, 0.28]) |
| Search, worst reply | 200 | 0.67 (**0.18** [0.12, 0.24]) | 0.69 (**0.29** [0.24, 0.34]) |
| Search, worst reply | 400 | 0.62 (0.23 [0.17, 0.28]) | 0.63 (0.35 [0.29, 0.40]) |

- *Thinking further is worth about as much as a whole step of teaching:* 0.20 less were worth 80 Elo in step 7. The gain is smaller for the better network, and with 400 boards both choose equally well.
- *The loops stop getting better after about 100 boards, the search does not.* What the loops gain, they gain where the first two moves are close (wide network, 16 times: 0.17 less there, 0.01 where today's favourite is clearly ahead). The
  version with 2 replies and 2 answers, which goes deepest, even gets worse again: where the favourite is clearly ahead it gives away 0.15 more. There a deep board that is judged wrongly talks us out of a good move.
- *Looked at afterwards, a lead only:* the loops believe the one board at the end of a line, the search averages over many. If the loops' judgements after 0, 1, 2, 4, 8 and 16 rounds are simply averaged, without one more board, they give away
  0.15 [0.11, 0.19] less with the wide network instead of 0.09, and 0.18 [0.14, 0.22] instead of 0.12 with step 8's; all three kinds of loops together 0.17 and 0.22. So they do look in useful places. What they lack is doubt.

### Loops that doubt (2026-12-31, a measurement, nothing is trained; written before the numbers are there)

The loops see useful things, but they believe whatever they saw last. So two questions: how much should a dream that goes on believe a single deep board, and where should it go on? To try many answers without paying for each of
them on the graphics cards, very generous dreams are recorded once (`scripts/record_thoughts.py`, plan `thoughts`): step 8's network and the wide one, real boards, up to 20,000 held-out positions that the measurement above has not used. Every
position gets today's dream, then a thought (3 replies, 3 answers to each, 12 boards) from each of its 36 last boards, then further down whatever four different rules ask for, some 1,000 boards in all. Kept is, for every board, who
is winning, the network's own doubt (how wide its distribution of win chances is) and how likely the move was that led there.

Then rules are replayed on the recording, on an ordinary processor (`scripts/try_thinking.py`, `chessr/thinking.py`), with at most 16 thoughts, that is 243 boards:

- *How much to believe:* a board's own win chance keeps some weight beside what the dream behind it says, perhaps more where the boards behind it are the more doubtful ones. A reply that is nearly as bad for us as the worst one
  counts as well. The loops so far are the special case in which only the last board of a line counts.
- *Where to go on:* at the ends of the lines of the best candidates, as the loops did, or where a surprise as large as the network's doubt would do most to change our choice, and nowhere if none would.

How it will be read:

- The rules are tried on the positions of three openings out of five, with both networks: what counts is the average. The best one is then tested once on the other openings, which nobody has looked at until then.
- If it gives away at least 0.15 less there than today's dream, the whole interval above 0, it is built into the player, with pictured boards and today's planner, and a match against today's best player decides: both
  with step 8's network, the only difference is that one of them thinks on.
- Between 0.10 and 0.15 it gets its match as well, but the search with its 0.18 says then that there is more to be found. Below 0.10 it does not.

**Can the judge read pictures that deep? (written before the numbers are there)** The rules are tried on real boards, the player dreams in pictures. The compiled loop is right: it finds to five decimals what a plain walk finds that goes to every
board alone, picture by picture (`tests/test_dreamlearn.py`). But the judge reads a picture some 0.014 differently from the real board (step 6), its lessons went only 3 half-moves deep, and a dream that thinks on goes further. So
`scripts/check_drift.py` follows 512 lines of 12 half-moves and asks both networks about every board in four ways: from the picture as the dream has it today; from one picture after a board that was read off its picture and looked at
again like a real one ("on"); from the board itself, read off and looked at again ("all"); and from the real board. Stockfish says who is right. All pictures so far showed the right board, so looking again costs little (the two frozen
blocks, about a tenth more work) and could take the error away that grows from picture to picture.

- If one of the two ways has a smaller squared error than today's pictures from the 4th half-move on, the whole interval above 0 with both networks, the dream that thinks on uses it.
- If the same is true for the first three half-moves, today's dream is compared with and without it on the 20,000 held-out positions as well; it is used there if it gives away less with both networks taken together, the whole interval above 0.
- If neither, the pictures stay as they are.

**Result (2026-12-31, free processor, 34 minutes; 384 lines, 4,482 boards from 199 openings): neither, the pictures stay as they are.** How far off the judge is, against Stockfish (root of the mean square):

| The judge reads | step 8's network, half-moves 1 to 3 | 4 to 12 | wide network, 1 to 3 | 4 to 12 |
|---|---|---|---|---|
| **the picture, as today** | **0.071** | **0.087** | **0.066** | **0.078** |
| one picture after a board looked at again ("on") | 0.077 | 0.089 | 0.068 | 0.079 |
| the board looked at again ("all") | 0.079 | 0.092 | 0.070 | 0.081 |
| the real board | 0.078 | 0.091 | 0.069 | 0.081 |

- *Nothing drifts.* The judge is 0.018 (step 8's network) and 0.012 to 0.015 (the wide one) away from what it says on the real board after 12 pictures as after one. All 64 squares, castling and en passant were right on every
  board; the 50-move clock was wrong on 2 of 100.
- *It reads pictures better than real boards,* with both networks (squared error 0.0008 less [0.0003, 0.0014] and 0.0004 less [0.0001, 0.0008]): nearly all boards of its lessons were pictures. So what was measured on real boards (`deeper`,
  the recordings) is, if anything, a little worse than what the player has. Looking again would throw this away, and was taken out of the player again (commit 99991b4 has it).
- *Its doubt is honest,* and the loops are built on that. Boards sorted by what the network says about how far off it may be, against how far off it is: 0.03 and 0.03, 0.05 and 0.04, 0.07 and 0.07, 0.10 and 0.09, 0.17 and 0.20
  (the wide one 0.03 and 0.03, 0.04 and 0.04, 0.06 and 0.06, 0.09 and 0.09, 0.16 and 0.18). It leans to neither side.

**Changed before the best rule is tested (2026-12-31).** The recording has 19,728 positions with step 8's network and 13,824 with the wide one. On the openings to try on (21,878 positions of 451 openings; today's dream gives
away 0.967 with step 8's network and 0.862 with the wide one), with at most 192 boards more than today's 51:

| Rule | boards | step 8's network | wide network | together |
|---|---|---|---|---|
| the loops so far: two lines, only the last board of a line counts | 217 | 0.172 less | 0.121 less | 0.151 less [0.115, 0.186] |
| a board's own word counts a third | 228 | 0.135 | 0.105 | 0.122 [0.090, 0.156] |
| **every depth counts the same**, and a move that is nearly as good counts as well | 236 | 0.262 | 0.203 | 0.238 [0.197, 0.277] |
| the same, but it goes on where a surprise would do most to change the choice | 235 | 0.267 | 0.211 | 0.244 [0.203, 0.286] |
| the same, with smaller thoughts: 2 replies, 2 answers to each, four at once | 223 | 0.284 | 0.253 | **0.271** [0.231, 0.312] |

- *What the loops lacked is the average.* All boards along the line of best play answer the same question: who is winning? The last one knows more, but it is one judgement, and going for the best of many judgements picks the lucky
  mistakes. If every depth counts the same, the mistakes cancel each other, and what is new still counts.
- *Now it pays to think longer.* With the old rule 48 thoughts gain less than 16 did (0.10 against 0.14). With the new one it is 0.12 after 2 thoughts, 0.24 after 16 and 0.27 after 48, although the recording has holes by then.
- *Two replies and two answers are enough.* Such a thought costs 6 boards instead of 12 and gains nearly as much, so there can be twice as many. The first dream needs its 3 and 3 (with 2 and 2 there it gives away 0.05 to 0.07 more in the end).
- *The rule was drawn up by hand, and there is little left to tune:* 22 changes of one part each, tried one after the other, gained 0.01 at most. Nor do
  learned weights help: nine ways of settling the same finished dream, combined by least squares and tested on openings they had not seen, give away 0.690 instead of 0.681 (step 8's network) and 0.578 instead of 0.602 (the wide one).
- *The judge's error between the moves* falls from 0.044 to 0.036 with step 8's network and from 0.040 to 0.034 with the wide one, and the size of the differences stays right (Stockfish's are 1.02 times ours). The first impression of
  a move, which the rule still adds, says nothing more once the dream has thought on.
- *The wide network still helps when both think on.* On the 9,008 positions that were recorded with both networks: 0.970 (step 8's) and 0.862 (wide) without, 0.673 and 0.602 with thinking on; the difference is 0.071 [0.032, 0.114].
- *Not our invention:* the plain average of all depths along the best line is how [Value Prediction Networks](https://arxiv.org/abs/1707.03497) planned in 2017, and a tree search that knows how unsure its judge is exists as
  [Epistemic MCTS](https://arxiv.org/abs/2210.13455).

So the limit is now 243 boards, however many thoughts that makes (32 of the small ones); before it said 16 thoughts. Everything else stays as written above: the openings kept back are opened once, for one rule.

**Correction (the same evening, the openings kept back are still closed).** "Little left to tune" is true only close to the rule drawn up by hand. Four wide searches (free processors, 50 minutes each, 3,942 rules, thoughts of 3 replies and
3 answers as planned) started from different places and ended in one and the same other place, and it is clearly better. All 50 best rules look alike:

| Rule, on the openings to try on | boards | step 8's network | wide network | together |
|---|---|---|---|---|
| every depth counts the same, 16 thoughts of 3 and 3 | 235 | 0.267 less | 0.211 less | 0.244 less |
| the same with 32 thoughts of 2 and 2, its numbers searched for as well | 223 | | | 0.283 |
| **the best of the searches, 16 thoughts of 3 and 3** | 203 | 0.327 | 0.274 | **0.305** [0.266, 0.342] |

- *A board's own word counts about an eighth* beside what the dream behind it says, and more where the boards behind it are the more doubtful ones. So the last board of a line keeps the most weight, and the ones before it still count, less and
  less the further up they are, as in the [λ-return](https://doi.org/10.1007/BF00115009) of learning from later predictions. Both ways out are worse: 0.734 is given away if only the last boards count, 0.691 if the own word counts a third, 0.625 with
  an eighth.
- *The first impression of a move counts a fifth of what it does today* (0.004 for the log chance instead of 0.02).
- *Small thoughts gain nothing here* (0.651 with 2 and 2 at the same number of boards), so the change of the limit above is withdrawn: at most 16 thoughts, 243 boards, as it was planned.
- *Today's 53 boards say more than the player hears:* the rule gives away 0.059 less [0.032, 0.086] before the first thought, only by reading the same dream differently.
- *Longer still helps, but little:* 0.29 after 16 thoughts, 0.32 after 48 (on half of the positions; the recording has holes there).

**The rule that is tested, once:** own 0.124 by doubt, soft 0.0175 with move chances to the power 0.114, trust 0.0042; four thoughts at a time, four times, where a surprise of 1.53 times the network's doubt (0.0264 at least) would do most to change the
choice (`configs/think.json`).

**Result (2026-12-31): it holds.** 11,674 positions of the 300 openings kept back, given away per 100 moves:

| | today's dream | thinking on | less |
|---|---|---|---|
| step 8's network | 1.017 | 0.708 | 0.309 |
| wide network | 0.924 | 0.652 | 0.272 |
| **together** | 0.979 | 0.685 | **0.294** [0.237, 0.349] |

That is what it was on the openings to try on (0.305), so the search among 3,942 rules has not fooled itself, and it is about twice the 0.15 that was asked for. 0.192 of it comes with the first four thoughts, 0.259 with eight. The tree search
above, on other positions, gained 0.18 (wide) and 0.29 (step 8's network) with as many boards. So the player gets this rule, and a match decides.

**In the player itself (2026-12-31, Kaggle 2 x T4, 23 minutes): the same gain.** Now everything is pictured and the dream decides itself where it goes on, with step 8's network, on 10,000 held-out positions that no rule was tried on and on 2,000 fresh ones from
games of its own. Given away per 100 moves:

| | today's dream | thinking on | less |
|---|---|---|---|
| held out, simple rule | 0.974 | 0.702 | **0.27** [0.22, 0.32] |
| held out, today's planner | 0.963 | 0.749 | 0.21 [0.16, 0.26] |
| fresh, simple rule | 0.982 | 0.704 | 0.28 [0.16, 0.41] |
| fresh, today's planner | 0.928 | 0.747 | 0.18 [0.08, 0.29] |

- *It blunders less.* Moves that give away 10 or more fall from 2.0% to 1.1%; the best move, or one as good, is found in 78.4% instead of 74.8%.
- *Today's planner does not quite fit any more.* It learned from wins while it read the short dream, and with the longer one it gives away 0.05 more [0.02, 0.08] than the simple rule. The match is played as it was written down, with the same planner
  on both sides, so that thinking on is the only difference. A planner that learns while it reads the longer dream comes after that.
- *Speed:* 58 positions a second with today's dream, 13 thinking on; asking only the judge that leads should make that about 18.

**The match (2027-01-01): +191 Elo [+174, +209]. This is the new best player.** 1,000 games between the best player so far and the same player thinking on: the same networks, the same planner, nothing was trained. It won 571, drew 359 and lost 70, 75.0% (76.7% with White, 73.4% with Black).
Of the 500 openings it won 370 over both games, 111 were level, 19 were lost. Counted again from the moves alone, with the same result. No step since the first dreams has brought more.

**Against Stockfish 19 with 3,000 nodes a move (2027-01-01, a measuring stick): 61.1%, +79 Elo [+51, +106].** 400 games from the same 200 openings as on 28 December, both colours: 163 won, 163 drawn, 74 lost (White 60.8%, Black 61.5%). The player before it had scored 42.5%, -52. So the goal set for
step 9, at least 50%, is reached before the wide network has played a single game.

- *Two thirds of the gain show against a stranger:* +131 Elo against Stockfish, +191 against its own predecessor.
- On our ladder, where Stockfish with 3,000 nodes stands at +430, these games put the player at +509 [+481, +536]. By the same games alone the one before it stood at +378.
- *Some half points are gifts again.* In 11 of the 19 draws by the fifty-move rule the player stood lost, in 9 of them with a bare king: with so few nodes Stockfish cannot always mate with a rook. Counted as lost, the score would be 59.8%, +68. Of the 130 draws by repetition none was lost, and
  10 were better or won for the player.
- *Checked* by the second program: 400 different games, every move allowed, every result right.

**Is today's planner still worth its place? (written before the games are played)** After the match, if there are graphics card hours left this week: 1,000 games between two players that both think on, in one and the same dream. One goes by the rule alone
(`rule:0.0042`, no planner), the other by today's planner. If one of them is better, the whole interval beside 0, it is the one to go on with; if neither is, the planner stays. Only games can say it: learning from wins
has made players stronger before without changing what they give away.

### Lessons where there is doubt (2026-12-31, a change of step 9's second night, written while that job still waits for its TPU)

**What the recording also shows** (`scripts/where_to_learn.py`, only the openings to try on). Both networks have judged the same 9,008 positions, step 8's and the wide one, which began as its copy and learned for one night. The boards after
their four candidates, compared with Stockfish:

| Doubt before that night | boards | of the squared error | of what the night taught |
|---|---|---|---|
| below 0.05 | 57% | 8% | 6% |
| 0.05 to 0.10 | 29% | 30% | 15% |
| 0.10 to 0.14 | 8% | 21% | 12% |
| above 0.14 | 6% | 42% | 67% |

- *The network knows what it does not know.* Error divided by doubt is 0.97 to 1.03 for nearly every kind of board: opening or endgame, in check or not, with a piece hanging, with a pawn about to promote. Adding such facts about a board to the doubt
  foretells its error no better (0.485 instead of 0.474 of the variance of its logarithm).
- *Where it is sure, a lesson is wasted.* More than half of the boards of a night teach next to nothing.
- *One glance tells.* The doubt about a position itself, before any of its moves is played, says how much there is to learn from its eleven boards: in the most doubtful third of the positions lie 67% of the error between the candidates and 67% of what the
  night taught about them. That glance costs about a thirtieth of the lesson on those boards.

**So the second night chooses.** In every step the network glances at four times as many positions (of the practice and of our own ones) as there is room for and learns from a quarter of them, drawn by lot with weights doubt squared (`--pool 4`). By the
numbers above there is twice as much to learn in a row then (1.95 times the error, 1.94 times what the first night taught), for about an eighth more work. The surest fifth still comes, 14 times less often than before, and DeepMind's single moves
stay as they are, a fifth of all boards: so what the network knows is still asked for. The new positions for Stockfish are chosen in the same way, one in three (`--glance 3`). Only the position decides, never Stockfish's answer: otherwise the network
would learn that things are always as unclear as in the rows it is shown, and its doubt would no longer be honest. Nothing is downloaded beyond what this night was allowed anyway.

Known relatives: [prioritized experience replay](https://arxiv.org/abs/1511.05952), [importance sampling by the size of the gradient](https://arxiv.org/abs/1803.00942), and the "surprise weighting" of [KataGo](https://github.com/lightvector/KataGo/blob/master/docs/KataGoMethods.md). Those go by the
error or by what a search found out; here a network whose doubt is honest needs no answer to know where to look.

**How it will be read.** The first night brought the error between the candidates from 0.0550 to 0.0513 on the held-out positions, with 580 million boards. My guess for a second night of the old kind is 0.049. If the new one does not get below that, choosing is
not worth its extra work, and that will be said here. The marks of step 9 stay what they are. If the TPU is free before the change is tested, the night goes ahead as it was planned.

### Second thoughts (2026-12-31, the plan, written before its numbers are there)

**What is missing when the player that thinks on still goes wrong** (`scripts/check_mistakes.py`; nothing is trained). All 1,150 positions of 12,870 in which it seems to lose more than 0.02 were looked at again: Stockfish with 1,000,000 nodes on the
best move and on the chosen one, and then along its best play, asking the network about every board on the way.

- *More than half of these mistakes are none.* By the labels (20,000 nodes) 0.054 is given away in each of them, by the longer look 0.027; only 43% are real, and in 28% the player's move is even the better one. That does not mean that less is left to gain, because the labels also
  overlook mistakes elsewhere: see the finer ruler below.
- *Thinking longer in the same way does not help any more.* With 24, 32 or 48 thoughts the rule gives away as much as with 16 (0.62 with step 8's network, 0.59 with the wide one; the differences are below 0.01, although three thoughts in four that it wanted
  beyond 16 were recorded).
- *Choosing more cleverly where to think does not help either.* Today's rule asks of every board "would this one thought change my mind?". The other question, "by how much would it shrink what I must expect to lose by choosing now, unsure as I am about both moves
  altogether?", gives away as much (twelve versions, all within 0.02 of today's rule, with both networks). Four thoughts at once are the best number: one or two at a time are 0.02 to 0.03 worse, all sixteen at once 0.1 worse.
- *Most of the real damage comes from moves that were never pictured:*

| What was missing | share of what is lost | share of the mistakes |
|---|---|---|
| **a move on the way was not among the few the dream looks at** | **48%** | **42%** |
| the network does not see it within the next 12 half-moves either | 22% | 30% |
| all moves were proposed, but no thought went there | 21% | 19% |
| the board was in the dream and did not count enough | 9% | 9% |

- *The missing move is seldom far away.* Three quarters of the damage done by missing moves (78%) is done by the network's 4th to 6th choice, and nearly three quarters (72%) by a reply of the opponent's, half of it by the very first one.

- *On an average board it is a small thing.* 120,000 positions named by the wide network, Stockfish with 5,000 nodes: the best move is among the 4 candidates in 92.5%, among the 3 replies in 88.1%, among our 3 answers in 88.6%. It costs 0.04, 0.14 and 0.15 per 100
  boards, but nearly all of that lies in a few boards.
- *The network knows where to look for them.* 6,000 boards whose best reply the wide network does not have among its three, seen by step 8's network: 84% of the damage is done where its doubt about the board is above 0.06, on 29% of these boards.
- *It cannot be calculated away.* If a reply may be missing, a move is worth a little less than the dream says. True, but this explains 1.5% of the dream's squared error (0.7% with the wide network). The missing moves have to be pictured.

**A finer ruler** (2026-12-31, `scripts/finer_labels.py`). Our labels come from Stockfish with 20,000 nodes for each move. How much of what we measure is their own error? Stockfish looked again, with 1,000,000 nodes, at all four candidates of 3,000 positions from the openings that were
kept back. Given away per 100 moves, among these four:

| who chooses | step 8's network, by our labels | by the finer ruler | wide network (2,112 of the positions), by our labels | by the finer ruler |
|---|---|---|---|---|
| one look | 2.06 | 2.25 | 1.79 | 1.94 |
| today's dream | 1.02 | 1.14 | 0.93 | 1.11 |
| **thinking on** | **0.72** | **0.77** | **0.65** | **0.78** |
| our labels themselves: Stockfish, 20,000 nodes for each of the four moves | | 0.54 | | 0.61 |

- Thinking on is worth as much by the finer ruler: 0.37 less given away [0.25, 0.49] with step 8's network, 0.33 less [0.24, 0.43] with the wide one, a third and 30%.
- The player that thinks on is now 0.23 [0.13, 0.33] behind its own teacher in this (the wide one 0.17 [0.03, 0.33]). Today's dream is 0.60 behind, one look 1.71.
- *How many nodes does Stockfish itself need to choose as well?* It was given the same positions and had to play one of the same four moves (`scripts/finer_labels.py stockfish`):

| Stockfish 19, nodes a move | 100 | 300 | 1,000 | 3,000 | 10,000 | 30,000 | 100,000 |
|---|---|---|---|---|---|---|---|
| gives away, by the finer ruler | 2.10 | 1.73 | 1.30 | 1.02 | 0.70 | 0.55 | 0.42 |

  So one look (2.25) chooses a little worse than Stockfish with 100 nodes, today's dream (1.14) between 1,000 and 3,000 nodes, which is just where it stood in real games (80.5% and 42.5%), and the player that thinks on (0.77) between 3,000 and 10,000, near the 10,000.
- The four moves are given here, so this says nothing about moves that are not among them, and nothing about playing strength as such: that is for matches to say.

**How games are lost** (2027-01-01, `scripts/autopsy.py`: Stockfish, 20,000 nodes, looks at every board of the 800 games that the best player of December, which did not think on yet, played against Stockfish with 3,000 and with 10,000 nodes; what a move gave away is how much the win
chance fell):

- *By many middling slips, not by a few blunders.* In the 151 games lost against 3,000 nodes it gave away 1.21 in all: 10% of that in moves that cost 0.3 or more, 19% in moves of 0.15 to 0.3, 36% in moves of 0.05 to 0.15 (five a game), the rest in small change.
- *In the middle game.* The lost games were last level with 21 pieces on the board (half of them with 16 to 25). With 17 to 24 pieces it gives away 2.45 per 100 moves, Stockfish with 3,000 nodes 2.14; with 8 or fewer 0.67 against 0.75, so endgames are no special weakness.
- *Overall it moved about as well as Stockfish with 3,000 nodes* (1.49 against 1.41 per 100 moves, and 42.5% of the points); Stockfish with 10,000 nodes gives away 0.88 against it.
- *The player that thinks on, in its own 400 games against 3,000 nodes (added the same day):* 1.44 against Stockfish's 1.60 per 100 moves. It has gained where many pieces are on the board: 2.10 instead of 2.45 with 17 to 24, 1.81 instead of 2.04 with more. With 16 or fewer nothing has changed (1.26 and
  0.74), but 400 games are few for that: on the 12,870 positions of the openings to try on, thinking on gives away 0.18 less with 9 to 16 pieces [0.10, 0.25] and 0.12 less with 8 or fewer [0.05, 0.21], where with more pieces it is 0.32 to 0.39. It loses in the same way as before, by middling slips in the middle game: the lost games were last level with 20 pieces, and the move that cost the balance gave away 0.22 (middle).

**The change.** So far every thought goes deeper: it starts at one of the last boards and follows the three likeliest replies and our three likeliest answers. Now a thought may also come back to a board where one has already started, and ask one of two questions
(`chessr/wider.py`):

- *What else could they play?* Their next three replies, with our three answers to each. Only our favourite move can be spoiled by that, so it is asked there only.
- *What else could we play?* Their three replies once more, with our next three answers to each. Only a move that is not our favourite can become it by that, so it is asked there only.

All thoughts compete for the same 16 places by one measure: how much our choice is expected to improve by them. For the new ones that is the chance that the best move is one of these three (the network's own word), times how much better it would then be (the network's doubt about
that board, times a number to be found), times how much this board counts for the candidate. No new weights, no more boards, nothing is trained.

**How the rule is found.** Dreams are recorded once more, with six moves of every board and thoughts wherever six different rules want them (`scripts/record_wider.py`), on the same positions as before; then rules are replayed without the network
(`scripts/try_wider.py`), only on the openings to try on. The player does exactly what the replay does (`tests/test_dream_wider.py`: 0.00000 apart on pictured boards), and the old way of thinking is still the same program, to the last byte.

**How it will be read.** The best rule goes into the player and is measured there once (plan `second-mark`), against the player that thinks on by today's rule, with as many thoughts, on the 10,000 held-out positions, no planner on either side:

- At least 0.05 less given away, the whole interval above 0, and not more on the 2,000 fresh positions: passed. Then 1,000 games between the two (plan `second-match`), and it is the new way of thinking if the whole interval is above 0.
- If the best rule in the replay is not even 0.03 better than today's on the openings to try on, it is not built in.
- Two of the four searches look for rules with 32 thoughts, because thinking longer may pay again when thoughts can come back. If the best of these gives away at least 0.05 less than the best one with 16 on the openings to try on, it is measured in the player as well, against
  the one with 16 thoughts, and is only used if it gives away at least 0.05 less there too, the whole interval above 0: it costs nearly twice as many boards.

**And could it think of the right move in the first place? (an experiment, written before its numbers are there)** The lesson so far says "Stockfish plays this move" and counts every board the same, although on most boards it hardly matters which move is missed. On the 6,000
boards above, 72% of the damage is done where the board turns out better for the side to move than the network had thought. So a lesson could count boards by that surprise. [KataGo](https://github.com/lightvector/KataGo/blob/master/docs/KataGoMethods.md) does so for its "optimistic
policy": an extra head for moves, taught on positions weighted by how much better things soon went than forecast, measured in the error the forecast itself expected; they put it at 40 to 90 Elo. Here the network stays as it is, and only copies of its last layer, the one that scores
moves, learn on (`scripts/try_proposals.py`, plan `proposals`, 25 minutes on the graphics cards): on the same boards of our own dreams with the same answers, one counting all boards the same, the others by doubt, by surprise, by surprise in doubts, as KataGo does, or by what the
missing move had cost. Then Stockfish (20,000 nodes) says what the moves are worth that they propose, on 4,000 positions of openings that nobody has learned from:

- If the three moves of one of the copies, or the network's first two and one of a copy, give away at least a quarter less per 100 boards than the network's own three, the whole interval above 0, the next lesson on the TPU gets this way of counting.
- Such a copy does not even have to wait for the TPU: it can be put into today's network (`scripts/with_proposals.py`), which then values boards exactly as before and only names other moves. It is measured in the player once (plan `proposals-mark`), both networks thinking on by
  today's rule: at least 0.05 less given away on the 10,000 held-out positions, the whole interval above 0, and not more on the 2,000 fresh ones. Then 1,000 games.
- If not, the last layer alone cannot do it, and nothing is changed without another trial.

**Result (2027-01-01): no. The last layer alone cannot do it.** 25 minutes of learning on 6.2 million boards, then Stockfish looked at every move that the network or a copy proposes, on 43,968 boards of 4,000 positions. Given away per 100 boards if only three moves are looked at:

| whose three moves | given away | less than the network's own |
|---|---|---|
| the network's own | 0.248 | |
| a copy that counts all boards the same | 0.250 | -0.002 [-0.007, 0.003] |
| by doubt | 0.249 | -0.001 [-0.006, 0.005] |
| by what the missing move had cost | 0.255 | -0.007 [-0.020, 0.005] |
| by surprise | 0.262 | -0.015 [-0.029, 0.000] |
| by surprise in doubts | 0.260 | -0.012 [-0.026, 0.000] |
| as KataGo does | 0.273 | -0.025 [-0.040, -0.012] |

The network's first two moves together with one of a copy's come out the same (0.246 to 0.257, no difference with an interval beside 0). A quarter less was asked for; nobody is better at all, and the more a copy looks at surprises, the worse it names. Which move it was that the network missed is
evidently not to be read from its last state by one layer. The thought that comes back for a second look stays the way to these moves, and the rest is for the next lesson of the whole network.

### Thinking longer where it matters (2027-01-01, the plan, written before the player's own numbers are there)

**The waste.** So far every position gets its 16 thoughts, whether there is anything to decide or not. A person looks for long where it is hard and moves at once where it is clear. The dream already knows the difference: it weighs every thought by how much our choice can be expected
to improve by it. Until now that only said *where* to think. Now it also says *when to stop*: a position in which no thought is worth a certain least gain any more (`enough`) has finished, and one that stays open may have up to 48 thoughts.

**What the replay says** (the recording for second thoughts, 12,870 positions of the openings to try on, step 8's network; second thoughts with the first numbers I tried, 0.5, 0.5 and all six moves alike):

| way of thinking | a thought has to be worth | thoughts on average | boards | given away per 100 moves |
|---|---|---|---|---|
| today's | nothing: 16 everywhere | 16 | 206 | 0.641 |
| today's | 0.0005 | 7.5 | 140 | 0.644 |
| today's | 0.001 | 5.4 | 115 | 0.639 |
| today's | 0.002 | 3.7 | 96 | 0.659 |
| with second thoughts | nothing: 16 everywhere | 16 | 210 | 0.633 |
| with second thoughts | nothing: 32 everywhere | 32 | 304 | 0.591 |
| **with second thoughts** | 0.0005 | 7.8 | 143 | **0.600** |
| with second thoughts | 0.001 | 5.9 | 121 | 0.606 |

- *Most thoughts change nothing.* Today's way of thinking is as good with a third of them, if they go to the positions that need them. In the bold line, a quarter of the
  positions get at most one thought, half of them five or fewer, one in twenty 26 or more.
- *With second thoughts it is better and cheaper at once:* 0.04 less given away [0.02, 0.06] than today's 16 thoughts everywhere, with 30% fewer boards, and nearly as little as with 32 thoughts everywhere.

**In the player** (`chessr/wider.py`, `share_out`). A graphics card works on many positions at once, and now they want to think for different times. So the thoughts are shared out: half as many at a time as there are positions, first those of the positions with most to gain, until nobody
wants to think any more. How a position thinks does not depend on the others, only when it gets its turn; the tests compare it with the replay, thought by thought.

**How it will be read.** The rule is searched for on the openings to try on (all its numbers, 150 boards a move on average) and confirmed once on the openings kept back. Then it goes into the player and is measured there once (plan `second-mark`, 10,000 held-out positions and 2,000 fresh
ones, no planner on either side) against the player that thinks on by today's rule, 16 thoughts everywhere. This takes the place of the marks for second thoughts above.

- Passed if it gives away less, the whole interval above 0, and pictures no more boards.
- Then 1,000 games between the two (plan `second-match`). If the whole interval is above 0, it is the new way of thinking. If 0 lies inside and the lower end is not below -15 Elo, it is taken as well, because it costs less; otherwise not.

**What the replay found** (2027-01-01). Three searches of 50 minutes from different starts looked at 500 rules on all positions. The best ones are very different in their numbers and alike in what they give away (0.586 to 0.590), so nothing hangs on a single number. I took the middle of
the best thirty instead of the best one, and looked at the openings kept back once:

| positions | today: 16 thoughts everywhere | longer where it matters | less given away |
|---|---|---|---|
| 12,870 of the openings to try on | 0.641 with 206 boards | 0.592 with 143 boards | 0.049 [0.026, 0.073] |
| **6,858 of the openings kept back** | 0.711 with 205 boards | **0.645 with 146 boards** | **0.067 [0.028, 0.105]** |
| the 3,000 of these with 1,000,000 nodes a move | 0.767 | 0.735 | 0.032 [-0.022, +0.089] |

*Confirmed: better and a third cheaper.* On average it takes 8 thoughts instead of 16: seven that go on, one that asks "what else could they play?" and, every other position, one "what else could we play?". It goes into the player.

### The fifth to eighth move (2027-01-01, the plan, written before any number is there)

**The blind spot that is left.** The player has only ever chosen among the four moves that the network finds likeliest. The best of these four gives away 0.22 per 100 moves, the best of the likeliest eight next to nothing (measured in December), and thinking on gives away about 0.7 *within*
the four: so of all that is lost now, about a quarter is moves that never had a chance. In December a dream of eight moves was no use all the same: it cost twice the boards and found a fifth of what was to be found, because it judged too coarsely to recognise the rare good move among the others.
Two things have changed since. Thinking on judges more finely. And the player now knows what a thought is worth, so it does not have to look at all eight for long.

**The change.** Four more boards: the network glances at the positions after its fifth to eighth move. From then on such a move is just a board that nobody has thought about yet, like all others: whether a thought goes there is decided by the same question as ever, what could change our choice most? A
move that looks bad at a glance is never looked at again; one that might be the best gets its thoughts first. Only a move that has been thought about may be played. No new number in the rule, nothing is trained (`chessr/wider.py` was written for more than four candidates from the start).

**How it is tried out.** The same positions are recorded once more with step 8's network and its eight likeliest moves (`scripts/record_wider.py --candidates 8`, 20 minutes on the graphics cards). Then Stockfish says what *all eight* are worth, with 100,000 nodes each instead of 20,000
(`scripts/label_candidates.py`, on free processors), because the old ruler has reached its end: Stockfish's own choice with 1,000,000 nodes gives away 0.54 by it, and the best rules are at 0.59. The lab compares two players on this record, both measured by the best of the eight moves: one that knows
four of them and one that knows all.

**How it will be read.** The rules for both are searched for on the openings to try on, with the same 150 boards on average. Eight candidates go into the player if they give away less on the openings kept back, looked at once, with the whole interval above 0. Then the mark in the player and the match of
the section before this one are played with everything together: thinking longer where it matters, second thoughts and eight candidates against today's best player.

**The result** (2027-01-01). On the openings to try on, two searches of 50 minutes for each side agree with each other: with the same 150 boards, four candidates give away 0.958 and 0.958 per 100 moves, eight 0.885 and 0.884. Then the one look at the openings kept back (5,708 positions, 300 openings):

| who | boards a move | gives away per 100 moves |
|---|---|---|
| four candidates, the best rule found on these dreams | 160 | 0.982 |
| four candidates, the rule confirmed in the section before the last (`configs/second_four.json`) | 153 | 0.975 |
| eight candidates | 152 | 0.943 |
| **eight candidates, a thought at half the price** (`configs/second.json`) | 179 | **0.910** |

- *By the letter of my rule, eight candidates have missed the mark by a hair:* with the same boards they give away 0.038 less, but the interval is [-0.003, +0.080].
- *The rule that was meant for the player does better.* I had chosen the lower price before this look, on the openings to try on, because there eight candidates gained from a few more boards, up to about 180, and four did not (0.957 with 157 boards, 0.962 with 178). It gives away 0.065 less than the
  confirmed rule for four [0.021, 0.109] and 0.072 less than the other one [0.033, 0.111], and it still needs 13% fewer boards than today's player (206).
- *So the player itself decides.* Both rules go through the mark, each against today's 16 thoughts everywhere, on the same 12,000 positions that no rule was made with (plans `second-mark` and `second-mark-four`). The one that gives away less there goes into the match, if it passes.
- Where the eight-candidate player still loses, 99.6% of the loss are moves that it did think about and judged wrongly. From here on the network's eye is the limit, no longer the choice of what to think about.

### What the new way of thinking still does wrong (2027-01-01, a check, nothing is trained)

**The check** (`scripts/check_mistakes.py`, plans `eight-why-0` and `-1`). In 1,342 of the 10,676 positions of the openings to try on, the player with eight candidates gives away more than 0.02; they hold 79% of its loss. In 600 of them it thinks again, 280 boards each. Then Stockfish says with 1,000,000 nodes
what its move and the best one are really worth, and plays on from there as well as it can, until it comes to a board that the player has not pictured.

*Half of what the ruler calls a loss is none.* By its values (100,000 nodes) each of these choices costs 0.053, in truth 0.027; in 24% of them the player's move is even the better one. 255 are real mistakes:

| what was missing | share of what they cost | share of the mistakes |
|---|---|---|
| the line breaks off: no thought went on from a board that matters | 33% | 29% |
| one of the fourth to sixth likeliest moves there; no second look came back for it | 22% | 20% |
| nothing: even at the end of the line the network does not see it | 21% | 29% |
| a move that is not among the six likeliest | 12% | 13% |
| nothing: it was all pictured and weighed wrongly | 12% | 9% |

- *Two thirds of the loss are boards that were never pictured,* and not because they are far-fetched: where the line breaks off, it is after four half-moves in two cases out of three, and what is missing is the opponent's likeliest reply in 71%.
- *Its doubt is honest there.* Where the line broke off, the network was off by one to three of its own doubts; more than three make up 4% of the loss. It did not trust itself too much, there were just too many other boards as doubtful as this one.
- *What does not help, by the same recordings:* telling the network who attacks what. Thirteen such facts, counted by hand, explain none of its errors on other openings. Nor knowing that a board has been there before within the dream: 0.008 [-0.007, +0.024], another move in 0.7% of the positions.
- So there are two ways on. To think longer, which the last section of this page measures. And a better eye, so that fewer boards are doubtful.

### The pupil has caught up with its teacher (2027-01-01, a measurement, and a plan written before its numbers are there)

**The measurement.** The network has learned what a board is worth from Stockfish's answers, and more than half of its lesson, the boards that tempt it, was answered with 5,000 nodes. In step 8 that was the right choice: such answers were far better than the network's own, and there were 3.6 times as
many of them as with 20,000. Now the finer ruler (1,000,000 nodes) can measure teacher and pupil by the same yardstick, on 700 of its positions, four candidates each:

| who | error between the candidates | gives away per 100 moves | repeats of the teacher's mistake (5,000 nodes) |
|---|---|---|---|
| Stockfish, 2,000 nodes | 0.059 | 1.13 | |
| **Stockfish, 5,000 nodes: the teacher** | **0.050** | **0.86** | |
| Stockfish, 20,000 nodes | 0.037 | 0.62 | |
| Stockfish, 60,000 nodes | 0.028 | 0.45 | |
| step 8's network, one look | 0.078 | 1.77 | 93% [83%, 102%] |
| the same after the short dream | 0.067 | 1.29 | 87% |
| **the same, thinking on as today** | **0.054** | **0.86** | 73% |
| the same, thinking on where it matters | 0.054 | 0.75 | 72% |

- *The player that thinks on now chooses as well as the teacher of its network, or better.* What it learns from it can still make its first look better. But where 5,000 nodes are wrong the network is wrong as well, almost as far, and thinking on mends only a quarter of that.
- *This does not say that the teacher is to blame.* What takes more than 5,000 nodes to see is hard to see at one look, whoever the teacher was. Only a lesson with better answers can tell.

**The trial.** The first night of step 9 left 18 million positions with their eleven boards, answered with 5,000 nodes, that step 8's network has never seen. Stockfish looks at some of them again, with 20,000 nodes for every board, on Kaggle's free processors, about 25,000 positions an hour and machine
(`scripts/relabel.py`, plans `teacher-0..4`). Then step 8's network goes on learning twice on the graphics cards, from the same positions, everything else alike: once with the short answers, once with the long ones (plans `pupil-short`, `pupil-long`). The measure is the error between
the moves of a position, against 100,000 nodes on the positions of the section before this one (`eight`, eight moves each) and against 1,000,000 nodes on the finer ruler's.

**A forecast first** (`scripts/probe_teacher.py`, plan `probe`; written before its numbers). The recording of the section before this one has the network's eight likeliest moves in 9,800 positions of the openings to try on. Stockfish values each of them with 5,000, 20,000 and 100,000 nodes.
The network stays as it is; on top of its last state a small correction is learned, once from each of these teachers, and measured on other openings against the 100,000 nodes. If the deeper teacher's correction is the better one, then a position shows some of what the shallow teacher
overlooks, and a network could learn it. If not, that proves little: a network that learns as a whole may come to see what its last state does not show today. *How it will be read:* if the correction learned from 20,000 nodes is less wrong than the one from 5,000 nodes by at least 0.5% of the
error, the whole interval above 0, then the second night of step 9, which is still waiting for its TPU, asks for 20,000 nodes for its new positions at once. If it is less, that night stays as it is, and the trial decides about the third.

**How the trial will be read.** The pupil of the long answers is less wrong than the pupil of the short ones, the whole interval above 0, on the first of these sets, and not more wrong on the second: then the next lesson on the TPU gets answers of 20,000 nodes. (I had first asked for at least
1% of the error. But the trial's lesson is thirty times shorter than a night on the TPU, and so is what it can show; no number of it is there yet.) With the wide network
the TPU machine's chips are the limit, not its processors, so that costs nothing but a smaller number of new positions (7 instead of 18 million a night). Otherwise 5,000 nodes stay.

**The forecast's answer** (2027-01-01, 10,676 positions of 451 openings, 81,902 moves): *a deeper teacher would hardly help.*

| a correction on top of the network's last state, learned from | error between the moves on other openings, against 100,000 nodes | less wrong than the one from 5,000 nodes |
|---|---|---|
| none: the network as it is | 0.0639 | |
| Stockfish, 5,000 nodes | 0.0638 | |
| Stockfish, 20,000 nodes | 0.0638 | 0.08% [0.05, 0.11] |
| Stockfish, 100,000 nodes | 0.0637 | 0.15% [0.07, 0.22] |

- *What 5,000 nodes overlook cannot be seen in the position,* not by this network: its last state shows 1% of it (of the square), and a small network in place of the straight line finds nothing more, although it reads 75% of what the moves are worth from the same state.
- *So the pupil does not repeat its teacher's mistakes because it has learned them.* Both find the same positions hard: what takes more than 5,000 nodes to see is what one look does not see either, whoever the teacher was.
- The 0.08% are real and far below the 0.5% asked for. **The second night of step 9 stays as it is:** 5,000 nodes, and three times as many positions for it. I also call off the trial with the two pupils (it has been rehearsed and works, `teacher-small`): a lesson of 20 million boards could not show a difference
  of this size, and five hours on the graphics cards have better uses. What limits the network is how much it sees at one look, that is its size and its practice, and what limits the player is which moves it thinks about: the section before this one.

### Practise what decides (2027-01-01, a measurement, nothing is trained; written before the numbers are there)

**Why.** Nothing is lost any more because a move was not considered: with eight candidates, 99.6% of what the player still gives away are moves it did think about and judged wrongly. So the network's eye is the limit. It has practised on boards picked by lot: the four likeliest moves of a position,
three replies to one of them, three answers to one of those. But the boards that decide a dream are not picked by lot. The player looks for the best, so it is drawn to boards where the network errs in its favour, and they lie deeper, five or seven half-moves from the position and not three.
If the network is worse there than where it practises, its practice should move there. It is an old lesson of computer chess: the boards of a search look different from the boards of games, and a program that learned from all boards of its search became far stronger than the same program
that learned from the board it stood at (2,157 against 1,362 points in their own tournament, [Veness and others 2009](https://papers.nips.cc/paper/3722-bootstrapping-from-game-tree-search)).

**Not a question of the kind of board.** Before that, a look at the 81,779 boards after the network's eight likeliest moves, which Stockfish has valued with 100,000 nodes: checks, captures, pieces that hang, threats, passed pawns, kings under attack, few pieces or many, queens on the board or not. The network
errs by 7.4 win chances of 100 on average, by 4 to 10 on any of these kinds, and everywhere it knows: its error is between 0.9 and 1.1 times its own doubt on nearly all of them. No kind of board stands out that it would have to learn.
Nor is it how the player weighs what it has pictured: a small network that reads thirty numbers about each candidate of a finished dream (its worth after every few thoughts, how many thoughts it got, how much its last boards count, how far apart they are, how doubtful) and learns from Stockfish what the rule got
wrong finds nothing. The error between the moves is 0.0424 instead of 0.0425 on openings it has not seen, and it chooses no better. What is left to ask is *where in a dream* the boards lie, and how they got there.

**The measurement** (`scripts/check_decisive.py`, plans `decisive-0` and `-1`, a free processor). The player thinks in 1,600 positions of the openings to try on, on real boards, with the new rule. Stockfish values, with 50,000 nodes each, three kinds of boards: those the lesson would have taken from the position
(*practice*), those that count most for the two best candidates (*decisive*), and last boards of the same dream drawn by lot (*any*). Three questions: how far is the network off there, does it lean to one side, and does it know (its own doubt)?

**What the recordings say already** (the network's doubt is in them, Stockfish's values are not): on the boards of the lesson the network expects to be off by 7.4 to 7.7 of 100, on those that count most in the finished dream by 6.6. That is what thinking is for: the thoughts go where there is doubt, and what
decides in the end are boards it is surer about. If it is right to be sure there, the practice is the right one. But those are also the boards that looked best to somebody, and whoever picks the best of many picks its own mistakes as well; only Stockfish can tell.

**How it will be read.** If its error on the decisive boards is at least a tenth larger than on practice boards of the same depth, or if it is a tenth larger than its doubt there while on the practice boards it is not, then a lesson with such boards is worth a trial on the graphics cards. If the network is as good
there as where it practises, the practice is the right one and it simply needs more of it, and a larger network.

**What the measurement says** (2027-01-01; 1,600 positions, 34,905 boards, an hour on each of two free processors). *The practice is the right one.* No lesson with such boards is tried; about six hours of the graphics cards stay free for something else.

| boards | the network is off by (win chances of 100, root mean square) | its own doubt there | half-moves from the position |
|---|---|---|---|
| *practice*: what the lesson would have taken | 7.87 [7.50, 8.22] | 7.71 | 1.9 |
| ***decisive*: those that count most in the finished dream** | **6.92 [6.46, 7.32]** | 6.63 | 3.9 |
| *any*: other last boards of the same dream | 8.13 [7.76, 8.46] | 7.98 | 3.9 |

- *At the same depth it is better there, not worse.* Three half-moves from the position it is off by 5.62 on the boards that decide, by 7.13 on any last board and by 8.21 on practice boards. So thinking does what it is for: what decides in the end are boards that it can judge.
- *It is honest everywhere.* Error divided by doubt lies between 0.94 and 1.08 for every kind of board and at every depth, also nine half-moves from the position, where it is off by 11 and says so.
- *It leans hardly at all.* The boards that decide look 0.4 too good for us; 0.3 for the move that is played, 0.5 for its best rival. So whoever picks the best does pick its own mistakes as well, but not many, and on both sides.
- So what it needs is more of the same practice, and a larger network: the second night on the TPU, and everything that makes a night teach more.

### Much longer (2027-01-01, a measurement, nothing is trained; written before its numbers are there)

**Why.** Most of what the player still loses it would not lose if it had looked in the right place ("What the new way of thinking still does wrong", above); only where the truth does not show even at the end of a long line is the network itself blind. So looking further has to help in the end, as it helps Stockfish: every time
it gets three times as many nodes it gives away a fifth to a third less. What the recordings say about us is much less: with a thought at a hundredth of its price, 310 boards instead of 177, it is 0.019 less of 0.87 [0.002, 0.036]. But the recordings end after 48 thoughts. At that price the rule asked for eight thoughts in
every position that nobody had recorded, and they are missing just where there is most to decide.

**The measurement** (`scripts/think_longer.py`, plans `longer-0` to `-3`, four free processors, eleven hours). In the positions of the openings to try on the player thinks on real boards by the rule of `configs/second.json`, only that a thought has to be worth no more than a fiftieth of what the rule asks for, and there
may be 240 of them (2,900 boards) instead of 48. After every round is written down what the eight candidates are worth, how many boards it has looked at, and what the best thought left would be worth. So one run shows what it gives away at every price, by Stockfish's values with 100,000 nodes.

**How it will be read.** If at some price it gives away at least 0.05 less than at today's, the whole interval above 0, the player may think that long: the highest price that still brings four fifths of the largest gain goes through the player's own mark as a third version beside the two that wait for it, on positions
that none of this has seen. If not, longer thinking is not worth its time with this network, the rule stays as it is, and only a better eye helps.

**An addition, still before its numbers are there.** The more there is, the more sharply it wants to be weighed. If all that was recorded is taken at once, 390 boards a position instead of 177, today's numbers give away 0.846 on the openings to try on. Five other numbers, found in a search of seven minutes, give
away 0.828: a board's own word counts as before, but moves that are worse than the best one count less, and their chances, the next three moves and the first impression as well. On the openings kept back it is 0.868 and 0.828, 0.040 less [0.012, 0.068]; three neighbours of these numbers, tried there too, are
better than today's as well. With 177 boards the new numbers bring nothing, and for deciding where to think next they are worse than the old ones.

So the rule gets a last word of its own (`Rule.end` in `chessr/wider.py`): the old numbers say where to think, the new ones weigh all of it when the thinking is over. Twice the boards and the last word together are worth 0.043 on the openings to try on and 0.082 on those kept back. That much is clear before the
long run: longer thinking does pay, the question is how far. The long run is read twice, as it was thought and with the last word of `configs/second_many.json`, whose numbers are fixed now; the better of the two tables counts, by the rule above, and Saturday's mark on positions that none of this has seen decides
in any case.

**What the measurement says** (2027-01-01; 10,627 positions of 451 openings, 44 hours on free processors). *Passed: thinking twice as long is worth it.*

| a thought must be worth | boards a move | gives away, weighed as today | with the last word of its own | that is less than today |
|---|---|---|---|---|
| what it must today, 12 rounds at most: the rule for the player | 180 | **0.875** | 0.880 | |
| half of that | 219 | 0.871 | 0.872 | 0.004 [-0.019, 0.026] |
| a quarter | 256 | 0.859 | 0.854 | 0.021 [-0.002, 0.047] |
| an eighth | 302 | 0.852 | 0.839 | 0.036 [0.011, 0.062] |
| a sixteenth | 344 | 0.845 | 0.838 | 0.037 [0.009, 0.065] |
| **three hundredths** | **384** | 0.835 | **0.821** | **0.054 [0.028, 0.079]** |

- *How it was counted matters here.* The reading I had planned gives a best gain of 0.047 [0.024, 0.070], a hair below the 0.05 asked for. But the run always thought all four thoughts of a round, also those that were not worth their price, and the player leaves them out. So the line "today's price" of that reading
  is not today's player but one that looks at 222 boards. I noticed it while checking something else, how many boards the player will look at on Saturday. The table above replays from the same recordings what the player would think (`think_longer.py read --replay`); only 0.04 to 0.08 thoughts a position are missing in them.
- So `configs/second_many.json` goes through the player's own mark as a third version (plan `second-mark-long`), on the 12,000 positions that none of this has seen. It looks at twice as many boards as the other two and has to earn them: it goes into the match instead of the better one of the short rules only
  if it gives away at least 0.03 less than that one on the same positions, the whole interval above 0. (Written before any of the three marks has run.) `scripts/choose_rule.py` reads the three marks by these rules; "the same positions" are all 12,000 together. It is written and tested before there is
  anything to read, too.

**Why twice the boards bring so little.** Stockfish gives away a fifth to a third less with three times the nodes, this player 6% less with twice the boards.

- *The doubts of single boards add up as they should, but they are not all there is.* Take the two best moves of a position and ask how wrong the distance between them is. The doubts of all their last boards, each by its weight, squared and added up, fall to a ninth: 31.5, 9.1, 6.0, 4.5 and 3.6
  (ten thousandths) with 55, 154, 222, 297 and 400 boards. The real squared error of the same 10,617 pairs falls by a third only: 50.5, 39.4, 37.5, 35.7, 34.9.
- *More than half of what is left is the same on all boards of a move.* If a fifth of the squared doubt about the board right after the move is added, a part that no thought removes, then what the player says is what it is, in every group from sure to unsure: 0.9 win chances of 100 said and 0.7 real,
  2.3 and 2.2, 4.2 and 4.3, 7.2 and 7.9, 11.6 and 12.4.
- *Correction (the same evening): a third of it is the ruler's own mistake.* A move has only one value from Stockfish, so an error in that value looks exactly like something the network sees wrongly on all boards behind the move. 1,500 positions whose four moves were valued with 1,000,000 nodes have now been asked
  again the way this ruler asks, with 100,000: the distance between the two best moves is wrong by 12.0 ± 1.2 (ten thousandths, squared; with 20,000 nodes 24.5 ± 2.7). So of the 35 that are left after 400 boards, 12 belong to the ruler, 4 to the doubts of single boards and about 19 to the network. The network's eye
  is still the larger part of what can be helped. Comparisons between two players are not touched by this: the ruler's mistakes favour neither.
- *Sharing the boards out better does not help.* The player asks what the next thought is worth. That is known to be short-sighted: one thought may be worth nothing and five together much ([Frazier and Powell 2010](https://doi.org/10.1287/deca.1100.0190)). Asking for the value of a whole series of thoughts
  instead gives away 0.011 less at best [-0.002, 0.023].
- *Weighing the same boards differently does not help either.* 381 sets of numbers were tried on the boards of the last line of the table, with three more screws to turn: how strongly doubt decides between a board's own win chance and what lies behind it, a sharper choice among replies where there is less doubt,
  and a doubt that shrinks when a board has been thought about. The best set gives away 0.017 less on the openings it was searched on and 0.007 less on the others [-0.020, 0.035].
- *It still makes the same mistakes* (`scripts/check_mistakes.py --longer`, plans `longer-why-0` and `-1`). 600 positions in which it gives away more than 0.02 after thinking for long, 635 boards each, and Stockfish's word with 1,000,000 nodes: 250 are real mistakes, in 23% of the positions its move is the better one.
  The line breaks off: 34% of what they cost (33% with 280 boards); one of the fourth to sixth likeliest moves is missing: 18% (22%); the network does not see it even at the end of the line: 24% (21%); a move that is not among the six likeliest: 18% (12%); weighed wrongly: 6% (12%). Where a line breaks off the
  network was off by 23 win chances of 100 and had expected 13, so nothing told the player to go on there. That takes a better eye.
- *A third look would bring little.* Of the moves that are not among the six likeliest, two thirds stand in the seventh to ninth place. They cost 8% of the real loss with 280 boards and 12% with 635, but their chance is only 2% on average, a third of that of the fourth to sixth (6 to 7%), of which second looks
  have recovered about half. So three more moves would have to be pictured at very many boards to find one of them. Not built.
- *Three more ways to decide where to think bring nothing* (the same evening, replayed on these recordings; as many boards as today's rule looks at, 180, with which it gives away 0.875). More doubt about a board that surprises, because the network sees us standing much better there than one move before: 0.884 to 0.889.
  A board's weight or its doubt counted more or less sharply, deeper boards counted for more or for less: 0.875 to 0.895. And a forecast: a small network has learned from 290,000 recorded thoughts how much a thought is going to change a board's worth. On openings it has not seen it knows that much better than the
  doubt does, and it is honest in every group from sure to unsure. Still the player gives away 0.011 to 0.021 more by it. What counts is all that may still be wrong about a board, not what the next thought alone would change.

### Two minds (2027-01-01, the plan, written before its numbers are there)

**Where the idea comes from.** What one network can see is nearly used up after about 180 boards; twice as many bring 6% ("Much longer", above). On the recordings nothing else that only uses the same network helps: not twenty other ways of weighing one and the same tree of thoughts, averaged (0.876 given away instead of 0.871); not two trees led by
different rules (0.874 to 0.892); not a fairer question for where to think, what a whole *series* of thoughts could change instead of a single one (0.5917 and 0.5921 with the same boards). Its mistakes show on all the boards of a line alike, so more of them do not cancel out.

Another network makes partly other mistakes. In December I had asked step 8's network and the wide one about the same short dream, and that gained nothing. But if each of them *thinks for itself* and only their verdicts on the candidates are mixed, both together are better than the better one alone. From the
recordings of 31 December (four candidates, 16 thoughts each, by the rule of that day):

| given away per 100 moves | 9,008 positions of the openings to try on | 4,816 of those kept back |
|---|---|---|
| step 8's network | 0.639 | 0.704 |
| the wide one after its first night | 0.584 | 0.652 |
| **both: a quarter step 8's word, three quarters the wide one's** | **0.560** | **0.620** |
| both, less than the wide one alone | 0.024 [0.003, 0.049] | 0.032 [-0.000, 0.067] |

- The errors of the two agree to 0.92 on a single look, after thinking only to 0.82.
- *There is no short cut.* If the wide network only looks at the four boards after our candidates, 0.2% of the squared error goes; with its short dream of 53 boards 4.6%; with its own thinking 15.2%. It has to think, too.
- It would double the time for a move. The wide network has four times the weights, but most of a dream's time goes into parts that both need and that would be calculated twice (on the graphics cards a dream with the wide network takes only a tenth longer than with step 8's).

These numbers have been looked at for several shares, and the openings kept back had been opened before for another question. So it is measured once more, with today's way of thinking.

**The measurement** (`scripts/think_longer.py --same-moves`, plans `wide-thinks-0` to `-3`, four free processors, eleven hours). The wide network thinks by the rule of `configs/second.json` about the same eight candidates in the same positions in which step 8's network has just thought for long ("Much longer", above).

**How it will be read.** The wide one's share is chosen on two thirds of the openings and tested on the last third, three times in turn.

- If both together give away at least 0.02 less than the wide one alone, the whole interval above 0, the player gets two minds as soon as the network of the second wide night is there, and its own mark decides with that one.
- If not, the wide network alone is the next player's eye.
- With the same numbers: how much the wide one alone is better than step 8's now that both think in the new way, and how short the second mind's thinking may be.
- *Added the same day, still before any number (`scripts/two_minds.py` reads it).* Thinking twice as long has passed in the meantime ("Much longer"), and a second mind costs as much. So it is not enough that two are better than one: in the player's mark both together also have to give away less than the wide one alone
  that thinks for twice as long. This measurement cannot tell, for in it the wide one thinks at today's price only.
- *Added in the afternoon, still before any number.* That comparison needs neither games nor a mark in the player. On Saturday the wide network thinks for as long as step 8's did in "Much longer", about the same moves in the same positions (plan `wide-longer`, about half an hour on the two graphics cards;
  `scripts/two_minds.py --long configs/second_many.json`).
  - *Two minds* get into the player only if both together, each at today's price, give away at least 0.02 less than the wide one alone by `configs/second_many.json`, which looks at about as many boards, the whole interval above 0. Otherwise the idea is closed, and the boards go to the better network.
  - *My guess:* they will miss it. In December's recordings a second mind brought 4 to 5%, twice as many boards bring step 8's network 6%.
  - The same recording tells how much the wide one gains from thinking twice as long. Its player may do so if that is at least 0.03 less, the whole interval above 0, as it was asked of step 8's.
  - *A check of the reading,* with step 8's network in both roles: conferring with itself brings nothing (0.000; with a shorter thinking of its own between 0.007 more and 0.002 less), and thinking twice as long comes out as before, 0.054 less [0.028, 0.079].
- *One more question for the same recording* (added in the evening, before any number): does the wide network want other numbers in its rule? Those of `configs/second.json` were found with step 8's. It is less often wrong, so its own word might count more and the dream behind it less. The five numbers with which a
  board is settled are searched for once more on two thirds of the openings and tested on the others. If they give away at least 0.02 less there, the whole interval above 0, the wide network gets numbers of its own, looked for again when the second night's network has thought (`more-longer`). If not, it keeps step 8's. My
  guess: it keeps them, for with step 8's network itself 381 other settings brought nothing that held.

**What came of it** (the same evening; 10,627 positions of 451 openings, by Stockfish's values with 100,000 nodes). *Missed: two networks that confer are no better than the better one alone. The idea is closed.*

| who thinks | boards a move | gives away per 100 moves |
|---|---|---|
| step 8's network | 180 | 0.875 |
| the wide one after its first night | 158 | 0.853 |
| **both** | 338 | **0.853** |

- Both together give away 0.000 less than the wide one alone [-0.016, 0.016]; I had asked for 0.02. However much the wide one's word counts, from a tenth to nine tenths, they stay between 0.846 and 0.874. The gain in December's recordings (0.024 [0.003, 0.049]) has not come back.
- *Where they agree they are wrong together.* In 85% of the positions both choose the same move, and there lie two thirds of all that is given away. Their errors agree to 0.92 on a single look and to 0.87 after thinking. That is not simply what their teacher got wrong: with the errors of Stockfish with 5,000 nodes theirs
  agree to 0.55 only.
- *The wide network is better, but by less than in the short dream.* It is less often in doubt, so it stops earlier. With as many boards, 158 each, it gives away 0.038 less than step 8's [0.000, 0.076]; at the same price 0.022 [-0.017, 0.059]. On a single look its squared error between the candidates is 14% smaller (41.6 against
  48.2 ten thousandths), after thinking 7% (22.0 against 23.6), and about 7 of each of these numbers belong to the ruler. Thinking makes up for a part of what the weaker eye misses.
- *Both choose better than their teacher.* Stockfish with 5,000 nodes gives away 1.017 in the same positions, 0.142 more than step 8's network [0.089, 0.197] and 0.164 more than the wide one [0.102, 0.221].
- *The wide network keeps step 8's numbers in its rule.* Two searches, 225 rules each: on the openings they had not seen the best ones give away 0.012 [-0.013, 0.040] and 0.003 [-0.025, 0.034] less, and 0.02 was asked for.
- So the wide network alone is the next player's eye, after its second night. The half hour on Saturday in which it was to think twice as long (`wide-longer`) is called off, for it was to decide about two minds. The network of the second night gets the same question (`more-longer`).

### Do these positions tell the truth about games? (2027-01-01, a check)

**Why.** For two days everything has been decided on recorded positions, but the goal is games. In the 400 games against Stockfish with 3,000 nodes (61.1%) I had measured what both sides gave away: Stockfish looks at the position before every move and after it, with 20,000 nodes, and the fall is the loss. Now
the same measure for 3,000 of the positions kept back, as if they were moves of games:

| who chooses | given away per 100 moves, positions | in the 400 games |
|---|---|---|
| the network at one look | 3.05 | |
| today's best player, 16 thoughts everywhere | 1.70 | 1.44 |
| **the new way of thinking** (`configs/second.json`, by the recordings) | **1.49** | |
| Stockfish, 3,000 nodes | 1.92 | 1.60 |

- *They do.* The positions are harder than those of the games for both, and by the same factor: today's player gives away 0.89 [0.81, 0.96] of what Stockfish gives away here, 0.90 there. For the new way of thinking it is 0.77 [0.71, 0.83].
- *The new way against today's player directly* (so far I had compared it only with the best rule for four candidates): on all 5,708 positions kept back, by 100,000 nodes a move, it gives away 0.910 instead of 1.053, 0.143 less [0.082, 0.205]. Saturday's mark and the match will show whether that is true in the player.
- *The lesson's positions are no handicap either.* They come from games of people, the marks from our own games. At the end of the first wide night the error between the candidates was 0.0507 to 0.0513 on fresh practice from people's games and 0.0513 on positions of our own.

### Points instead of win chances (2027-01-01, an idea that did not survive its check)

**The idea.** In those 400 games a win chance between 0.7 and 0.8 brought 0.74 to 0.80 points with many pieces on the board and only 0.58 with eight or fewer; between 0.2 and 0.3 it brought 0.20 to 0.27, and 0.39 with eight or fewer. If an advantage is worth less in a small endgame, then the player should
choose for points: keep the pieces when it stands better, exchange them when it stands worse. Stockfish's own [model of wins, draws and losses](https://github.com/official-stockfish/WDL_model) depends on the pieces, too. By the curve fitted to the games it promised 0.01 to 0.04 points a game without one more board.

**The check** (`scripts/check_points.py`; five matches, 3,200 games, 138,379 boards valued by Stockfish). Points = logistic(steepness x log odds of the win chance + the lead of the better player). The steeper, the more an advantage is worth:

| | 2,000 games between our own players | 800 against Stockfish, 3,000 nodes | 400 against Stockfish, 10,000 nodes |
|---|---|---|---|
| all boards with at most 20 pieces | 1.09 | 0.66 | 1.13 |
| all boards with at most 6 | 1.04 | 0.50 | 1.08 |
| **the moment a game gets down to 20 pieces** | 1.13 [1.04, 1.26] | 0.99 [0.87, 1.15] | 1.35 [0.92, 1.88] |
| **the moment it gets down to 6** | 1.21 [1.12, 1.39] | 0.76 [0.69, 0.84] | 1.25 [1.03, 1.70] |
| the last pawn is gone | 1.67 [1.37, 2.55] | 0.63 [0.56, 0.75] | 1.08 [0.88, 1.65] |
| 30 or more half-moves without a capture or a pawn's move | 0.53 | 0.22 | 0.74 |

- *I had counted the draws many times over.* A drawn endgame goes on for a hundred half-moves, a won one is soon over, so the boards of the draws outvote all others. A choice is made only once, at the moment the game enters the endgame. Counted like that, an advantage is worth as much with six pieces as with
  twenty in our own games and against 10,000 nodes. Only against 3,000 nodes something is left.
- *What an advantage loses its worth by is time in which nothing happens.* But that is rare: 12 of the 400 games were drawn although the player stood clearly better at the end (win chance above 0.7), and 12 others although it stood clearly worse.
- So the idea is dropped, before any game was played for it.

### Echoes (2027-01-01, a measurement, nothing is trained; written before its numbers are there)

**The question.** Every pictured board names its likeliest moves by itself. If a reply of the opponent's turns out to be strong after one of our moves, the boards of the other lines do not hear of it. A third of what the player still loses, it loses to moves that were never looked at: in 22% of it
one of the fourth to sixth likeliest moves was missing, in 12% one that is not even among those. Has the player seen such a move do well somewhere else in the same dream?

Others use this. Chess programs look first at moves that have just refuted something else (killer moves, the history heuristic). KataGo corrects its network's value in one part of the search by what it has found out about similar places in another and reports 30 to 60 Elo in Go
([KataGo's methods](https://github.com/lightvector/KataGo/blob/master/docs/KataGoMethods.md)); [a fork of Lc0](https://gh.r-mj.com/daniel-monroe/lc0) reports 8 Elo for the same in chess. Stockfish corrects its evaluation by how far off it was in positions with the same pawns
([the first version](https://m.nextchessmove.com/dev-builds/b4d995d0d910044cf4ea2ad3ee30fd1d21070cd8)). All of them look at thousands of positions a move; this player looks at 180.

**The measurement** (`scripts/echoes.py`, plan `echoes`): the player thinks again, by the rule of `configs/second.json`, on real boards, and the sixteen likeliest moves of every board are kept; first in the positions of the real mistakes found before (`eight-why-0` and `-1`), then in others drawn by lot. An *echo* of a move at
a board is how the same move (same side, same squares) has done on the other boards of the same dream.

1. *The missing moves:* have they done well elsewhere more often than the other likely moves that nobody had looked at on the same board?
2. *All boards with six moves pictured:* does the echo tell which of the six is best, beyond the network's own chances? Learned on half of the openings, tested on the other half.
3. *Values:* is the network off by the same way on boards to which the same move has led?

**How it will be read.**

- The echo goes into the player's rule if it gives the best of six moves a log chance at least 0.02 higher on the openings it has not learned from, the whole interval above 0, *and* missing moves have done well elsewhere at least twice as often as the others. Then the rule gets one more number, the lab decides as before (at least
  0.03 less given away with the same boards, on openings kept back), and then the player's mark.
- Values are corrected in the same way only if that takes at least 3% of the squared error away, the whole interval above 0.
- If neither, a dream's lines have nothing to tell each other that this network does not know already, and this is closed.

**What the measurement says** (2027-01-01; 3,456 dreams, 185 boards each, the last five minutes of the week's graphics cards). *No: the lines of a dream have nothing to tell each other that helps the choice.*

- *The missing moves* had done well on some other board in 49% of the cases (one of the fourth to sixth likeliest, or not among the six at all), the other likely moves on the same boards in 32%. That is one and a half times as often, not twice, and compared with moves of the same chance it is no more often at all (50%).
- *Six moves pictured:* the echo does tell something. The best of the six gets a log chance 0.037 higher [0.026, 0.050]. But it stands among the first three in 79.8% of the cases instead of 78.1%, so hardly any second look would be saved. By the rule above, which asks for both, moves get no echo.
- *Values* looked promising at first: the network is off by the same way on boards after the same move, and taking that away leaves 80% of the squared error [75, 85]. Part of it is a mere constant and the lean of the whole dream. Beyond these it is 5% [3, 7] on boards after our moves and 11% [7, 15] on boards after theirs, still more than the 3% asked for.
- *But the choice does not get better.* On the 3,250 dreams drawn by lot, with Stockfish's values for the candidates: if the ends of the lines are corrected by 0.3, 0.6 or 1 times the error found elsewhere after the same move, the player gives away 0.002, 0.006 and 0.028 *more*, and the squared error between the
  candidates changes by less than a percent (0.2% less, the same, 1.2% more). An error that comes with the same move in every line is there for all candidates, and cancels out when they are compared.
- *The same board twice.* Another order of moves often leads to the same position, and chess programs gain much by recognising it. Here it is 8% of the boards after our moves, and only 1.5 boards a dream stand at the end of one line while the player has thought about them in another. If they share what was found out, 0.003 less is
  given away [-0.004, 0.011]. Not worth building.

### A glance at six (2027-01-01, the plan, written before its numbers are there)

**Where the idea comes from.** A thought always goes on with the three replies the network finds likeliest. That is a judgement made *before* anybody has looked at the boards after them. For our own eight candidates Stockfish has said what each is worth, so it can be counted what three out of six cost
(10,627 positions, win chances given away per 100 moves if the best of the six is not among the three):

| the three are chosen by | lost |
|---|---|
| the likeliest moves, as today | 0.351 |
| a glance at the six boards | 0.263 |
| **a glance, and 0.02 times the log chance** | **0.228**, 0.123 less [0.088, 0.161] |

A third of what is lost by looking at too few moves could be saved, for three boards more a thought (15 instead of 12). Today the player gets part of it back with second looks at the next three, which cost twelve boards each.

**What did not help, tried on the recordings the same day:**

- *Leaner thoughts.* If moves with a chance below 1% are not pictured and the boards saved go into other thoughts, the player gives away the same with 8% fewer boards (0.874 with 165, 0.875 with 180). From 3% on it gets worse: 0.02 to 0.13 more. Unlikely moves matter; what is missing is a better eye for them.
- *No answers to harmless replies.* A thought looks at their three replies, then at our three answers to each. If the answers are left out wherever a reply looks worse for them than their best one, by 0.3 or more of the win chance, 6% of the boards are saved and nothing is lost (0.871 with 170). From 0.15 on it loses:
  0.02 with 157 boards, 0.08 with 141, 0.10 with 122. One look at the board after a reply does not say well enough whether the reply is dangerous. That is a warning for the glance at six, too: it also puts replies aside after one look.
- *Thin thoughts.* Where a line broke off too early, what was missing was the opponent's likeliest reply in 71% of the cases. So why not follow only the likeliest moves, two boards instead of twelve? One reply alone takes away 19% of the squared error between the candidates, two replies with two answers each
  35% and the whole thought 38%. But only if it is mixed with the first look in just the right way. The choice itself gains nothing: 8,028 positions in which all eight candidates had a thought give away 1.82 without any thought and with one reply each, 1.52 with three replies and no answers (31 boards),
  1.42 with two replies and two answers at the four likeliest (32 boards) and 1.40 with today's dream (55 boards). A move that got only one reply looks better than it is, because a second one may be worse for us.
- *Another beginning.* Today every position starts with four thoughts, at the four likeliest candidates. If they go to those that look best after the glance, or if there are only three, two or one of them, 1 to 4% of the boards are saved and as much or a little more is given away (0.005 to 0.024).

**The measurement** (`scripts/think_longer.py` with `configs/second_glance.json`; plan `glance` on the graphics cards, a quarter of an hour, or `glance-0` and `-1` on free processors). The player thinks in the same positions as in "Much longer", at a quarter of the price, so that stopping earlier can be read from the same record. A thought
looks at the boards after their six likeliest replies and goes on with the three that look best for the opponent; the other three are the next three from then on. All the other numbers stay those of `configs/second.json`.

**How it will be read.** In pairs, position by position, against `configs/second.json` on the recording of "Much longer", at the price at which both look at as many boards (180, all glances counted).

- If it gives away at least 0.03 less, the whole interval above 0, the glance is built into the player, and gets a mark of its own beside Saturday's others.
- Second looks will be worth less then. How much they still count (`theirs`) may be looked for on the openings with even numbers; what counts is the gain on the others.
- On the same record, without a claim: whether replies that look much worse than the best one after the glance need our answers at all.
- If it is less, the plain three stay.

    python scripts/think_longer.py read --labels data/runs/eight_labels --run glance --replay configs/second_glance.json --against longer,configs/second.json --try theirs=0,0.5,1,1.5

The line `AS MANY BOARDS` decides. Tried on the old recording against itself it says 180 boards, 0.875, and a difference of 0.000.

*In the player.* The glance is built into the player's own thinking, too, behind a number in the rule that is 0 today (`glance`), so that a pass does not have to wait for it. The dream itself begins with it: 12 more boards for its first four thoughts. With made-up networks the player thinks exactly as the recorder does, and with the real ones, too: thought after thought by a plain walk, or all at once as in a match, the same numbers to five digits.

**The three put aside** (added the same evening, still before any number). A glance pays for six boards and then forgets three of them. What it saw there can be used in two ways, both for nothing:

- *Where to look a second time* (`aside` in the rule). Today a second look at their next three replies is worth what their chances say (`theirs`), because nothing else is known about them. After a glance more is known: each of the three is a board like any other that nobody has thought about yet, with a win chance and a
  doubt. Our favourite is spoiled if one of them turns out to be so much better for them that another candidate overtakes it, and how likely that is follows from these two numbers, as for every other board.
- *What the board before them is worth* (`counts`). The three may count with what the glance said, instead of not at all until somebody has thought about them.

The recorder keeps the three from now on. The run that is on its way on a free processor began before that, so only Saturday's recording on the cards can say something about it:

    python scripts/think_longer.py read --labels data/runs/eight_labels --run glance --replay configs/second_glance.json --against glance,configs/second_glance.json --try aside=0.5,aside=1,aside=2,counts=1,aside=0.5+counts=1,aside=1+counts=1,aside=2+counts=1

That compares with the glance alone, at as many boards. The best of the seven on the openings with even numbers has to give away at least 0.015 less on the others, the whole interval above 0; then it is built into the player. If not, or if the glance itself does not pass, it stays out.

**Both together** (added the same evening, still before any number). If the glance passes, the strongest way of thinking there is would be the long one with the glance, and a match each for the two would cost a week's hours. So the two together get a mark of their own on Saturday (`configs/second_both.json`, plan `second-mark-both`;
without a pass it does not run). Nothing is fitted for it. It counts as a long one: of the two long ones the one that gives away less is asked, and it goes into the match only if it gives away at least 0.03 less than the best short one on the same positions, the whole interval above 0 (`scripts/choose_rule.py`).

**What came of it** (2027-01-02; the first half of the positions, 5,319 of 450 openings, eight hours on a free processor). *Missed: the player gets worse. The plain three stay.*

| a thought goes on with | boards a move | gives away per 100 moves | less than the likeliest three |
|---|---|---|---|
| their three likeliest replies, as today | 181 | **0.889** | |
| the three that look best after a glance at six, as many boards | 181 | 0.930 | -0.041 [-0.076, -0.012] |
| the same at today's price | 208 | 0.913 | -0.024 [-0.059, 0.006] |

- *The glance finds what it should, only it does not matter.* Our moves look 0.11 win chances of 100 worse on average after it, just about what the count above had promised (0.12). But on the same boards the network is off by 5.8, and the error between the candidates is the same with and without the glance (23.4 ten thousandths, squared). What
  remains is the price: three boards more for every thought, and they are missing elsewhere.
- *The mistake was in the count.* It took for granted that the best of the three is then recognised. What is lost because a reply is missing was right, but it is small beside what is lost because the network misjudges the replies it sees.
- Other second looks do not save it: the best setting on the openings with even numbers (`theirs` 1) gives away 0.046 more on the others [-0.002, 0.104].
- The whole interval lies below 0, so the other half of the positions cannot turn this round. The run on the graphics cards is called off, and with it the question about the three put aside; `second-mark-glance` and `second-mark-both` do not run. Three marks are left: eight candidates, four, and thinking twice as long.

### More practice of the same kind? (2027-01-01, a look at the first wide night, nothing is trained)

Would Stockfish have to value more positions for the next nights? A network that has too little to practise on gets better at what it has practised than at what it has not. The wide network has not: at the end of its first night the error between the moves was 0.0513 on practice it had seen about once, and 0.0513
on positions kept back. So more positions of the same kind would not help, only more learning or a better network. The night itself: the error rose from 0.0550 to 0.0559 at first, was back at 0.0550 after three hours, and fell to 0.0513; the last 90 minutes, with small steps, brought only 0.0002 of that.

### Today's planner on top of the new way of thinking (2027-01-01, the plan, written before any game)

**Why.** The new way of thinking plays by its rule alone. Today's best player has a planner, which learned from wins what the numbers of a dream do not say: from which boards it really wins. When planners were first built, that was worth 29 and then 49 Elo over the rule. Since then the network has become much better and the
planner has learned on, but the two were never compared again. And it costs nothing to ask: the planner reads the 53 boards of the first dream, which the new way of thinking begins with as well, with what has come of thinking on from them.

**How.** The planner corrects the scores of the first four moves as ever. It has read nothing about the fifth to eighth; they get what it gives the first four on average (`chessr/planner.py`).

**The match** (plans `second-planner`, `-four`, `-glance`, `-long`: with the rule that wins Saturday's marks and its match). 1,000 games, 500 openings with both colours, the same network and the same way of thinking on both sides, one of them with the planner on top.

**How it will be read.**

- Whole interval above 0: the planner stays on top. It has learned with the short dream; a lesson from wins with the new way of thinking is then worth a night on the graphics cards.
- 0 inside the interval, or worse: the rule plays alone, because it is simpler, and the hours go to the network.

**In two halves** (added on 2027-01-02, before any of these games). With the long rule on both sides the match takes about four and a half hours. And there is a reason to expect a no: when thinking on was new, the same planner made the moves a little worse in Stockfish's eyes, 0.75 given away per 100 moves with it and 0.70 by
the rule alone. That is not the last word, because it has learned from wins and not from Stockfish. But it is reason enough to look after half of the games (`second-planner-long-0`, every second opening): if the player with the planner is behind then, the match is over and the rule plays alone. Otherwise the other half
(`second-planner-long-1`) is played and all 1,000 games count, read as above. Stopping like this can only end in a no, so it does not make a yes by luck more likely; a planner that is worth 20 Elo would be thrown out by mistake about once in 30 times.

**If it passes: a lesson from wins with the new way of thinking** (plans `second-wins`, `-four`, `-glance`, `-long`, `configs/second_wins.json`). Five hours on both cards, from today's planner on, with games in which it thinks in the new way: half of them against itself, half against Stockfish 19 with 1,000 to
30,000 nodes. In the last lesson from wins most of what was learned came early: its practice rating rose from about 745 to 850 in the first 18 of 42 rounds and to 865 by the end, so five hours may be enough although games with the new way of thinking take longer. Right after it, in the same job, 1,000 games of the new
planner against today's, both thinking in the new way. Whole interval above 0: the new one plays. Otherwise today's stays.

**What the first half says (2027-01-02): with the planner on top the player is 77 Elo weaker [-98, -57]. The match is over, the rule plays alone.** It won 70 games, drew 251 and lost 179, 39.1%; over the two games of an opening it was ahead in 36 of 250 and behind in 121. Every move is legal and all games are different. The
side without the planner is the player that won in the morning: where the same position came up in both matches it chose the same move 6,074 times out of 6,112.

- *The mark had foretold it.* 0.75 given away with the planner and 0.70 without are -54 Elo by the rule of the ratio. It is the third match that this rule gets about right.
- *So a part of this morning's +222 is no merit of the new way of thinking.* The old player carried this planner along, and it must have cost that one something like 50 Elo as well. What is left for the new way is about +170. I had meant to ask this question on 1 January and put it behind other matches; it would have been worth asking first.
- *Why does it do harm now?* My explanation, not tested: it has learned to correct a dream that broke off early, where the numbers were too hopeful. Thinking on puts the same places right by looking at them, and then the correction is added once too often.
- By the rule above there is no lesson from wins with the new way of thinking (`second-wins`), and its nine hours on the cards go to the network.

### What the cards do with their time (2027-01-01, the plan of a measurement, written before its numbers are there)

**Why.** The wide network has four times as many weights, and a dream with it takes only a tenth longer (40 instead of 44 positions a second on two T4). So where does the time go? If most of it went into something useless, games could be several times as fast, and every mark and match would cost a fraction of the free hours.

**The arithmetic, before any measurement.** 44 positions of 53 boards on two cards are about 840 microseconds a board and card. A block of width 256 takes about 23 microseconds a board when it runs alone, a wide one about 37; only about 7 of the 23 are matrix products, the rest is traffic between the chip and its
memory. A board goes through about 27 blocks: 4 to play the move, 2 to see what is allowed, 1 to read the position, 10 of the judge, 10 of the older judge, which the planner reads. That makes 620, and the planner's own layers about a fifth on top. So little is left to be explained, and the hope of several times the speed
does not survive this. What could be gained by hand is about a third, by this estimate. Without the planner 17 blocks are enough.

**The measurement** (`scripts/where_time_goes.py`, plan `where`, a quarter of an hour on the cards): every part of the player compiled alone, whole dreams and thinking on as in a match, and the same under JAX's profiler, which names the kernels that take the most time and the place in the program they come from.

**How it will be read.** A part is worth work if it takes at least a tenth of the time and the account shows how to make it cheaper. A change goes into the player only if the moves stay the same and matches become at least a fifth faster. If nothing of the kind shows, the player stays as it is, and the question is closed.

**What the account says** (2027-01-02, 2 x T4, 11 minutes).

| one board, both cards together | microseconds | of a picture |
|---|---|---|
| playing the move | 34 | 20% |
| what is allowed then | 18 | 10% |
| the judge, step 8's network | 121 | 69% |
| a whole picture | 175 | |
| the judge, the wide network | 293 | |
| a whole picture with it | 355 | |

| as in a match | boards a position | positions a second | boards a second |
|---|---|---|---|
| a dream by the rule | 49 | 98.6 | 4,853 |
| thinking on, step 8's network | 171 | 23.6 | 4,037 |
| thinking on, the wide network | 152 | 14.1 | 2,139 |

- *The cards are never idle,* and seven tenths of their time goes into the judge. So with the new way of thinking the wide network makes a board cost twice as much, not a tenth more: that was true for the player with the planner, which also asks the older judge about every board.
- *The network as it was written for the TPU is no faster here* (0.83 times the speed of the Keras one; 1.3 times was asked for). It stays on the TPU.
- *The steps are full enough.* A card pictures the thoughts of many positions at once. Replayed from the recordings, 86% of the places in a step are taken. With half as many places it would be 91%, a gain of 5%.
- *What takes the time inside the judge the account does not say:* XLA sends its kernels to the card in bundles, and the profiler sees only the bundles. One more look without the bundles (plan `kernels`, ten minutes, in an hour in which a card place is free anyway). If it shows nothing that could make a match a
  fifth faster, this question is closed.

**Inside the judge** (2027-01-02, plan `kernels`, 4 minutes). The same without bundles, 3,072 boards at once; the wide judge, of which the list is complete:

| what the kernels do | microseconds a board and card | share |
|---|---|---|
| matrix products | 235 | 43% |
| softmax of the attention | 87 | 16% |
| other layouts of the same numbers, small things | 71 | 13% |
| filling up 68 tokens to 72, which the products want | 62 | 11% |
| the bend in the forward layers (GELU) | 36 | 7% |
| adding the three parts of the attention: token to token, and two with the relations between squares | 28 | 5% |
| norms | 23 | 4% |

- *The products run as fast as can be expected:* the large ones at about 30 of the 65 trillion operations a second that the card has on paper.
- *The rest is traffic between chip and memory,* most of it because every step of the attention is a kernel of its own. XLA can melt such steps into one, but [only on cards from the Ampere generation on](https://github.com/openxla/xla/blob/main/xla/backends/gpu/codegen/triton/support.cc); the T4 is older.
- *By hand about a tenth of the judge could be saved:* 72 tokens from the beginning (7%, because four more tokens cost something, too) and a softmax that does not look for the largest number first (3%). That is less than a tenth of a match, and a fifth was asked for. **The question is closed.** On newer cards it would have to be asked again.

**A match wastes a third of the time** (2027-01-02). The match of the player that thinks on took 7,368 seconds. At the speed of its full batches the 132,000 positions would have taken 4,700. The cards got 128 positions at once, about half of them with either player to move. Each half was calculated as a batch of 80
places, and only 51 of them were taken on average: not all positions were there in time, the halves are never equal, and with 256 games at once the places of finished games stay empty for a long time at the end, when there is no new game to begin.

So matches are played in step from now on (`--lockstep` in `scripts/duel_planners.py`): 64 games at once, and in all of them the same player has the move; a new game waits one step if it has to. Every batch belongs to one player and is full, and at the end there are 64 games to wait for. Not one move changes: a test
plays 36 games both ways and compares them. By arithmetic the match of the player that thinks twice as long takes three hours instead of four. That is the fifth that was asked for, and it comes from the match, not from the network.

### How large the steps should be (2027-01-01, a change of the coming TPU nights, written before their numbers are there)

A lesson's steps start large and end small, like a cosine, every night anew. The courses of both nights, by the error between the moves on positions kept back:

| part of the night | 0 | 1/8 | 1/4 | 3/8 | 1/2 | 5/8 | 3/4 | 7/8 | end |
|---|---|---|---|---|---|---|---|---|---|
| size of a step, as a share of the largest | 0 | 0.96 | 0.85 | 0.69 | 0.50 | 0.31 | 0.15 | 0.04 | 0 |
| step 8's night, width 256 | 0.0630 | 0.0619 | 0.0604 | 0.0586 | 0.0574 | 0.0565 | 0.0558 | 0.0555 | 0.0553 |
| the first wide night | 0.0550 | 0.0556 | 0.0553 | 0.0541 | 0.0530 | 0.0525 | 0.0517 | 0.0514 | 0.0513 |

The last quarter of a night brings 0.0004 to 0.0005, and the next one begins by losing what the small steps had gained. [Hägele and others](https://arxiv.org/abs/2405.18392) found for language models that steps that stay level and become small only in the last fifth end as well as a cosine, at about half its largest step,
and then a lesson can be made longer afterwards without losing anything. Over two or three nights that should be worth a little, by my estimate less than 1% of the error.

What the table cannot say is how large a level step should be: while the steps are large, the weights jitter, and the jitter hides how far the lesson has come. An average of the weights over the last part of the way does not jitter ([Karras and others](https://arxiv.org/abs/2312.02696),
[Morales-Brotons and others](https://arxiv.org/abs/2411.18704)). So from now on two such averages run beside the lesson (`--averages 0.1,0.05` in `scripts/school.py`), which knows nothing of them. They are graded at every check, and the best of the three networks is kept.

**How it will be read.** The third night's steps are as large as they were when the second night's average fell fastest, they stay level for four fifths of the night and then fall in a straight line to nothing (`--hold 0.8`). The weights from just before the fall are kept for a fourth night. If the averages show nothing
clear, the third night is a cosine with a largest step of 1.2e-4, as planned. `scripts/step_size.py` does the reading: three checks in a row of each average, taken to be as old as the weights in it are; clear means that both averages name the same size within a factor of 1.5. (Written and tested before that night has begun.)

### Saturday's marks (2027-01-02)

Three versions of the new way of thinking, each against today's best player, on the same 12,000 positions that nothing was tuned on: 10,000 from 750 openings kept back and 2,000 from fresh games. Today's player looks at 204 boards, has its planner on top and gives away about 0.73 per 100 moves. The new versions play by
their rule alone.

| way of thinking | boards a move | less given away than today's player: openings kept back | fresh games | all |
|---|---|---|---|---|
| four candidates | 140 | 0.058 [0.022, 0.094] | 0.136 [0.047, 0.235] | 0.071 [0.039, 0.104] |
| eight candidates | 169 | 0.104 [0.065, 0.144] | 0.184 [0.084, 0.299] | 0.117 [0.079, 0.155] |
| **eight candidates, thinking for twice as long** | 352 | 0.135 [0.086, 0.183] | 0.233 [0.116, 0.350] | **0.151 [0.108, 0.198]** |

- *All three pass.* Eight candidates give away 0.045 less than four [0.022, 0.070].
- *The one that thinks for longer goes into the match.* It gives away 0.034 less than the short one with eight [0.014, 0.056]; 0.03 was asked for, because it needs twice the boards. That is close to the line, and the rule was written before.
- *The lab was right, and a little too kind:* it had promised 0.065 for eight against four, 0.143 for eight against today's player and 0.054 for thinking twice as long. Here it is 0.045, 0.117 and 0.034, each within the interval of the lab. Numbers that were chosen because they were good always lose a little on new positions.

**Next:** 1,000 games of this player against today's best one (plan `second-match-long`); whole interval above 0: it is the new best player. Then the same with and without today's planner on top.

### The new way of thinking wins its match: +222 Elo (2027-01-02)

1,000 games, 500 openings with both colours, three and a half hours on two T4: 601 won, 363 drawn, 36 lost, 78.2%, **+222 Elo [+206, +239]**. The player that asks what else could be played, with eight candidates and 352 boards a move, is the new best player. It plays by its rule alone, without a planner. With White it
scores 79.8%, with Black 76.7%; over the two games of an opening it is ahead in 402 of 500 and behind in 9.

**Is that true?** It is twice what the marks had made me expect, so the match was looked at before the result was believed. All games are different and every move is legal. And the other side was no weaker than it should be: 4,359 positions came up in this match and in the one of 31 December with the same moves before, and there
the old player chose the same move 4,347 times (99.7%; half precision rounds a little differently from batch to batch).

**What was wrong was my rule of thumb.** I had drawn a straight line: 0.27 less given away was +191 Elo, so 0.15 less should be about +110. But from a smaller loss the same step is a bigger one. Stockfish's own ladder shows it: from 3,000 to 100,000 nodes it gives away 1.02, 0.70, 0.55, 0.42 per 100 moves and stands at +430, +724,
+943, +1107. That is about **82 Elo for every tenth less** (776 times the logarithm of the ratio), and it fits both of our matches:

| match | given away, held out / fresh games | foretold by the ratio | measured |
|---|---|---|---|
| thinking on, 31 December | 0.96 -> 0.75 / 0.93 -> 0.75 | +192 / +167 | +191 |
| the new way of thinking | 0.74 -> 0.60 / 0.77 -> 0.54 | +163 / +275 | +222 |

So a mark should be read as a ratio from now on. For the wide network it says less than I thought: its first night was worth 2 to 4% in the thinking player, that is 20 to 35 Elo.

**Next.** The planner on top, in two halves (above). And the measuring stick, because this is the largest step since step 6: 400 games against Stockfish 19 with 3,000 nodes a move and 400 with 10,000 (plan `second-stockfish-long`). My forecast, before any of them: the old player stood at +509, and against Stockfish a player has gained
about seven tenths of what it gains against itself; that makes about +665 on our ladder, 79% against 3,000 nodes and 42% against 10,000.

**Against Stockfish 19 (the same afternoon): +658 on our ladder [+641, +677].** 800 games, the same 200 openings as on 28 December and 1 January with both colours, an hour and three quarters on two T4 (`scripts/standing.py`).

| Stockfish 19 with | won | drawn | lost | score | so the player stands at |
|---|---|---|---|---|---|
| 3,000 nodes a move | 245 | 138 | 17 | 78.5% [75.6%, 81.4%] | +655 |
| 10,000 nodes a move | 64 | 200 | 136 | 41.0% [37.9%, 44.4%] | +661 |

- *As foretold.* And two thirds of the gain show against a stranger again: +149 of +222; the last time it was +131 of +191.
- Both levels say the same, so the rungs of our ladder fit together. The player is about as strong as a Stockfish 19 that looks at 7,600 positions a move; it pictures 352 itself. 66 Elo are missing to be level with 10,000.
- Five days ago the same networks, with their short dream, scored 12.5% against 10,000 nodes. Only the way of thinking has changed since.
- *Hardly any gifts this time.* After the 261 draws by repetition the last board was level 250 times, better or won for the player 11 times and never lost. In three draws by the fifty-move rule Stockfish with 3,000 nodes could not mate a bare king; in six others the player was winning and did not get on.
- *Checked* by the second program: 800 different games, every move allowed, every result right.

### A judge that remembers the boards before (2027-01-02, the plan, written before any number)

**Why.** Seven tenths of the time goes into the judge, and the judge does the same work again and again. It reads every pictured board from the beginning, with all of its ten blocks, although it has just read the board before it, and the two differ by one move. People do not think like that. They read a position once, and then look
at what a move changes. So the judge shall carry what it has understood along the line: ten blocks for the position on the table, and only three for every board after it, on top of its last state on the board before.

*Not our invention:* MuZero ([Schrittwieser and others 2019](https://arxiv.org/abs/1911.08265)) goes from state to state like this, with 16 blocks for each where AlphaZero needs 20, and its authors suspect that it caches its computation in the search tree. And Stockfish's own small network only works out what a move has changed.
Here the board itself is still pictured exactly as today, so the line cannot drift away from the game; only the understanding is handed on.

**How.** The short judge gets the picture of the board, as today, and what was understood on the *two* boards before it. Two, because the board changes sides with every move. What the judge understood one move earlier it understood for the other side: what *they* could do. The side that is to move now was last asked two moves earlier, and most
of what it could do then it still can. On the table there is no board before the last one, so in its place the judge looks once at the same position with the other side to move, as if we had passed: what would they like to do? That is one more look for a whole move. The two last moves are marked on their squares.
It says what the judge says (who is winning and how sure that is, which moves are likely), and its own last state goes on to the next board. It begins as the judge's own last three blocks. The layer in front of them is not drawn by lot but calculated, so that they get as nearly as possible what they are used to getting.

Because that layer is calculated, something can be measured before anything is learned: how wrong is the short judge at the very beginning with both boards, with only the one before, with only the one before that, and with none? Whichever memory is best then goes into the test (`recall-small`).

It learns from rows that are there already: 17 million positions of the first wide night, which step 8's network has never seen, each with four moves, three replies to one of them and three answers to one of these, all valued by Stockfish. That is a line of three half-moves with rivals at every step. It has to say what Stockfish says, as
in the school, and also what the whole judge says about the same board: its chances, its moves and its last state.

**What could come of it.** One board, both cards together, in microseconds, from the account above; 43 and 95 are estimates:

| | playing the move | what is allowed | judge | a picture | as fast as today |
|---|---|---|---|---|---|
| step 8's network, today | 34 | 18 | 121 | 175 | |
| with a short judge of three blocks | 34 | 18 | 43 | 95 | 1.8 times |
| the wide network, today | 34 | 18 | 293 | 355 | |
| with a short judge of three blocks | 34 | 18 | 95 | 150 | 2.4 times |

Twice as many boards make the player give away 6% less. The wide network is 7% less wrong between the moves of a position, and that makes the player give away 4 to 6% less with as many boards. So 1% of error is worth about 0.7% of what is given away, and the short judge may be up to 7% more wrong than the whole one before it costs more
than it brings; that of the wide network up to 11%. For the wide one there is more to it: it would be cheaper than step 8's network is today, and its matches would take three hours and not six or seven. And a night on the TPU would teach from twice as many boards, if only one board in six or eleven needs all ten blocks.

**The test** (`scripts/learn_recall.py`, plan `recall`): three hours on two T4 with step 8's network, which stays as it is; only the short judge learns. Two of them learn from the same rows in the same way: one that remembers, and one that gets zeros in place of what was understood before. The second one says whether it is the memory that
helps, or whether three blocks would do by themselves.

**How it will be read.** On the 12,288 positions that the school is graded on. The whole judge's errors between the candidates, replies and answers are 0.0553, 0.0536 and 0.0536; what counts is by how much the short judge's are larger, on average over the three.

- At most 4% more: it goes into the player, and there it has to give away less than today's best player in the same time, the whole interval above 0. And the wide network learns its own short judge on the TPU.
- Between 4% and 8%, and still falling (the last quarter of the lesson brought at least 1%): one longer lesson, then the same question.
- More than 8%: closed.
- If the one without memory is less than 1% worse than the one with it, memory is not what helps, and the simpler one is taken if it is good enough.
- Besides, for use in the player: along lines of eight half-moves it may not drift away from the whole judge. At the eighth board the two may differ between three rivals by at most half as much again as at the third.

*My guess:* 6% with memory, 15% without.

**Before anything is learned** (2027-01-02, plan `recall-small`, free processors, 2,048 of the positions; here the whole judge's errors are 0.0546, 0.0530 and 0.0549, and one look gives away 1.40).

| it remembers | the way in misses, of the state it should meet | more wrong than the whole judge | one look gives away |
|---|---|---|---|
| both boards | 24.5% | +87% | 4.88 |
| only the one before | 32.7% | +89% | 4.86 |
| only the one before that | 26.4% | +89% | 4.96 |
| nothing | 39.4% | +117% | 5.39 |

- *Both boards go into the test, as planned.* What the same side understood two moves earlier says more about its state now (26% missed) than what the other side understood one move earlier (33%): the reason for remembering two boards holds.
- *It begins far away.* Three blocks behind a calculated layer are nearly twice as wrong as all ten, and at most 4% more is what is asked for. Everything depends on how fast it learns.

*What else could be handed on, and would more blocks help?* (`scripts/what_to_remember.py`, plan `what-to-remember-fast`, free processors, 1,024 of the positions.) The whole judge has a state after every block. Besides the last one, the short judge could be handed the one at the very place where it comes in, or all
from there on. More wrong than the whole judge, before anything is learned:

| blocks of its own | nothing | the last state | the state where it comes in | both | all from there on |
|---|---|---|---|---|---|
| 2 | +128% | +94% | +95% | +95% | +95% |
| **3** | +128% | **+92%** | +94% | +93% | +92% |
| 4 | +120% | +90% | +94% | +93% | +91% |
| 5 | +113% | +89% | +93% | +92% | +90% |

More memory meets the inner state better (with three blocks 19% missed instead of 24%), but the verdicts do not get better by it, and not by more blocks either. What is missing at the beginning is neither memory nor depth; it is that nobody has learned yet what a move changes. So the simplest stays: three blocks, and the
last state is handed on. (The same with twice as many positions, plan `what-to-remember`, differs by 2.3 points at most.) The wide network's own short judge begins just as far away (24% missed, +92%; plan `recall-wide-small`), and on a processor its pictures are 2.6 times as fast as with all ten blocks.

**The reading rule, made exact** (the same afternoon, after these numbers and before anything was learned; whoever reads this should know that I had seen how far away it begins). "Between 4% and 8%, and still falling: one longer lesson" was vague, and there is a better question to ask. One hour on the TPU machine teaches from about nine times as
many rows as these three hours on two graphics cards. So the three hours are a sample, and two hours on the TPU would be the same lesson doubled four times. What would be left of the error then?

- The steps keep their full size for three quarters of the lesson and then fall to nothing in a straight line. Beside the weights runs an average of them over the last tenth of the way. It shows how far the lesson has come without the trembling of large steps.
- *x* is by how much the short judge is more wrong at the end, its weights or their average, whichever is better. At most 4%: it goes into the player.
- Between 4% and 12% the player itself has to say, in one hour on the cards. That 1% of error costs 0.7% of what is given away comes from networks whose errors were the same along a whole line. If what the short judge adds to the error is different on every board, most of it averages out over some hundred boards, as the
  doubts about single boards do ("Much longer", above: to a ninth), and then 10% more may cost next to nothing. If it is not different, 10% is far too much.
- Whatever *x* is, *q* is what doubling the lesson does: how much more wrong the average is after six eighths of the lesson, divided by the same after three eighths. If *x* times *q* four times is at most 4%, hours on the TPU are worth it.
- If neither holds, the question is closed.
- Unchanged: if the one without memory is less than 1% worse, memory is not what helps; along lines of eight half-moves the two judges may differ between rivals at the eighth board by at most half as much again as at the third; and in the player it has to give away less than today's best in the same time. My guess stays as well.

**Half an hour before the lesson** (plan `recall-rates`) four of them learn side by side from the same rows. Three remember both boards and take steps of 2, 5 and 12 ten-thousandths; the best size goes into the lesson.

The fourth gets no picture, only what was understood on the two boards before and the move. With a short judge the picture itself (playing the move, and seeing what is allowed then) becomes more than half of the work. Three quarters of the boards are last boards of a line, and most of them are never looked at again. If a
judge can say what they are worth without seeing them, a thought would take a third of today's time, with either network. This learner decides nothing; it says whether that is worth a plan of its own.

*What came of it* (18:35, 38 minutes). More wrong than the whole judge about how rivals compare, on 4,096 positions held out, the better of the weights and their average:

| positions learned from | 54,400 | 99,600 | 150,700 | 201,600, the steps fallen to nothing |
|---|---|---|---|---|
| both boards, steps of 2 ten-thousandths | +56% | +50% | +47% | +45% |
| both boards, 5 | +51% | +46% | +42% | +40% |
| both boards, 12 | +48% | +42% | +40% | **+36%** |
| no picture, 5 | +63% | +57% | +55% | +53% |

- The largest steps are ahead at every check, so the lesson takes those.
- *It learns too slowly.* Twice as much of the lesson takes away 13 to 15% of what is missing. Three hours are about ten times as much as the trial: that would leave 20 to 23%, and two hours on the TPU after that 11 to 13%. Asked for are at most 12% and at most 4%. So I expect the lesson to miss both, and my guess of 6% was far too hopeful.
  It runs all the same. Its hours on the graphics cards are gone on Saturday if nobody uses them, nobody else needs them, and this is a forecast from a tenth of the way, not a result. But nothing more is prepared for it until it has spoken.
- A judge that does not see the board learns more slowly still. That is not worth a plan of its own.

**In the player** (plan `recall-mark`, an hour on the two cards; written before anything was learned). On the same 12,000 positions as Saturday's marks the player that remembers thinks on by the rule of today's best player, at three prices: a thought has to be worth as much as today (`configs/remember.json`), a sixteenth of that
(`remember_long.json`) or a 128th (`remember_longer.json`). That should be about 350, 500 and 630 boards a move. Each says how long a position takes on the cards. The one that counts is the one that looks at the most boards among those that take at most a twentieth longer than today's player; if it gives away less than today's, the whole
interval above 0, it plays 1,000 games against it.

*Room for the memory.* A pictured board that may be thought about again has to be kept, and with what was understood on it that is 105 KB. Until now every position had room for all the thoughts it might ever get, 240 of them, although on average it gets 25: with the memory that would be 7 GB a card. So the positions of a batch now share one
store, with room for 56, 90 or 130 thoughts for each of them on average; who has much to decide takes more of it, who has little takes less. How many thoughts a position gets is spread widely (the spread is as large as the average), but over 32 positions room for 2.2 times the average is practically never used up, and if it is, this batch
stops thinking a little early. Without a memory the player does exactly what it did before (`tests/test_wider.py`).

### The bookkeeping (2027-01-02, a change that must not change a single move; the plan, written before it has run on the cards)

**What was found.** In its games against Stockfish the new player took 6.8 seconds for 64 positions of 352 boards, 301 microseconds a board on two T4. A picture costs 175 (above). Replayed from the recordings, 88% of the places in its steps are taken, so that is 199. The other hundred, a third of the time, goes into working out again after every
step what all boards are worth and where to think next. That was written for short dreams: one group of four thoughts after the other, from the last to the first, 61 groups with room for 240 thoughts. Each is a handful of tiny jobs for the card, and starting a job takes it longer than doing it. It also takes nine minutes to compile, in every job.

**The change.** The lines of these dreams are short: 2.3 levels on average, never more than ten in 5,000 positions. So now all thoughts of one level are worked out at once, from the ends of the lines to their beginnings (`by_levels` in `chessr/wider.py`), and what a board counts for its candidate comes from following its line upwards, twice as
far with every step. The old way stays: the recordings are still replayed with it, and the new one is tested against it, in a made-up game and on random trees with more than ten levels: the same numbers but for the last digits, and the same wishes. Compiling the loop takes three seconds instead of a minute or more on the laptop, however long the dream.

**How it will be read** (`scripts/how_fast.py`, plan `how-fast`, half an hour on the cards: 256 positions, both ways, and a few numbers of positions and thoughts at once). It goes into all matches from now on if it plays the same moves, at least 99 of 100 in the same batches, and is at least a fifth faster, as was asked for before. By arithmetic it should
be a quarter: 5.1 seconds instead of 6.8. Not for a shorter wait: the free hours are what there is too little of, and the wide network's mark, its match and its games against Stockfish are all still to come.

### Who sees better? (2027-01-02, an exam, nothing is trained; the plan, written before Leela's numbers are there)

**Why.** If some fifty hours on one large card come our way, what should they teach: the wide network more of the same, or a larger one? That depends on how much a network of its size can still learn. Nobody can tell from our own nights alone, but there are public networks that have learned for very much longer.

**The exam** (`scripts/exam.py`). The board after each of the 7,765 moves of step 3d's 2,000 fresh positions, one look at each, against Stockfish's values: how wrong is the comparison between the moves of a position, and what does the move that looks best give away (of 100 points)? No network of ours has learned from these positions. Any
program that speaks the chess programs' usual language (UCI) can take it. Who has taken it so far:

| one look at the board after each move | weights | has learned from | error between the moves, by 60,000 nodes | by 1,000,000 nodes | gives away, by 1,000,000 |
|---|---|---|---|---|---|
| step 8's network | 9.6 million | 1.2 billion boards | 0.0596 | 0.0630 | 1.31 |
| DeepMind's | 9 million | 26 billion | 0.0577 | 0.0612 | 1.24 |
| our wide one after its first night | 36 million | 1.8 billion | 0.0556 | 0.0598 | 1.08 |
| our wide one after its second night | 36 million | 2.3 billion | 0.0551 | **0.0591** | 1.05 |
| DeepMind's, 1,024 wide with 8 blocks (19:21) | 136 million | 26 billion | 0.0465 | **0.0504** | 0.94 |
| DeepMind's, 1,024 wide with 16 blocks (19:42) | 270 million | 26 billion | 0.0435 | **0.0471** | 0.82 |
| *Stockfish 19 told to look at one board (it looks at about 50 before it stops)* | | | 0.0860 | 0.0902 | 1.87 |
| *Stockfish 19 with 1,000 nodes* | | | 0.0469 | 0.0518 | 1.13 |

- *A network with nine million weights is probably nearly used up.* DeepMind's saw 22 times as many boards as ours, four and a half doublings, and is 3% less wrong. By our own rule of thumb (4 to 5% for every doubling) it should have been nearly a fifth. (Theirs was another lesson, every move of human games instead of the tempting ones, so this is a hint and
  no proof.)
- *Correction (19:25):* until today these notes said 41 billion boards for DeepMind's networks, in five places (corrected now; where their paper's own games are meant it stays at 41). That is where their paper's lesson ended, after 10 million steps of 4,096 boards ([Ruoss and others 2024](https://arxiv.org/abs/2402.04494), appendix A). The networks they have published are loaded
  [from step 6,400,000](https://github.com/google-deepmind/searchless_chess/blob/main/src/engines/constants.py), all three: about 26 billion boards.
- *Two eyes from different schools are not worth their price.* The mistakes of DeepMind's network and of our wide one are alike to 84%. Their average is 2.2% less wrong than the wide one alone [0.3, 4.1], for the work of a second network. Most of what one of them does not see at one look the other does not see either:
  87% of the wide one's squared error they have in common.
- *The finer ruler (added at 18:45) makes everybody look worse, and I had that the wrong way round.* I had expected that the ruler's own error had been counted against the networks, nearly a fifth of it. The two rulers do differ by as much as expected, 0.024 between the moves of a position. But what Stockfish finds when it looks 17 times as long is
  news to everybody: of the way from the old value to the new one the networks know 12 to 17%, and Stockfish with 1,000 nodes no more. So the old ruler had not added to their error, it had hidden some of it. By the new one all are 6 to 8% more wrong, the order stays the same, and the differences are a little smaller.
- *One night is too small a step for this exam.* The wide network after the second night is 1.2% less wrong than after the first [−1.0, 3.5]; on the 12,288 positions of its own lesson it was 3.6%. Two thousand positions tell 5% from nothing, not 1% from 3%. That is enough for what the exam is there for.
- *Our networks judge the picture better than the real board*, by 1 to 3%: they have learned from nothing but pictures. The table has the pictures, which are all the player ever sees.

**Leela's networks.** The Leela project ([lczero.org](https://lczero.org/play/networks/bestnets)) publishes networks of several sizes, built like ours ([Monroe and Chalmers 2024](https://arxiv.org/abs/2409.12272)), that learned from billions of positions of games Leela played against itself. Four of them take the exam on a free processor: 256 wide with 10 blocks,
just as large as step 8's; 512 wide with 15 blocks, as wide as our wide one and half as deep again; 768 and 1,024 wide. That makes a curve: what does one look see at each size when it has learned for as long as anybody cares to teach it? Our wide network after its second night takes the exam with them.

**How it will be read.**

- *512 wide:* if Leela's is at least 10% less wrong than ours after the second night, ours has room, and the large card's hours go on with it. If it is less than 5%, that width is nearly used up too, and the hours go to a larger network that grows out of ours. In between, it is asked whether five more blocks would do.
- *256 wide:* if Leela's is at least 10% less wrong than step 8's, then not only size and hours matter but also what they learned from, and ours gets a trial lesson from Leela's public games. I do not expect it, after what DeepMind's shows.
- *768 and 1,024* say what a larger network could see at best. The player pays for every board; with a judge that remembers (above) the large network would read only the position on the table.
- *A teacher?* If the best of them is at least 15% less wrong than our wide one, it gets a trial as its teacher. What Stockfish says about a board holds also what nobody sees at one look. To the pupil that is noise, and most of what it still gets wrong is of this kind (the 87% above). The answer of a network that sees more holds only what can
  be seen at one look, and it says something about every allowed move. So the pupil should need fewer boards for the same step. Whether it does would be tried side by side before any long lesson. And it would be for the author to say whether our network may learn from Leela at all.
- *Leela learned how her own games end, not what Stockfish says.* That may count against her here. So everybody's answers are bent to Stockfish's scale first, hers also with a second number, how likely she thinks a draw is, and the better one of the two counts.

- *A finer ruler.* The values above came from Stockfish with 60,000 nodes a board, and by what was found on New Year's Eve that is off by about 0.027 itself: nearly a fifth of our wide network's squared error would be the ruler's own. So Stockfish looks at the 7,765 boards once more, with 1,000,000 nodes. That is the ruler for the numbers above.
  (It has looked: see the second error column of the table, and what it says.)

The author said yes to the download the same evening: four networks with 720 MB in all, and Leela's program with the libraries and tools it is built with (plan `leela`, `scripts/leela.py`), all of it on Kaggle's machine.

*Her own server turns programs away* (18:09). The program was built in four minutes, but all four networks were refused ("403 Forbidden"), and the server's rules for automatic visitors say the same: nobody, nothing. So it is left alone. The project also has [a page at Hugging Face](https://huggingface.co/LeelaChessZero), a place made for
programs, with three of the four files, the same to the byte. In the place of the 512-wide network with 16 heads there is the older one with 8, which may see a little less. That is another source than the one the author said yes to, so the job waits for a second yes.

**DeepMind's larger networks, too** (`scripts/deepmind.py`, plans `deepmind-136M` and `deepmind-270M`, waiting for the same yes; written before anything of theirs was fetched). They had the very same lesson as the 9M above, as many boards of it, and are 1,024 wide, with 8 and with 16 blocks ([Ruoss and others 2024](https://arxiv.org/abs/2402.04494)).
So they say what size alone brings, and since they learned from Stockfish's values, as ours do, the objection to Leela's falls away. Their checkpoints are read without their program: for the 9M the 30 lines that stand in for it give the same answers to a millionth. The larger one should take a free processor about an hour.

- *How much room has our width?* Nobody has a 512-wide network of this school. What it would see when it is used up is taken to lie in the middle, on a logarithmic scale, between the 9M's error (256 wide) and the 136M's. For this number the rule for Leela's 512-wide one holds, too: at least 10% less wrong than ours after the second night, and ours has room;
  less than 5%, and it is nearly used up. If the two say different things, the less wrong one counts: one network that sees more is proof that it can be seen, one that does not proves nothing.
- *What is the best use of the hours, then?* With three sizes of one school, and our own two at different numbers of boards, a curve can be laid through error, size and boards. The hours go to the size that by this curve is least wrong at their end, counting that a board costs four times as much when the network is twice as wide. That is an estimate. It
  decides only if it sees at least 3% between two sizes; otherwise the smaller one is taken, which costs the player less.

*The author said yes to both* (18:52). *Which of our numbers counts* (19:25, written before any foreign number has been read): in all these rules "ours after the second night" is 0.0591 and "step 8's" is 0.0630, on the picture, because that is what the player reads, and by 1,000,000 nodes. So "10% less wrong" means at most 0.0532, "less than 5%"
more than 0.0561, a teacher at most 0.0502, and for the 256-wide one at most 0.0567. The foreign networks read the real board; ours would stand at 0.0599 there.

**DeepMind's 136M has taken it** (19:21).

- *It sees more than ours, and by a good deal:* 14.7% less wrong than our wide network after its second night [11.4, 18.0], 17.7% less than DeepMind's own 9M [14.0, 21.4]. So there is much more to be seen at one look than any of our networks sees.
- *Our width has some room, not much.* The middle between the 9M and the 136M, which stands in for a used-up network 512 wide, is 0.0555: 6.0% less wrong than ours [3.1, 8.9]. That is between the two lines of the rule, and the line of 10% is out of reach. (The middle itself is an assumption, and this interval knows nothing of that.)
- *As a teacher it misses the line by a hair:* 14.7% where 15% was asked for. The line stays where it was drawn; the 270M and Leela's are still at work.
- *Ours has next to nothing to tell it.* Their mistakes are alike to 78%, and the plain average of the two is 2.5% worse than the 136M alone [0.6, 4.6]. By arithmetic, ours with a sixth of the say would take off 0.7%.

**And the 270M** (19:42).

- *It passes as a teacher:* 20.3% less wrong than ours [17.0, 23.5], where 15% was asked for. So by the rule a network of ours gets a trial with it, side by side with today's lesson. Whether ours may learn from a foreign network at all is for the author to say first.
- *One look of it is better than Stockfish with 1,000 nodes* at telling the moves of a position apart: 9.1% less wrong [3.5, 14.6], and the move that looks best to it gives away 0.82 instead of 1.13 [0.12, 0.50 less]. So much can be seen without calculating anything. (That is not playing strength: the exam gives the moves, and Stockfish with 1,000 nodes spends them on one board here.)
- *More blocks pay at least as well as more width.* Twice as deep, for twice the work: 6.5% less wrong [3.3, 9.5]. Four times as wide, for sixteen times the work: 17.7%, which is 4.7% for every doubling of the work [3.7, 5.9]. The difference between the two is not certain [−1.8, 5.1]. But more blocks are also the
  easier way to grow: new ones that add nothing at first leave everything as it was, and for the player a board costs twice as much with twice as many, four times as much with twice the width.

**The curve** (19:48, before Leela's numbers). How wrong a used-up network of each size is, from DeepMind's three; how the rest wears off with the boards it has seen, from our two nights; 40 hours on a card that teaches our wide network 15,000 boards a second, after the third night. Eighteen sets of assumptions (how fast the rest wears off,
how many more boards a larger network needs, how much the third night brings); the range is over these, and it is an estimate, not a measurement:

| ours, grown to | a board costs | boards in 40 hours | ends at | less wrong than after the third night | less wrong than if it stays as it is |
|---|---|---|---|---|---|
| 512 wide, 10 blocks (as it is) | 1 | 2.2 billion | 0.0571 | 2.3% (1.8 to 2.8) | |
| **512 wide, 15 blocks** | 1.5 | 1.4 billion | 0.0555 | 5.1% (4.5 to 5.8) | 2.9% (1.9 to 3.8) |
| 512 wide, 20 blocks | 2 | 1.1 billion | 0.0555 | 5.2% (3.9 to 6.3) | 3.0% (1.2 to 4.4) |
| 768 wide, 10 blocks | 2.2 | 1.0 billion | 0.0559 | 4.4% (3.0 to 5.6) | 2.1% (0.3 to 3.8) |
| 1,024 wide, 10 blocks | 4 | 0.5 billion | 0.0566 | 3.2% (1.4 to 5.6) | 0.9% (−1.4 to 3.8) |

- *Five more blocks are the best bet, just at the line of 3% that was asked for.* Ten more bring no more in this time and cost the player more; a wider network would not get far enough. Leela's 512-wide one, which has just these 15 blocks, can still tip it either way.
- *Forty hours are no miracle:* some 5% less wrong, which by our rules of thumb is about 25 Elo for the player at the same number of boards.
