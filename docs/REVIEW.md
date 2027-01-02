# Review: what we have, why we got stuck, what to do next (2026-12-22)

## In short

- **The way of thinking works.** Dreaming a few half-moves ahead, and a planner that reads the dreams, made the model hundreds of
  Elo stronger than its own first look. With 21 boards the planner chooses as well as a classic tree search does with about 100
  boards of the same network.
- **Since then nothing worked:** longer dreams, a better judge, a relearned planner and dream loops all failed.
- **Cause 1: the dream is unfair to our own side.** It lets the opponent choose between two replies, but gives us a single answer to
  each. So the longer a line is dreamt, the worse it looks, until a good move is dropped. That is why the loops did harm. With three
  answers the harm is gone, and a simple rule that never learned anything chooses about as well as our trained planner.
- **Cause 2: the base network takes a bad move for a good one** twice as often as DeepMind's network of the same size. It lacks
  practice on the moves that tempt it. Everything is built on it, so it limits everything.
- **Next:** first a fair dream (step 6: no new data, about 8 free hours), then practice for the base (step 7).

## What worked and what did not

| Step | Result | |
|---|---|---|
| Base network, one look | -416 Elo (Stockfish at 1,000 nodes = 0) | the start |
| Loops inside the network, 7 runs | no gain over a single pass | failed |
| Learning from wins, one look | +31, then +20 Elo | worked, fading |
| Dreaming ahead (imagination) | +424 Elo against itself; a smaller dream +201 against Stockfish | **worked** |
| 3a: teach the dreams to the first look | -19 [-40, +2] | failed |
| 3b: a planner reads the dreams | +29 [7, 50] | **worked** |
| 3c: the planner learns from wins | +49 [32, 66] | **worked** |
| Scratchpad between moves, twice | no gain | failed |
| 3d: longer dreams | gives away more | failed |
| 4, 4b: a better judge; planner relearned with it | gives away as much or more | failed |
| 5: dream loops | +3 [-14, +20]; 8 loops against 2: -73 [-90, -55] | failed |

The best player is still `rl_long` + the imagination + planner A of step 3c.

*Added later:* step 6, built after this review, gave **+77 [+60, +95]** (1,000 games, 2026-12-22). The best player is now `rl_long` + the imagination
+ the fair dream + the planner that learned from wins on it. Details: "Step 6, mark 3" in docs/IMAGINATION.md.

*Added on 2026-12-24:* the same planner after 10.9 million more moves of learning from wins, on the TPU machine: **+36 [+20, +54]** against the version it started as
(1,000 games). Details: "The TPU machine" in docs/IMAGINATION.md.

*Added on 2026-12-25:* step 7, the practice for the base described below, gave **+80 [+62, +97]** (1,000 games). The network that practised now judges the dreams and names the moves;
that is the best player now. Its extra lesson, the jump, did not help. Details: "Step 7, result" in docs/IMAGINATION.md.

*Added on 2026-12-26:* cause 2 still holds. The network of step 7 is less wrong about the moves of one position (0.066) than step 4's judge (0.068), DeepMind's of the same size less than both
(0.058). A dream three times as big would give away 0.09 less per 100 moves, a network that is 5% less wrong 0.10 less. Details: "Before step 8" in docs/IMAGINATION.md.

*Added on 2027-01-01, the steps since then, each 1,000 games against the player before:* step 8, ten times more practice on the TPU, and a planner that learned from wins with it: **+175 [+156, +192]**. Against Stockfish 19 that player stood at +343 on our ladder: 80.5% against 1,000 nodes a
move, 42.5% against 3,000, 12.5% against 10,000. Then *thinking on*: the dream goes on, up to 16 times, at the boards where a surprise would do most to change the choice. Nothing was trained for it: **+191 [+174, +209]**, and 61.1% instead of 42.5% against Stockfish with
3,000 nodes a move (+79 [+51, +106]). Loops like those of step 5, made fair, save less than half as much on our positions. Details:
"Loops that doubt" in docs/IMAGINATION.md.

*Added on 2027-01-02:* a new way of thinking: eight moves to choose from instead of four, the question what else could be played there, and longer thinking where it matters; 352 pictured boards a move. Again nothing was trained for it: **+222 [+206, +239]** against the player of the day before, and +658 on our ladder
[+641, +677]: 78.5% against Stockfish 19 with 3,000 nodes a move, 41.0% against 10,000. The planner that had learned from wins is out: with it on top the new player is 77 Elo weaker [-98, -57]. Details: "The new way of thinking wins its match" in docs/IMAGINATION.md.

## Checks made for this review

All on the 2,000 positions of step 3d: one own move from each of 2,000 games, with Stockfish's value of the 4 candidate moves.
"Gives away" is the expected score lost per 100 moves against the best of the 4: first look 2.92, planner A 1.53. Lower is better.
Square brackets are 95% intervals. Nothing was trained. `scripts/check_search.py` and `scripts/review_numbers.py` print the numbers.

### 1. The dream is unfair to our own side

A dreamt line is worth its worst reply, because the opponent chooses. But we choose too, and the dream gives us only one answer to
each reply: the network's first instinct. If that answer is poor, the line looks bad although a better answer exists. Every loop of
step 5 added more chances of that. The same loops once more, with a simple rule instead of the planner (the worst reply, and our best
answer to it):

| Dream | Without loops | 4 loops | 16 loops |
|---|---|---|---|
| 2 replies, 1 answer (as built) | 1.87 | 2.37 | 3.56 |
| 2 replies, 2 answers | 1.69 | 1.62 | 1.60 |
| 3 replies, 2 answers | 1.72 | 1.63 | 1.53 |
| 3 replies, 3 answers | 1.59 | 1.41 | 1.44 |
| 2 replies, 1 answer, step 4's judge | 1.62 | 2.27 | 3.24 |
| 3 replies, 3 answers, step 4's judge | **1.41** | **1.37** | 1.43 |

- **The bias is visible.** After 16 loops as built, the move the rule liked best looks 0.11 of win chance worse than Stockfish says.
  With three answers it stays within 0.02.
- **It is the answers that count** (both judges averaged, no loops). The second saves 0.12 [0.00, 0.25], the third 0.11 [0.02, 0.21]; a
  third reply alone saves 0.02 [-0.07, +0.11].
- **Most of the gain needs neither loops nor training.** 3 replies, 3 answers and step 4's judge give away 0.46 less [0.28, 0.66] than
  the same rule on today's dream. That is 1.41, against 1.53 for planner A, which learned for hours (0.12 less [-0.06, +0.30]).
- **Loops are harmless now**, but add little to a wide first dream (4 loops: 0.11 less [-0.02, +0.24], both judges averaged).
- **Stockfish sees the same flaw** (11,481 other positions, from step 4). A perfect judge at the end of our dreams' lines would give
  away 0.78 after the opponent's reply, but 1.34 after our single answer (0.44 of it is Stockfish's own noise). In 13% of the lines
  that answer throws away 0.05 or more.

### 2. The base too often takes a bad move for a good one

What decides a move is not how well the judge knows who is winning, but how wrong it is about the *differences* between the moves of
one position. Those moves typically lie 0.106 of win chance apart.

| Judge, looking once at the board after each move | Error between moves | Gives away |
|---|---|---|
| Base network | 0.084 | 2.27 |
| + 16 million fresh positions, same lesson | 0.082 | 2.25 |
| + learning from wins (`rl_long`, today's judge) | 0.075 | 2.21 |
| + step 4: practice on 390,000 valued boards of our own dreams | 0.068 | 1.92 |
| DeepMind's network of the same size, valuing moves | **0.058** | **1.38** |

- **More of the same lesson changed nothing** measurable (0.01 less [-0.20, +0.23]). A little practice on our own dreams did (0.28 less
  [0.07, 0.50]).
- **The harm comes from bad moves that look good.** Of the moves that lose 0.10 or more, our judge prefers 13% to the best move, step
  4's 11%, DeepMind's 6%. Positions with such a move are 43% of all and hold 87% of the (squared) error.
- **Practice helps where it was practised.** On 1,300 positions from other people's games step 4's judge is hardly better than the old
  one (it gives away 1.18 instead of 1.16).
- **A network of our size can be much better at this.** DeepMind's, with one look per move, is about as good as our planner with 21
  boards (0.15 less [-0.08, +0.38]).
- If our error between moves were a fifth smaller, a simple rule on today's dreams would give away 1.42 instead of 2.19; two fifths
  smaller, 0.86.
- It is missing knowledge, not noise: judging the mirrored board as well and averaging leaves the error where it is.

### 3. Tree search with our own network, as a measuring stick

AlphaZero's tree search with our own frozen network, choosing among the same 4 moves. It may look at far more boards than the dream:

| Boards looked at | With today's judge | With step 4's judge |
|---|---|---|
| 20 | 1.96 | 1.66 |
| 50 | 1.73 | 1.40 |
| 100 | 1.50 | 1.26 |
| 200 | 1.27 | 1.16 |
| 400 | 1.14 | 0.99 |
| 800 | 1.16 | 0.96 |

- **Our planner is efficient:** with 21 boards it chooses as well as the search does with about 100.
- **More thinking does help, slowly, and then it stops.** From 100 to 400 boards the search gives away 0.36 less [0.17, 0.56], from 400
  to 800 nothing measurable. What is left then is what the network does not know.
- **A better judge helps at every size:** 0.22 less [0.14, 0.31] on average from 20 to 800 boards, or the same quality with about half
  the boards. So step 4's judge was good after all. It did not help planner A, which had learned the old judge's numbers.
- **Four candidates are few.** The best move of all is among the first 4 in 84% of positions, among the first 8 in 95%. Leaving out the
  others costs another 0.30 [0.19, 0.42], which none of the numbers above count.

(The table takes the worst reply on the search's boards. Averaging them, as AlphaZero does, gives 1.69, 1.51, 1.32 and 1.11 for 100 to
800 boards with today's judge.)

## How much the base was taught

| | Positions trained on | Lesson |
|---|---|---|
| Our base | 0.22 billion (about 36 million different ones) | copy the best move; who is winning |
| [Chessformer CF-6M](https://arxiv.org/abs/2409.12272) (6M parameters, one look) | about 4 billion | moves and results of a strong network's own games |
| [DeepMind's networks](https://arxiv.org/abs/2402.04494) | 41 billion in the paper, 26 billion in the published files | the value of every move |

- In DeepMind's comparison, valuing moves solved 83% of their puzzles, copying the best move 66%.
- Chessformer's networks also know which squares belong together (relative positions). In their 6M network that brought more than
  doubling its size would. Ours uses the plain version.
- About 63 of our 99 million positions were never used, and neither were Kaggle's free TPU hours (20 a week). The one job sent there
  (step 4, 18 December) started on 20 December and stopped after 21 seconds on a wrong file name. That went unnoticed, because step 4
  had by then run elsewhere, with a tenth of the positions. A second mistake of that kind waited behind it. Both are repaired in
  `kaggle/judge/judge_kernel.py`, but no full run on that machine has been tried yet.

## Step 6 (proposal): a fair dream

**What changes.**

1. *The dream:* 4 candidates, 3 replies to each, our 3 best answers to each reply: 52 imagined boards instead of 20. Same imagination,
   same depth, one dream of a fixed shape, no search and no rules from outside.
2. *The judge:* step 4's scores the dreamt boards.
3. *The planner* starts as planner A, reads the new boards as well, and learns again: first from Stockfish's values of 800,000 positions
   from our own games (as in step 3b), then from winning (as in step 3c).

**Where:** Kaggle's two free graphics cards, about 8 hours in two sessions.

**Marks**, set before any training:

1. **Before training (minutes), on the 2,000 positions:** the simple rule on the new dream gives away at least 0.25 less than on today's,
   with the whole 95% interval above 0, now in the imagination's own pictures. The check above looked at real boards.
2. **After the first lesson, same positions:** the new planner gives away less than planner A, with the whole interval above 0. If not:
   no learning from wins, no match.
3. **Decides:** the new player against today's best, 1,000 games: at least +40 Elo, with the whole interval above 0.

**What to expect.** Planner A gives away 18% less than its rule. The same on the new dream would be about 1.15. So far 0.1 less was worth
some 25 to 40 Elo, so about +90 to +150 Elo if all goes well. This is a guess from two earlier steps, not a measurement.

**Why it could fail.** Planner A may already have learned to make up for part of the unfairness; then less is left to gain. And the
imagination's pictures may lose part of the gain, which mark 1 will tell.

**After it, loops again**, now fair: the planner chooses which line to dream on, as in step 5. The search shows how much is there: 1.0
instead of 1.5 with twenty times the boards.

## Step 7 (after it): the base practises on the moves that tempt it

Step 4's lesson worked until its material ran out: the best weights came after 2.6 passes over 390,000 boards, then it began to learn them
by heart. So the same again, with two changes:

1. *At least ten times the material.* 200,000 positions from our own games (we have 7.4 million, step 4 used 20,000). The model names
   the moves it likes and dreams on from them, Stockfish values every board. Kaggle's TPU machine has
   [224 processor cores](https://docs.cloud.google.com/tpu/docs/v5e); at step 4's speed per core that would be about 8 million
   boards an hour.
2. *The whole base learns*, not a second judge beside it: the value of each board, the differences between the moves of one position, and
   which moves deserve a dream. Only the first 2 blocks stay frozen, so that the imagination keeps working.

Mixed in: the 3.8 million valued moves of step 3b's material, from which only the planner ever learned, and never-used positions of the
big file, so that it does not forget the rest of chess. That material alone would not do. It lists Stockfish's five best moves, and those
tempt our judge less: it prefers one that loses 0.10 or more in 8% of cases, against 13% among its own candidates.

**Gate:** on the 2,000 positions the simple rule on the new dream gives away at least 0.2 less than before, with the whole interval above 0.
Then the planner relearns, and a match decides as in step 6. The material can be made while step 6 runs, since it needs no graphics card.
The queue for the TPU machine took two days last time.

## Not now

- Longer dreams or more loops before the dream is fair.
- Tree search as a way of playing. It stays a measuring stick.
- A new base from zero, with relative positions, all 99 million positions and DeepMind's public data (the value of every legal move).
  Promising, but it takes weeks of free hours.

## How far Stockfish still is

Our best player is roughly level with Stockfish at about 1,000 nodes per move (an estimate from separate matches, not measured
since the planner). With 100,000 nodes Stockfish is about 1,100 Elo stronger, and in a normal game it uses millions. Step 6 could be
worth tens of Elo to a good hundred, step 7 perhaps as much again. Beating Stockfish at full strength needs steps we do not have yet.
