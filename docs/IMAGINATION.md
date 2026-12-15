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
