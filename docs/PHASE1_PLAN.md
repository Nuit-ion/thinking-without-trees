# Phase 1 plan: the Thinker learns to think longer

**Goal.** Show that a recurrent-depth transformer gets stronger by *thinking*: looping its
core in latent space, with no search tree. Elo against Stockfish cannot tell reasoning from
calculation, so Phase 1 measures reasoning directly with a six-part evaluation suite (below).

**Gate** (from the research plan): Elo rises steadily from k = 4 to k = 32. The suite adds the
evidence that this rise comes from reasoning rather than memorised patterns or hidden search.

## Training runs

| Run | What | Data | Steps | Cost (Kaggle h, 2× T4) |
|---|---|---|---|---|
| GPU benchmark | Measured Thinker speed, replacing the 3–4× estimate | — | ~200 | ~0.5 (or $1–2 on Modal) |
| Pilot | `d_model` 256, 2 prelude + 4 core layers, k ~ log-normal(median 8), backprop through last 8 loops, distillation weight 0.5 | v1 (99M positions) | 40k | ~13 |
| Variants | Distillation weight, loop range, core width; the best goes on | v1 | 40k each | ~13 each |
| Main run | Best variant | v1 | 200k | ~63 |
| Seeds | Best variant, 2 more seeds | v1 | 40k each | ~26 |

The baseline (`baseline_v0`, 10M parameters, 200k steps on v0) is the reference throughout.
Its validation log gives held-out accuracy every 5k steps.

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

## Order of work

1. Finish the baseline. Evaluate it searchless (E1 tools) and calibrate search (E2).
2. Upload dataset v1 to Kaggle; run the GPU benchmark; train the pilot.
3. Run E1 and E6 on the pilot. Gate check on the pilot curve before spending on variants.
4. Build and run E3, E4 and E5 on the pilot (all CPU).
5. Variants, then the main run and seeds. Repeat the suite on the final model.

If the pilot curve is flat beyond k = 8, apply the research plan's fallbacks before scaling up:
more distillation weight, a wider core, input re-injection variants. E3 and E5 then help show
*where* the loops stop helping.
