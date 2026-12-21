"""DeepMind's 9M move-scoring (action-value) model on our puzzles and positions.

Runs DeepMind's own transformer, tokenizer and move list (Apache 2.0) on their released weights
(CC-BY 4.0), so nothing is re-implemented except the batching: every legal move of every position
is scored, and the move with the highest expected win probability is played, as in their
ActionValueEngine. (Their repetition rule does not apply: puzzles carry no game history.)

Runs in the separate environment with dm-haiku, orbax-checkpoint, jax and chess:
    <venv>/python scripts/eval_dm9m_av.py --code <dir containing searchless_chess> \
        --ckpt <dir>/9M/6400000/params --puzzles data/eval/puzzles_eval.csv
    ... --positions positions.csv          # columns fen, best (UCI), hard (0/1)
    ... --dm-puzzles puzzles.csv           # DeepMind's own puzzle set (columns PGN, Moves)
    ... --candidates data/eval/longer/positions.json   # step 3d's positions: what it thinks of the 4 candidates
                                           # each (docs/REVIEW.md), saved as dm9m.npy beside them
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import sys
import time
import types
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))


class Predictor(NamedTuple):
    initial_params: Any
    predict: Any


def load_scorer(code: str, ckpt: str, batch: int):
    """score(list[Board]) -> list of (moves, expected win probabilities)."""
    sys.path.insert(0, code)
    # their constants.py only adds type names, but imports apache_beam and grain: not needed here
    sys.modules["searchless_chess.src.constants"] = types.SimpleNamespace(Predictor=Predictor)
    import jax
    import orbax.checkpoint as ocp
    from searchless_chess.src import tokenizer, transformer, utils

    cfg = transformer.TransformerConfig(            # engines/constants.py, model '9M'
        vocab_size=utils.NUM_ACTIONS, output_size=128, pos_encodings=transformer.PositionalEncodings.LEARNED,
        max_sequence_length=tokenizer.SEQUENCE_LENGTH + 2, num_heads=8, num_layers=8, embedding_dim=256,
        apply_post_ln=True, apply_qk_layernorm=False, use_causal_mask=False)
    net = transformer.build_transformer_predictor(cfg)
    shapes = net.initial_params(rng=jax.random.PRNGKey(1), targets=np.ones((1, 1), np.uint32))
    params = ocp.Checkpointer(ocp.PyTreeCheckpointHandler()).restore(
        str(Path(ckpt).resolve()), restore_args=ocp.checkpoint_utils.construct_restore_args(shapes))
    same = jax.tree.map(lambda a, b: a.shape == b.shape, shapes, params)
    assert all(jax.tree.leaves(same)), "checkpoint does not fit DeepMind's model code"
    print(f"{sum(p.size for p in jax.tree.leaves(params)):,} parameters", flush=True)
    _, values = utils.get_uniform_buckets_edges_values(128)
    fwd = jax.jit(lambda t: jax.numpy.exp(net.predict(params=params, targets=t, rng=None)[:, -1]) @ values)

    def score(boards):
        rows, moves = [], []
        for b in boards:
            mv = sorted(b.legal_moves, key=lambda m: utils.MOVE_TO_ACTION[m.uci()])
            fen = tokenizer.tokenize(b.fen()).astype(np.int32)
            rows += [np.concatenate([fen, [utils.MOVE_TO_ACTION[m.uci()], 0]]) for m in mv]
            moves.append(mv)
        x = np.stack(rows).astype(np.int32)
        n = len(x)
        x = np.pad(x, ((0, -n % batch), (0, 0)))
        wp = np.concatenate([np.asarray(fwd(x[i:i + batch])) for i in range(0, len(x), batch)])[:n]
        out, i = [], 0
        for mv in moves:
            out.append((mv, wp[i:i + len(mv)]))
            i += len(mv)
        return out
    return score


class Only:
    """A board that offers only the given moves, so that only they are scored."""

    def __init__(self, board, moves):
        self.board, self.legal_moves = board, moves

    def fen(self):
        return self.board.fen()


def judge_candidates(score, path):
    """(n, 4) win chance of each candidate move of step 3d's fresh positions, nan where there are fewer."""
    import chess
    rows = json.loads(Path(path).read_text())["fresh"]
    out = np.full((len(rows), 4), np.nan)
    for i in range(0, len(rows), 32):
        boards = []
        for x in rows[i:i + 32]:
            b = chess.Board(x["fen"] + " 0 1")
            for u in x["moves"]:
                b.push_uci(u)
            boards.append(Only(b, [b.parse_uci(u) for u in x["candidates"]]))
        for j, (mv, wp) in enumerate(score(boards)):
            by = {m.uci(): float(w) for m, w in zip(mv, wp)}
            want = rows[i + j]["candidates"]
            out[i + j, :len(want)] = [by[u] for u in want]
    np.save(Path(path).with_name("dm9m.npy"), out)
    print(f"{np.isfinite(out).sum()} moves of {len(rows)} positions scored", flush=True)


def main():
    import chess
    import chess.pgn
    from eval_puzzles import bucket_label, solve_all
    ap = argparse.ArgumentParser()
    ap.add_argument("--code", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--puzzles")
    ap.add_argument("--dm-puzzles")
    ap.add_argument("--positions")
    ap.add_argument("--candidates")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--out")
    a = ap.parse_args()
    score = load_scorer(a.code, a.ckpt, a.batch)
    if a.candidates:
        return judge_candidates(score, a.candidates)
    done, t0 = [0], time.time()

    def choose(boards):
        out = []
        for i in range(0, len(boards), 100):
            out += [mv[int(np.argmax(wp))] for mv, wp in score(boards[i:i + 100])]
            done[0] += len(boards[i:i + 100])
            if done[0] % 1000 < 100:
                print(f"  {done[0]} positions, {time.time() - t0:.0f}s", flush=True)
        return out

    res = {}

    def save():      # after each test, so an interrupted run keeps what it finished
        print(json.dumps(res, indent=2), flush=True)
        if a.out:
            Path(a.out).write_text(json.dumps(res, indent=2))

    if a.positions:
        rows = list(csv.DictReader(open(a.positions)))[:a.limit]
        mv = choose([chess.Board(r["fen"]) for r in rows])
        ok = np.array([m.uci() == r["best"] for m, r in zip(mv, rows)])
        hard = np.array([r["hard"] == "1" for r in rows])
        res["positions"] = {"n": len(ok), "all": float(ok.mean()), "hard": float(ok[hard].mean()) if hard.any() else None}
        save()
    if a.puzzles:
        rows = list(csv.DictReader(open(a.puzzles)))[:a.limit]
        ok = np.array(solve_all(rows, choose))
        by = {}
        for r, o in zip(rows, ok):
            by.setdefault(bucket_label(int(r["Rating"])), []).append(bool(o))
        res["puzzles"] = {"n": len(ok), "accuracy": float(ok.mean()), "by_rating": {k: float(np.mean(v)) for k, v in sorted(by.items())}}
        save()
    if a.dm_puzzles:
        rows = []
        for r in list(csv.DictReader(open(a.dm_puzzles)))[:a.limit]:
            # their position is the end of the PGN; Moves starts with the opponent's move
            rows.append({"FEN": chess.pgn.read_game(io.StringIO(r["PGN"])).end().board().fen(), "Moves": r["Moves"]})
        ok = np.array(solve_all(rows, choose))
        res["dm_puzzles"] = {"n": len(ok), "accuracy": float(ok.mean())}
        save()


if __name__ == "__main__":
    main()
