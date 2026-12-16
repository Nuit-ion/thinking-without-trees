"""Second opinion on the learned imagination, sharing no grading code with the training (docs/IMAGINATION.md).

    python scripts/check_imagination.py --base data/runs/rl_long/last.keras --run data/runs/imagine_gpu/winner

The imagined squares are turned back into pieces here and compared with python-chess's own board. Starts: real
positions not among the practice positions, and positions reached by random games from the first move.
Lines go far beyond the 4 half-moves of training; special moves are graded apart; and two controls show what
"right" would be worth by chance: the board before the move, and another line's board.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("KERAS_BACKEND", "jax")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import chess  # noqa: E402
import numpy as np  # noqa: E402

from chessr import encoding as enc  # noqa: E402


def kind(b, m):
    if b.is_castling(m):
        return "castling"
    if b.is_en_passant(m):
        return "en passant"
    if m.promotion:
        return "promotion to " + chess.piece_name(m.promotion)
    return "capture" if b.is_capture(m) else "quiet move"


def picture(squares, turn):
    """Predicted classes, seen by the side to move -> {square: piece}, without chessr's encoder."""
    out = {}
    for s, c in enumerate(squares):
        if c:
            mine, t = c <= 6, (int(c) - 1) % 6 + 1
            out[s if turn == chess.WHITE else chess.square(chess.square_file(s), 7 - chess.square_rank(s))] = \
                chess.Piece(t, turn if mine else not turn)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--starts", default="data/rl/starts_tactics.epd")
    ap.add_argument("--practice", default="data/imagine/train_fens.txt")
    ap.add_argument("--lines", type=int, default=512)
    ap.add_argument("--plies", type=int, default=30)
    ap.add_argument("--special", type=int, default=300, help="examples of each kind of move")
    ap.add_argument("--out", default="data/eval/results/imagination_check.json")
    a = ap.parse_args()
    from chessr.imagine import build_read, build_step, split
    from chessr.rl import load_for_rl
    cfg = json.loads((Path(a.run) / "config.json").read_text())
    encode, _ = split(load_for_rl(a.base), cfg["cut"])
    step, read = build_step(encode.output.shape[-1], 8, cfg["blocks"]), build_read(encode.output.shape[-1])
    step.load_weights(Path(a.run) / "step.weights.h5")
    read.load_weights(Path(a.run) / "read.weights.h5")
    rng = np.random.default_rng(20261216)

    def see(z):
        r = read.predict_on_batch(z)
        return np.asarray(r["board"]).argmax(-1), np.asarray(r["legal"]) > 0

    practice = set(open(a.practice).read().splitlines())
    real = [" ".join(x.split()[:4]) for x in open(a.starts)]
    real = [f for f in real if f not in practice and enc.fen_key(enc.board_from_fen(f)) not in practice]
    rng.shuffle(real)
    print(f"{len(real):,} real positions not practised on")

    def random_start():
        while True:
            b = chess.Board()
            for _ in range(int(rng.integers(8, 80))):
                if b.is_game_over():
                    break
                b.push(rng.choice(list(b.legal_moves)))
            else:
                if not b.is_game_over():
                    return b

    def lines(make):
        out = []
        while len(out) < a.lines:
            b = make()
            b0, ms = b.copy(stack=False), []
            while len(ms) < a.plies and any(b.legal_moves):
                ms.append(rng.choice(list(b.legal_moves)))
                b.push(ms[-1])
            if len(ms) == a.plies:
                out.append((b0, ms))
        return out

    res, it = {}, iter(real)
    for name, make in (("real positions", lambda: enc.board_from_fen(next(it))), ("random games", random_start)):
        ls = lines(make)
        bs = [b.copy() for b, _ in ls]
        z = encode.predict_on_batch(np.stack([enc.encode_board(b) for b in bs]).astype("int32"))
        rows = []
        for p in range(a.plies):
            before = [b.piece_map() for b in bs]
            idx = np.array([enc.move_to_index(ms[p], b.turn) for b, (_, ms) in zip(bs, ls)], "int32")
            for b, (_, ms) in zip(bs, ls):
                b.push(ms[p])
            z = step.predict_on_batch([z, idx])
            sq, legal = see(z)
            pics = [picture(s, b.turn) for s, b in zip(sq, bs)]
            truth = [b.piece_map() for b in bs]
            rows.append([np.mean([x == y for x, y in zip(pics, truth)]), np.mean([x == y for x, y in zip(pics, before)]),
                         np.mean([x == y for x, y in zip(pics, truth[1:] + truth[:1])]),
                         np.mean([set(np.flatnonzero(g)) == {enc.move_to_index(m, b.turn) for m in b.legal_moves} for g, b in zip(legal, bs)])])
        res[name] = np.round(rows, 5).tolist()
        for p in (1, 3, 4, 8, 12, 20, 30):
            if p <= a.plies:
                r = rows[p - 1]
                print(f"{name:15s} after {p:2d}: whole board right {100*r[0]:.2f}%  (controls: old board {100*r[1]:.1f}%, "
                      f"another line's {100*r[2]:.1f}%)  legal moves all right {100*r[3]:.1f}%", flush=True)

    found, i = {}, 0      # one move of each kind, from positions that allow it
    while i < 60_000 and (len(found) < 8 or min(map(len, found.values())) < a.special):
        b = enc.board_from_fen(real[i % len(real)]) if i % 2 else random_start()
        i += 1
        by = {}
        for m in b.legal_moves:
            by.setdefault(kind(b, m), []).append(m)
        for k, ms in by.items():
            if len(found.setdefault(k, [])) < a.special:
                found[k].append((b.copy(stack=False), rng.choice(ms)))
    res["kinds"] = {}
    for k, xs in sorted(found.items()):
        z = encode.predict_on_batch(np.stack([enc.encode_board(b) for b, _ in xs]).astype("int32"))
        sq, _ = see(step.predict_on_batch([z, np.array([enc.move_to_index(m, b.turn) for b, m in xs], "int32")]))
        for b, m in xs:
            b.push(m)
        ok = [picture(s, b.turn) == b.piece_map() for s, (b, _) in zip(sq, xs)]
        res["kinds"][k] = [int(sum(ok)), len(ok)]
        print(f"{k:22s} {sum(ok)} of {len(ok)} boards right", flush=True)
    Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
