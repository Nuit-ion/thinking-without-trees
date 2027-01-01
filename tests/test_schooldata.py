"""Step 8: the three sources of the school say what python-chess says."""
import math
import struct
import sys

import chess
import numpy as np
import pytest

from chessr import encoding as enc, paths
from chessr.labels import cp_to_winprob
from chessr.schooldata import KIDS, SCALE, Shelf, Stream, among, bag_rows, key_of, legal_bits, our_curve, shard_rows, without

SHARD = paths.DATA / "shards_v1/valid-evals_0040.tfrecord.gz"


def test_the_curves():
    for cp in (-900, -150, -20, 0, 35, 400, 1200):
        assert abs(float(our_curve(cp_to_winprob(cp))) - 1 / (1 + 10 ** (-cp / 400))) < 1e-6
        for source, (x, y) in SCALE.items():
            more = np.sign(cp) * (np.interp(abs(cp), x, y) + max(abs(cp) - x[-1], 0))
            assert abs(float(our_curve(cp_to_winprob(cp), source)) - 1 / (1 + 10 ** (-more / 400))) < 1e-6
    for source, (x, y) in SCALE.items():
        assert x[0] == y[0] == 0 and (np.diff(x) > 0).all() and (np.diff(y) > 0).all()                 # better stays better
        np.testing.assert_allclose(our_curve([0.0, 0.5, 1.0], source), [0, 0.5, 1], atol=1e-6)
    assert our_curve(0.0) < 1e-6 and our_curve(1.0) > 1 - 1e-6


def positions(rng, n):
    """Positions of random games, more of those where castling, promotions and en passant are possible."""
    out = [chess.Board("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 3 20"), chess.Board("r3k2r/8/8/8/8/8/8/R3K2R b Kq - 99 130"), chess.Board("8/P6k/8/8/8/8/p6K/8 b - - 0 60"),
           chess.Board("3n4/P1P4k/8/8/8/8/7K/8 w - - 100 90"), chess.Board("rnbqkbnr/ppp1pppp/8/8/3pP3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 3")]
    while len(out) < n:
        b = chess.Board()
        for _ in range(int(rng.integers(0, 160))):
            ms = list(b.legal_moves)
            if not ms:
                break
            special = [m for m in ms if m.promotion or b.is_en_passant(m) or b.is_castling(m) or b.piece_type_at(m.from_square) == chess.PAWN]
            b.push((special or ms)[rng.integers(len(special or ms))] if rng.random() < 0.6 else ms[rng.integers(len(ms))])
            if b.has_legal_en_passant() and rng.random() < 0.5:
                break
        if any(b.legal_moves):
            out.append(b)
    return out


def test_deepminds_records():
    rng, records, want = np.random.default_rng(0), [], []
    for b in positions(rng, 500):
        ms = list(b.legal_moves)
        special = [m for m in ms if m.promotion or b.is_en_passant(m) or b.is_castling(m)]
        m = (special or ms)[rng.integers(len(special or ms))]
        p, fen = float(rng.random()), b.fen().encode()
        records.append(bytes([len(fen)]) + fen + bytes([len(m.uci())]) + m.uci().encode() + struct.pack(">d", p))
        want.append((enc.encode_board(b), enc.move_to_index(m, b.turn), float(our_curve(1 - p, "DeepMind")), b.has_legal_en_passant(), bool(m.promotion), b.turn))
    broken = [bytes([4]) + b"8/8 " + bytes([4]) + b"e2e4" + struct.pack(">d", 0.5), bytes([20]) + b"x" * 40]                 # nothing a file should have
    records = records[:100] + broken + records[100:]
    raw = b"".join(records) + b"".join(struct.pack("<Q", x) for x in np.cumsum([len(r) for r in records]).tolist())
    got = bag_rows(raw, chunk=130)
    assert len(got["move"]) == len(want) and sum(w[3] for w in want) > 20 and sum(w[4] for w in want) > 20 and 0.3 < np.mean([w[5] for w in want]) < 0.7
    np.testing.assert_array_equal(got["tokens"], np.stack([w[0] for w in want]))
    np.testing.assert_array_equal(got["move"], [w[1] for w in want])
    np.testing.assert_allclose(got["value"], [w[2] for w in want], atol=1e-6)
    assert len(bag_rows(raw, most=50)["move"]) == 50


@pytest.mark.skipif(not SHARD.exists(), reason="needs a shard of our own positions")
def test_our_own_positions():
    d = shard_rows(SHARD, most=300)
    assert len(d["tokens"]) == 300 and d["legal"].shape == (300, 235)
    for i in range(300):
        b = enc.decode_board(d["tokens"][i])
        ids = set(enc.legal_move_indices(b).tolist())
        assert set(np.flatnonzero(np.unpackbits(d["legal"][i])).tolist()) == ids
        mv = d["moves"][i][d["moves"][i] >= 0]
        assert 3 <= len(mv) <= KIDS and set(mv.tolist()) <= ids and len(set(mv.tolist())) == len(mv)
        v = d["value"][i]
        assert np.isfinite(v[:1 + len(mv)]).all() and np.isnan(v[1 + len(mv):]).all()
        assert abs(v[0] - (1 - v[1])) < 1e-5 and v[1] <= np.nanmin(v[1:]) + 1e-6             # the best move leaves the other side the least


def test_positions_kept_apart_are_left_out():
    bs = positions(np.random.default_rng(1), 60)
    t = np.stack([enc.encode_board(b) for b in bs])
    old = t[[3, 10, 11]].copy()
    old[:, 66] = 7                                                           # another clock is still the same position
    apart = np.unique(key_of(old))
    keys = key_of(t)
    assert np.array_equal(np.flatnonzero(among(keys, apart)), np.flatnonzero(np.isin(keys, apart))) and among(keys, apart)[[3, 10, 11]].all()
    left = without({"tokens": t, "x": np.arange(60)}, apart)
    assert not set(left["x"].tolist()) & {3, 10, 11} and len(left["tokens"]) == 60 - among(keys, apart).sum()
    assert not among(keys, np.zeros(0, np.uint64)).any()


def test_legal_moves_as_bits():
    ids = [[0, 5, 1879], [7]]
    x = np.unpackbits(legal_bits([np.array(i) for i in ids]), axis=1)[:, :enc.N_MOVES]
    assert [np.flatnonzero(r).tolist() for r in x] == ids


def test_shelf_and_stream():
    s = Shelf(100, often=2)
    assert s.draw(1) is None
    s.add({"x": np.arange(30), "y": np.arange(60).reshape(30, 2)})
    a = np.concatenate([s.draw(10)["x"] for _ in range(3)])
    assert sorted(a) == list(range(30))                                      # everything once before anything twice
    s.add({"x": np.arange(30, 60), "y": np.zeros((30, 2), int)})
    b = [s.draw(10) for _ in range(9)]
    assert all(x is not None for x in b) and s.draw(10) is None and set(np.concatenate([x["x"] for x in b])) == set(range(60))
    r = b[0]
    assert all(np.array_equal(y, [2 * x, 2 * x + 1]) if x < 30 else not y.any() for x, y in zip(r["x"], r["y"]))
    s.add({"x": np.arange(200), "y": np.zeros((200, 2), int)})
    assert s.n == 100                                                        # no more room
    s, seen = Shelf(1000, often=2.5, fresh=True), []                         # what comes in is shown before anything is shown again
    for k in range(10):
        s.add({"x": np.arange(30 * k, 30 * k + 30)})
        seen.append(np.concatenate([s.draw(12)["x"] for _ in range(4)]))
        assert set(range(30 * k, 30 * k + 30)) <= set(seen[-1]) and seen[-1].max() < 30 * k + 30
    count = np.bincount(np.concatenate(seen))
    assert count.min() >= 1 and count.sum() == 480 and s.first == s.n == 300
    while (x := s.draw(12)) is not None:
        assert len(x["x"]) == 12
    assert s.shown == 744                                                    # one more step would be more than 2.5 times 300
    f = Stream()
    assert f.draw(3) is None
    f.add({"tokens": np.arange(5)})
    f.add({"tokens": np.arange(5, 8)})
    assert f.draw(6)["tokens"].tolist() == [0, 1, 2, 3, 4, 5] and f.left() == 2
    assert f.draw(4)["tokens"].tolist() == [6, 7, 0, 1] and f.left() == 0
    f.add({"tokens": np.arange(8, 10)})
    assert f.draw(8)["tokens"].tolist() == [2, 3, 4, 5, 6, 7, 8, 9]


def test_the_network_may_name_moves_in_our_own_positions():
    import queue
    sys.path.insert(0, str(paths.ROOT / "scripts"))
    from school import read
    if not SHARD.exists():
        pytest.skip("our own positions are not here")
    want = shard_rows(SHARD)
    for ours, n in ((0, 0), (0.25, len(want["tokens"]) // 4)):
        jobs, made = queue.Queue(), queue.Queue()
        for job in (("families", str(SHARD), 0), None):
            jobs.put(job)
        read(jobs, made, np.zeros(0, np.uint64), 100, 0.5, "", ours)
        got = dict(made.queue)
        assert set(got) == ({"families", "read", "roots"} if ours else {"families", "read"}) and len(got["families"]["tokens"]) == len(want["tokens"])
        if ours:
            r = got["roots"]
            assert len(r["tokens"]) == len(r["legal"]) == n > 10
            bits = np.unpackbits(r["legal"], axis=1)
            for i in range(0, n, n // 10):                                                      # which moves are allowed there, python-chess says
                assert set(np.flatnonzero(bits[i])) == set(enc.legal_move_indices(enc.decode_board(r["tokens"][i])))


def test_how_large_the_steps_are():
    sys.path.insert(0, str(paths.ROOT / "scripts"))
    from school import size
    assert size(0) == 1 and abs(size(0.5) - 0.5) < 1e-9 and abs(size(1)) < 1e-9                                       # like a cosine ...
    assert size(0, 0.8) == size(0.79, 0.8) == 1 and abs(size(0.9, 0.8) - 0.5) < 1e-9 and abs(size(1, 0.8)) < 1e-9     # ... or level, and then in a straight line


def test_a_step_is_put_together_from_all_sources_or_from_what_there_is():
    sys.path.insert(0, str(paths.ROOT / "scripts"))
    from school import ROWS, Library
    rng = np.random.default_rng(0)

    def practice(n, mark):
        return {"tokens": np.full((n, 68), mark, np.uint8), "moves": np.zeros((n, 12), np.int16), "value": np.zeros((n, 11), np.float32), "over": np.zeros((n, 11), bool), "best": np.zeros((n, 11), np.int16)}
    lib = object.__new__(Library)
    lib.singles, lib.families, lib.old, lib.new, lib.wait = Stream(), Shelf(100), Shelf(100), Shelf(100, often=2.0), {"singles": 1}
    lib.old.add(practice(50, 1))
    n, at = 40, np.arange(40)
    moves = np.stack([at * 5 + j for j in range(KIDS)], 1).astype(np.int16)
    moves[::2, 3:] = -1                                                                      # every other one has only three moves
    value = np.concatenate([np.full((n, 1), 0.5), np.where(moves >= 0, moves / 1000, np.nan)], 1).astype(np.float32)
    lib.families.add({"tokens": np.zeros((n, 68), np.uint8), "legal": np.zeros((n, 235), np.uint8), "moves": moves, "value": value})
    assert lib.batch((8, 6, 20), rng) is None                                                # DeepMind's boards are still on their way
    some, lib.families, lib.wait["families"] = lib.families, Shelf(100), 0                   # our own positions could not be read: their rows teach nothing
    lib.singles.add({"tokens": np.full((30, 68), 2, np.uint8), "move": np.arange(30, dtype=np.int16), "value": np.full(30, 0.25, np.float32)})
    b = lib.batch((8, 6, 20), rng)
    assert b["f_tokens"].shape == (6, 68) and (b["f_moves"] == -1).all() and np.isnan(b["f_value"]).all() and b["f_legal"].shape == (6, 235)
    lib.families, lib.singles = some, Stream()
    lib.wait["singles"] = 0                                                                  # they will not come: single moves of our own positions
    b = lib.batch((8, 6, 20), rng)
    assert b["s_tokens"].shape == (20, 68) and (b["s_move"] >= 0).all()
    np.testing.assert_allclose(b["s_value"], b["s_move"] / 1000, atol=1e-6)
    lib.singles.add({"tokens": np.full((30, 68), 2, np.uint8), "move": np.arange(30, dtype=np.int16), "value": np.full(30, 0.25, np.float32)})
    b = lib.batch((8, 6, 20), rng)
    assert {k.split("_")[0] for k in b} == {"p", "f", "s"} and (b["s_value"] == 0.25).all() and (b["p_tokens"][:, 0] == 1).all()
    assert b["p_tokens"].shape == (8, 68) and b["f_moves"].shape == (6, KIDS) and all(f"p_{c}" in b for c in (*ROWS, "flip"))
    b = lib.batch((8, 6, 20), rng, 3)                                                        # three times as many to choose from, with a lot for each; the singles are taken as they come
    assert b["p_tokens"].shape == (24, 68) and b["f_moves"].shape == (18, KIDS) and b["s_tokens"].shape == (20, 68)
    assert b["p_lot"].shape == (24,) and b["f_lot"].shape == (18,) and b["p_lot"].dtype == np.float32 and 0 <= b["p_lot"].min() < b["p_lot"].max() < 1 and "s_lot" not in b
    lib.new.add(practice(9, 3))                                                              # new practice: seven in eight of the practice, each at most twice on average
    assert [int((lib.batch((8, 6, 20), rng)["p_tokens"][:, 0] == 3).sum()) for _ in range(4)] == [7, 7, 0, 0]
