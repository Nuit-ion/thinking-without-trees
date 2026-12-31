"""The recorder of dreams that go on almost everywhere: every number in the record is what a plain, slow walk to that board finds there. The network is made up."""
import sys
from pathlib import Path

import chess
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import record_thoughts as rt  # noqa: E402
from chessr import encoding as enc  # noqa: E402
from chessr.search import terminal_value  # noqa: E402
from chessr.thinking import FIRST, MORE, packed, unpacked  # noqa: E402


def boards(n, seed, plies=(4, 160)):
    rng, out = np.random.default_rng(seed), []
    while len(out) < n:
        b = chess.Board()
        for _ in range(int(rng.integers(*plies))):
            ms = list(b.legal_moves)
            if not ms:
                break
            b.push(ms[rng.integers(len(ms))])
        out.append(b)
    return out


def test_boards_as_numbers_and_ends_of_games():
    bs = boards(1500, 0) + [chess.Board(f) for f in ("rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3", "r3k2r/8/8/8/3pP3/8/8/R3K2R b Kq e3 7 9", "8/8/8/8/8/k7/8/K7 w - - 0 1",
                                                     "7k/5Q2/6K1/8/8/8/8/8 b - - 0 1", "R5k1/5ppp/8/8/8/8/8/6K1 b - - 99 80", "4k3/8/8/8/8/8/4R3/4K3 b - - 100 90")]
    np.testing.assert_array_equal(rt.encoded([rt.facts(b) for b in bs]), np.stack([enc.encode_board(b) for b in bs]))
    ends = [terminal_value(b) for b in bs]
    assert [rt.over(b, list(b.legal_moves)) for b in bs] == ends and {-1.0, 0.0, None} <= set(ends)


def made_up(tokens, ids, whole=False):
    """A network that says something else about every board, and always the same about the same one."""
    w, d, which, best, lp = [], [], [], [], []
    for t, i in zip(tokens, ids):
        rng = np.random.default_rng(np.frombuffer(t.tobytes(), np.uint8).astype(np.int64) + 1)
        g = rng.normal(size=len(i))
        g -= np.log(np.exp(g).sum())
        o = np.argsort(-g)[:3]
        w.append(rng.random())
        d.append(0.02 + 0.2 * rng.random())
        which.append(np.pad(o, (0, 3 - len(o))))
        best.append(np.pad(g[o], (0, 3 - len(o)), constant_values=-np.inf))
        lp.append(np.pad(g, (0, 218 - len(g)), constant_values=-np.inf))
    out = [np.array(x) for x in (w, d, which, best, lp)]
    return out if whole else out[:4]


def test_everything_recorded_is_what_a_plain_walk_finds():
    bs = [b for b in boards(40, 1, (10, 90)) if len(list(b.legal_moves)) > 5][:6]
    n, rng = len(bs), np.random.default_rng(2)
    d = {"tokens": np.stack([enc.encode_board(b) for b in bs]), "group": np.arange(n), "moves": np.stack([rng.permutation(enc.legal_move_indices(b))[:4] for b in bs]), "sf": rng.random((n, 4))}
    d["moves"][2, 3], d["sf"][2, 3] = -1, np.nan
    x, said = rt.block(d, np.arange(n), made_up)
    assert said[0] <= FIRST and said == sorted(said) and said[-1] > FIRST + 8
    seen = 0

    def says(b, ours):
        """win chance for us, doubt, likeliest moves, their log chances"""
        end, ms = terminal_value(b), list(b.legal_moves)
        if end is not None:
            return (1 + end if ours else 1 - end) / 2, 0.0, [], []
        w, e, which, best = (y[0] for y in made_up(enc.encode_board(b)[None], [enc.legal_move_indices(b)]))
        k = min(3, len(ms))
        return (w if ours else 1 - w), e, [ms[j] for j in which[:k]], best[:k]

    def after(b, move):
        c = b.copy()
        c.push(move)
        return c

    def same(place, names, b, p, ours):
        nonlocal seen
        v, e, ms, ps = says(b, ours)
        for name, y in zip(names, (v, e, p)):
            assert x[name][place] == pytest.approx(y, abs=1e-9), (name, place)
        seen += 1
        return list(zip(ms, ps))
    for i, t in enumerate(d["tokens"]):
        root, there = enc.decode_board(t), {}
        lp = dict(zip(enc.legal_move_indices(root).tolist(), made_up(t[None], [enc.legal_move_indices(root)], True)[4][0]))
        for c, m in enumerate(d["moves"][i]):
            if m < 0:
                assert np.isnan(x["v0"][i, c]) and np.isnan(x["v2"][i, c]).all()
                continue
            b0 = after(root, enc.index_to_move(int(m), root.turn))
            assert x["logp"][i, c] == pytest.approx(lp[int(m)])
            for r, (m1, p1) in enumerate(same((i, c), ("v0", "d0"), b0, 0, False)):
                b1 = after(b0, m1)
                for k, (m2, p2) in enumerate(same((i, c, r), ("v1", "d1", "p1"), b1, p1, True)):
                    there[MORE * c + 3 * r + k] = b2 = after(b1, m2)
                    same((i, c, r, k), ("v2", "d2", "p2"), b2, p2, False)
        starts = x["at"][i][x["at"][i] >= 0]
        assert len(set(starts.tolist())) == len(starts) and {b for b, y in there.items() if terminal_value(y) is None} <= set(starts.tolist())
        for k, start in enumerate(starts.tolist()):
            for r, (m1, p1) in enumerate(zip(*says(there[start], False)[2:])):
                b1 = after(there[start], m1)
                for j, (m2, p2) in enumerate(same((i, k, r), ("w1", "e1", "q1"), b1, p1, True)):
                    there[FIRST + MORE * k + 3 * r + j] = b2 = after(b1, m2)
                    same((i, k, r, j), ("w2", "e2", "q2"), b2, p2, False)
    assert seen == sum(np.isfinite(x[k]).sum() for k in ("v0", "v1", "v2", "w1", "w2")) > 400 * n
    y = unpacked(packed(x | {"root_v": np.zeros(n), "root_d": np.zeros(n)}))
    for k in ("v0", "d2", "w2", "e1", "p2", "at", "sf"):
        np.testing.assert_allclose(y[k], x[k], atol=1e-5 if k != "p2" else 1e-2)
    assert ((y["e2"] > 0) == (x["e2"] > 0)).all()
