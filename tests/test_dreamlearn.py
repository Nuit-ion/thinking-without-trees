"""Dreaming in one compiled call must decide as chessr/dreamer.py does, and lessons must point at the right boards."""
import chess
import numpy as np
import pytest

from chessr import encoding as enc, paths
from chessr.arena import MAX_LEGAL
from chessr.dreamlearn import BACK, DreamLearner, DreamRecorder, Memory, board_hash

BASE, RUN = paths.RUNS / "rl_long/last.keras", paths.RUNS / "imagine_gpu/winner"
needs_model = pytest.mark.skipif(not (RUN / "check.weights.h5").exists(), reason="needs the trained imagination")


def row(b, rep=False):
    ids = enc.legal_move_indices(b)
    return enc.encode_board(b, rep), np.r_[ids, np.full(MAX_LEGAL - len(ids), -1)].astype(np.int16)


def boards(n=12):
    rng, out = np.random.default_rng(11), []
    while len(out) < n:
        b = chess.Board()
        for _ in range(int(rng.integers(4, 90))):
            if not b.is_game_over():
                b.push(rng.choice(list(b.legal_moves)))
        if not b.is_game_over():
            out.append(b)
    out += [chess.Board("6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1"), chess.Board("7k/8/5K2/8/8/8/8/6R1 b - - 0 1"),
            chess.Board("k7/8/8/1Q6/8/8/8/K7 w - - 0 1")]             # mate in one; a single legal move; stalemate near
    b = chess.Board()
    for u in "g1f3 g8f6 f3g1 f6g8 g1f3 g8f6 f3g1".split():
        b.push_uci(u)
    return out + [b]                                                 # f6g8 would repeat the start a third time


@needs_model
def test_one_compiled_dream_is_the_same_dream():
    from chessr.dreamer import Dreamer, dream
    from chessr.lookahead import choose
    bs = boards()
    t, l = (np.stack(x) for x in zip(*(row(b, b.is_repetition(2)) for b in bs)))
    twice = np.zeros((len(bs), 8, 2), np.uint32)
    for i, b in enumerate(bs):                                        # the memory, from the game's own boards
        m, c = Memory(), b.copy()
        hist = []
        while True:
            hist.append(enc.encode_board(c))
            if not c.move_stack or c.halfmove_clock == 0:
                break
            c.pop()
        for x in hist[::-1]:
            twice[i] = m.look(np.array([5]), x[None])[0]
    old = Dreamer(BASE, RUN)
    for lines, replies, plies, trust in ((4, 2, 3, 0.02), (3, 1, 2, 0.03)):
        new = DreamLearner(BASE, RUN, lines=lines, replies=replies, plies=plies, trust=trust)
        move, pi, value, first, after, q, slot = new.act(t, l, twice, greedy=True)
        d = dream(old, bs, lines, replies, plies)
        np.testing.assert_array_equal(move, choose(d, lines, replies, plies, trust))
        worst = np.where(np.isnan(d["value"][..., plies - 1]), np.inf, d["value"][..., plies - 1]).min(-1)
        there = d["moves"] >= 0
        np.testing.assert_array_equal(np.take_along_axis(l, slot, 1)[there], d["moves"][there])
        np.testing.assert_allclose(q[there], worst[there], atol=2e-3)
        np.testing.assert_allclose(pi.sum(-1), 1, atol=2e-2)
        for i, b in enumerate(bs):                                    # the hash of the board after the move is right
            c = b.copy()
            c.push(enc.index_to_move(int(move[i]), b.turn))
            e = enc.encode_board(c)
            np.testing.assert_array_equal(after[i], board_hash(np.r_[e[:66], e[67] & 1][None])[0])


def test_memory_counts_boards_with_and_without_the_model_on_both_sides():
    for both in (True, False):                                        # self-play; or the model is White
        m, b, seen = Memory(), chess.Board(), []
        for u in "g1f3 g8f6 f3g1 f6g8 g1f3 g8f6 f3g1 f6g8".split() + [None]:
            if both or b.turn:
                tw = m.look(np.array([3]), enc.encode_board(b)[None])
                seen.append((tw[0] != 0).any(-1).sum())
                if u and not both:
                    c = b.copy()
                    c.push_uci(u)
                    e = enc.encode_board(c)
                    m.moved(np.array([3]), board_hash(np.r_[e[:66], e[67] & 1][None]))
            if u:
                b.push_uci(u)
        assert seen == ([0, 0, 0, 0, 1, 2, 3, 4, 4] if both else [0, 0, 1, 3, 4])


def test_lessons_come_with_the_moves_that_led_to_them():
    rec, rng = DreamRecorder(), np.random.default_rng(0)
    games = {7: chess.Board(), 8: chess.Board()}                      # 7 self-play, 8 with the model as Black
    truth = []
    for ply in range(8):
        use = [u for u, b in games.items() if u == 7 or b.turn == chess.BLACK]
        t, l = (np.stack(x) for x in zip(*(row(games[u]) for u in use)))
        mv = np.array([rng.choice(enc.legal_move_indices(games[u])) for u in use], np.int16)
        rec.on_batch(np.array(use), t, l, mv, np.ones((len(use), MAX_LEGAL), np.float16), np.full(len(use), .5, np.float32), np.full(len(use), .5))
        for u in games:
            m = int(mv[use.index(u)]) if u in use else int(enc.legal_move_indices(games[u])[0])
            if u == 7:
                truth.append(games[u].copy())
            games[u].push(enc.index_to_move(m, games[u].turn))
    rec.on_game({"uid": 7, "nodes": 0, "white": True, "score": 1.0})
    rec.on_game({"uid": 8, "nodes": 100, "white": False, "score": 1.0})
    s = rec.samples(1.0)
    assert s["chain"].tolist() == [0, 1, 2, 3, 3, 3, 3, 3] + [0] * 4
    np.testing.assert_allclose(s["ret"], [1, 0] * 4 + [1] * 4, atol=1e-6)
    for i in range(BACK, 8):                                          # playing the moves in between leads to the board
        b = truth[i - BACK].copy()
        for j in range(i - BACK, i):
            b.push(enc.index_to_move(int(s["action"][j]), b.turn))
        np.testing.assert_array_equal(enc.encode_board(b), s["tokens"][i])


@needs_model
def test_learning_moves_the_judge_and_only_the_judge(tmp_path):
    bs = boards(13)[:16]
    t, l = (np.stack(x) for x in zip(*(row(b) for b in bs)))
    m = DreamLearner(BASE, RUN, lr=1e-4, warmup=1, lines=3, replies=1, plies=2)
    move, pi, value, first, *_ = m.act(t, l)
    s = {"tokens": t, "legal": l, "pi": pi, "ret": value, "action": move, "chain": np.zeros(len(t), int)}
    a = m.update(s, 16, 3, np.random.default_rng(0))
    b = m.update(s, 16, 25, np.random.default_rng(0))
    c = m.update(s, 16, 3, np.random.default_rng(0))
    assert c["kl_real"] < 0.5 * a["kl_real"] and b["skipped"] == 0
    m.save(tmp_path / "x.keras")
    from chessr.inference import ModelPlayer
    old, new = ModelPlayer(BASE, k=1), ModelPlayer(tmp_path / "x.keras", k=1)
    changed = {v.path.split("/")[0] + "/" + v.path.split("/")[1] for v, w in zip(old.model.variables, new.model.variables)
               if not np.array_equal(v.numpy(), w.numpy())}
    assert changed and not any(x.startswith(("embed", "prelude_0", "prelude_1")) for x in changed), changed


@needs_model
def test_the_planner_starts_out_as_the_rule():
    import jax
    import jax.numpy as jnp
    from chessr.planner import Plan
    bs = boards()
    t, l = (np.stack(x) for x in zip(*(row(b) for b in bs)))
    m, twice = DreamLearner(BASE, RUN), np.zeros((len(bs), 8, 2), np.uint32)
    move, _, _, _, after, q, _ = m.act(t, l, twice, greedy=True)
    x = jax.jit(m.tree)(m.tv, m.fz, jnp.asarray(t), jnp.asarray(l), jnp.asarray(twice))
    ok = np.asarray(x["ok"])
    np.testing.assert_allclose(np.asarray(x["q"])[ok], q[ok], atol=2e-3)
    for notes in (0, 8):
        p = Plan(notes)
        p.build()
        score, n1 = p(x)
        pick = np.asarray(score).argmax(1)
        np.testing.assert_array_equal(np.asarray(x["move"])[np.arange(len(bs)), pick], move)
        if notes:
            assert n1.shape == (len(bs), 8, 256)
            assert not np.allclose(p(x, n1)[1], n1)                  # what is handed back is read and rewritten
