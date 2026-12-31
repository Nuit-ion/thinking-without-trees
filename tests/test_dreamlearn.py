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


@needs_model
def test_a_fair_dream_takes_the_worst_reply_after_our_best_answer():
    import jax
    bs = boards()
    t, l = (np.stack(x) for x in zip(*(row(b) for b in bs)))
    n, twice, res = len(bs), np.zeros((len(bs), 8, 2), np.uint32), {}
    for R, A in ((2, 1), (3, 3)):
        m = DreamLearner(BASE, RUN, replies=R, answers=A)
        res[R] = jax.device_get(jax.jit(m.tree)(m.tv, m.fz, t, l, twice))
        assert not res[R]["line"][..., 2].any()                       # one judge: nobody to disagree with

    def levels(x, R, A, *k):                                          # after our move, after the reply, after our answer
        return [[v[:, 1:5], v[:, 5:5 + 4 * R].reshape(n, 4, R), v[:, 5 + 4 * R:].reshape(n, 4, R, A)] for v in (x[i] for i in k)]
    now, there0 = levels(res[2], 2, 1, "value", "there")
    value, there, over, gap = levels({**res[3], "gap": res[3]["line"][..., 1]}, 3, 3, "value", "there", "over", "gap")
    np.testing.assert_allclose(np.where(there0[1], now[1] - value[1][:, :, :2], 0), 0, atol=1e-4)                # today's dream is in it
    np.testing.assert_allclose(np.where(there0[2], now[2] - value[2][:, :, :2, :1], 0), 0, atol=1e-4)
    reply = np.where(over[1], value[1], np.where(there[2], value[2], -np.inf).max(-1))
    q = np.where(over[0], value[0], np.where(there[1], reply, np.inf).min(-1))
    ok = res[3]["ok"]
    np.testing.assert_allclose(res[3]["q"][ok], q[ok], atol=1e-5)
    np.testing.assert_allclose(gap[1][there[1]], (reply - q[:, :, None])[there[1]], atol=1e-5)
    np.testing.assert_allclose(gap[2][there[2]], (value[2] - reply[..., None])[there[2]], atol=1e-5)
    assert np.isfinite(res[3]["line"]).all() and res[3]["line"][..., 0].max() <= 0


def test_a_planner_keeps_what_it_knows_when_its_dream_gets_wider():
    from chessr.planner import Plan, widen
    old, new, rng = Plan(0), Plan(0, replies=3, answers=3), np.random.default_rng(0)
    old.build()
    new.build()
    w = [rng.normal(size=v.shape).astype(np.float32) for v in old.trainable_variables]
    for v, x in zip(old.trainable_variables, w):
        v.assign(x)
    for v, x in zip(new.trainable_variables, widen(w, old, new)):
        v.assign(x)
    a, b = (np.asarray(p.e_where[2]) for p in (old, new))
    np.testing.assert_array_equal(b, a[[0, 1, 1, 2]])                                                       # the third reply as the second
    assert not np.asarray(new.e_where[3]).any() and not np.asarray(new.more.kernel).any()
    feat = rng.normal(size=(2, 3, 68, 256)).astype(np.float32)
    np.testing.assert_allclose(old.read(feat), new.read(feat), rtol=1e-5)
    h = rng.normal(size=(2, 9, 256)).astype(np.float32)
    for p, q in zip(old.blocks, new.blocks):
        np.testing.assert_allclose(p(h), q(h), rtol=1e-5)
    B = new.where.shape[1]
    assert B == 1 + 4 + 12 + 36
    x = {"seen": rng.normal(size=(2, B, 4, 256)).astype(np.float32), "value": rng.random((2, B)).astype(np.float32), "there": np.ones((2, B), bool),
         "over": np.zeros((2, B), bool), "logp": -np.ones((2, 4), np.float32), "q": rng.random((2, 4)).astype(np.float32), "ok": np.ones((2, 4), bool),
         "line": rng.normal(size=(2, B, 3)).astype(np.float32)}
    np.testing.assert_allclose(new(x)[0], new({**x, "line": 0 * x["line"]})[0])                             # new facts count for nothing yet


def test_a_closer_look_starts_without_corrections(tmp_path):
    """Step 6b: the untrained rules network changes nothing, and a dream with it reads its file."""
    import jax
    from chessr.imagine import build_rules
    for by_pawn in (False, True):
        net = build_rules(256, 1, by_pawn=by_pawn)
        np.savez(tmp_path / f"rules{by_pawn:d}.npz", blocks=1, **({"by_pawn": 1} if by_pawn else {}), **{f"a{i}": np.asarray(v.value) for i, v in enumerate(net.variables)})
    b = chess.Board("r1b1k1nr/ppppqppp/8/2b1N3/3n4/2N3P1/PPP1PP1P/R1BQKB1R w KQkq - 0 1")
    (t, l), twice = (x[None] for x in row(b)), np.zeros((1, 8, 2), np.uint32)
    res = []
    for rules in (None, str(tmp_path / "rules0.npz"), str(tmp_path / "rules1.npz")):
        m = DreamLearner(BASE, RUN, replies=2, answers=2, rules=rules)
        assert ("rules" in m.fz) == (rules is not None)
        res.append(jax.device_get(jax.jit(m.tree)(m.tv, m.fz, t, l, twice)))
    for k in res[0]:
        for r in res[1:]:
            assert np.allclose(np.asarray(res[0][k], np.float64), np.asarray(r[k], np.float64), atol=1e-4), k


@needs_model
def test_the_second_judge_may_name_the_moves(tmp_path):
    """Step 7: with `lead` the dream is the one a network with the second judge's weights would have, but the planner's eyes stay the
    first judge's. The same compiled dream serves both sides of a match."""
    import jax
    t, l = (np.stack(x) for x in zip(*(row(b) for b in boards(1))))
    twice, old, rng = np.zeros((len(t), 8, 2), np.uint32), DreamLearner(BASE, RUN, replies=2, answers=2), np.random.default_rng(3)
    other = [np.asarray(x) * (1 + 0.03 * rng.normal(size=x.shape)).astype(np.float32) for x in old.tv]            # another network
    np.savez(tmp_path / "other.npz", **{f"a{i}": x for i, x in enumerate(other)})
    was = jax.device_get(jax.jit(old.tree)(old.tv, old.fz, t, l, twice))
    alone = jax.device_get(jax.jit(old.tree)(other, old.fz, t, l, twice))
    m = DreamLearner(BASE, RUN, replies=2, answers=2, valuer="copy", lead=False)
    dream = jax.jit(m.tree)
    same, led, judged = (jax.device_get(dream(m.tv, fz, t, l, twice)) for fz in (m.fz, m.other(tmp_path / "other.npz", True), m.other(tmp_path / "other.npz", False)))
    assert dream._cache_size() == 1

    def close(a, b, *keys):
        for k in keys:
            np.testing.assert_allclose(np.asarray(a[k], np.float64), np.asarray(b[k], np.float64), atol=2e-3, err_msg=k)
    close(same, was, *was)                                               # a second judge that is a copy of the first changes nothing
    close(led, alone, "move", "logp", "q", "value", "there", "over", "ok", "after", "replies", "best")
    assert not np.allclose(led["value"], was["value"], atol=2e-3) and not np.allclose(led["logp"], was["logp"], atol=2e-3)
    np.testing.assert_allclose(led["feat"][:, 0], was["feat"][:, 0], atol=2e-3)          # the board on the table, seen with the old eyes
    assert not np.allclose(led["feat"][:, 0], alone["feat"][:, 0], atol=2e-2)
    close(judged, was, "move", "logp", "after", "replies", "best")                       # judge only: it follows the old one's moves
    np.testing.assert_allclose(judged["value"][:, 0], alone["value"][:, 0], atol=2e-3)


def test_a_correction_for_a_promotion_moves_that_promotion_only():
    from chessr.imagine import build_rules
    net, z = build_rules(256, 1), np.random.default_rng(0).normal(size=(2, 68, 256)).astype(np.float32)
    l = net.get_layer("promote_d")
    for m in ("c7c8q", "c7d8n", "h7g8r", "a7a8b"):
        x = chess.Move.from_uci(m)
        bias = np.zeros(12, np.float32)
        bias[4 * (chess.square_file(x.to_square) - chess.square_file(x.from_square) + 1) + enc.PROMO_PIECES.index(x.promotion)] = 7
        l.set_weights([np.zeros((256, 12), np.float32), bias])
        got = np.flatnonzero(np.abs(np.asarray(net(z)["legal"])[0]) > 1)
        moves = [enc.index_to_move(int(i), chess.WHITE) for i in got]
        assert x in moves and all(y.promotion == x.promotion and y.to_square - y.from_square == x.to_square - x.from_square for y in moves)


def test_a_chorus_is_the_average_of_its_judges():
    import keras
    from chessr.dreamlearn import chorus

    def judge():
        z, legal = keras.Input((68, 8)), keras.Input((enc.N_MOVES,))
        x = keras.layers.Dense(8)(z)
        h = keras.layers.GlobalAveragePooling1D()(x)
        j = keras.Model([z, legal], {"feat": x, "value": keras.layers.Dense(64)(h), "policy": keras.layers.Dense(enc.N_MOVES)(h)}, name="judge")
        j.trainable = False
        return j
    a, b = judge(), judge()
    x = [np.random.default_rng(0).normal(size=(5, 68, 8)).astype(np.float32), np.ones((5, enc.N_MOVES), np.float32)]
    ra, rb = ({k: np.asarray(v) for k, v in j(x).items()} for j in (a, b))
    c = chorus([a, b])
    rc = {k: np.asarray(v) for k, v in c.stateless_call([], [v.value for v in c.non_trainable_variables], x)[0].items()}

    def chance(r):
        e = np.exp(r["value"] - r["value"].max(-1, keepdims=True))
        return e / e.sum(-1, keepdims=True)
    np.testing.assert_allclose(chance(rc), (chance(ra) + chance(rb)) / 2, atol=1e-5)
    np.testing.assert_allclose(rc["policy"], (ra["policy"] + rb["policy"]) / 2, atol=1e-5)
    np.testing.assert_allclose(rc["feat"], ra["feat"], atol=1e-6)
    assert len(c.variables) == len(a.variables) + len(b.variables) and not np.allclose(ra["value"], rb["value"])


def test_a_big_dream_contains_every_smaller_one():
    import sys
    sys.path.insert(0, str(paths.ROOT / "scripts"))
    from test_shapes import boards as size, inside
    rng, big, n = np.random.default_rng(5), (5, 4, 3), 40
    L, R, A = big
    cut = [1, 1 + L, 1 + L + L * R, size(big)]
    x = {"value": rng.random((n, cut[3])), "there": np.ones((n, cut[3]), bool), "over": rng.random((n, cut[3])) < 0.1}
    level = [np.arange(cut[0], cut[1]), np.arange(cut[1], cut[2]).reshape(L, R), np.arange(cut[2], cut[3]).reshape(L, R, A)]
    n_replies, n_answers = rng.integers(1, R + 1, (n, L)), rng.integers(1, A + 1, (n, L, R))
    for i in range(n):
        for l in range(L):
            for r in range(R):
                x["there"][i, level[1][l, r]] = alive = r < n_replies[i, l] and not x["over"][i, level[0][l]]
                for a in range(A):
                    x["there"][i, level[2][l, r, a]] = alive and a < n_answers[i, l, r] and not x["over"][i, level[1][l, r]]
    for small in (big, (4, 3, 3), (3, 4, 1), (5, 1, 2)):
        got = inside(x, big, small)
        assert got.shape == (n, small[0])
        for i in range(n):
            v, there, over = x["value"][i], x["there"][i], x["over"][i]
            for l in range(small[0]):
                if over[level[0][l]]:
                    want = v[level[0][l]]
                else:
                    want = min(v[j] if over[j] else max(v[k] for k in level[2][l, r, :small[2]] if there[k])
                               for r, j in enumerate(level[1][l, :small[1]]) if there[j])
                assert got[i, l] == want


@needs_model
@pytest.mark.parametrize("afresh", ["", "on", "all"])
def test_thinking_on_in_pictures_is_a_plain_walk_through_them(afresh):
    """Step 10. Without a thought it is the same dream. With thoughts, a candidate is worth exactly what the recorder finds with the same rule if it walks to every board alone, picture by picture from the
    root. On real boards it finds about the same: the judge reads a picture some 0.014 differently from the real board (step 6), and a thinking dream is no further off than that. If every picture is looked
    at again (afresh="all"), there is no such difference, but for a wrong list of moves here and there."""
    import argparse
    import sys
    from pathlib import Path

    import jax
    import jax.numpy as jnp
    from chessr.thinking import Rule, loops
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
    import record_thoughts as rt
    school, rules = paths.RUNS / "school/school.npz", paths.RUNS / "fair_rules/rules.npz"
    if not school.exists() or not (paths.EVAL / "longer/positions.json").exists():
        pytest.skip("needs step 8's network and step 3d's positions")
    from test_fair import load
    _, _, _, t, l, _ = load(paths.EVAL / "longer", 16 if afresh else 24)
    bs = [enc.decode_board(x) for x in t]                             # without the history of the game
    rule, twice, got = Rule(own=0.3, soft=0.03, prior=0.5, look="doubt", each=2), np.zeros((len(bs), 8, 2), np.uint32), {}
    for name, think in (("plain", None), ("none", (Rule(), 0)), ("some", (rule, 3))):
        m = DreamLearner(BASE, RUN, valuer=school, lead=True, rules=rules, replies=3, answers=3, think=think, afresh=afresh)
        x = jax.device_get(jax.jit(m.tree)(m.tv, m.fz, t, l, twice))
        got[name] = {k: v for k, v in x.items() if k != "feat"}
    ok, logp = got["plain"]["ok"], np.where(got["plain"]["ok"], got["plain"]["logp"], -np.inf)
    for k in ("q", "value", "line"):
        np.testing.assert_allclose(got["none"][k], got["plain"][k], atol=1e-4, err_msg=k)
    for k in ("move", "there", "over", "logp"):
        np.testing.assert_allclose(got["some"][k], got["plain"][k], atol=1e-4, err_msg=k)

    @jax.jit
    def follow(fz, tokens, path):
        """The last picture of each path (-1: no more moves): win chance of the side to move, doubt, three likeliest moves, how many there are."""
        z, there = m.net(fz, "encode", tokens.astype(jnp.int32)), jnp.concatenate([path, jnp.full((len(path), 1), -1)], 1) >= 0
        for k, mv in enumerate(path.T):
            z = jnp.where(there[:, k, None, None], m.net(fz, "step", [z, jnp.maximum(mv, 0)]), z)
            if afresh:                                                # "on": all but the last one, which only the judge sees
                s = m.net(fz, "read", z)
                board = jnp.concatenate([s["board"].argmax(-1)] + [s[x].argmax(-1)[:, None] for x in ("castling", "ep", "clock", "side")], 1)
                z = jnp.where(there[:, k + (afresh == "on"), None, None], m.net(fz, "encode", board.astype(jnp.int32)), z)
        s, r, check = m.net(fz, "read", z), m.net(fz, "rules", z), m.net(fz, "check", z)[:, 0]
        may = s["legal"] + r["legal"] > 0
        said = m.net(fz, "valuer", [z, may.astype(jnp.float32)])
        p, w = jax.nn.softmax(said["value"], -1), m.wp(said["value"])
        off = jnp.sqrt((p * ((jnp.arange(p.shape[-1]) + 0.5) / p.shape[-1] - w[:, None]) ** 2).sum(-1))
        lp, first = jax.lax.top_k(jax.nn.log_softmax(jnp.where(may, said["policy"], -jnp.inf), -1), 3)
        over = ~may.any(-1)
        return jnp.where(over, jnp.where(check + r["check"] > 0, 0.0, 0.5), w), jnp.where(over, 0.0, jnp.maximum(off, 1e-3)), first, lp, may.sum(-1)

    def walk(_, todo, ours, __):
        """As rt.see, for pictures; a move is its number in the vocabulary."""
        out, size = [], 64
        for k in range(0, len(todo), size):
            some = todo[k:k + size]
            path = np.full((size, 9), -1, np.int32)
            for row, (_, p) in zip(path, some):
                row[:len(p)] = p
            out.append([x[:len(some)] for x in jax.device_get(follow(m.fz, t[[i for i, _ in some] + [0] * (size - len(some))], path))])
        v, d, first, lp, count = (np.concatenate(x) for x in zip(*out))
        return v if ours else 1 - v, d, [(a[:n].tolist(), b[:n].tolist()) for a, b, n in zip(first, lp, count)]
    see, off = rt.see, {}
    look = rt.looker(argparse.Namespace(base=BASE, imagination=RUN, precision="float32", judge=str(school), batch=64))
    for where, tops in (("pictures", [[int(k) for k in ks[o]] for ks, o in zip(got["plain"]["move"], ok)]),
                        ("real boards", [[enc.index_to_move(int(k), b.turn) for k in ks[o]] for b, ks, o in zip(bs, got["plain"]["move"], ok)])):
        rt.see = walk if where == "pictures" else see
        try:
            r = rt.Recorder(bs, tops, logp, look)
            for rounds, name in ((0, "none"), (3, "some")):
                *_, (s, cost) = loops(r.rec, Rule() if name == "none" else rule, rounds)
                x = off[where, name] = np.abs(s.worth - got[name]["q"])[ok]
                print(f"{where}, {name}: off by {x.mean():.5f} on average, {np.median(x):.5f} in the middle, at most", np.round(np.sort(x)[::-1][:6], 4), "boards", cost.mean().round(1), flush=True)
        finally:
            rt.see = see
    for name in ("none", "some"):
        assert np.quantile(off["pictures", name], 0.9) < 2e-3 and off["pictures", name].mean() < 2e-3, name
        assert off["real boards", name].mean() < (0.003 if afresh == "all" else 0.03), name
    assert np.abs(got["some"]["q"] - got["none"]["q"])[ok].mean() > 0.01 and cost.mean() > 80