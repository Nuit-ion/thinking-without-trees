"""One long run of thinking, read at many prices (scripts/think_longer.py). With a made-up network, and Stockfish's values for the made-up record of tests/test_check_mistakes.py."""
import json
import sys
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts"), str(ROOT / "tests")]
import record_wider as rw  # noqa: E402
import think_longer as tl  # noqa: E402
from chessr import paths, wider  # noqa: E402
from test_check_mistakes import RULE, record  # noqa: E402, F401
from test_record_wider import made_up  # noqa: E402
from try_wider import labelled  # noqa: E402

pytestmark = pytest.mark.skipif(not Path(paths.stockfish_path()).exists(), reason="no Stockfish here")


def run(monkeypatch, folder, *more):
    monkeypatch.setattr(rw, "looker", lambda a: made_up)
    monkeypatch.setattr(paths, "RUNS", folder)
    monkeypatch.setattr(sys, "argv", ["think_longer.py", *map(str, more)])
    tl.main()


def test_a_glance_at_six_replies(record, monkeypatch):                                             # noqa: F811
    """The thought goes on with the three that look best for the opponent after a glance; a plain walk to every board says the same. And what was written down, thought through again, is the same once more."""
    from chessr import encoding as enc
    from test_record_wider import after, says
    (folder, d), rule = record, replace(RULE, glance=0.05)
    tried = np.flatnonzero(d["group"] % 5 < 3)[:8]
    r, about = tl.recorder(d["tokens"][tried], made_up, 8, wider.DREAM + 4 * 12, glance=rule.glance)
    *_, (s, boards, m) = wider.loops(r.rec, rule, 12)
    others = second = 0
    for i, t in enumerate(d["tokens"][tried]):
        root = enc.decode_board(t)
        there = {c: after(root, enc.index_to_move(int(x), root.turn)) for c, x in enumerate(about["moves"][i]) if x >= 0}
        looked, started, order = 1 + len(there), 0, {}
        for k in np.flatnonzero(r.x["at"][i] >= 0):
            b, way = int(r.x["at"][i, k]), int(r.x["way"][i, k])
            if way == 0:
                _, _, moves, p = says(there[b], False)
                v = np.array([says(after(there[b], x), True)[0] for x in moves])
                o = np.argsort(v - 0.05 * p[:len(v)], kind="stable")
                order[b] = [moves[j] for j in o]
                kept = r.x["p0"][i, b] if b < 8 else r.x["p2"][i, (b - 8) // 9, (b - 8) % 9 // 3, (b - 8) % 3]
                np.testing.assert_allclose(kept[:len(o)], p[o], atol=1e-9)
                np.testing.assert_allclose(r.x["o1"][i, k], np.r_[v[o[3:]], np.full(3 - len(o[3:]), np.nan)], atol=1e-9)       # what it thinks of the three put aside
                others, started, looked = others + (sorted(o[:3]) != list(range(min(3, len(o))))), started + 1, looked + len(o[3:])
            second += way > 0
            replies = order[b][3 * (way == 1):][:3]
            for q, x in enumerate(replies):
                v, e, answers, chances = says(after(there[b], x), True)
                assert r.x["w1"][i, k, q] == pytest.approx(v, abs=1e-9) and r.x["e1"][i, k, q] == pytest.approx(e, abs=1e-9)
                np.testing.assert_allclose(r.x["q1"][i, k, q], chances, atol=1e-9)
                answers = answers[3 * (way == 2):][:3]
                for a, y in enumerate(answers):
                    there[8 + 9 * k + 3 * q + a] = after(after(there[b], x), y)
                    assert r.x["w2"][i, k, q, a] == pytest.approx(says(there[8 + 9 * k + 3 * q + a], False)[0], abs=1e-9)
                looked += 1 + len(answers)
            assert np.isfinite(r.x["w1"][i, k]).sum() == len(replies)
        assert looked == boards[i]
    assert others > 20 and second > 5                                                                  # other moves than the three likeliest, and second looks at the rest
    *_, (s2, boards2, m2) = wider.loops(wider.Record(wider.unpacked(wider.packed(r.x | about))), rule, 12)
    assert np.array_equal(boards, boards2) and np.allclose(s.last[:, :8], s2.last[:, :8], atol=3e-3, equal_nan=True)
    first = r.x["way"] == 0
    assert (np.isfinite(r.x["o1"]) == np.isfinite(r.x["od"])).all() and np.isfinite(r.x["o1"][first]).any() and not np.isfinite(r.x["o1"][~first]).any()
    (folder / "glance.json").write_text(json.dumps({"rule": asdict(rule), "rounds": 12}))
    run(monkeypatch, folder, "think", "--record", folder / "eight", "--judge", "made up", "--think", folder / "glance.json", "--rounds", 12, "--price", 0.3, "--run", "glanced")
    with np.load(next((folder / "glanced").glob("long_*.npz"))) as z:
        x, asked, last, many = wider.unpacked(dict(z)), float(z["asked"]), z["worth"][-1], z["boards"][-1]
    assert x["o1"].shape == x["w1"].shape and np.isfinite(x["o1"]).sum() == np.isfinite(x["od"]).sum() > 100
    *_, (s, boards, m) = wider.loops(wider.Record(x), replace(rule, enough=0.3 * asked), 12)
    assert np.array_equal(boards, many) and np.allclose(wider.choice(m, s, x["logp"], rule), last, atol=3e-3)


def test_from_end_to_end(record, monkeypatch, capsys):                                             # noqa: F811
    folder, d = record
    for share in ("0/2", "1/2"):
        run(monkeypatch, folder, "think", "--record", folder / "eight", "--judge", "made up", "--think", folder / "rule.json", "--share", share, "--block", 5, "--rounds", 14, "--price", 0.1)
    capsys.readouterr()
    run(monkeypatch, folder, "read", "--record", folder / "eight", "--labels", folder / "labels")
    said, x = capsys.readouterr().out, tl.taken(folder / "longer")
    tried = np.flatnonzero(d["group"] % 5 < 3)
    assert sorted(x["index"]) == list(tried) and said.count("price") == 2 * len(tl.PRICES) and f"{len(tried)} positions" in said
    lines = [float(s.split("gives away ")[1].split(";")[0]) for s in said.splitlines()[1:]]
    assert min(lines) >= 0 and len(set(lines)) > 1
    # with the price it thought at, it has done what the rule does by itself; with a higher one it stops earlier, never later
    order = np.argsort(x["index"])
    r, about = tl.recorder(d["tokens"][tried], made_up, 8, wider.DREAM + 4 * 14)
    worth, boards, left = tl.think_on(r, replace(RULE, enough=RULE.enough * 0.1), 14)
    assert (about["moves"] == x["moves"][order]).all()
    n, stop = np.arange(len(tried)), tl.stopped(x, 0.1)[order]
    assert np.array_equal(x["boards"][:, order][stop, n], boards[-1]) and np.allclose(x["worth"][:, order][stop, n], worth[-1], atol=1e-6)
    assert all((tl.stopped(x, p) >= tl.stopped(x, 2 * p)).all() for p in (0.1, 0.3, 1))
    # all that was pictured can be settled again, by this rule or another
    f = sorted((folder / "longer").glob("long_*.npz"))[0]
    with np.load(f) as z:
        y, last = wider.unpacked(dict(z)), z["worth"][-1]
    *_, (s, b, m) = wider.loops(wider.Record(y), replace(RULE, enough=RULE.enough * 0.1), 14)
    assert np.allclose(wider.choice(m, s, y["logp"], RULE), last, atol=2e-3)
    # also as it stood when the run would have stopped, for every price; and by other numbers it is worth something else
    other, many = replace(RULE, own=0.4, soft=0.05), 0
    for f in sorted((folder / "longer").glob("long_*.npz")):
        with np.load(f) as z:
            x = dict(z)
        W = tl.weighed(f, [RULE, other], tl.PRICES, RULE.each)
        for j, p in enumerate(tl.PRICES):
            stop = tl.stopped(x, p)
            assert np.allclose(W[j, 0], x["worth"][stop, np.arange(len(stop))], atol=3e-3)
            many += len(set(stop)) > 1
        assert not np.allclose(W[:, 1], W[:, 0], atol=3e-3)
    assert many > 3
    (folder / "other.json").write_text(json.dumps({"rule": asdict(other), "rounds": 14}))
    run(monkeypatch, folder, "read", "--labels", folder / "labels", "--weigh", f"{folder / 'rule.json'},{folder / 'other.json'}")
    told = [[x.split(";")[0] for x in t.splitlines()[1:]] for t in capsys.readouterr().out.split("weighed ")[1:]]
    assert len(told) == 3 and [len(t) for t in told] == [len(tl.PRICES)] * 3 and told[0] != told[2] and sum(a == b for a, b in zip(told[0], told[1])) >= len(tl.PRICES) - 2
    # replayed: what somebody has thought who only takes the thoughts that are worth their price, in every round
    ways, files = [(replace(RULE, enough=RULE.enough * p), 14) for p in (1, 0.25, 0.1)], sorted((folder / "longer").glob("long_*.npz"))
    got = [tl.replayed((f, folder / "labels", ways, [other])) for f in files]
    assert sum(g[3] for g in got)[2] == 0                                                            # at the run's own price nothing is missing in its record
    index, moves = (np.concatenate([np.load(f)[k] for f in files]) for k in ("index", "moves"))
    order, all_of_it = np.argsort(index), tl.taken(folder / "longer")
    for j, (rule, rounds) in enumerate(ways):
        r, _ = tl.recorder(d["tokens"][tried], made_up, 8, wider.DREAM + 4 * 14)
        *_, (s, b, m) = wider.loops(r.rec, rule, rounds)
        lost, boards = (np.concatenate([g[k][j] for g in got], -1)[..., order] for k in (1, 2))
        i, sf = labelled({"index": index[order], "moves": moves[order]}, np.arange(len(index)), folder / "labels")
        same, sf = boards == b, np.where(sf == 65535, np.nan, sf / 65534.0)
        assert (index[order] == tried).all() and len(i) == len(tried) and (same.all() if j == 2 else same.mean() > 0.4)          # as many boards as live
        for k, w in enumerate((rule, other)):
            y = np.where(np.isnan(sf), -np.inf, wider.choice(m, wider.settle(m, w), r.x["logp"], w))
            assert (np.abs(lost[k] - 100 * (np.nanmax(sf, 1) - sf[np.arange(len(sf)), y.argmax(1)])) > 1e-6)[same].sum() <= 1    # and the same choice
        if not j:                                                                                    # fewer than the run had looked at by then
            assert boards.mean() < all_of_it["boards"][tl.stopped(all_of_it, 1), np.arange(len(tried))].mean()
    run(monkeypatch, folder, "read", "--labels", folder / "labels", "--weigh", folder / "other.json", "--replay", folder / "rule.json", "--rounds", 14, "--workers", 1)
    said = capsys.readouterr().out
    assert said.count("price") == 2 * (len(tl.PRICES) - 1) and f"{len(tried)} positions" in said and "today's" in said


def test_two_ways_of_thinking_at_as_many_boards(record, monkeypatch, capsys):                    # noqa: F811
    folder, d = record
    glance = replace(RULE, glance=0.05)
    (folder / "glance.json").write_text(json.dumps({"rule": asdict(glance), "rounds": 14}))
    for name, rule in (("plain", "rule.json"), ("glanced", "glance.json")):
        run(monkeypatch, folder, "think", "--record", folder / "eight", "--judge", "made up", "--think", folder / rule, "--block", 7, "--rounds", 14, "--price", 0.1, "--run", name)
    rounds = wider.read_rule(folder / "rule.json")[1]
    (folder / "glance.json").write_text(json.dumps({"rule": asdict(glance), "rounds": rounds}))
    ask = ["read", "--labels", folder / "labels", "--against", f"plain,{folder / 'rule.json'}", "--workers", 1, "--prices", "4,1,0.25"]
    capsys.readouterr()
    run(monkeypatch, folder, *ask, "--run", "plain", "--replay", folder / "rule.json")
    said = capsys.readouterr().out.splitlines()
    assert "price     1" in said[2] and said[2].endswith("+0.000 [+0.000, +0.000]") and said[-1].startswith("AS MANY BOARDS") and said[-1].endswith("+0.000 [+0.000, +0.000]")        # itself: no difference
    run(monkeypatch, folder, *ask, "--run", "glanced", "--replay", folder / "glance.json", "--try", "theirs=0,9,aside=1+counts=1")
    said = capsys.readouterr().out.splitlines()
    first, same = said[0], next(s for s in said if s.startswith("AS MANY BOARDS"))
    many = int(first.split(": ")[1].split(" boards")[0])
    assert abs(int(same.split(": ")[1].split(" boards")[0]) - many) <= 1 and "ON THE OTHER OPENINGS" in said[-1] and sum("even numbers" in s for s in said) == 4 and any(s.startswith("  aside 1 and counts 1, ") for s in said)
    # the sums by hand: every position thought through once more, both ways
    (i, sf), x = (lambda x: (labelled(x, np.arange(len(x["index"])), folder / "labels"), x))(tl.taken(folder / "plain"))
    got = {k: [tl.replayed((f, folder / "labels", [(r, rounds)], [])) for f in sorted((folder / k).glob("long_*.npz"))] for k, r in (("plain", RULE), ("glanced", glance))}
    plain, new = (np.concatenate([g[1][0, 0] for g in got[k]])[np.argsort(np.concatenate([g[4] for g in got[k]]))] for k in ("plain", "glanced"))
    assert len(plain) == len(i) and f"gives away {plain.mean():.3f}" in first and f"gives away {new.mean():.3f}; less than the old way: {(plain - new).mean():+.3f}" in said[2]


def test_other_numbers_in_the_rule():
    assert tl.others(RULE, "") == []
    assert tl.others(RULE, "theirs=0,2.5,aside=1+counts=1,aside=2") == [("theirs 0", replace(RULE, theirs=0.0)), ("theirs 2.5", replace(RULE, theirs=2.5)), ("aside 1 and counts 1", replace(RULE, aside=1.0, counts=1.0)),
                                                                       ("aside 2", replace(RULE, aside=2.0))]


def test_half_of_the_positions_at_one_price_half_at_the_other():
    lost, boards = np.array([[1.0, 3], [5, 7], [2, 2]]), np.array([[30, 50], [10, 10], [70, 90]])                    # 40, 10 and 80 boards on average
    many, which, share = tl.at_as_many(lost, boards, 60)
    assert which == (0, 2) and share == 0.5 and list(many) == [1.5, 2.5]
    for target, one in ((5, 1), (10, 1), (40, 0), (80, 2), (200, 2)):
        many, which, share = tl.at_as_many(lost, boards, target)
        assert np.allclose(many, lost[one])


def test_another_network_thinks_about_the_same_moves(record, monkeypatch):                         # noqa: F811
    (folder, d), before = record, made_up

    def other(tokens, ids, whole=False):
        """Finds other moves likely: the same numbers the other way round."""
        w, e, which, best, *lp = before(tokens, ids, True)
        lp = np.where(np.isfinite(lp[0]), -np.arange(lp[0].shape[1])[::-1] * 0.1, -np.inf)
        order = np.argsort(-lp, 1, kind="stable")[:, :6]
        out = (1 - w, e, order, np.take_along_axis(lp, order, 1))
        return [*out, lp] if whole else list(out)
    ask = ["think", "--record", folder / "eight", "--judge", "made up", "--think", folder / "rule.json", "--block", 30, "--rounds", 4, "--price", 1]
    run(monkeypatch, folder, *ask, "--run", "one")
    monkeypatch.setattr(sys.modules[__name__], "made_up", other)
    run(monkeypatch, folder, *ask, "--run", "two", "--same-moves")
    run(monkeypatch, folder, *ask, "--run", "three")
    one, two, three = (tl.taken(folder / k) for k in ("one", "two", "three"))
    assert np.array_equal(one["index"], two["index"])
    assert all(set(a) == set(b) for a, b in zip(one["moves"], two["moves"]))                        # the same moves ...
    assert not np.array_equal(one["moves"], two["moves"]) and not all(set(a) == set(b) for a, b in zip(one["moves"], three["moves"]))         # ... in its own order, and it would have taken others


def test_why_it_still_goes_wrong_after_long_thinking(record, monkeypatch, capsys):               # noqa: F811
    import check_mistakes as cm
    folder, d = record
    run(monkeypatch, folder, "think", "--record", folder / "eight", "--judge", "made up", "--think", folder / "rule.json", "--block", 30, "--rounds", 14, "--price", 0.1, "--run", "long_why")
    index, chosen, lost, moves, sf = cm.longer_choices(folder / "long_why", folder / "labels", 0.1)
    x = tl.taken(folder / "long_why")
    assert np.array_equal(index, x["index"]) and np.array_equal(chosen, x["worth"][-1].argmax(1)) and (lost >= 0).all() and (lost > 0.01).sum() > 4
    monkeypatch.setattr(sys, "argv", ["check_mistakes.py", "--record", str(folder / "eight"), "--labels", str(folder / "labels"), "--judge", "made up", "--think", str(folder / "rule.json"), "--run", "why_long",
                                      "--longer", str(folder / "long_why"), "--price", "0.1", "--rounds", "14", "--nodes", "3000", "--workers", "2", "--n", "8", "--least", "0.01", "--deep", "5"])
    capsys.readouterr()
    cm.main()
    said, got = capsys.readouterr().out, json.loads((folder / "why_long/mistakes.json").read_text())
    assert "differs from the best move in 100%" in said and len(got["mistakes"]) > 1               # it has chosen the same moves again: it thought as long
    boards = x["boards"][-1][np.isin(x["index"], index[lost > 0.01])]
    assert float(said.split("of them, ")[1].split(" boards each")[0]) > 0.5 * boards.mean()


def test_a_price_stops_it_where_no_thought_is_worth_so_much():
    d = {"left": np.array([[9, 1, 5.0], [3, 0.5, 4], [1, 0.2, 3]]), "boards": np.array([[57] * 3, [105] * 3, [153] * 3]), "asked": 1.0, "group": np.arange(3),
         "worth": np.array([[[1, 0], [0, 1], [1, 0]], [[0, 1], [0, 1], [1, 0]], [[1, 0], [1, 0], [0, 1.0]]])}
    assert list(tl.stopped(d, 1)) == [2, 0, 2] and list(tl.stopped(d, 3)) == [1, 0, 2] and list(tl.stopped(d, 5)) == [1, 0, 0] and list(tl.stopped(d, 0.3)) == [2, 2, 2]
    sf = np.array([[0.5, 0.6], [0.5, 0.6], [0.5, 0.6]])
    lines = tl.table(d, sf, (5, 1, 0.3))[0].splitlines()
    # with price 5 it plays the 2nd, the 2nd and the 1st move, after 105, 57 and 57 boards; with 1 the 1st, 2nd, 2nd; with 0.3 the 1st, 1st, 2nd. Only the 2nd loses nothing
    assert "    73 boards" in lines[0] and "gives away 3.333" in lines[0] and "another move in 0.0%" in lines[0]
    assert "   121 boards" in lines[1] and "gives away 3.333; less than with price 5: +0.000" in lines[1] and "another move in 66.7%" in lines[1]
    assert "   153 boards" in lines[2] and "gives away 6.667; less than with price 5: -3.333" in lines[2] and "another move in 100.0%" in lines[2]


def test_the_same_moves_in_another_order_keep_their_labels(tmp_path):
    moves = np.array([[5, 3, 8, 2]] * 98 + [[7, 1, 4, -1], [6, 9, 2, 1]])
    sf = np.where(moves < 0, np.nan, moves / 10)                                                    # so a value tells its move
    np.savez(tmp_path / "labels_0.npz", index=np.arange(100)[::-1], moves=moves[::-1], sf=sf[::-1])
    mine = moves.copy()
    mine[0], mine[98], mine[99] = (3, 5, 8, 2), (1, 7, 4, -1), (6, 9, 2, 3)                         # two in another order, and one whose last move is another
    i, v = labelled({"index": np.arange(103), "moves": np.concatenate([mine, mine[:3]])}, np.arange(103), tmp_path)
    assert list(i) == list(range(99))
    assert np.allclose(np.where(v == 65535, -0.1, v / 65534), np.where(mine[:99] < 0, -1, mine[:99]) / 10, atol=1e-4)
