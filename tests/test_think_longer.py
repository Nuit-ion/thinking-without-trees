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

pytestmark = pytest.mark.skipif(not Path(paths.stockfish_path()).exists(), reason="no Stockfish here")


def run(monkeypatch, folder, *more):
    monkeypatch.setattr(rw, "looker", lambda a: made_up)
    monkeypatch.setattr(paths, "RUNS", folder)
    monkeypatch.setattr(sys, "argv", ["think_longer.py", *map(str, more)])
    tl.main()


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
